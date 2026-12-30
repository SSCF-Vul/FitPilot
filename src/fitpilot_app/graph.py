from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from datetime import date, timedelta
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from fitpilot_app.config import settings
from fitpilot_app.schemas import (
    EXERCISE_ALIASES,
    ConfirmationDecision,
    ConsultKBInput,
    ConsultLastWorkoutInput,
    ConsultProgressInput,
    WorkoutDraft,
    WorkoutParseResult,
    WorkoutSet,
    build_clarification_question,
    normalize_exercise_name,
)
from fitpilot_app.storage import FitPilotRepository
from fitpilot_app.tools import (
    CONSULT_READONLY_TOOLS,
    get_last_workout,
    get_rag_engine,
    get_workout_progress,
    save_workout_log,
    soft_delete_workout_log,
    update_workout_log,
)

logger = logging.getLogger(__name__)


class FitPilotState(MessagesState, total=False):
    intent: str
    decision_mode: Literal["fixed_route", "model_tool_calling", "fallback"]
    partial_slots: dict[str, Any] | None
    pending_draft: dict[str, Any] | None
    last_committed_draft: dict[str, Any] | None
    task_updated_at: float | None
    task_updated_date: str | None
    domain_boundary_idx: int
    expired_task_notice: str | None
    session_reset: bool
    missing_fields: list[str]
    clarification_question: str | None
    clarification_form: dict[str, Any] | None
    query_exercise: str | None
    search_query: str | None
    draft_action: Literal["confirm", "cancel", "expired_cancel"] | None
    retrieved_sources: list[str]
    trace_tool_calls: list[dict[str, Any]]
    stage_timings_ms: dict[str, float]
    llm_calls: int
    token_usage: dict[str, int]
    fallback_used: bool


_MISSING_FIELD_CN: dict[str, str] = {
    "exercise": "动作名",
    "weight": "重量数值",
    "unit": "重量单位（kg/lb）",
    "reps_per_set": "每组次数",
    "sets_reps_mismatch": "组数与次数匹配",
}


def _format_draft_summary(draft: dict[str, Any]) -> str:
    sets = draft.get("sets") or []
    reps_str = "/".join(str(s.get("reps")) for s in sets)
    weights = {f"{float(s.get('weight', 0)):g} {s.get('unit', 'kg')}" for s in sets}
    w_str = next(iter(weights)) if len(weights) == 1 else "多组不同重量"
    ex = draft.get("exercise") or draft.get("exercise_canonical") or "训练"
    d_str = draft.get("workout_date") or ""
    return f"{ex}（{d_str}）{w_str} × {len(sets)}组 [{reps_str}]"


def inspect_expired_task(
    state_values: dict[str, Any] | None,
    *,
    now_ts: float | None = None,
    today_str: str | None = None,
    ttl_minutes: int | None = None,
) -> tuple[bool, bool, str | None]:
    """
    检查结构化任务域是否已跨自然日或超过 TTL（默认 30 分钟）：
    返回 (has_expired_unfinished_task, domain_crossed, notice_text)。
    - 未完成草稿（partial_slots）或未确认草稿（pending_draft）过期时，生成显式中文提醒文案，
      绝不静默丢弃也不让隔夜旧槽位污染今日新任务。
    """
    if not state_values:
        return False, False, None
    now = now_ts if now_ts is not None else time.time()
    today = today_str or date.today().isoformat()
    ttl_sec = (ttl_minutes if ttl_minutes is not None else settings.task_ttl_minutes) * 60

    updated_at = state_values.get("task_updated_at")
    updated_date = state_values.get("task_updated_date")
    if updated_at is None and not updated_date:
        return False, False, None

    crossed_day = bool(updated_date and updated_date != today)
    timed_out = bool(updated_at is not None and (now - float(updated_at)) > ttl_sec)
    if not (crossed_day or timed_out):
        return False, False, None

    reason_time = f"已跨日期（上次停留在 {updated_date}）" if crossed_day else f"已超过 {settings.task_ttl_minutes} 分钟未继续"
    partial = state_values.get("partial_slots")
    pending = state_values.get("pending_draft")

    if isinstance(partial, dict) and any(partial.get(k) is not None for k in ("exercise", "weight", "unit", "reps_per_set")):
        ex = partial.get("exercise") or "训练"
        w = partial.get("weight")
        u = partial.get("unit") or ""
        w_part = f" {float(w):g}{u}" if w is not None else ""
        missing = state_values.get("missing_fields") or []
        missing_cn = "、".join(_MISSING_FIELD_CN.get(m, m) for m in missing) or "必填参数"
        notice = (
            f"你上次记录的「{ex}{w_part}」因信息不全（缺少{missing_cn}）且{reason_time}，"
            "未成功记录（未写入数据库）并已自动清理；如需补记，直接发送完整训练信息即可。"
        )
        return True, True, notice

    if isinstance(pending, dict) and pending.get("exercise"):
        summary = _format_draft_summary(pending)
        action_word = "修改" if pending.get("target_record_id") is not None else "保存"
        notice = (
            f"你上次待确认{action_word}的「{summary}」因未点击确认且{reason_time}，"
            "已自动取消且未写入数据库；如需处理请重新发送。"
        )
        return True, True, notice

    return False, True, None


def _prepend_expired_notice(text: str, state: FitPilotState) -> str:
    notice = state.get("expired_task_notice")
    if not notice:
        return text
    return f"> ⚠️ **未完成任务提醒**：{notice}\n\n{text}"


def extract_text_content(content: Any) -> str:
    """兼容标准字符串与 GPT-6 推理模型的 list[dict] content，绝不泄漏 reasoning 块。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type", "")
                if btype in ("text", "output_text") and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "".join(parts)
    return ""


def _empty_usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}


def _merge_usage(acc: dict[str, int], msg: Any) -> dict[str, int]:
    out = dict(acc or _empty_usage())
    meta = getattr(msg, "usage_metadata", None)
    if not isinstance(meta, dict):
        return out
    out["input_tokens"] += int(meta.get("input_tokens") or 0)
    out["output_tokens"] += int(meta.get("output_tokens") or 0)
    out["total_tokens"] += int(meta.get("total_tokens") or 0)
    details = meta.get("output_token_details") or {}
    if isinstance(details, dict):
        out["reasoning_tokens"] += int(details.get("reasoning") or 0)
    return out


def _merge_timings(base: dict[str, float] | None, delta: dict[str, float]) -> dict[str, float]:
    merged = dict(base or {})
    for k, v in delta.items():
        merged[k] = round(merged.get(k, 0.0) + float(v), 2)
    return merged


def _build_llm(temperature: float = 0.0, streaming: bool = False) -> ChatOpenAI:
    kwargs: dict[str, Any] = {
        "model": settings.openai_model,
        "base_url": settings.openai_base_url,
        "api_key": settings.openai_api_key,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": 0,  # 显式由 _ainvoke_with_retry 控制只读有限退避重试
        "streaming": streaming,
    }
    if streaming:
        kwargs["stream_usage"] = True
    if not settings.openai_model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        kwargs["temperature"] = temperature
    return ChatOpenAI(**kwargs)


def _skip_stream_config(config: RunnableConfig) -> RunnableConfig:
    """为内部结构化解析/工具决策节点附加 skip_stream 标签，防止中间输出泄漏到前端 SSE Token 流。"""
    merged: dict[str, Any] = dict(config)
    tags = list(config.get("tags") or [])
    if "skip_stream" not in tags:
        tags.append("skip_stream")
    merged["tags"] = tags
    return merged  # type: ignore[return-value]


async def _ainvoke_with_retry(
    coro_factory,
    *,
    max_retries: int = 1,
    base_backoff: float = 0.35,
    timeout_s: float | None = None,
):
    """只读调用有限退避重试与超时控制，防止瞬时网络抖动直接失败。"""
    limit = timeout_s or settings.llm_timeout_seconds
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(coro_factory(), timeout=limit)
        except Exception as ex:
            last_err = ex
            # 不对明显的参数/认证错误做无意义重试
            err_s = str(ex).lower()
            if "401" in err_s or "400" in err_s or "invalid_api_key" in err_s:
                raise
            if attempt < max_retries:
                await asyncio.sleep(base_backoff * (2**attempt))
    assert last_err is not None
    raise last_err


def trim_recent_messages(messages: list[BaseMessage], max_len: int | None = None) -> list[BaseMessage]:
    """滑动窗口上下文裁剪：控制长对话 Token 成本，保留最近 N 条消息。"""
    limit = max_len or settings.max_history_messages
    if len(messages) <= limit:
        return list(messages)
    return list(messages[-limit:])


def _latest_human_text(state: FitPilotState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return extract_text_content(msg.content).strip()
    return ""


def _build_sets(weight: float, unit: Literal["kg", "lb"], reps_per_set: list[int]) -> list[WorkoutSet]:
    return [
        WorkoutSet(set_index=i + 1, weight=weight, unit=unit, reps=r)
        for i, r in enumerate(reps_per_set)
    ]


def _resolve_date(raw_date: str | None) -> str:
    today = date.today()
    if not raw_date:
        return today.isoformat()
    cleaned = raw_date.strip()
    if cleaned in ("今天", "today"):
        return today.isoformat()
    if cleaned in ("昨天", "yesterday"):
        return (today - timedelta(days=1)).isoformat()
    try:
        date.fromisoformat(cleaned)
        return cleaned
    except ValueError:
        return today.isoformat()


def _detect_mentioned_exercise(text: str) -> str | None:
    lowered = text.lower()
    # 按长度降序匹配，优先命中“罗马尼亚硬拉 / 平板卧推 / 上斜卧推”而非子串“卧推”
    for alias in sorted(EXERCISE_ALIASES.keys(), key=len, reverse=True):
        if alias in lowered:
            return EXERCISE_ALIASES[alias]
    return None


def _try_fast_route(user_text: str, state: FitPilotState, *, has_partial: bool = False) -> dict[str, Any] | None:
    """
    确定性规则快路径（0 LLM 意图解析耗时）：
    - 仅在无未填完草稿 partial_slots 时启用；
    - 严格避开一切写入/记录/修改/取消意图（全部留给 LLM + Pydantic + HITL）；
    - 对明确的单动作历史查询、纯知识问答、域外/打招呼拦截，以及需要模型自主选工具的复合咨询，省去一次串行意图解析 LLM 调用。
    """
    if has_partial:
        return None

    text = user_text.strip()
    lowered = text.lower()
    if not text:
        return None

    # 任何写操作/记录/修改/删除/确认关键词，绝不走只读咨询快路径
    write_keywords = (
        "记成", "记一下", "帮我记", "记录", "打卡", "入库", "保存", "改成", "修改",
        "算错了", "写错了", "记错了", "实际是", "改为", "更正",
        "删掉", "删除", "移除", "作废", "多记了", "记重了", "撤销",
        "负重", "今天练了", "昨天练了", "公斤", "千克", "kg", "磅", "lb", "已完成",
    )
    if any(kw in lowered for kw in write_keywords):
        return None
    if re.search(r"(今天|昨天).*(三组|两组|四组|五组|\d+\s*组)", text):
        return None

    ex = _detect_mentioned_exercise(text)
    advice_or_progress_kws = (
        "疼", "痛", "酸", "受伤", "怎么练", "建议", "加重量", "加多少", "增重",
        "下一次", "下次", "进步", "趋势", "分析", "参考我", "结合我", "pr", "练得怎么样",
        "调整", "纠错", "要不要", "适合",
    )
    has_advice_or_progress = any(kw in lowered for kw in advice_or_progress_kws)

    # 0. 明确打招呼或明显非健身域外问题 -> 0-LLM 秒级拦截（省 Token 防白嫖）
    greeting_exact = {"你好", "您好", "hi", "hello", "hey", "嗨", "在吗", "你是谁", "你能做什么", "怎么用", "帮助", "help"}
    fitness_domain_kws = (
        "健身", "训练", "力量", "增肌", "减脂", "热身", "拉伸", "有氧", "分化", "蛋白", "补剂",
        "肌酸", "肩", "腰", "膝", "背", "胸", "腿", "臀", "核心", "二头", "三头", "rpe", "1rm",
        "pr", "组数", "次数", "重量", "动作", "杠铃", "哑铃", "器械", "卧推", "深蹲", "硬拉",
        "划船", "引体", "推举", "弯举", "减载", "超负荷", "公斤", "磅",
    )
    offtopic_kws = (
        "天气", "股票", "写代码", "写一段代码", "冒泡排序", "快速排序", "python代码", "java代码",
        "翻译", "写诗", "写作文", "数学题", "旅游", "攻略", "电影", "小说", "笑话", "星座",
        "情感", "面试题", "写简历", "帮我写",
    )
    has_fitness_signal = bool(ex) or any(kw in lowered for kw in fitness_domain_kws)
    if lowered.rstrip("！!？?。") in greeting_exact or (
        not has_fitness_signal and any(kw in lowered for kw in offtopic_kws)
    ):
        return {
            "intent": "general_chat",
            "decision_mode": "fixed_route",
            "query_exercise": None,
            "search_query": text,
            "pending_draft": None,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": 0.1},
            "llm_calls": 0,
            "token_usage": _empty_usage(),
            "fallback_used": False,
        }

    # 1. 明确的单动作历史查询（如“上次卧推做了几组？”“我上次平板卧推做了多少？”）
    if (
        ex
        and ("上次" in text or "最近一次" in text)
        and any(kw in text for kw in ("多少", "几组", "几次", "多重", "重量", "记录", "成绩"))
        and not has_advice_or_progress
    ):
        return {
            "intent": "query_last_workout",
            "decision_mode": "fixed_route",
            "query_exercise": ex,
            "search_query": text,
            "pending_draft": None,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": 0.1},
            "llm_calls": 0,
            "token_usage": _empty_usage(),
            "fallback_used": False,
        }

    # 2. 明确的纯健身知识问答（不含个人指代词与历史词）
    personal_kws = ("我", "上次", "最近", "之前", "这次", "个人", "历史", "记录", "pr", "下一次", "下次")
    kb_kws = (
        "热身", "四分化", "分化", "有氧", "蛋白质", "恢复", "减载", "渐进超负荷",
        "双渐进", "膝盖内扣", "眨眼", "butt wink", "valgus", "pull the slack",
        "面拉", "face pull", "肩峰", "动作要领", "腰椎", "保护腰", "发力感",
    )
    if not any(kw in lowered for kw in personal_kws) and any(kw in lowered for kw in kb_kws):
        return {
            "intent": "fitness_qa",
            "decision_mode": "fixed_route",
            "query_exercise": ex,
            "search_query": text,
            "pending_draft": None,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": 0.1},
            "llm_calls": 0,
            "token_usage": _empty_usage(),
            "fallback_used": False,
        }

    # 3. 明确的咨询/进步分析/复合建议 -> 直接进入原生 Function Calling ReAct 节点由模型自主决定调哪些只读工具
    if has_advice_or_progress and any(kw in lowered for kw in ("我", "上次", "最近", "之前", "下次", "下一次", "pr")):
        return {
            "intent": "agentic_rag",
            "decision_mode": "model_tool_calling",
            "query_exercise": ex,
            "search_query": text,
            "pending_draft": None,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": 0.1},
            "llm_calls": 0,
            "token_usage": _empty_usage(),
            "fallback_used": False,
        }

    return None


async def parse_and_route(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """意图路由 + 结构化槽位抽取 + 跨天/超时任务域隔离 + 多轮缺参持久化 + 已入库向前指代修改。"""
    t0 = time.perf_counter()
    now_ts = time.time()
    today_str = date.today().isoformat()
    user_text = _latest_human_text(state)

    # 1. 任务域生命周期检查（跨自然日或超时 30min -> 清空旧任务域 + 生成显式未完成提醒）
    has_expired, domain_crossed, expired_notice = inspect_expired_task(
        state, now_ts=now_ts, today_str=today_str
    )
    all_msgs = state.get("messages", [])
    domain_boundary_idx = int(state.get("domain_boundary_idx") or 0)
    session_reset = False

    if domain_crossed:
        domain_boundary_idx = max(0, len(all_msgs) - 1)
        partial: dict[str, Any] = {}
        last_committed = None
        session_reset = True
    else:
        partial = dict(state.get("partial_slots") or {})
        last_committed = state.get("last_committed_draft")
        # 若此前由 _prepare_invocation 触发过过期取消，透传已写入 state 的提醒
        if not expired_notice and state.get("expired_task_notice"):
            expired_notice = state.get("expired_task_notice")

    domain_patch: dict[str, Any] = {
        "domain_boundary_idx": domain_boundary_idx,
        "expired_task_notice": expired_notice,
        "session_reset": session_reset,
        "clarification_form": None,
    }
    if domain_crossed:
        domain_patch["partial_slots"] = None
        domain_patch["pending_draft"] = None
        domain_patch["last_committed_draft"] = None
        try:
            u_id = str(config["configurable"].get("user_id", ""))
            t_id = str(config["configurable"].get("thread_id", ""))
            if u_id and t_id:
                await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=t_id, user_id=u_id)
        except Exception:
            pass

    # 快速通道 1：刚保存完且无待确认草稿时，用户再次发送“确认/保存” -> 触发幂等防重演示链路
    confirm_tokens = {"确认", "确认保存", "保存", "确定", "好的保存", "ok", "yes", "confirm"}
    if user_text.lower() in confirm_tokens and last_committed and not state.get("pending_draft"):
        return {
            **domain_patch,
            "intent": "duplicate_confirm",
            "decision_mode": "fixed_route",
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": round((time.perf_counter() - t0) * 1000, 2)},
            "llm_calls": 0,
            "token_usage": _empty_usage(),
            "fallback_used": False,
        }

    # 快速通道 2：明确的只读历史/知识/咨询/域外直达路由（省去冗余串行解析 LLM 调用）
    fast = _try_fast_route(user_text, state, has_partial=bool(partial))
    if fast is not None:
        return {**domain_patch, **fast}

    last_committed_ctx = (
        json.dumps(
            {
                "record_id": last_committed.get("record_id"),
                "summary": _format_draft_summary(last_committed),
                "exercise": last_committed.get("exercise"),
                "workout_date": last_committed.get("workout_date"),
                "sets": last_committed.get("sets"),
            },
            ensure_ascii=False,
        )
        if isinstance(last_committed, dict) and last_committed.get("record_id")
        else "无"
    )

    system_prompt = (
        f"你是 FitPilot 智能健身助手的意图识别与参数抽取模块。今天日期是 {today_str}。\n"
        "请严格遵守以下规则输出 JSON：\n"
        "1. 意图分类：\n"
        "   - log_workout：用户想要新建记录一组/多组训练（含“把刚才建议的重量记成今天已完成”），或正在补充上一轮缺失的重量/单位/次数。\n"
        "   - update_workout：用户明确表示刚才已保存的那条训练数据算错了/写错了、要修改刚刚记下的重量、单位、组数、次数、日期或动作（例如“刚才重量算错了，实际是100kg”“把刚才那条次数改成8/8/6”）。仅抽取用户明确要改的新字段，未提到的字段填 null。\n"
        "   - delete_workout：用户明确表示多记了/记重了某条训练记录、想删除或作废它（例如“刚才那条卧推多记了，帮我删掉”“把我上次深蹲记录删掉”）。如果用户提到了具体动作名请填入 exercise，未提则填 null。\n"
        "   - query_last_workout：用户单纯查询自己上次某个动作做了多少（不涉及伤痛纠错或训练建议）。\n"
        "   - query_progress：用户单纯查询自己某动作的最高重量 PR 或历史记录统计（不涉及伤痛纠错或下次加重量建议）。\n"
        "   - agentic_rag：复合咨询！用户结合自己训练表现询问动作纠错、伤痛调整、下次加不加重量、进步分析或训练建议。\n"
        "   - fitness_qa：单纯询问健身动作要领、伤痛原因、分化计划、热身、单位换算或营养恢复知识。\n"
        "   - general_chat：普通打招呼或与健身无关的域外闲聊。\n"
        "2. 记录训练（log_workout）强约束：\n"
        "   - **绝不猜测**用户没说出的动作、重量、单位（kg/lb）或每组次数！如果用户只说'60'没说公斤/kg/磅/lb，unit 必须为 null！\n"
        "   - '公斤'/'千克'/'kg' 统一为 'kg'，'磅'/'lb' 统一为 'lb'。\n"
        "   - 如果用户说'3组每组10次'，reps_per_set 为 [10, 10, 10]，sets_count 为 3。\n"
        "   - 如果存在上一轮未填完的草稿槽位，且用户本轮是在补充缺失参数，请结合旧槽位一起输出完整字段；如果用户本轮是在插问健身知识/查历史，请正常分类为 fitness_qa/query_last_workout/agentic_rag。\n"
        f"3. 当前未完成的结构化草稿槽位：{json.dumps(partial, ensure_ascii=False)}\n"
        f"4. 当前会话最近一次已入库的训练记录（供 update_workout 向前指代修改）：{last_committed_ctx}\n"
    )

    scoped_messages = all_msgs[domain_boundary_idx:] if domain_boundary_idx < len(all_msgs) else all_msgs[-1:]
    history = trim_recent_messages(scoped_messages, max_len=settings.max_history_messages)
    fallback_used = False
    usage = _empty_usage()
    llm_calls = 0
    try:
        llm = _build_llm(temperature=0.0, streaming=False).with_structured_output(
            WorkoutParseResult, include_raw=True
        )
        raw_res = await _ainvoke_with_retry(
            lambda: llm.ainvoke([SystemMessage(content=system_prompt), *history], _skip_stream_config(config)),
            max_retries=1,
        )
        llm_calls = 1
        if isinstance(raw_res, dict):
            parsed: WorkoutParseResult = raw_res["parsed"]
            usage = _merge_usage(usage, raw_res.get("raw"))
        else:
            parsed = raw_res
    except Exception as ex:
        logger.warning("LLM structured parse failed, using graceful fallback: %s", ex)
        fallback_used = True
        parsed = WorkoutParseResult(intent="general_chat")

    parse_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 已入库记录的向前指代修改 -> 合并修改字段并强制进入 HITL Diff 确认卡片
    if parsed.intent == "update_workout":
        if not (isinstance(last_committed, dict) and last_committed.get("record_id")):
            return {
                **domain_patch,
                "intent": "update_workout",
                "decision_mode": "fixed_route",
                "pending_draft": None,
                "missing_fields": ["no_target_record"],
                "clarification_question": (
                    "当前会话里还没有刚保存的训练记录可供直接修改。"
                    "你可以在左侧「训练数据看板」中删除误记后重新记录，或直接发送一条完整的训练记录。"
                ),
                "retrieved_sources": [],
                "trace_tool_calls": [],
                "stage_timings_ms": {"intent_parse_ms": parse_ms},
                "llm_calls": llm_calls,
                "token_usage": usage,
                "fallback_used": fallback_used,
            }
        prev_sets = last_committed.get("sets") or []
        base_weight = float(prev_sets[0]["weight"]) if prev_sets else 0.0
        base_unit: Literal["kg", "lb"] = prev_sets[0]["unit"] if prev_sets else "kg"
        base_reps = [int(s["reps"]) for s in prev_sets] if prev_sets else [1]
        new_ex = parsed.exercise or str(last_committed.get("exercise") or "卧推")
        new_date = _resolve_date(parsed.workout_date) if parsed.workout_date else str(last_committed.get("workout_date") or today_str)
        new_weight = parsed.weight if parsed.weight is not None else base_weight
        new_unit = parsed.unit or base_unit
        new_reps = parsed.reps_per_set or base_reps
        new_notes = parsed.notes or str(last_committed.get("notes") or "")
        update_draft = WorkoutDraft(
            draft_id=str(last_committed.get("draft_id") or f"upd-{uuid.uuid4().hex[:8]}"),
            exercise=new_ex,
            exercise_canonical=normalize_exercise_name(new_ex),
            workout_date=new_date,
            sets=_build_sets(new_weight, new_unit, new_reps),
            notes=new_notes,
            target_record_id=int(last_committed["record_id"]),
            previous_summary=_format_draft_summary(last_committed),
            pending_action="update",
        )
        try:
            u_id = str(config["configurable"].get("user_id", ""))
            t_id = str(config["configurable"].get("thread_id", ""))
            if u_id and t_id:
                await asyncio.to_thread(
                    FitPilotRepository().upsert_pending_task,
                    thread_id=t_id,
                    user_id=u_id,
                    task_type="pending_update",
                    exercise=update_draft.exercise_canonical,
                    weight=new_weight,
                    unit=new_unit,
                    summary=_format_draft_summary(update_draft.model_dump()),
                    updated_at=now_ts,
                    updated_date=today_str,
                )
        except Exception:
            pass
        return {
            **domain_patch,
            "intent": "update_workout",
            "decision_mode": "fixed_route",
            "pending_draft": update_draft.model_dump(),
            "task_updated_at": now_ts,
            "task_updated_date": today_str,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": parse_ms},
            "llm_calls": llm_calls,
            "token_usage": usage,
            "fallback_used": fallback_used,
        }

    # 已入库记录的对话软删除 -> 绝不物理删库，强制进入 HITL 风险确认卡片后置 is_deleted=1
    if parsed.intent == "delete_workout":
        u_id = str(config["configurable"].get("user_id", "default_user"))
        t_id = str(config["configurable"].get("thread_id", ""))
        target_rec: dict[str, Any] | None = None
        req_canon = normalize_exercise_name(parsed.exercise) if parsed.exercise else None

        if (
            isinstance(last_committed, dict)
            and last_committed.get("record_id")
            and (req_canon is None or last_committed.get("exercise_canonical") == req_canon)
        ):
            target_rec = dict(last_committed)
        elif req_canon:
            last_res = await asyncio.to_thread(
                FitPilotRepository().get_last_workout, user_id=u_id, exercise=req_canon
            )
            if last_res.found and last_res.record:
                rec = last_res.record
                target_rec = {
                    "record_id": rec["id"],
                    "draft_id": rec["draft_id"],
                    "exercise": rec["exercise"],
                    "exercise_canonical": rec["exercise_canonical"],
                    "workout_date": rec["workout_date"],
                    "sets": rec["sets"],
                    "notes": rec.get("notes", ""),
                }
        elif isinstance(last_committed, dict) and last_committed.get("record_id"):
            target_rec = dict(last_committed)

        if not target_rec:
            return {
                **domain_patch,
                "intent": "delete_workout",
                "decision_mode": "fixed_route",
                "pending_draft": None,
                "missing_fields": ["no_target_record"],
                "clarification_question": (
                    "没有找到可供作废的对应训练记录。"
                    "你可以指定具体动作（例如“把我上次卧推记录删掉”），或在左侧「训练数据看板」里直接点删除。"
                ),
                "retrieved_sources": [],
                "trace_tool_calls": [],
                "stage_timings_ms": {"intent_parse_ms": parse_ms},
                "llm_calls": llm_calls,
                "token_usage": usage,
                "fallback_used": fallback_used,
            }

        del_sets = [WorkoutSet.model_validate(s) for s in (target_rec.get("sets") or [])]
        del_draft = WorkoutDraft(
            draft_id=str(target_rec.get("draft_id") or f"del-{uuid.uuid4().hex[:8]}"),
            exercise=str(target_rec.get("exercise") or "训练"),
            exercise_canonical=str(target_rec.get("exercise_canonical") or normalize_exercise_name(str(target_rec.get("exercise") or "训练"))),
            workout_date=str(target_rec.get("workout_date") or today_str),
            sets=del_sets,
            notes=str(target_rec.get("notes") or ""),
            target_record_id=int(target_rec["record_id"]),
            previous_summary=_format_draft_summary(target_rec),
            pending_action="delete",
        )
        try:
            if u_id and t_id:
                await asyncio.to_thread(
                    FitPilotRepository().upsert_pending_task,
                    thread_id=t_id,
                    user_id=u_id,
                    task_type="pending_delete",
                    exercise=del_draft.exercise_canonical,
                    weight=del_sets[0].weight if del_sets else None,
                    unit=del_sets[0].unit if del_sets else "kg",
                    summary=del_draft.previous_summary or "",
                    updated_at=now_ts,
                    updated_date=today_str,
                )
        except Exception:
            pass
        return {
            **domain_patch,
            "intent": "delete_workout",
            "decision_mode": "fixed_route",
            "pending_draft": del_draft.model_dump(),
            "task_updated_at": now_ts,
            "task_updated_date": today_str,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": parse_ms},
            "llm_calls": llm_calls,
            "token_usage": usage,
            "fallback_used": fallback_used,
        }

    if parsed.intent == "log_workout" and partial:
        merged_exercise = parsed.exercise or partial.get("exercise")
        merged_date = parsed.workout_date or partial.get("workout_date")
        merged_weight = parsed.weight if parsed.weight is not None else partial.get("weight")
        merged_unit = parsed.unit or partial.get("unit")
        merged_sets_count = parsed.sets_count if parsed.sets_count is not None else partial.get("sets_count")
        merged_reps = parsed.reps_per_set or partial.get("reps_per_set")
        merged_notes = parsed.notes or partial.get("notes", "")
        parsed = WorkoutParseResult(
            intent="log_workout",
            exercise=merged_exercise,
            workout_date=merged_date,
            weight=merged_weight,
            unit=merged_unit,
            sets_count=merged_sets_count,
            reps_per_set=merged_reps,
            notes=merged_notes,
        )

    if parsed.intent == "log_workout":
        if parsed.missing_fields:
            new_partial = {
                "exercise": parsed.exercise,
                "workout_date": parsed.workout_date,
                "weight": parsed.weight,
                "unit": parsed.unit,
                "sets_count": parsed.sets_count,
                "reps_per_set": parsed.reps_per_set,
                "notes": parsed.notes,
            }
            try:
                u_id = str(config["configurable"].get("user_id", ""))
                t_id = str(config["configurable"].get("thread_id", ""))
                if u_id and t_id:
                    await asyncio.to_thread(
                        FitPilotRepository().upsert_pending_task,
                        thread_id=t_id,
                        user_id=u_id,
                        task_type="partial_slots",
                        exercise=normalize_exercise_name(parsed.exercise) if parsed.exercise else "",
                        weight=parsed.weight,
                        unit=parsed.unit or "",
                        missing_fields=parsed.missing_fields,
                        updated_at=now_ts,
                        updated_date=today_str,
                    )
            except Exception:
                pass
            return {
                **domain_patch,
                "intent": "log_workout",
                "decision_mode": "fixed_route",
                "partial_slots": new_partial,
                "pending_draft": None,
                "task_updated_at": now_ts,
                "task_updated_date": today_str,
                "missing_fields": parsed.missing_fields,
                "clarification_question": parsed.clarification_question,
                "retrieved_sources": [],
                "trace_tool_calls": [],
                "stage_timings_ms": {"intent_parse_ms": parse_ms},
                "llm_calls": llm_calls,
                "token_usage": usage,
                "fallback_used": fallback_used,
            }
        draft = WorkoutDraft(
            draft_id=f"fp-{uuid.uuid4().hex[:8]}",
            exercise=parsed.exercise or "未知动作",
            exercise_canonical=normalize_exercise_name(parsed.exercise or "未知动作"),
            workout_date=_resolve_date(parsed.workout_date),
            sets=_build_sets(parsed.weight or 0.0, parsed.unit or "kg", parsed.reps_per_set or [1]),
            notes=parsed.notes,
        )
        try:
            u_id = str(config["configurable"].get("user_id", ""))
            t_id = str(config["configurable"].get("thread_id", ""))
            if u_id and t_id:
                await asyncio.to_thread(
                    FitPilotRepository().upsert_pending_task,
                    thread_id=t_id,
                    user_id=u_id,
                    task_type="pending_draft",
                    exercise=draft.exercise_canonical,
                    weight=parsed.weight,
                    unit=parsed.unit or "kg",
                    summary=_format_draft_summary(draft.model_dump()),
                    updated_at=now_ts,
                    updated_date=today_str,
                )
        except Exception:
            pass
        return {
            **domain_patch,
            "intent": "log_workout",
            "decision_mode": "fixed_route",
            "partial_slots": None,
            "pending_draft": draft.model_dump(),
            "task_updated_at": now_ts,
            "task_updated_date": today_str,
            "missing_fields": [],
            "clarification_question": None,
            "retrieved_sources": [],
            "trace_tool_calls": [],
            "stage_timings_ms": {"intent_parse_ms": parse_ms},
            "llm_calls": llm_calls,
            "token_usage": usage,
            "fallback_used": fallback_used,
        }

    # 非写库意图（插问咨询/查历史/知识问答）：保留同任务域内未过期的结构化 partial_slots，不丢失半成品草稿！
    preserved_state: dict[str, Any] = {
        **domain_patch,
        "intent": parsed.intent,
        "decision_mode": "model_tool_calling" if parsed.intent == "agentic_rag" else ("fallback" if fallback_used else "fixed_route"),
        "pending_draft": None,
        "missing_fields": [],
        "clarification_question": None,
        "query_exercise": parsed.exercise,
        "search_query": parsed.search_query or user_text,
        "retrieved_sources": [],
        "trace_tool_calls": [],
        "stage_timings_ms": {"intent_parse_ms": parse_ms},
        "llm_calls": llm_calls,
        "token_usage": usage,
        "fallback_used": fallback_used,
    }
    if partial:
        preserved_state["partial_slots"] = partial
    return preserved_state


def route_after_parse(state: FitPilotState) -> str:
    intent = state.get("intent", "general_chat")
    if intent == "duplicate_confirm":
        return "execute_idempotent_save"
    if intent == "query_last_workout":
        return "execute_query_tool"
    if intent == "query_progress":
        return "execute_progress_tool"
    if intent == "agentic_rag":
        return "execute_agentic_rag"
    if intent == "fitness_qa":
        return "execute_fitness_qa"
    if intent in ("update_workout", "delete_workout"):
        if state.get("pending_draft"):
            return "review_and_confirm"
        return "ask_clarification"
    if intent == "log_workout":
        if state.get("missing_fields"):
            return "ask_clarification"
        return "review_and_confirm"
    return "respond_general"


async def ask_clarification(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """缺参追问节点：输出文字提示，同时为训练记录缺参生成“执练风”交互式滑块表单 payload（支持参考上次重量预填）。"""
    question = state.get("clarification_question") or build_clarification_question(["weight", "unit"])
    missing = list(state.get("missing_fields") or [])
    partial = dict(state.get("partial_slots") or {})
    form_payload: dict[str, Any] | None = None

    # 仅在新建记录缺参场景下弹出交互表单（no_target_record 不弹新建表单）
    if state.get("intent") == "log_workout" and "no_target_record" not in missing:
        ex_raw = partial.get("exercise") or ""
        ex_canon = normalize_exercise_name(ex_raw) if ex_raw else ""
        last_ref: dict[str, Any] | None = None
        if ex_canon:
            try:
                user_id = str(config["configurable"].get("user_id", "default_user"))
                repo = FitPilotRepository()
                last_res = await asyncio.to_thread(repo.get_last_workout, user_id=user_id, exercise=ex_canon)
                if last_res.found and last_res.record:
                    rec = last_res.record
                    sets_list = rec.get("sets") or []
                    if sets_list:
                        last_ref = {
                            "workout_date": rec.get("workout_date"),
                            "weight": float(sets_list[0].get("weight", 60)),
                            "unit": sets_list[0].get("unit", "kg"),
                            "sets_count": len(sets_list),
                            "reps_per_set": [int(s.get("reps", 8)) for s in sets_list],
                        }
            except Exception as ex:
                logger.debug("Fetch last reference for form failed: %s", ex)

        default_weight = partial.get("weight")
        if default_weight is None:
            default_weight = last_ref["weight"] if last_ref else 60.0
        default_unit = partial.get("unit") or (last_ref["unit"] if last_ref else "kg")
        default_reps = partial.get("reps_per_set")
        if not default_reps:
            sc = partial.get("sets_count") or (last_ref["sets_count"] if last_ref else 4)
            default_reps = (
                list(last_ref["reps_per_set"])
                if last_ref and not partial.get("sets_count")
                else [8] * max(1, min(int(sc), 10))
            )

        form_payload = {
            "type": "workout_form",
            "draft_id": f"form-{uuid.uuid4().hex[:8]}",
            "exercise": ex_raw or "卧推",
            "exercise_canonical": ex_canon or "卧推",
            "workout_date": _resolve_date(partial.get("workout_date")),
            "weight": float(default_weight),
            "unit": default_unit,
            "sets_count": len(default_reps),
            "reps_per_set": [int(r) for r in default_reps],
            "notes": partial.get("notes") or "",
            "missing_fields": missing,
            "last_reference": last_ref,
        }

    return {
        "expired_task_notice": None,
        "clarification_form": form_payload,
        "messages": [AIMessage(content=_prepend_expired_notice(question, state))],
    }


async def review_and_confirm(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """HITL 人工确认节点（LangGraph interrupt()），支持新建保存与已入库 Diff 修改，修改时保持同一 draft_id/record_id。"""
    draft_dict = dict(state["pending_draft"])
    draft_obj = WorkoutDraft.model_validate(draft_dict)
    notice = state.get("expired_task_notice")

    while True:
        if draft_obj.pending_action == "delete":
            payload_type = "workout_delete_confirm"
        elif draft_obj.target_record_id is not None:
            payload_type = "workout_update_confirm"
        else:
            payload_type = "workout_confirm"
        card_msg = draft_obj.format_card()
        if notice:
            card_msg = f"> ⚠️ **未完成任务提醒**：{notice}\n\n{card_msg}"
        user_reply = str(
            interrupt(
                {
                    "type": payload_type,
                    "draft": draft_obj.model_dump(),
                    "message": card_msg,
                    "expired_task_notice": notice,
                }
            )
        ).strip()
        notice = None
        if user_reply == "__EXPIRED_AUTO_CANCEL__":
            return {
                "pending_draft": None,
                "draft_action": "expired_cancel",
            }
        lowered = user_reply.lower()

        if lowered in {"确认", "确认保存", "确认修改", "确认删除", "确认移除", "确认作废", "删除", "保存", "确定", "对", "没问题", "ok", "yes", "confirm"}:
            return {
                "pending_draft": draft_obj.model_dump(),
                "draft_action": "confirm",
                "expired_task_notice": None,
                "messages": [HumanMessage(content=user_reply)],
            }
        if lowered in {"取消", "不用了", "算了", "不保存", "不改了", "不删了", "保留", "保留不删", "放弃", "cancel", "no"}:
            return {
                "pending_draft": None,
                "draft_action": "cancel",
                "expired_task_notice": None,
                "messages": [HumanMessage(content=user_reply)],
            }

        decision_prompt = (
            "用户正在确认一条待保存或待修改的健身训练草稿，请判断用户回复的意图。\n"
            f"当前草稿：{json.dumps(draft_obj.model_dump(), ensure_ascii=False)}\n"
            f"用户回复：{user_reply}\n"
            "如果用户要修改重量/单位/每组次数/日期/动作，请将 action 设为 'modify' 并填写对应新字段；未改的字段填 null。"
        )
        try:
            llm = _build_llm(temperature=0.0, streaming=False).with_structured_output(ConfirmationDecision)
            decision: ConfirmationDecision = await _ainvoke_with_retry(
                lambda: llm.ainvoke([SystemMessage(content=decision_prompt)], _skip_stream_config(config)),
                max_retries=1,
            )
        except Exception:
            decision = ConfirmationDecision(action="unclear")

        if decision.action == "confirm":
            return {
                "pending_draft": draft_obj.model_dump(),
                "draft_action": "confirm",
                "expired_task_notice": None,
                "messages": [HumanMessage(content=user_reply)],
            }
        if decision.action == "cancel":
            return {
                "pending_draft": None,
                "draft_action": "cancel",
                "expired_task_notice": None,
                "messages": [HumanMessage(content=user_reply)],
            }
        if decision.action == "modify":
            cur_weight = decision.new_weight if decision.new_weight is not None else draft_obj.sets[0].weight
            cur_unit = decision.new_unit or draft_obj.sets[0].unit
            cur_reps = decision.new_reps_per_set or [s.reps for s in draft_obj.sets]
            cur_ex = decision.new_exercise or draft_obj.exercise
            cur_date = _resolve_date(decision.new_workout_date) if decision.new_workout_date else draft_obj.workout_date
            draft_obj = WorkoutDraft(
                draft_id=draft_obj.draft_id,
                exercise=cur_ex,
                exercise_canonical=normalize_exercise_name(cur_ex),
                workout_date=cur_date,
                sets=_build_sets(cur_weight, cur_unit, cur_reps),
                notes=draft_obj.notes,
                target_record_id=draft_obj.target_record_id,
                previous_summary=draft_obj.previous_summary,
                pending_action=draft_obj.pending_action,
            )
            continue


def route_after_confirm(state: FitPilotState) -> str:
    if state.get("draft_action") == "expired_cancel":
        return "cancel_expired_draft"
    if state.get("draft_action") == "confirm":
        pending = state.get("pending_draft") or {}
        if pending.get("pending_action") == "delete":
            return "execute_soft_delete_tool"
        if pending.get("target_record_id") is not None:
            return "execute_update_tool"
        return "execute_save_tool"
    return "cancel_draft"


async def cancel_draft(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    try:
        u_id = str(config["configurable"].get("user_id", ""))
        t_id = str(config["configurable"].get("thread_id", ""))
        if u_id and t_id:
            await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=t_id, user_id=u_id)
    except Exception:
        pass
    return {
        "pending_draft": None,
        "draft_action": None,
        "expired_task_notice": None,
        "messages": [AIMessage(content="好的，已取消本次训练记录操作，未改动数据库。需要重新记录时直接告诉我即可。")],
    }


async def cancel_expired_draft(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """超时未确认草稿静默结束旧中断节点，保留提醒给紧随其后的新对话轮次展示。"""
    _, _, notice = inspect_expired_task(state)
    try:
        u_id = str(config["configurable"].get("user_id", ""))
        t_id = str(config["configurable"].get("thread_id", ""))
        if u_id and t_id:
            await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=t_id, user_id=u_id)
    except Exception:
        pass
    return {
        "pending_draft": None,
        "partial_slots": None,
        "last_committed_draft": None,
        "draft_action": None,
        "expired_task_notice": notice,
        "session_reset": True,
        "domain_boundary_idx": len(state.get("messages", [])),
    }


async def execute_save_tool(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """调用 save_workout_log 工具将已确认草稿幂等写入长期 SQLite 库。"""
    t0 = time.perf_counter()
    draft_dict = dict(state["pending_draft"])
    user_id = str(config["configurable"].get("user_id", "default_user"))
    thread_id = str(config["configurable"].get("thread_id", ""))
    tool_args = {
        "user_id": user_id,
        "draft_id": draft_dict["draft_id"],
        "thread_id": thread_id,
        "exercise": draft_dict["exercise"],
        "workout_date": draft_dict["workout_date"],
        "sets": draft_dict["sets"],
        "notes": draft_dict.get("notes", ""),
    }
    raw_out = await asyncio.to_thread(save_workout_log.invoke, tool_args)
    parsed_out = json.loads(raw_out)
    try:
        if user_id and thread_id:
            await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=thread_id, user_id=user_id)
    except Exception:
        pass
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    committed = dict(draft_dict)
    committed["record_id"] = parsed_out.get("record_id")
    trace_entry = {
        "tool": "save_workout_log",
        "args": {"exercise": draft_dict["exercise"], "draft_id": draft_dict["draft_id"], "workout_date": draft_dict["workout_date"]},
        "result": parsed_out,
        "duration_ms": db_ms,
        "deduplicated": False,
        "error": None,
    }
    return {
        "pending_draft": None,
        "draft_action": None,
        "last_committed_draft": committed,
        "task_updated_at": time.time(),
        "task_updated_date": date.today().isoformat(),
        "expired_task_notice": None,
        "decision_mode": "fixed_route",
        "trace_tool_calls": [trace_entry],
        "stage_timings_ms": _merge_timings(state.get("stage_timings_ms"), {"db_query_ms": db_ms}),
        "messages": [AIMessage(content=parsed_out["message"])],
    }


async def execute_update_tool(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """用户确认 Diff 后，调用 update_workout_log 工具按 record_id 更新已保存的训练记录。"""
    t0 = time.perf_counter()
    draft_dict = dict(state["pending_draft"])
    user_id = str(config["configurable"].get("user_id", "default_user"))
    record_id = int(draft_dict["target_record_id"])
    tool_args = {
        "user_id": user_id,
        "record_id": record_id,
        "exercise": draft_dict["exercise"],
        "workout_date": draft_dict["workout_date"],
        "sets": draft_dict["sets"],
        "notes": draft_dict.get("notes", ""),
    }
    raw_out = await asyncio.to_thread(update_workout_log.invoke, tool_args)
    parsed_out = json.loads(raw_out)
    try:
        thread_id = str(config["configurable"].get("thread_id", ""))
        if user_id and thread_id:
            await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=thread_id, user_id=user_id)
    except Exception:
        pass
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    committed = dict(draft_dict)
    committed["record_id"] = record_id
    committed["target_record_id"] = None
    committed["previous_summary"] = None
    trace_entry = {
        "tool": "update_workout_log",
        "args": {"record_id": record_id, "exercise": draft_dict["exercise"], "workout_date": draft_dict["workout_date"]},
        "result": parsed_out,
        "duration_ms": db_ms,
        "deduplicated": False,
        "error": None,
    }
    return {
        "pending_draft": None,
        "draft_action": None,
        "last_committed_draft": committed if parsed_out.get("status") == "updated" else state.get("last_committed_draft"),
        "task_updated_at": time.time(),
        "task_updated_date": date.today().isoformat(),
        "expired_task_notice": None,
        "decision_mode": "fixed_route",
        "trace_tool_calls": [trace_entry],
        "stage_timings_ms": _merge_timings(state.get("stage_timings_ms"), {"db_query_ms": db_ms}),
        "messages": [AIMessage(content=parsed_out["message"])],
    }


async def execute_soft_delete_tool(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """用户 HITL 确认作废后，调用 soft_delete_workout_log 以 UPDATE is_deleted=1 替代物理删库。"""
    t0 = time.perf_counter()
    draft_dict = dict(state["pending_draft"])
    user_id = str(config["configurable"].get("user_id", "default_user"))
    thread_id = str(config["configurable"].get("thread_id", ""))
    record_id = int(draft_dict["target_record_id"])
    raw_out = await asyncio.to_thread(
        soft_delete_workout_log.invoke, {"user_id": user_id, "record_id": record_id}
    )
    parsed_out = json.loads(raw_out)
    try:
        if user_id and thread_id:
            await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=thread_id, user_id=user_id)
    except Exception:
        pass
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace_entry = {
        "tool": "soft_delete_workout_log",
        "args": {"record_id": record_id, "exercise": draft_dict.get("exercise", "")},
        "result": parsed_out,
        "duration_ms": db_ms,
        "deduplicated": False,
        "error": None,
    }
    prev_committed = state.get("last_committed_draft")
    clear_committed = isinstance(prev_committed, dict) and prev_committed.get("record_id") == record_id
    return {
        "pending_draft": None,
        "draft_action": None,
        "last_committed_draft": None if clear_committed else prev_committed,
        "task_updated_at": time.time(),
        "task_updated_date": date.today().isoformat(),
        "expired_task_notice": None,
        "decision_mode": "fixed_route",
        "trace_tool_calls": [trace_entry],
        "stage_timings_ms": _merge_timings(state.get("stage_timings_ms"), {"db_query_ms": db_ms}),
        "messages": [AIMessage(content=parsed_out["message"])],
    }


async def execute_idempotent_save(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """重复确认时复用原 draft_id 再次调用 save_workout_log，触发数据库 UNIQUE(user_id, draft_id) 幂等拦截。"""
    t0 = time.perf_counter()
    draft_dict = state["last_committed_draft"]
    user_id = str(config["configurable"].get("user_id", "default_user"))
    thread_id = str(config["configurable"].get("thread_id", ""))
    tool_args = {
        "user_id": user_id,
        "draft_id": draft_dict["draft_id"],
        "thread_id": thread_id,
        "exercise": draft_dict["exercise"],
        "workout_date": draft_dict["workout_date"],
        "sets": draft_dict["sets"],
        "notes": draft_dict.get("notes", ""),
    }
    raw_out = await asyncio.to_thread(save_workout_log.invoke, tool_args)
    parsed_out = json.loads(raw_out)
    try:
        if user_id and thread_id:
            await asyncio.to_thread(FitPilotRepository().clear_pending_task, thread_id=thread_id, user_id=user_id)
    except Exception:
        pass
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace_entry = {
        "tool": "save_workout_log",
        "args": {"exercise": draft_dict["exercise"], "draft_id": draft_dict["draft_id"]},
        "result": parsed_out,
        "duration_ms": db_ms,
        "deduplicated": False,
        "error": None,
    }
    return {
        "decision_mode": "fixed_route",
        "trace_tool_calls": [trace_entry],
        "stage_timings_ms": _merge_timings(state.get("stage_timings_ms"), {"db_query_ms": db_ms}),
        "messages": [AIMessage(content=parsed_out["message"])],
    }


async def execute_query_tool(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """跨会话调用 get_last_workout 工具查询历史训练记录（明确查询直出，不强制调知识库或额外生成 LLM）。"""
    t0 = time.perf_counter()
    user_id = str(config["configurable"].get("user_id", "default_user"))
    exercise = state.get("query_exercise") or _detect_mentioned_exercise(_latest_human_text(state))
    if not exercise:
        return {
            "expired_task_notice": None,
            "decision_mode": "fixed_route",
            "messages": [AIMessage(content=_prepend_expired_notice("请告诉我你想查询哪个具体动作的历史记录（例如：卧推、深蹲、硬拉）？", state))],
        }
    raw_out = await asyncio.to_thread(get_last_workout.invoke, {"user_id": user_id, "exercise": exercise})
    parsed_out = json.loads(raw_out)
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace_entry = {
        "tool": "get_last_workout",
        "args": {"exercise": exercise},
        "result": parsed_out,
        "duration_ms": db_ms,
        "deduplicated": False,
        "error": None,
    }
    return {
        "expired_task_notice": None,
        "decision_mode": "fixed_route",
        "trace_tool_calls": [trace_entry],
        "stage_timings_ms": _merge_timings(state.get("stage_timings_ms"), {"db_query_ms": db_ms}),
        "messages": [AIMessage(content=_prepend_expired_notice(parsed_out["message"], state))],
    }


async def execute_progress_tool(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """跨会话调用 get_workout_progress 工具查询某动作的 PR 与近期进步趋势。"""
    t0 = time.perf_counter()
    user_id = str(config["configurable"].get("user_id", "default_user"))
    exercise = state.get("query_exercise") or _detect_mentioned_exercise(_latest_human_text(state))
    if not exercise:
        return {
            "expired_task_notice": None,
            "decision_mode": "fixed_route",
            "messages": [AIMessage(content=_prepend_expired_notice("请告诉我你想查看哪个具体动作的 PR 与进步趋势（例如：卧推、深蹲、硬拉）？", state))],
        }
    raw_out = await asyncio.to_thread(
        get_workout_progress.invoke, {"user_id": user_id, "exercise": exercise, "limit": 5}
    )
    parsed_out = json.loads(raw_out)
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace_entry = {
        "tool": "get_workout_progress",
        "args": {"exercise": exercise, "limit": 5},
        "result": parsed_out,
        "duration_ms": db_ms,
        "deduplicated": False,
        "error": None,
    }
    return {
        "expired_task_notice": None,
        "decision_mode": "fixed_route",
        "trace_tool_calls": [trace_entry],
        "stage_timings_ms": _merge_timings(state.get("stage_timings_ms"), {"db_query_ms": db_ms}),
        "messages": [AIMessage(content=_prepend_expired_notice(parsed_out["message"], state))],
    }


async def _run_readonly_tool_call(
    *,
    tool_name: str,
    raw_args: dict[str, Any],
    user_id: str,
) -> dict[str, Any]:
    """
    受约束的只读工具执行器：
    1. 严格白名单（仅允许 get_last_workout / get_workout_progress / search_fitness_kb）；
    2. Pydantic 参数强校验；
    3. user_id 强制由服务端注入；
    4. 异步卸载同步 DB / Embedding 调用，不阻塞事件循环。
    """
    t0 = time.perf_counter()
    if tool_name == "get_last_workout":
        try:
            validated = ConsultLastWorkoutInput.model_validate(raw_args)
        except ValidationError as ex:
            return {
                "tool": tool_name,
                "args": raw_args,
                "result": {"error": f"参数校验失败：{ex.errors()[0]['msg']}"},
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "timing_bucket": "db_query_ms",
                "sources": [],
                "fallback_used": False,
                "error": "validation_error",
            }
        raw_out = await asyncio.to_thread(
            get_last_workout.invoke, {"user_id": user_id, "exercise": validated.exercise}
        )
        parsed = json.loads(raw_out)
        return {
            "tool": tool_name,
            "args": validated.model_dump(),
            "result": parsed,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "timing_bucket": "db_query_ms",
            "sources": [],
            "fallback_used": False,
            "error": None,
        }

    if tool_name == "get_workout_progress":
        try:
            validated = ConsultProgressInput.model_validate(raw_args)
        except ValidationError as ex:
            return {
                "tool": tool_name,
                "args": raw_args,
                "result": {"error": f"参数校验失败：{ex.errors()[0]['msg']}"},
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "timing_bucket": "db_query_ms",
                "sources": [],
                "fallback_used": False,
                "error": "validation_error",
            }
        raw_out = await asyncio.to_thread(
            get_workout_progress.invoke,
            {"user_id": user_id, "exercise": validated.exercise, "limit": validated.limit},
        )
        parsed = json.loads(raw_out)
        return {
            "tool": tool_name,
            "args": validated.model_dump(),
            "result": parsed,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "timing_bucket": "db_query_ms",
            "sources": [],
            "fallback_used": False,
            "error": None,
        }

    if tool_name == "search_fitness_kb":
        try:
            validated = ConsultKBInput.model_validate(raw_args)
        except ValidationError as ex:
            return {
                "tool": tool_name,
                "args": raw_args,
                "result": {"error": f"参数校验失败：{ex.errors()[0]['msg']}"},
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "timing_bucket": "rag",
                "sources": [],
                "fallback_used": False,
                "error": "validation_error",
            }
        chunks, metrics = await get_rag_engine().asearch_with_metrics(
            query=validated.query, top_k=validated.top_k, mode="hybrid"
        )
        sources = [f"{c.source}#{c.section}" for c in chunks]
        return {
            "tool": tool_name,
            "args": validated.model_dump(),
            "result": {
                "hits": sources,
                "backend": metrics["backend"],
                "low_confidence": metrics["low_confidence"],
                "chunks": [
                    {"source": f"{c.source}#{c.section}", "content": c.content}
                    for c in chunks
                ],
            },
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "timing_bucket": "rag",
            "embedding_ms": metrics["embedding_ms"],
            "fusion_ms": metrics["fusion_ms"],
            "sources": sources,
            "fallback_used": bool(metrics["fallback_used"]),
            "error": None,
        }

    return {
        "tool": tool_name,
        "args": raw_args,
        "result": {"error": f"工具 {tool_name} 未授权或只读咨询模式不可调用"},
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        "timing_bucket": "db_query_ms",
        "sources": [],
        "fallback_used": False,
        "error": "unauthorized_tool",
    }


async def execute_agentic_rag(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """
    核心升级（P0-1 + P0-2）：受约束的原生 Function Calling ReAct 循环
    - 使用原生 bind_tools(CONSULT_READONLY_TOOLS)，模型自主决定 0/1/多个只读工具；
    - 严禁猜测缺失动作（移除默认查卧推！）；严禁开放任何写/删/改档案工具；
    - 护栏：最多 max_react_rounds=2 轮决策、max_tool_calls=4 次工具执行、参数重复调用直接复用缓存；
    - 同轮无依赖只读工具通过 asyncio.gather 并行执行；
    - 决策轮次 skip_stream 隔离内部 JSON，最终综合回答走真 Token 流式输出！
    """
    user_id = str(config["configurable"].get("user_id", "default_user"))
    timings = dict(state.get("stage_timings_ms") or {})
    usage = dict(state.get("token_usage") or _empty_usage())
    llm_calls = int(state.get("llm_calls") or 0)
    fallback_used = bool(state.get("fallback_used", False))

    t_pf = time.perf_counter()
    profile = await asyncio.to_thread(FitPilotRepository().get_profile, user_id)
    timings = _merge_timings(timings, {"db_query_ms": round((time.perf_counter() - t_pf) * 1000, 2)})

    bw_text = f"{profile.body_weight_kg:g} kg" if profile.body_weight_kg else "未填写"
    profile_text = (
        f"训练目标：{profile.goal}｜分化计划：{profile.split_plan}｜"
        f"体重：{bw_text}｜伤病备注：{profile.injury_notes}"
    )

    decision_system = (
        "你是 FitPilot 科学健身教练的自主工具决策模块。你可以按需选择调用 0 个、1 个或多个只读工具，"
        "如果同一轮需要多个相互独立的工具（如查某动作进步趋势 + 查对应健身知识），请在同一轮并行发出多个工具调用以降低延迟。\n"
        "严格约束：\n"
        "1. **绝不猜测缺失动作**：如果用户问“我之前练得怎么样？下次加多少？”且本轮与近期对话都未指定具体动作名（如卧推/深蹲/硬拉），"
        "不要调用任何工具，也不要默认去查卧推，直接礼貌追问用户想分析哪个具体动作。\n"
        "2. **按需调用**：只需要查记录就只查记录，只需要知识库就只查知识库；凡是用户提到“我上次/最近某具体动作...”并询问今天怎么练、伤痛调整或加重建议（如“我上次卧推做完肩前侧疼，今天该怎么练？”），"
        "**必须同时调用个人训练查询工具（`get_last_workout` 或 `get_workout_progress`）与 `search_fitness_kb`**，以便结合用户真实重量给出具体降重/加重数字建议，不可只查知识库。\n"
        "3. **诚实汇报**：若工具返回 `found: false`，绝不编造历史成绩或进步趋势，直接诚实说明暂无该动作记录。\n"
        "4. **禁止未确认写入**：你只有只读工具；若用户要求保存/记录训练，请勿声称已保存，引导用户提供具体数据并走确认流程。\n"
        "5. 引用知识库观点时，在句末标注 `[来源：fitness_kb#章节名]`；若检索结果 `low_confidence: true` 或知识库未覆盖，诚实说明知识库未覆盖。\n\n"
        f"【当前用户个人档案】：{profile_text}"
    )

    recent_history = trim_recent_messages(state.get("messages", []), max_len=settings.max_history_messages)
    loop_messages: list[BaseMessage] = [SystemMessage(content=decision_system), *recent_history]

    trace_tools: list[dict[str, Any]] = []
    sources: list[str] = []
    dedup_cache: dict[tuple[str, str], dict[str, Any]] = {}
    exec_count = 0
    decision_mode: Literal["fixed_route", "model_tool_calling", "fallback"] = "model_tool_calling"
    direct_answer: str | None = None
    hit_budget_or_tools = False

    try:
        llm_with_tools = _build_llm(temperature=0.0, streaming=False).bind_tools(CONSULT_READONLY_TOOLS)

        for _round in range(settings.max_react_rounds):
            t_dec = time.perf_counter()
            ai_msg: AIMessage = await _ainvoke_with_retry(
                lambda: llm_with_tools.ainvoke(loop_messages, _skip_stream_config(config)),
                max_retries=1,
            )
            dec_ms = round((time.perf_counter() - t_dec) * 1000, 2)
            timings = _merge_timings(timings, {"model_decision_ms": dec_ms})
            llm_calls += 1
            usage = _merge_usage(usage, ai_msg)

            tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])
            if not tool_calls:
                direct_answer = extract_text_content(ai_msg.content).strip()
                break

            hit_budget_or_tools = True
            loop_messages.append(ai_msg)

            # 同轮拆分：跨轮缓存复用 / 同轮重复合并 / 预算超限 / 待并行执行的独立只读工具
            pending_coros: list[tuple[int, dict[str, Any], tuple[str, str]]] = []
            in_round_first: dict[tuple[str, str], int] = {}
            in_round_dups: list[tuple[int, tuple[str, str]]] = []
            ordered_results: dict[int, dict[str, Any]] = {}

            for idx, tc in enumerate(tool_calls):
                t_name = str(tc.get("name", ""))
                t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                cache_key = (t_name, json.dumps(t_args, ensure_ascii=False, sort_keys=True))

                if cache_key in dedup_cache:
                    cached_res = dict(dedup_cache[cache_key])
                    cached_res["deduplicated"] = True
                    cached_res["duration_ms"] = 0.0
                    ordered_results[idx] = cached_res
                elif cache_key in in_round_first:
                    in_round_dups.append((idx, cache_key))
                elif exec_count >= settings.max_tool_calls:
                    ordered_results[idx] = {
                        "tool": t_name,
                        "args": t_args,
                        "result": {"error": f"已达单轮最大工具调用预算（{settings.max_tool_calls}次），请基于已有结果直接回答"},
                        "duration_ms": 0.0,
                        "deduplicated": False,
                        "error": "budget_exceeded",
                        "sources": [],
                        "fallback_used": False,
                    }
                else:
                    exec_count += 1
                    in_round_first[cache_key] = idx
                    pending_coros.append((idx, tc, cache_key))

            # 同轮无依赖只读工具并发执行（asyncio.gather）
            if pending_coros:
                coro_outputs = await asyncio.gather(
                    *(
                        _run_readonly_tool_call(
                            tool_name=str(tc.get("name", "")),
                            raw_args=tc.get("args") if isinstance(tc.get("args"), dict) else {},
                            user_id=user_id,
                        )
                        for _, tc, _ in pending_coros
                    )
                )
                for (idx, _tc, cache_key), res in zip(pending_coros, coro_outputs):
                    res["deduplicated"] = False
                    if not res.get("error"):
                        dedup_cache[cache_key] = res
                    ordered_results[idx] = res

            # 回填同轮内重复调用的复用结果
            for dup_idx, dup_key in in_round_dups:
                first_res = ordered_results[in_round_first[dup_key]]
                reused = dict(first_res)
                reused["deduplicated"] = True
                reused["duration_ms"] = 0.0
                ordered_results[dup_idx] = reused

            # 按模型原顺序回传 ToolMessage（严格匹配 tool_call_id）并汇总耗时与溯源
            for idx, tc in enumerate(tool_calls):
                res = ordered_results[idx]
                if res.get("fallback_used"):
                    fallback_used = True
                for s in res.get("sources") or []:
                    if s not in sources:
                        sources.append(s)

                if not res.get("deduplicated"):
                    if res.get("timing_bucket") == "rag":
                        timings = _merge_timings(
                            timings,
                            {
                                "embedding_ms": float(res.get("embedding_ms") or 0.0),
                                "rag_fusion_ms": float(res.get("fusion_ms") or 0.0),
                            },
                        )
                    elif res.get("timing_bucket") == "db_query_ms":
                        timings = _merge_timings(timings, {"db_query_ms": float(res.get("duration_ms") or 0.0)})

                trace_tools.append(
                    {
                        "tool": res["tool"],
                        "args": res["args"],
                        "result": (
                            {"hits": res["result"].get("hits", []), "backend": res["result"].get("backend"), "low_confidence": res["result"].get("low_confidence")}
                            if res["tool"] == "search_fitness_kb" and isinstance(res.get("result"), dict) and "hits" in res["result"]
                            else res["result"]
                        ),
                        "duration_ms": res["duration_ms"],
                        "deduplicated": bool(res.get("deduplicated", False)),
                        "error": res.get("error"),
                    }
                )
                loop_messages.append(
                    ToolMessage(
                        content=json.dumps(res["result"], ensure_ascii=False),
                        tool_call_id=str(tc.get("id") or f"call_{idx}"),
                        name=res["tool"],
                    )
                )

            # 若这一轮已经既拿到了个人数据又拿到了知识库，且未报错，可以直接进入流式最终生成，省掉一轮决策开销！
            called_names = {t["tool"] for t in trace_tools if not t.get("error")}
            if ("search_fitness_kb" in called_names) and (
                "get_workout_progress" in called_names or "get_last_workout" in called_names
            ):
                break
            if exec_count >= settings.max_tool_calls:
                break

        # 最终回答阶段：如果工具已调用（或达预算），用无工具绑定的 streaming=True LLM 真流式输出最终建议！
        if direct_answer and not hit_budget_or_tools:
            answer = direct_answer
        elif direct_answer and hit_budget_or_tools:
            answer = direct_answer
        else:
            synth_instruction = SystemMessage(
                content=(
                    "请基于上方已经获取到的工具结果与用户个人档案，直接给用户输出最终中文回答（控制在 280 字以内，分点清晰）：\n"
                    "1. 若查到真实历史训练/PR 数据，先明确引用具体重量、次数或容量变化；若 `found: false`，诚实说明暂无该动作历史记录，绝不编造；\n"
                    "2. 引用知识库内容时在句末附带 `[来源：fitness_kb#章节名]`；\n"
                    "3. 若工具结果中出现超时/降级/信息缺失，明确告知用户哪些数据暂不可用。"
                )
            )
            t_gen = time.perf_counter()
            llm_stream = _build_llm(temperature=0.2, streaming=True)
            final_msg = await _ainvoke_with_retry(
                lambda: llm_stream.ainvoke([*loop_messages, synth_instruction], config),
                max_retries=1,
            )
            gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)
            timings = _merge_timings(timings, {"final_generation_ms": gen_ms})
            llm_calls += 1
            usage = _merge_usage(usage, final_msg)
            answer = extract_text_content(final_msg.content).strip()

    except Exception as ex:
        logger.warning("ReAct Agentic RAG failed, using explicit graceful degradation: %s", ex)
        decision_mode = "fallback"
        fallback_used = True
        avail_bits: list[str] = []
        for tc in trace_tools:
            if tc["tool"] in ("get_last_workout", "get_workout_progress") and isinstance(tc.get("result"), dict):
                msg_txt = tc["result"].get("message")
                if msg_txt:
                    avail_bits.append(msg_txt)
        prefix = "\n".join(avail_bits) + "\n\n" if avail_bits else ""
        answer = (
            f"{prefix}（服务降级提示：当前大模型分析接口超时或暂时不可用，以上仅展示了本地已查到的训练数据，"
            "个性化动作/加重分析暂不可用，请稍后重试。）"
        )

    return {
        "expired_task_notice": None,
        "decision_mode": decision_mode,
        "retrieved_sources": sources,
        "trace_tool_calls": trace_tools,
        "stage_timings_ms": timings,
        "llm_calls": llm_calls,
        "token_usage": usage,
        "fallback_used": fallback_used,
        "messages": [AIMessage(content=_prepend_expired_notice(answer, state))],
    }


async def execute_fitness_qa(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """纯健身知识问答：异步混合检索 + 单次真流式 LLM 生成（省去前序解析调用）。"""
    user_text = _latest_human_text(state)
    search_q = state.get("search_query") or user_text
    timings = dict(state.get("stage_timings_ms") or {})
    usage = dict(state.get("token_usage") or _empty_usage())
    llm_calls = int(state.get("llm_calls") or 0)
    fallback_used = bool(state.get("fallback_used", False))

    t_rag = time.perf_counter()
    rag_chunks, rag_metrics = await get_rag_engine().asearch_with_metrics(
        query=search_q, top_k=3, mode="hybrid"
    )
    rag_total_ms = round((time.perf_counter() - t_rag) * 1000, 2)
    timings = _merge_timings(
        timings,
        {
            "embedding_ms": rag_metrics["embedding_ms"],
            "rag_fusion_ms": rag_metrics["fusion_ms"],
        },
    )
    if rag_metrics["fallback_used"]:
        fallback_used = True

    sources = [f"{c.source}#{c.section}" for c in rag_chunks]
    kb_context = "\n\n".join(f"[来源：{c.source}#{c.section}]\n{c.content}" for c in rag_chunks)
    low_conf_note = (
        "注意：检索相关性偏低，如果下方知识库片段与用户问题无关，必须诚实说明当前本地健身知识库未覆盖该问题，不要强行编造或乱贴不相关来源。\n"
        if rag_metrics.get("low_confidence")
        else ""
    )
    prompt = (
        "你是 FitPilot 科学健身助手，请严格依据下方检索到的知识库片段回答用户问题。\n"
        f"{low_conf_note}"
        "要求：简洁分点（200字以内），每条核心建议末尾附带 `[来源：fitness_kb#章节名]` 引用；若知识库未覆盖请直接诚实说明。\n\n"
        f"【知识库片段】：\n{kb_context}\n\n"
        f"【用户问题】：{user_text}"
    )

    try:
        t_gen = time.perf_counter()
        llm = _build_llm(temperature=0.2, streaming=True)
        resp = await _ainvoke_with_retry(
            lambda: llm.ainvoke([SystemMessage(content=prompt)], config),
            max_retries=1,
        )
        timings = _merge_timings(
            timings, {"final_generation_ms": round((time.perf_counter() - t_gen) * 1000, 2)}
        )
        llm_calls += 1
        usage = _merge_usage(usage, resp)
        answer = extract_text_content(resp.content).strip()
    except Exception as ex:
        logger.warning("Fitness QA LLM failed, using grounded fallback: %s", ex)
        fallback_used = True
        answer = (
            f"（大模型生成服务暂时超时，以下为本地知识库直接召回片段）[来源：{sources[0]}]：\n{rag_chunks[0].content}"
            if rag_chunks
            else "当前大模型生成接口暂时不可用，且本地知识库未检索到直接匹配片段，请稍后重试。"
        )

    return {
        "expired_task_notice": None,
        "decision_mode": "fallback" if fallback_used else "fixed_route",
        "retrieved_sources": sources,
        "trace_tool_calls": [
            {
                "tool": "search_fitness_kb",
                "args": {"query": search_q, "top_k": 3},
                "result": {
                    "hits": sources,
                    "backend": rag_metrics["backend"],
                    "low_confidence": rag_metrics["low_confidence"],
                },
                "duration_ms": rag_total_ms,
                "deduplicated": False,
                "error": None,
            }
        ],
        "stage_timings_ms": timings,
        "llm_calls": llm_calls,
        "token_usage": usage,
        "fallback_used": fallback_used,
        "messages": [AIMessage(content=_prepend_expired_notice(answer, state))],
    }


async def respond_general(state: FitPilotState, config: RunnableConfig) -> dict[str, Any]:
    """域外问题与打招呼 0-LLM 毫秒级确定性拦截，避免浪费 API 额度并防公网滥用。"""
    user_text = _latest_human_text(state).strip().lower().rstrip("！!？?。")
    timings = dict(state.get("stage_timings_ms") or {})
    usage = dict(state.get("token_usage") or _empty_usage())
    llm_calls = int(state.get("llm_calls") or 0)
    fallback_used = bool(state.get("fallback_used", False))

    greeting_exact = {"你好", "您好", "hi", "hello", "hey", "嗨", "在吗", "你是谁", "你能做什么", "怎么用", "帮助", "help"}
    if user_text in greeting_exact:
        answer = (
            "你好！我是 **FitPilot 科学健身与训练记录助手**，我可以帮你：\n"
            "1. **记训练 / 改记录**：直接说“今天卧推 80 公斤，5 组每组 5 次”，人工确认后安全入库（记错了也能直接说“刚才重量算错了，实际是 100kg”）；\n"
            "2. **查历史与 PR**：随时问“我上次卧推做了多少”或“我最近深蹲进步了吗”；\n"
            "3. **动作纠错与加重建议**：结合你的个人档案、历史数据与健身知识库给出带溯源的建议。"
        )
    else:
        answer = (
            "我是专注于**力量训练记录与科学健身咨询**的 FitPilot 助手，暂不处理健身领域以外的问题。\n"
            "你可以直接告诉我今天的训练数据（如“今天深蹲 100kg，4 组每组 6 次”），或咨询动作要领、伤痛调整与加重建议。"
        )

    return {
        "expired_task_notice": None,
        "decision_mode": "fallback" if fallback_used else "fixed_route",
        "stage_timings_ms": timings,
        "llm_calls": llm_calls,
        "token_usage": usage,
        "fallback_used": fallback_used,
        "messages": [AIMessage(content=_prepend_expired_notice(answer, state))],
    }


def build_fitpilot_graph(checkpointer=None):
    builder = StateGraph(FitPilotState)
    builder.add_node("parse_and_route", parse_and_route)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("review_and_confirm", review_and_confirm)
    builder.add_node("cancel_draft", cancel_draft)
    builder.add_node("cancel_expired_draft", cancel_expired_draft)
    builder.add_node("execute_save_tool", execute_save_tool)
    builder.add_node("execute_update_tool", execute_update_tool)
    builder.add_node("execute_soft_delete_tool", execute_soft_delete_tool)
    builder.add_node("execute_idempotent_save", execute_idempotent_save)
    builder.add_node("execute_query_tool", execute_query_tool)
    builder.add_node("execute_progress_tool", execute_progress_tool)
    builder.add_node("execute_agentic_rag", execute_agentic_rag)
    builder.add_node("execute_fitness_qa", execute_fitness_qa)
    builder.add_node("respond_general", respond_general)

    builder.add_edge(START, "parse_and_route")
    builder.add_conditional_edges(
        "parse_and_route",
        route_after_parse,
        {
            "ask_clarification": "ask_clarification",
            "review_and_confirm": "review_and_confirm",
            "execute_idempotent_save": "execute_idempotent_save",
            "execute_query_tool": "execute_query_tool",
            "execute_progress_tool": "execute_progress_tool",
            "execute_agentic_rag": "execute_agentic_rag",
            "execute_fitness_qa": "execute_fitness_qa",
            "respond_general": "respond_general",
        },
    )
    builder.add_conditional_edges(
        "review_and_confirm",
        route_after_confirm,
        {
            "execute_save_tool": "execute_save_tool",
            "execute_update_tool": "execute_update_tool",
            "execute_soft_delete_tool": "execute_soft_delete_tool",
            "cancel_draft": "cancel_draft",
            "cancel_expired_draft": "cancel_expired_draft",
        },
    )
    for terminal in (
        "ask_clarification",
        "cancel_draft",
        "cancel_expired_draft",
        "execute_save_tool",
        "execute_update_tool",
        "execute_soft_delete_tool",
        "execute_idempotent_save",
        "execute_query_tool",
        "execute_progress_tool",
        "execute_agentic_rag",
        "execute_fitness_qa",
        "respond_general",
    ):
        builder.add_edge(terminal, END)

    return builder.compile(checkpointer=checkpointer)
