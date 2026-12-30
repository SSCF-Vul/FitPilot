from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from fitpilot_app.auth import (
    VISITOR_COOKIE_NAME,
    resolve_visitor_id,
    sign_visitor_id,
    verify_visitor_token,
)
from fitpilot_app.config import settings
from fitpilot_app.graph import build_fitpilot_graph, extract_text_content, inspect_expired_task
from fitpilot_app.schemas import UserProfile, WorkoutSet
from fitpilot_app.storage import FitPilotRepository
from fitpilot_app.tools import get_rag_engine

STATIC_DIR = Path(__file__).resolve().parent / "static"
STREAMABLE_NODES = {"execute_agentic_rag", "execute_fitness_qa"}

INTENT_LABELS: dict[str, str] = {
    "log_workout": "记录训练数据",
    "update_workout": "修改已保存训练记录（Diff 人工确认）",
    "delete_workout": "作废已保存训练记录（软删除人工确认）",
    "query_last_workout": "查询历史训练记录",
    "query_progress": "查询动作 PR 与进步趋势",
    "agentic_rag": "自主工具决策分析（ReAct + Agentic RAG）",
    "fitness_qa": "科学健身知识问答",
    "duplicate_confirm": "重复确认幂等防重校验",
    "general_chat": "域外拦截与日常引导（0-LLM）",
    "hitl_resume": "人工确认恢复执行",
}


def _sanitize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对外 Trace 脱敏：移除 user_id / 私有 notes 等字段，仅保留工具名、关键入参、耗时、缓存与错误摘要。"""
    sanitized: list[dict[str, Any]] = []
    for tc in tool_calls:
        raw_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
        safe_args = {k: v for k, v in raw_args.items() if k not in ("user_id", "thread_id", "notes")}
        sanitized.append(
            {
                "tool": tc.get("tool", ""),
                "args": safe_args,
                "duration_ms": tc.get("duration_ms"),
                "deduplicated": bool(tc.get("deduplicated", False)),
                "error": tc.get("error"),
                "result": tc.get("result"),
            }
        )
    return sanitized


def _format_tool_step(tc: dict[str, Any]) -> dict[str, Any]:
    tool_name = tc.get("tool", "")
    args = tc.get("args") or {}
    result = tc.get("result") or {}
    dedup = bool(tc.get("deduplicated", False))
    err = tc.get("error")
    if err:
        summary = f"工具 {tool_name} 执行受限（{err}）"
    elif tool_name == "get_last_workout":
        ex = args.get("exercise", "")
        if result.get("found") and result.get("record"):
            rec = result["record"]
            reps = "/".join(str(s["reps"]) for s in rec.get("sets", []))
            summary = f"查询上次「{rec.get('exercise_canonical', ex)}」→ {rec.get('top_weight_kg')}kg · {rec.get('total_sets')}组 [{reps}]"
        else:
            summary = f"查询上次「{ex}」→ 暂无历史记录"
    elif tool_name == "get_workout_progress":
        ex = args.get("exercise", "")
        if result.get("found"):
            delta = result.get("volume_change_pct")
            delta_str = f"（容量变化 {'+' if delta >= 0 else ''}{delta}%）" if delta is not None else ""
            summary = f"分析「{result.get('exercise_canonical', ex)}」PR {result.get('pr_weight_kg')}kg · 共 {result.get('sessions_count')} 次{delta_str}"
        else:
            summary = f"分析「{ex}」PR 趋势 → 暂无历史记录"
    elif tool_name == "save_workout_log":
        ex = args.get("exercise", "")
        if result.get("status") == "duplicate_ignored":
            summary = f"幂等拦截「{ex}」重复提交（草稿 {args.get('draft_id')} 已入库）"
        else:
            summary = f"正式入库「{ex}」记录（编号 #{result.get('record_id')} · 总容量 {result.get('total_volume_kg')}kg）"
    elif tool_name == "update_workout_log":
        ex = args.get("exercise", "")
        if result.get("status") == "updated":
            summary = f"更新「{ex}」记录（编号 #{result.get('record_id')} · 新容量 {result.get('total_volume_kg')}kg）"
        else:
            summary = f"更新「{ex}」失败（记录不存在或无权限）"
    elif tool_name == "soft_delete_workout_log":
        if result.get("status") == "soft_deleted":
            summary = f"已逻辑作废记录（编号 #{result.get('record_id')} · is_deleted=1，不物理删库）"
        else:
            summary = f"作废记录失败（记录不存在或已作废）"
    elif tool_name == "search_fitness_kb":
        hits = result.get("hits", [])
        clean_hits = [h.split("#", 1)[-1] for h in hits]
        rag_backend = result.get("backend") or get_rag_engine().semantic_backend
        summary = f"双路混合检索（BM25 + {rag_backend} RRF）命中 {len(hits)} 篇：" + "、".join(clean_hits[:2])
    else:
        summary = f"调用工具：{tool_name}"
    if dedup:
        summary += "（复用本轮缓存）"
    return {
        "tool": tool_name,
        "summary": summary,
        "duration_ms": tc.get("duration_ms"),
        "deduplicated": dedup,
        "error": err,
    }


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, description="用户输入消息")
    thread_id: str | None = Field(default=None, description="会话线程 ID")
    user_id: str | None = Field(default=None, description="（忽略客户端伪造，严格由服务端签名 Cookie 注入）")


class ChatResponse(BaseModel):
    thread_id: str
    user_id: str
    model: str = ""
    reply: str
    interrupted: bool = False
    interrupt_payload: dict[str, Any] | None = None
    intent: str = "unknown"
    decision_mode: str = "fixed_route"
    retrieved_sources: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    llm_calls: int = 0
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    fallback_used: bool = False
    expired_task_notice: str | None = None
    clarification_form: dict[str, Any] | None = None


class FormSubmitWorkoutRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    draft_id: str = Field(min_length=4)
    exercise: str = Field(min_length=1)
    workout_date: str = Field(description="YYYY-MM-DD")
    weight: float = Field(gt=0, le=1000)
    unit: str = Field(default="kg")
    reps_per_set: list[int] = Field(min_length=1)
    notes: str = Field(default="")


class ManualWorkoutRequest(BaseModel):
    user_id: str | None = Field(default=None)
    exercise: str = Field(min_length=1)
    workout_date: str = Field(description="YYYY-MM-DD")
    weight: float = Field(gt=0, le=1000)
    unit: str = Field(default="kg")
    reps_per_set: list[int] = Field(min_length=1)
    notes: str = Field(default="")


class ProfileUpdateRequest(BaseModel):
    user_id: str | None = Field(default=None)
    goal: str = Field(default="力量与增肌结合")
    split_plan: str = Field(default="胸背肩腿四分化 + 有氧")
    body_weight_kg: float | None = Field(default=None, gt=20, le=300)
    injury_notes: str = Field(default="无特殊伤病")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    app.state.repo = FitPilotRepository()
    await asyncio.to_thread(get_rag_engine)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        await saver.setup()
        app.state.graph = build_fitpilot_graph(checkpointer=saver)
        yield


app = FastAPI(title="FitPilot Fitness AI Agent", version="2.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _prepare_invocation(graph, repo: FitPilotRepository, req: ChatRequest, visitor_id: str) -> tuple[Any, dict[str, Any], str]:
    thread_id = req.thread_id or f"thread-{uuid.uuid4().hex[:8]}"
    if not repo.ensure_thread_owner(thread_id=thread_id, user_id=visitor_id):
        raise HTTPException(status_code=403, detail="无权访问或恢复其他访客的会话线程")
    config = {"configurable": {"thread_id": thread_id, "user_id": visitor_id}}
    state = await graph.aget_state(config)
    interrupted_tasks = [t for t in state.tasks if getattr(t, "interrupts", None)]
    if interrupted_tasks:
        # 若停留在待确认草稿上的中断已跨天或超过 TTL，自动取消旧中断，不让昨天的卡片劫持今天的新消息
        has_expired, _, _ = inspect_expired_task(state.values if state else None)
        if has_expired:
            await graph.ainvoke(Command(resume="__EXPIRED_AUTO_CANCEL__"), config=config)
            graph_input: Any = {"messages": [HumanMessage(content=req.message)]}
        else:
            graph_input = Command(resume=req.message)
    else:
        graph_input = {"messages": [HumanMessage(content=req.message)]}
    return graph_input, config, thread_id


@app.get("/health")
async def health():
    rag = get_rag_engine()
    return {
        "status": "UP",
        "version": "2.1.0",
        "model": settings.openai_model,
        "embedding_model": settings.embedding_model,
        "embedding_backend": rag.semantic_backend,
        "embedding_dim": rag.embedding_dim,
        "visitor_isolation": "signed_httponly_cookie",
        "task_ttl_minutes": settings.task_ttl_minutes,
        "workout_db": str(settings.workout_db_path),
        "checkpoint_db": str(settings.checkpoint_db_path),
    }


@app.get("/api/session")
async def get_session(request: Request, response: Response):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    expired_tasks = repo.list_expired_pending_tasks(user_id=visitor_id)
    return {
        "user_id": visitor_id,
        "authenticated_by": "signed_cookie",
        "expired_pending_tasks": expired_tasks,
    }


@app.get("/api/pending-tasks/expired")
async def list_expired_pending_tasks(request: Request, response: Response):
    """用户级跨会话未完成任务检查：无论进入哪个对话都能全局提醒过期未记录草稿。"""
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    return {
        "user_id": visitor_id,
        "items": repo.list_expired_pending_tasks(user_id=visitor_id),
    }


@app.post("/api/pending-tasks/{thread_id}/dismiss")
async def dismiss_pending_task(thread_id: str, request: Request, response: Response):
    """忽略/确认已知晓某条跨会话过期未完成任务提醒（严格按 user_id 隔离）。"""
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    ok = repo.dismiss_pending_task(thread_id=thread_id, user_id=visitor_id)
    return {"dismissed": ok, "thread_id": thread_id}


@app.get("/")
async def index(request: Request):
    resp = FileResponse(STATIC_DIR / "index.html")
    resolve_visitor_id(request, resp)
    return resp


@app.get("/api/workouts")
async def list_workouts(request: Request, response: Response, limit: int = 30):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    return {"user_id": visitor_id, "items": repo.list_workouts(user_id=visitor_id, limit=limit)}


@app.post("/api/workouts/manual")
async def create_manual_workout(req: ManualWorkoutRequest, request: Request, response: Response):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    unit = "lb" if req.unit.lower() == "lb" else "kg"
    sets = [
        WorkoutSet(set_index=i + 1, weight=req.weight, unit=unit, reps=r)
        for i, r in enumerate(req.reps_per_set)
    ]
    res = repo.save_workout_idempotent(
        user_id=visitor_id,
        draft_id=f"manual-{uuid.uuid4().hex[:8]}",
        exercise=req.exercise.strip(),
        workout_date=req.workout_date,
        sets=sets,
        notes=req.notes.strip(),
    )
    return res.model_dump()


@app.get("/api/dashboard")
async def get_dashboard(request: Request, response: Response):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    return repo.get_dashboard_summary(user_id=visitor_id)


@app.delete("/api/workouts/{record_id}")
async def delete_workout(record_id: int, request: Request, response: Response):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    deleted = repo.delete_workout(user_id=visitor_id, record_id=record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Workout record not found")
    return {"deleted": True, "record_id": record_id}


@app.get("/api/profile")
async def get_profile(request: Request, response: Response):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    return repo.get_profile(visitor_id).model_dump()


@app.put("/api/profile")
async def put_profile(req: ProfileUpdateRequest, request: Request, response: Response):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    profile = UserProfile(
        user_id=visitor_id,
        goal=req.goal,
        split_plan=req.split_plan,
        body_weight_kg=req.body_weight_kg,
        injury_notes=req.injury_notes,
    )
    saved = repo.upsert_profile(profile)
    return saved.model_dump()


@app.get("/api/threads")
async def list_threads(request: Request, response: Response, limit: int = 15):
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    return {"user_id": visitor_id, "items": repo.list_user_threads(user_id=visitor_id, limit=limit)}


@app.get("/api/threads/{thread_id}/history")
async def get_thread_history(thread_id: str, request: Request, response: Response):
    """从 LangGraph AsyncSqliteSaver 检查点恢复当前访客自己的历史对话与未完成 HITL 卡片。"""
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    if not repo.check_thread_owner(thread_id=thread_id, user_id=visitor_id):
        raise HTTPException(status_code=403, detail="无权查看其他访客的会话历史")

    graph = app.state.graph
    config = {"configurable": {"thread_id": thread_id, "user_id": visitor_id}}
    state = await graph.aget_state(config)
    raw_msgs = state.values.get("messages", []) if state and state.values else []
    messages = []
    for m in raw_msgs:
        mtype = getattr(m, "type", "")
        content = extract_text_content(getattr(m, "content", "")).strip()
        if not content:
            continue
        if mtype == "human":
            messages.append({"role": "user", "content": content})
        elif mtype == "ai":
            messages.append({"role": "ai", "content": content})

    pending_interrupt = None
    if state and state.tasks:
        for t in state.tasks:
            intr_list = getattr(t, "interrupts", None)
            if intr_list:
                val = intr_list[0].value
                pending_interrupt = val if isinstance(val, dict) else {"message": str(val)}
                break

    has_expired, _, expired_notice = inspect_expired_task(state.values if state else None)
    clarification_form = state.values.get("clarification_form") if state and state.values else None
    if has_expired:
        # 过期的未确认草稿不再作为有效确认卡片或表单展示，改为顶部显式暖色横幅主动告知用户
        pending_interrupt = None
        clarification_form = None

    return {
        "thread_id": thread_id,
        "user_id": visitor_id,
        "messages": messages,
        "pending_interrupt": pending_interrupt,
        "clarification_form": clarification_form,
        "expired_task_notice": expired_notice,
    }


@app.post("/api/chat/submit_form")
async def submit_interactive_form(req: FormSubmitWorkoutRequest, request: Request, response: Response):
    """
    执练风交互式滑块表单提交端点（0-LLM 毫秒级确认入库 + 同步 LangGraph Checkpointer）：
    1. 严格校验访客 Cookie 与 thread_id 归属；
    2. Pydantic 校验并调用 save_workout_idempotent（靠 draft_id 幂等防重）；
    3. 同步更新 LangGraph 状态：清空 partial_slots/clarification_form，写入 last_committed_draft（带 record_id）与确认消息，
       保证 F5 刷新和紧接着说“刚才重量算错了实际是100kg”都能无缝衔接！
    """
    from datetime import date

    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    if not repo.ensure_thread_owner(thread_id=req.thread_id, user_id=visitor_id):
        raise HTTPException(status_code=403, detail="无权操作其他访客的会话线程")

    unit = "lb" if req.unit.lower() == "lb" else "kg"
    sets = [
        WorkoutSet(set_index=i + 1, weight=req.weight, unit=unit, reps=r)
        for i, r in enumerate(req.reps_per_set)
    ]
    res = repo.save_workout_idempotent(
        user_id=visitor_id,
        draft_id=req.draft_id,
        thread_id=req.thread_id,
        exercise=req.exercise.strip(),
        workout_date=req.workout_date,
        sets=sets,
        notes=req.notes.strip(),
    )
    repo.clear_pending_task(thread_id=req.thread_id, user_id=visitor_id)

    graph = app.state.graph
    config = {"configurable": {"thread_id": req.thread_id, "user_id": visitor_id}}
    committed_snapshot = {
        "record_id": res.record_id,
        "draft_id": res.draft_id,
        "exercise": res.exercise,
        "exercise_canonical": res.exercise_canonical,
        "workout_date": res.workout_date,
        "sets": [s.model_dump() for s in sets],
        "notes": req.notes.strip(),
    }
    reps_str = " / ".join(str(r) for r in req.reps_per_set)
    user_summary_msg = f"通过交互表单确认记录：{res.exercise} {req.weight:g}{unit} × {len(req.reps_per_set)}组 [{reps_str}]"
    await graph.aupdate_state(
        config,
        {
            "partial_slots": None,
            "pending_draft": None,
            "clarification_form": None,
            "expired_task_notice": None,
            "last_committed_draft": committed_snapshot,
            "task_updated_at": time.time(),
            "task_updated_date": date.today().isoformat(),
            "messages": [
                HumanMessage(content=user_summary_msg),
                AIMessage(content=res.message),
            ],
        },
    )
    return res.model_dump()


@app.get("/api/traces")
async def list_traces(request: Request, response: Response, limit: int = 20):
    """仅返回当前访客自己的脱敏 Trace 记录。"""
    visitor_id = resolve_visitor_id(request, response)
    repo: FitPilotRepository = app.state.repo
    raw_items = repo.list_traces(user_id=visitor_id, limit=limit)
    safe_items = []
    for it in raw_items:
        safe_items.append(
            {
                "id": it["id"],
                "thread_id": it["thread_id"],
                "intent": it["intent"],
                "retrieved_sources": it["retrieved_sources"],
                "tool_calls": _sanitize_tool_calls(it["tool_calls"]),
                "latency_ms": it["latency_ms"],
                "fallback_used": it["fallback_used"],
                "status": it["status"],
                "created_at": it["created_at"],
            }
        )
    return {"items": safe_items}


@app.post("/api/chat/invoke", response_model=ChatResponse)
async def chat_invoke(req: ChatRequest, request: Request, response: Response) -> ChatResponse:
    t0 = time.perf_counter()
    visitor_id = resolve_visitor_id(request, response)
    graph = app.state.graph
    repo: FitPilotRepository = app.state.repo
    graph_input, config, thread_id = await _prepare_invocation(graph, repo, req, visitor_id)

    result = await graph.ainvoke(graph_input, config=config)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    interrupted = "__interrupt__" in result and bool(result["__interrupt__"])
    interrupt_payload = None
    if interrupted:
        val = result["__interrupt__"][0].value
        if isinstance(val, dict):
            interrupt_payload = val
            reply = str(val.get("message", ""))
        else:
            reply = str(val)
    else:
        reply = extract_text_content(result["messages"][-1].content) if result.get("messages") else ""

    intent = str(result.get("intent") or "hitl_resume")
    decision_mode = str(result.get("decision_mode") or "fixed_route")
    sources = list(result.get("retrieved_sources") or [])
    tool_calls = _sanitize_tool_calls(list(result.get("trace_tool_calls") or []))
    stage_timings_ms = dict(result.get("stage_timings_ms") or {})
    llm_calls = int(result.get("llm_calls") or 0)
    token_usage = dict(result.get("token_usage") or {})
    fallback_used = bool(result.get("fallback_used", False))
    expired_notice = None
    if isinstance(interrupt_payload, dict) and interrupt_payload.get("expired_task_notice"):
        expired_notice = str(interrupt_payload["expired_task_notice"])
    elif reply.startswith("> ⚠️ **未完成任务提醒**："):
        first_line = reply.split("\n\n", 1)[0]
        expired_notice = first_line.replace("> ⚠️ **未完成任务提醒**：", "").strip()

    repo.record_trace(
        thread_id=thread_id,
        user_id=visitor_id,
        user_message=req.message,
        intent=intent,
        retrieved_sources=sources,
        tool_calls=tool_calls,
        latency_ms=latency_ms,
        fallback_used=fallback_used,
        status="interrupted" if interrupted else "ok",
    )

    return ChatResponse(
        thread_id=thread_id,
        user_id=visitor_id,
        model=settings.openai_model,
        reply=reply,
        interrupted=interrupted,
        interrupt_payload=interrupt_payload,
        intent=intent,
        decision_mode=decision_mode,
        retrieved_sources=sources,
        tool_calls=tool_calls,
        stage_timings_ms=stage_timings_ms,
        llm_calls=llm_calls,
        token_usage=token_usage,
        latency_ms=latency_ms,
        fallback_used=fallback_used,
        expired_task_notice=expired_notice,
        clarification_form=result.get("clarification_form"),
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE 真 Token 流式推送：分阶段耗时 + Token 消耗 + 脱敏 Trace + 访客隔离。"""
    existing_cookie = verify_visitor_token(request.cookies.get(VISITOR_COOKIE_NAME))
    visitor_id = existing_cookie or f"guest-{uuid.uuid4().hex[:12]}"

    graph = app.state.graph
    repo: FitPilotRepository = app.state.repo
    graph_input, config, thread_id = await _prepare_invocation(graph, repo, req, visitor_id)

    async def event_gen() -> AsyncGenerator[str, None]:
        t0 = time.perf_counter()
        yield _sse("stage", {"thread_id": thread_id, "step": "parse", "label": "正在理解问题与上下文..."})

        final_reply = ""
        interrupted = False
        interrupt_payload: dict[str, Any] | None = None
        intent = "hitl_resume"
        decision_mode = "fixed_route"
        sources: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        stage_timings_ms: dict[str, float] = {}
        llm_calls = 0
        token_usage: dict[str, int] = {}
        fallback_used = False
        expired_notice: str | None = None
        streamed_any_token = False
        ttft_ms: float | None = None

        try:
            async for mode, chunk in graph.astream(
                graph_input,
                config=config,
                stream_mode=["updates", "messages"],
            ):
                if mode == "messages":
                    msg_chunk, metadata = chunk
                    if not isinstance(msg_chunk, AIMessageChunk):
                        continue
                    node_name = metadata.get("langgraph_node", "")
                    tags = metadata.get("tags") or []
                    if node_name not in STREAMABLE_NODES or "skip_stream" in tags:
                        continue
                    delta = extract_text_content(msg_chunk.content)
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                        streamed_any_token = True
                        yield _sse("token", {"delta": delta})
                    continue

                # mode == "updates"
                for node_name, updates in chunk.items():
                    if node_name == "__interrupt__":
                        interrupted = True
                        val = updates[0].value
                        if isinstance(val, dict):
                            interrupt_payload = val
                            final_reply = str(val.get("message", ""))
                        else:
                            final_reply = str(val)
                        # 纯确认卡片无正文回答，ttft_ms 保持 None（不适用），不用总耗时填补
                        yield _sse(
                            "interrupt",
                            {"thread_id": thread_id, "payload": interrupt_payload, "message": final_reply},
                        )
                        continue

                    if not isinstance(updates, dict):
                        continue
                    if updates.get("expired_task_notice") and not expired_notice:
                        expired_notice = str(updates["expired_task_notice"])
                        yield _sse("notice", {"message": expired_notice})
                    if updates.get("clarification_form"):
                        yield _sse("ui_form", {"form": updates["clarification_form"]})
                    if updates.get("decision_mode"):
                        decision_mode = str(updates["decision_mode"])
                    if updates.get("stage_timings_ms"):
                        stage_timings_ms = dict(updates["stage_timings_ms"])
                    if updates.get("llm_calls") is not None:
                        llm_calls = int(updates["llm_calls"])
                    if updates.get("token_usage"):
                        token_usage = dict(updates["token_usage"])
                    if updates.get("intent"):
                        intent = str(updates["intent"])
                        cn_label = INTENT_LABELS.get(intent, intent)
                        yield _sse(
                            "stage",
                            {
                                "thread_id": thread_id,
                                "step": "route",
                                "intent": intent,
                                "decision_mode": decision_mode,
                                "label": f"意图识别：{cn_label}",
                            },
                        )
                    if updates.get("retrieved_sources"):
                        sources = list(updates["retrieved_sources"])
                        clean_titles = [s.split("#", 1)[-1] for s in sources]
                        yield _sse(
                            "rag",
                            {
                                "sources": sources,
                                "label": f"双路混合检索（{get_rag_engine().semantic_backend}）命中 {len(sources)} 篇：{'、'.join(clean_titles[:2])}",
                            },
                        )
                    if updates.get("trace_tool_calls"):
                        tool_calls = _sanitize_tool_calls(list(updates["trace_tool_calls"]))
                        for tc in tool_calls:
                            yield _sse("tool", _format_tool_step(tc))
                    if updates.get("fallback_used"):
                        fallback_used = True
                    if updates.get("messages"):
                        last_msg = updates["messages"][-1]
                        if getattr(last_msg, "type", "") == "ai":
                            txt = extract_text_content(last_msg.content)
                            if txt:
                                final_reply = txt

            # 确定性工具节点或直接澄清回复不经 streaming=True，直接输出正文并记录真实首个正文耗时
            if final_reply and not interrupted and not streamed_any_token:
                clean_reply = final_reply
                if expired_notice and clean_reply.startswith("> ⚠️ **未完成任务提醒**："):
                    parts = clean_reply.split("\n\n", 1)
                    clean_reply = parts[1] if len(parts) > 1 else clean_reply
                ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                chunk_size = 12
                for i in range(0, len(clean_reply), chunk_size):
                    yield _sse("token", {"delta": clean_reply[i : i + chunk_size]})
                    await asyncio.sleep(0.005)

            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            repo.record_trace(
                thread_id=thread_id,
                user_id=visitor_id,
                user_message=req.message,
                intent=intent,
                retrieved_sources=sources,
                tool_calls=tool_calls,
                latency_ms=latency_ms,
                fallback_used=fallback_used,
                status="interrupted" if interrupted else "ok",
            )
            yield _sse(
                "trace",
                {
                    "thread_id": thread_id,
                    "model": settings.openai_model,
                    "embedding_backend": get_rag_engine().semantic_backend,
                    "intent": intent,
                    "intent_label": INTENT_LABELS.get(intent, intent),
                    "decision_mode": decision_mode,
                    "retrieved_sources": sources,
                    "tool_calls": tool_calls,
                    "tool_exec_count": sum(1 for tc in tool_calls if not tc.get("deduplicated")),
                    "stage_timings_ms": stage_timings_ms,
                    "llm_calls": llm_calls,
                    "token_usage": token_usage,
                    "ttft_ms": ttft_ms,
                    "latency_ms": latency_ms,
                    "true_token_stream": streamed_any_token,
                    "fallback_used": fallback_used,
                    "interrupted": interrupted,
                },
            )
            yield _sse("done", {"thread_id": thread_id})
        except asyncio.CancelledError:
            return
        except Exception as ex:
            yield _sse("error", {"message": f"服务处理异常：{ex}"})

    resp = StreamingResponse(event_gen(), media_type="text/event-stream")
    if existing_cookie is None:
        resp.set_cookie(
            key=VISITOR_COOKIE_NAME,
            value=sign_visitor_id(visitor_id),
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 30,
            path="/",
        )
    return resp


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
