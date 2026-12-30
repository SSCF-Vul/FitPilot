"""
FitPilot v2.1 自动化测试套件：
1. 已入库记录的对话向前指代修改（update_workout + HITL Diff 确认 + DB 原地更新 + 跨访客权限隔离）
2. 结构化未完成草稿持久化（同任务域内中途插问咨询不丢失 partial_slots）
3. 跨自然日 / 超时（Task TTL）显式主动提醒（/history 返回横幅文案 + 下次对话自动清理旧草稿并首句提醒一次）
4. 域外问题与打招呼 0-LLM 毫秒级硬拦截（防 API 额度滥用）
"""

from __future__ import annotations

import asyncio
import time
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from fitpilot_app import graph as graph_mod
from fitpilot_app import main as main_mod
from fitpilot_app import tools as tools_mod
from fitpilot_app.config import FitPilotSettings
from fitpilot_app.schemas import WorkoutParseResult, WorkoutSet
from fitpilot_app.storage import FitPilotRepository


class _FakeStructuredLLM:
    def __init__(self, parsed_results):
        self._results = list(parsed_results)

    def with_structured_output(self, schema, include_raw=False):
        return self

    async def ainvoke(self, messages, config=None):
        item = self._results.pop(0)
        return {"parsed": item, "raw": AIMessage(content="")}


def _make_isolated_settings(tmp_path: Path) -> FitPilotSettings:
    return FitPilotSettings(
        openai_api_key="sk-test-offline",
        workout_db_path=tmp_path / "v21_workouts.db",
        checkpoint_db_path=tmp_path / "v21_checkpoints.db",
        kb_path=Path(__file__).resolve().parents[1] / "data" / "fitness_kb.md",
        kb_embeddings_cache_path=Path(__file__).resolve().parents[1] / "data" / "kb_embeddings.json",
        session_secret_path=tmp_path / ".session_secret",
        session_secret="v21-test-hmac-secret-0123456789abcdef",
        task_ttl_minutes=30,
    )


def _patch_settings(monkeypatch, s: FitPilotSettings):
    monkeypatch.setattr("fitpilot_app.config.settings", s)
    monkeypatch.setattr("fitpilot_app.storage.settings", s)
    monkeypatch.setattr("fitpilot_app.auth.settings", s)
    monkeypatch.setattr("fitpilot_app.main.settings", s)
    monkeypatch.setattr("fitpilot_app.graph.settings", s)
    monkeypatch.setattr("fitpilot_app.auth._SIGNING_SECRET", None)


def test_offtopic_and_greeting_zero_llm_interception(tmp_path: Path, monkeypatch):
    """v2.1-4: 域外非健身问题和打招呼走 0-LLM 毫秒级硬拦截，不消耗模型额度也不触发 RAG/工具。"""
    _patch_settings(monkeypatch, _make_isolated_settings(tmp_path))

    with TestClient(main_mod.app) as client:
        r1 = client.post("/api/chat/invoke", json={"message": "帮我写一段Python冒泡排序代码", "thread_id": "t-off1"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["intent"] == "general_chat"
        assert d1["llm_calls"] == 0
        assert d1["tool_calls"] == []
        assert "健身领域以外" in d1["reply"]

        r2 = client.post("/api/chat/invoke", json={"message": "你好", "thread_id": "t-off1"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["intent"] == "general_chat"
        assert d2["llm_calls"] == 0
        assert "FitPilot" in d2["reply"]


def test_update_committed_workout_via_coreference_and_hitl_diff(tmp_path: Path, monkeypatch):
    """v2.1-1: 刚保存卧推 80kg 5×5 后，说“刚才重量算错了实际是100kg”→ 弹 Diff 确认卡片 → 确认后原地更新 DB。"""
    s = _make_isolated_settings(tmp_path)
    _patch_settings(monkeypatch, s)

    fake_llm = _FakeStructuredLLM(
        [
            WorkoutParseResult(
                intent="log_workout",
                exercise="卧推",
                weight=80.0,
                unit="kg",
                sets_count=5,
                reps_per_set=[5, 5, 5, 5, 5],
            ),
            WorkoutParseResult(
                intent="update_workout",
                weight=100.0,
                unit="kg",
            ),
        ]
    )

    with patch.object(graph_mod, "_build_llm", return_value=fake_llm), TestClient(main_mod.app) as client:
        # 1. 新建卧推 80kg 5x5 -> HITL 中断
        r1 = client.post(
            "/api/chat/invoke",
            json={"message": "今天卧推80kg五组每组五次", "thread_id": "t-upd1"},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["interrupted"] is True
        assert d1["interrupt_payload"]["type"] == "workout_confirm"

        # 2. 确认保存 -> DB 产生 1 条 80kg 记录
        r2 = client.post("/api/chat/invoke", json={"message": "确认", "thread_id": "t-upd1"})
        assert r2.status_code == 200
        items_before = client.get("/api/workouts").json()["items"]
        assert len(items_before) == 1
        rec_id = items_before[0]["id"]
        assert items_before[0]["top_weight_kg"] == 80.0

        # 3. 向前指代纠错 -> 必须弹出 workout_update_confirm Diff 卡片，未确认前 DB 仍为 80kg
        r3 = client.post(
            "/api/chat/invoke",
            json={"message": "刚才我重量算错了，我实际的重量是100kg", "thread_id": "t-upd1"},
        )
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["interrupted"] is True
        assert d3["interrupt_payload"]["type"] == "workout_update_confirm"
        assert d3["interrupt_payload"]["draft"]["target_record_id"] == rec_id
        assert "80 kg" in d3["interrupt_payload"]["draft"]["previous_summary"]
        assert client.get("/api/workouts").json()["items"][0]["top_weight_kg"] == 80.0

        # 4. 点击确认修改 -> 原地 UPDATE 同一条 record_id，行数仍为 1，重量变为 100kg
        r4 = client.post("/api/chat/invoke", json={"message": "确认", "thread_id": "t-upd1"})
        assert r4.status_code == 200
        assert "已更新训练记录" in r4.json()["reply"]
        items_after = client.get("/api/workouts").json()["items"]
        assert len(items_after) == 1
        assert items_after[0]["id"] == rec_id
        assert items_after[0]["top_weight_kg"] == 100.0
        assert items_after[0]["total_volume_kg"] == 2500.0

        # 5. 跨访客更新权限隔离验证：访客 B 绝无法修改访客 A 的 record_id
        repo = FitPilotRepository(db_path=s.workout_db_path)
        bad_upd = repo.update_workout_record(
            user_id="guest-attacker",
            record_id=rec_id,
            exercise="卧推",
            workout_date=date.today().isoformat(),
            sets=[WorkoutSet(set_index=1, weight=10.0, unit="kg", reps=1)],
        )
        assert bad_upd.status == "not_found"
        assert client.get("/api/workouts").json()["items"][0]["top_weight_kg"] == 100.0


def test_partial_slots_persist_across_side_qa_in_same_domain(tmp_path: Path, monkeypatch):
    """v2.1-2: 未填完的训练草稿在结构化状态中持久化，同任务域内插问咨询不丢失草稿，补齐单位后无缝继续。"""
    _patch_settings(monkeypatch, _make_isolated_settings(tmp_path))

    fake_llm = _FakeStructuredLLM(
        [
            # 第1轮：缺少单位 unit -> 存 partial_slots 并追问
            WorkoutParseResult(
                intent="log_workout",
                exercise="深蹲",
                weight=100.0,
                unit=None,
                sets_count=3,
                reps_per_set=[8, 8, 8],
            ),
            # 第2轮：中途插问一般问题/咨询 -> 保留 partial_slots
            WorkoutParseResult(intent="general_chat"),
            # 第3轮：用户直接回复“kg” -> 合并保留的 partial_slots，触发 HITL 确认卡片！
            WorkoutParseResult(
                intent="log_workout",
                unit="kg",
            ),
        ]
    )

    with patch.object(graph_mod, "_build_llm", return_value=fake_llm), TestClient(main_mod.app) as client:
        r1 = client.post("/api/chat/invoke", json={"message": "今天深蹲100，3组8次", "thread_id": "t-side1"})
        assert r1.status_code == 200
        assert "单位" in r1.json()["reply"]

        r2 = client.post("/api/chat/invoke", json={"message": "顺便问下你能干嘛", "thread_id": "t-side1"})
        assert r2.status_code == 200
        assert r2.json()["intent"] == "general_chat"

        r3 = client.post("/api/chat/invoke", json={"message": "kg", "thread_id": "t-side1"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["interrupted"] is True
        assert d3["interrupt_payload"]["draft"]["exercise_canonical"] == "深蹲"
        assert d3["interrupt_payload"]["draft"]["sets"][0]["weight"] == 100.0
        assert d3["interrupt_payload"]["draft"]["sets"][0]["unit"] == "kg"


def test_expired_unfinished_task_proactive_banner_and_clean_domain_switch(tmp_path: Path, monkeypatch):
    """v2.1-3: 跨天/超时未完成草稿 -> /history 主动返回横幅提醒；下次发消息自动清理旧草稿并首句提醒一次、不串台。"""
    _patch_settings(monkeypatch, _make_isolated_settings(tmp_path))

    # 1. 纯函数边界单测（跨自然日 + 超时 30 分钟）
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    has_exp, crossed, notice = graph_mod.inspect_expired_task(
        {
            "partial_slots": {"exercise": "卧推", "weight": 80.0, "unit": None},
            "missing_fields": ["unit"],
            "task_updated_date": yesterday,
            "task_updated_at": time.time() - 86400,
        }
    )
    assert has_exp is True and crossed is True and notice is not None
    assert "卧推" in notice and "信息不全" in notice and "未写入数据库" in notice

    # 2. 端到端测试：先在 t-exp1 留下一条缺单位草稿 -> 模拟时间过 2 小时 -> 验证 /history 与下一轮对话
    fake_llm = _FakeStructuredLLM(
        [
            WorkoutParseResult(
                intent="log_workout",
                exercise="卧推",
                weight=80.0,
                unit=None,
                sets_count=3,
                reps_per_set=[10, 10, 10],
            ),
        ]
    )

    with patch.object(graph_mod, "_build_llm", return_value=fake_llm), TestClient(main_mod.app) as client:
        r1 = client.post("/api/chat/invoke", json={"message": "今天卧推80，3组每组10次", "thread_id": "t-exp1"})
        assert r1.status_code == 200
        assert "单位" in r1.json()["reply"]

        # 把检查点里的 task_updated_at 回拨 2 小时 + 跨自然日，模拟隔夜打开页面
        visitor_id = client.get("/api/session").json()["user_id"]
        cfg = {"configurable": {"thread_id": "t-exp1", "user_id": visitor_id}}
        asyncio.run(
            main_mod.app.state.graph.aupdate_state(
                cfg,
                {"task_updated_at": time.time() - 7200, "task_updated_date": yesterday},
            )
        )

        # (a) 前端打开页面拉 /history -> 立即返回 expired_task_notice 供弹窗/横幅主动展示
        hist = client.get("/api/threads/t-exp1/history").json()
        assert hist["expired_task_notice"] is not None
        assert "卧推" in hist["expired_task_notice"]
        assert "未写入数据库" in hist["expired_task_notice"]

        # (b) 下次用户直接发新消息 -> 自动清空旧草稿且在本次回复首句主动提醒一次
        r2 = client.post("/api/chat/invoke", json={"message": "你好", "thread_id": "t-exp1"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["expired_task_notice"] is not None
        assert "未完成任务提醒" in d2["reply"]
        assert "卧推" in d2["reply"]

        # (c) 再发下一句 -> 提醒已销账，不再重复啰嗦，且旧 partial_slots 已彻底清空
        r3 = client.post("/api/chat/invoke", json={"message": "你好", "thread_id": "t-exp1"})
        assert r3.status_code == 200
        assert r3.json()["expired_task_notice"] is None
        assert "未完成任务提醒" not in r3.json()["reply"]


def test_exercise_alias_longest_match_normalization():
    """v2.1-5: 动作同义词归一长词优先，杜绝“杠铃上斜卧推”被短词“卧推”误吞。"""
    from fitpilot_app.schemas import normalize_exercise_name

    assert normalize_exercise_name("平板卧推") == "卧推"
    assert normalize_exercise_name("Bench Press") == "卧推"
    assert normalize_exercise_name("杠铃上斜卧推") == "上斜卧推"
    assert normalize_exercise_name("上斜哑铃卧推") == "上斜哑铃卧推"
    assert normalize_exercise_name("龙门架夹胸") == "绳索夹胸"
    assert normalize_exercise_name("保加利亚蹲") == "保加利亚分腿蹲"
    assert normalize_exercise_name("RDL") == "罗马尼亚硬拉"


def test_interactive_workout_form_and_submit_sync(tmp_path: Path, monkeypatch):
    """v2.1-6: 缺参记录返回“执练风”交互表单（参考上次记录预填），submit_form 幂等入库并同步 Checkpointer 支持后续改数据。"""
    _patch_settings(monkeypatch, _make_isolated_settings(tmp_path))

    fake_llm = _FakeStructuredLLM(
        [
            WorkoutParseResult(intent="log_workout", exercise="卧推"),
            WorkoutParseResult(intent="update_workout", weight=90.0, unit="kg"),
        ]
    )

    with patch.object(graph_mod, "_build_llm", return_value=fake_llm), TestClient(main_mod.app) as client:
        # 预置一条历史卧推 80kg × 5组，验证交互表单自动带出“上次参考”
        client.post(
            "/api/workouts/manual",
            json={
                "exercise": "卧推",
                "workout_date": "2026-12-25",
                "weight": 80.0,
                "unit": "kg",
                "reps_per_set": [5, 5, 5, 5, 5],
            },
        )

        # 1. 用户只说“我想记录卧推” -> 缺参追问 + 返回交互式表单 payload（带 last_reference=80kg）
        r1 = client.post("/api/chat/invoke", json={"message": "我想记录卧推", "thread_id": "t-form1"})
        assert r1.status_code == 200
        d1 = r1.json()
        form = d1["clarification_form"]
        assert form is not None and form["type"] == "workout_form"
        assert form["exercise_canonical"] == "卧推"
        assert form["weight"] == 80.0
        assert form["last_reference"]["sets_count"] == 5

        # 2. 用户在滑块表单里点“确认并保存”（重复提交同一 draft_id 验证幂等）
        payload = {
            "thread_id": "t-form1",
            "draft_id": form["draft_id"],
            "exercise": "卧推",
            "workout_date": date.today().isoformat(),
            "weight": 82.5,
            "unit": "kg",
            "reps_per_set": [8, 8, 7],
            "notes": "",
        }
        s1 = client.post("/api/chat/submit_form", json=payload)
        assert s1.status_code == 200 and s1.json()["status"] == "saved"
        s2 = client.post("/api/chat/submit_form", json=payload)
        assert s2.status_code == 200 and s2.json()["status"] == "duplicate_ignored"

        # 3. 表单提交已同步 Checkpointer：/history 不再残留学旧表单，且紧接着说“刚才重量算错了实际是90kg”能直接弹 Diff 卡片
        hist = client.get("/api/threads/t-form1/history").json()
        assert hist["clarification_form"] is None

        r_upd = client.post(
            "/api/chat/invoke",
            json={"message": "刚才重量算错了，实际是90kg", "thread_id": "t-form1"},
        )
        assert r_upd.status_code == 200
        assert r_upd.json()["interrupted"] is True
        assert r_upd.json()["interrupt_payload"]["type"] == "workout_update_confirm"
        assert r_upd.json()["interrupt_payload"]["draft"]["target_record_id"] == s1.json()["record_id"]


def test_global_user_level_expired_pending_tasks_across_threads(tmp_path: Path, monkeypatch):
    """v2.1-7: 用户级跨会话未完成任务提醒——即使换新会话进入助手，/api/session 与 /api/pending-tasks/expired 仍主动提醒，且支持 dismiss 与跨访客隔离。"""
    s = _make_isolated_settings(tmp_path)
    _patch_settings(monkeypatch, s)
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    fake_llm = _FakeStructuredLLM(
        [
            WorkoutParseResult(
                intent="log_workout",
                exercise="卧推",
                weight=80.0,
                unit=None,
                sets_count=3,
                reps_per_set=[10, 10, 10],
            ),
        ]
    )

    with patch.object(graph_mod, "_build_llm", return_value=fake_llm), TestClient(main_mod.app) as client_a, TestClient(main_mod.app) as client_b:
        # 1. 访客 A 在旧会话 t-old-1 留下一条缺单位草稿
        r1 = client_a.post("/api/chat/invoke", json={"message": "今天卧推80，3组10次", "thread_id": "t-old-1"})
        assert r1.status_code == 200

        # 模拟跨天（修改 pending_tasks 里的 updated_at 与 updated_date 为昨天）
        repo = FitPilotRepository(db_path=s.workout_db_path)
        uid_a = client_a.get("/api/session").json()["user_id"]
        repo.upsert_pending_task(
            thread_id="t-old-1",
            user_id=uid_a,
            task_type="partial_slots",
            exercise="卧推",
            weight=80.0,
            unit="",
            missing_fields=["unit"],
            updated_at=time.time() - 86400,
            updated_date=yesterday,
        )

        # 2. 访客 A 重新进入助手（未打开 t-old-1，仅拉 /api/session 或进新会话）-> 立即收到跨会话过期提醒！
        sess_a = client_a.get("/api/session").json()
        exp_a = sess_a["expired_pending_tasks"]
        assert len(exp_a) == 1
        assert exp_a[0]["thread_id"] == "t-old-1"
        assert exp_a[0]["exercise"] == "卧推"
        assert "信息不全" in exp_a[0]["notice"] and "未写入数据库" in exp_a[0]["notice"]

        # 3. 访客 B 进入助手完全看不到访客 A 的提醒，也无法 dismiss 访客 A 的提醒
        sess_b = client_b.get("/api/session").json()
        assert sess_b["expired_pending_tasks"] == []
        dis_b = client_b.post("/api/pending-tasks/t-old-1/dismiss").json()
        assert dis_b["dismissed"] is False
        assert len(client_a.get("/api/pending-tasks/expired").json()["items"]) == 1

        # 4. 访客 A 点击“我知道了” dismiss 后，下次再进助手不再重复打扰
        dis_a = client_a.post("/api/pending-tasks/t-old-1/dismiss").json()
        assert dis_a["dismissed"] is True
        assert client_a.get("/api/session").json()["expired_pending_tasks"] == []


def test_conversational_soft_delete_hitl_and_data_audit(tmp_path: Path, monkeypatch):
    """v2.1-8: 对话逻辑软删除（UPDATE is_deleted=1 替代物理 DELETE）+ HITL 风险确认 + 业务隐藏与审计留痕 + 跨访客隔离。"""
    import sqlite3

    s = _make_isolated_settings(tmp_path)
    _patch_settings(monkeypatch, s)

    fake_llm = _FakeStructuredLLM(
        [
            WorkoutParseResult(
                intent="log_workout",
                exercise="卧推",
                weight=80.0,
                unit="kg",
                sets_count=5,
                reps_per_set=[5, 5, 5, 5, 5],
            ),
            WorkoutParseResult(
                intent="delete_workout",
                exercise="卧推",
            ),
        ]
    )

    with patch.object(graph_mod, "_build_llm", return_value=fake_llm), TestClient(main_mod.app) as client:
        # 1. 保存一条卧推 80kg 5×5
        r1 = client.post("/api/chat/invoke", json={"message": "今天卧推80kg五组每组五次", "thread_id": "t-del1"})
        assert r1.status_code == 200 and r1.json()["interrupted"] is True
        r2 = client.post("/api/chat/invoke", json={"message": "确认", "thread_id": "t-del1"})
        assert r2.status_code == 200
        items = client.get("/api/workouts").json()["items"]
        assert len(items) == 1
        rec_id = items[0]["id"]

        # 2. 对话请求删除 -> 必须先弹 workout_delete_confirm 风险卡片，未确认前记录仍有效！
        r3 = client.post("/api/chat/invoke", json={"message": "刚才那条卧推多记了，帮我删掉", "thread_id": "t-del1"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["interrupted"] is True
        assert d3["interrupt_payload"]["type"] == "workout_delete_confirm"
        assert d3["interrupt_payload"]["draft"]["target_record_id"] == rec_id
        assert len(client.get("/api/workouts").json()["items"]) == 1

        # 3. 跨访客软删除拦截验证
        repo = FitPilotRepository(db_path=s.workout_db_path)
        bad_del = repo.soft_delete_workout_record(user_id="guest-attacker", record_id=rec_id)
        assert bad_del.status == "not_found"
        assert len(client.get("/api/workouts").json()["items"]) == 1

        # 4. 用户点击“确认删除” -> 业务视图（/workouts、/dashboard、get_last_workout）立即消失
        r4 = client.post("/api/chat/invoke", json={"message": "确认删除", "thread_id": "t-del1"})
        assert r4.status_code == 200
        assert "已作废训练记录" in r4.json()["reply"]
        assert len(client.get("/api/workouts").json()["items"]) == 0
        assert client.get("/api/dashboard").json()["total_sessions"] == 0

        # 5. 底层 SQLite 审计留痕验证：物理行仍存在，且 is_deleted=1、deleted_at 非空！
        with sqlite3.connect(s.workout_db_path) as conn:
            row = conn.execute("SELECT is_deleted, deleted_at FROM workout_logs WHERE id = ?", (rec_id,)).fetchone()
        assert row is not None
        assert row[0] == 1
        assert bool(row[1])



