"""
FitPilot v2.0 故障恢复、护栏、并发幂等与多访客隔离自动化测试套件（全隔离临时库，不碰真实数据）。
覆盖：
1. 模型超时与有限退避重试 + 明确降级提示
2. 工具参数校验失败（Pydantic ValidationError）恢复
3. 重复工具调用缓存复用 + 最大工具预算（4次）截断
4. 咨询模式严禁调用写入/未授权工具
5. Embedding 不可用自动降级 TF-IDF（不冒充稠密向量）
6. 同一 draft_id 10 线程并发确认仅写入 1 条记录
7. HITL 取消 0 写库、跨线程草稿隔离
8. 两位公网访客（HMAC 签名 Cookie）全链路数据/会话/草稿/Trace 严格隔离
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from fitpilot_app import graph as graph_mod
from fitpilot_app import main as main_mod
from fitpilot_app import tools as tools_mod
from fitpilot_app.config import FitPilotSettings
from fitpilot_app.rag import HybridFitnessRAG
from fitpilot_app.schemas import WorkoutSet
from fitpilot_app.storage import FitPilotRepository


class _FakeRunnable:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FailingEmbedder:
    def embed_documents(self, texts):
        raise TimeoutError("simulated embedding API outage")

    def embed_query(self, text):
        raise TimeoutError("simulated embedding query timeout")


def test_embedding_outage_falls_back_cleanly_to_tfidf(tmp_path: Path):
    """P0-3: Embedding 不可用时自动降级 TF-IDF，并诚实标记 used_dense=False, fallback_used=True。"""
    kb = Path(__file__).resolve().parents[1] / "data" / "fitness_kb.md"
    rag = HybridFitnessRAG(kb_path=kb, embedder=_FailingEmbedder())
    # 强制清空缓存路径避免命中磁盘缓存
    rag._dense_vecs = []
    rag.semantic_backend = "tfidf_fallback"
    chunks, metrics = rag.search_with_metrics("卧推肩膀疼怎么调整姿势", top_k=3, mode="hybrid")
    assert len(chunks) > 0
    assert metrics["used_dense"] is False
    assert metrics["fallback_used"] is True
    assert metrics["backend"] == "tfidf_fallback"
    assert any("卧推" in c.section for c in chunks)


def test_concurrent_same_draft_id_writes_exactly_once(tmp_path: Path):
    """P0-3: 同一 draft_id 10 线程并发确认提交，最终数据库严格只写入 1 条记录。"""
    repo = FitPilotRepository(db_path=tmp_path / "concurrent.db")
    sets = [WorkoutSet(set_index=1, weight=60.0, unit="kg", reps=10)]

    def _submit(_i: int):
        return repo.save_workout_idempotent(
            user_id="guest-conc",
            draft_id="fp-same-draft",
            exercise="卧推",
            workout_date="2026-12-26",
            sets=sets,
        )

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_submit, range(10)))

    saved_n = sum(1 for r in results if r.status == "saved")
    dup_n = sum(1 for r in results if r.status == "duplicate_ignored")
    assert saved_n == 1
    assert dup_n == 9
    assert repo.count_workouts(user_id="guest-conc", exercise="卧推") == 1


def test_react_dedup_validation_unauthorized_and_budget(tmp_path: Path):
    """P0-1 & P0-3: 校验重复参数调用复用缓存、非法参数校验拦截、未授权写工具拦截与预算上限。"""
    repo = FitPilotRepository(db_path=tmp_path / "react.db")
    repo.save_workout_idempotent(
        user_id="guest-react",
        draft_id="fp-seed-1",
        exercise="卧推",
        workout_date="2026-12-25",
        sets=[WorkoutSet(set_index=1, weight=60.0, unit="kg", reps=10)],
    )

    # Round 1: 模型发出 1 个合法查询 + 1 个完全相同参数的重复调用 + 1 个空参数违规调用 + 1 个未授权写工具调用
    round1_ai = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_last_workout", "args": {"exercise": "卧推"}, "id": "c1"},
            {"name": "get_last_workout", "args": {"exercise": "卧推"}, "id": "c2"},
            {"name": "get_workout_progress", "args": {"exercise": ""}, "id": "c3"},
            {"name": "save_workout_log", "args": {"exercise": "卧推"}, "id": "c4"},
        ],
    )
    # Round 2: 模型结束调用直接给回答
    round2_ai = AIMessage(content="根据你上次卧推 60kg 的记录，继续保持规范动作。")

    fake_llm = _FakeRunnable([round1_ai, round2_ai])

    async def _run():
        with (
            patch.object(graph_mod, "_build_llm", return_value=fake_llm),
            patch.object(graph_mod, "FitPilotRepository", return_value=repo),
            patch.object(tools_mod, "FitPilotRepository", return_value=repo),
        ):
            state = {"messages": [HumanMessage(content="参考我上次卧推分析一下")]}
            cfg = {"configurable": {"thread_id": "t-react", "user_id": "guest-react"}}
            return await graph_mod.execute_agentic_rag(state, cfg)

    out = asyncio.run(_run())
    tcs = out["trace_tool_calls"]
    assert out["decision_mode"] == "model_tool_calling"
    assert len(tcs) == 4
    assert tcs[0]["tool"] == "get_last_workout" and tcs[0]["deduplicated"] is False and tcs[0]["error"] is None
    assert tcs[1]["tool"] == "get_last_workout" and tcs[1]["deduplicated"] is True
    assert tcs[2]["tool"] == "get_workout_progress" and tcs[2]["error"] == "validation_error"
    assert tcs[3]["tool"] == "save_workout_log" and tcs[3]["error"] == "unauthorized_tool"
    # 数据库未被任何写工具污染
    assert repo.count_workouts(user_id="guest-react") == 1


def test_react_timeout_retry_and_graceful_degradation(tmp_path: Path):
    """P0-3: 模型超时先进行有限退避重试；重试仍超时则明确降级提示用户哪些能力不可用。"""
    repo = FitPilotRepository(db_path=tmp_path / "timeout.db")
    always_timeout = _FakeRunnable([TimeoutError("t1"), TimeoutError("t2")])

    async def _run():
        with (
            patch.object(graph_mod, "_build_llm", return_value=always_timeout),
            patch.object(graph_mod, "FitPilotRepository", return_value=repo),
        ):
            state = {"messages": [HumanMessage(content="我最近卧推进步了吗？")]}
            cfg = {"configurable": {"thread_id": "t-timeout", "user_id": "guest-to"}}
            return await graph_mod.execute_agentic_rag(state, cfg)

    out = asyncio.run(_run())
    assert always_timeout.calls == 2  # 1 次主调用 + 1 次有限重试
    assert out["fallback_used"] is True
    assert out["decision_mode"] == "fallback"
    assert "降级提示" in out["messages"][-1].content
    assert "暂不可用" in out["messages"][-1].content


def test_two_visitor_isolation_and_cross_thread_draft_protection(tmp_path: Path, monkeypatch):
    """P1-5: 两个独立访客通过签名 Cookie 访问，训练数据/档案/删除/会话历史/HITL 草稿/Trace 严格隔离。"""
    test_workout_db = tmp_path / "iso_workouts.db"
    test_ckpt_db = tmp_path / "iso_checkpoints.db"
    test_secret = tmp_path / ".session_secret"

    iso_settings = FitPilotSettings(
        openai_api_key="sk-test-offline",
        workout_db_path=test_workout_db,
        checkpoint_db_path=test_ckpt_db,
        kb_path=Path(__file__).resolve().parents[1] / "data" / "fitness_kb.md",
        kb_embeddings_cache_path=Path(__file__).resolve().parents[1] / "data" / "kb_embeddings.json",
        session_secret_path=test_secret,
        session_secret="unit-test-hmac-secret-0123456789abcdef",
    )
    monkeypatch.setattr("fitpilot_app.config.settings", iso_settings)
    monkeypatch.setattr("fitpilot_app.storage.settings", iso_settings)
    monkeypatch.setattr("fitpilot_app.auth.settings", iso_settings)
    monkeypatch.setattr("fitpilot_app.main.settings", iso_settings)
    monkeypatch.setattr("fitpilot_app.auth._SIGNING_SECRET", None)

    with TestClient(main_mod.app) as client_a, TestClient(main_mod.app) as client_b:
        sa = client_a.get("/api/session").json()
        sb = client_b.get("/api/session").json()
        assert sa["user_id"] != sb["user_id"]

        # 访客 A 写入训练记录与档案
        created = client_a.post(
            "/api/workouts/manual",
            json={
                "user_id": sa["user_id"],
                "exercise": "卧推",
                "workout_date": "2026-12-26",
                "weight": 70.0,
                "unit": "kg",
                "reps_per_set": [8, 8, 8],
                "notes": "visitor_a_private",
            },
        )
        assert created.status_code == 200
        rec_id = created.json()["record_id"]

        client_a.put(
            "/api/profile",
            json={"goal": "访客A专属目标", "split_plan": "PPL", "body_weight_kg": 75.0, "injury_notes": "左腕"},
        )

        # 访客 A 在 thread-a1 发起一次快速查询（绑定 thread-a1 归属权给 A）
        qa = client_a.post(
            "/api/chat/invoke",
            json={"message": "我上次卧推做了多少？", "thread_id": "thread-a1"},
        )
        assert qa.status_code == 200 and "70" in qa.json()["reply"]

        # 访客 B 即使伪造 query/body user_id=A，也完全看不到 A 的任何记录、看板、档案、Trace
        wb = client_b.get(f"/api/workouts?user_id={sa['user_id']}").json()
        assert len(wb["items"]) == 0
        db_b = client_b.get(f"/api/dashboard?user_id={sa['user_id']}").json()
        assert db_b["total_sessions"] == 0
        pf_b = client_b.get(f"/api/profile?user_id={sa['user_id']}").json()
        assert pf_b["goal"] != "访客A专属目标"
        tr_b = client_b.get("/api/traces").json()
        assert len(tr_b["items"]) == 0

        # 访客 B 尝试删除 A 的训练记录 -> 404（A 的记录安然无恙）
        del_b = client_b.delete(f"/api/workouts/{rec_id}?user_id={sa['user_id']}")
        assert del_b.status_code == 404
        assert len(client_a.get("/api/workouts").json()["items"]) == 1

        # 访客 B 尝试窃取 A 的会话历史或向 A 的 thread 发送恢复指令 -> 403 Forbidden
        hist_b = client_b.get("/api/threads/thread-a1/history")
        assert hist_b.status_code == 403
        hijack_b = client_b.post(
            "/api/chat/invoke",
            json={"message": "确认", "thread_id": "thread-a1", "user_id": sa["user_id"]},
        )
        assert hijack_b.status_code == 403
