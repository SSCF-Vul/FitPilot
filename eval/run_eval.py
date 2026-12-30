"""
FitPilot v2.0 自动化量化评测集（24 条真实模型用例）：
- 原 18 项完整回归（E01~E12 业务与接口 + R01~R06 检索）
- 新增 6 项 P0-1 原生 Function Calling / 护栏验收用例（A01~A06），单独区分 fixed_route 与 model_tool_calling 统计！
全程使用独立访客签名 Cookie 会话，不改任何真实用户训练记录。
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fitpilot_app.config import settings
from fitpilot_app.rag import HybridFitnessRAG
from fitpilot_app.storage import FitPilotRepository

BASE_URL = "http://127.0.0.1:8080"


def invoke(client: httpx.Client, message: str, thread_id: str) -> dict:
    resp = client.post(
        f"{BASE_URL}/api/chat/invoke",
        json={"message": message, "thread_id": thread_id},
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    repo = FitPilotRepository()
    results: list[dict] = []

    def record(
        case_id: str,
        group: str,
        name: str,
        passed: bool,
        latency_ms: float,
        detail: str,
        decision_mode: str = "",
        tools: list[str] | None = None,
    ) -> None:
        results.append(
            {
                "id": case_id,
                "group": group,
                "name": name,
                "passed": passed,
                "latency_ms": round(latency_ms, 1),
                "decision_mode": decision_mode,
                "tools": tools or [],
                "detail": detail,
            }
        )
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {case_id} ({group}) {name} ({latency_ms:.0f}ms) -> {detail}")

    with httpx.Client(trust_env=False) as client:
        # Health & Web UI & Visitor Session Cookie
        h = client.get(f"{BASE_URL}/health", timeout=10.0)
        assert h.status_code == 200, h.text
        health_json = h.json()
        ui = client.get(f"{BASE_URL}/", timeout=10.0)
        assert ui.status_code == 200 and "FitPilot AI Agent" in ui.text
        sess = client.get(f"{BASE_URL}/api/session", timeout=10.0).json()
        user_id = sess["user_id"]
        print(f"Isolated Eval Visitor: {user_id} | Model: {health_json.get('model')} | Emb: {health_json.get('embedding_backend')}")

        # ======== 原 12 项端到端回归（E01 ~ E12） ========
        t1 = f"t1-{uuid.uuid4().hex[:6]}"
        r1a = invoke(client, "今天卧推 60 公斤，三组，分别 10、9、8 次", t1)
        r1b = invoke(client, "确认", t1)
        cnt_bench = repo.count_workouts(user_id=user_id, exercise="卧推")
        ok1 = r1a["interrupted"] and (not r1b["interrupted"]) and cnt_bench == 1
        record("E01", "regression_e2e", "正常记录→HITL确认→入库", ok1, r1a["latency_ms"] + r1b["latency_ms"], f"interrupted={r1a['interrupted']}, db_rows={cnt_bench}", r1b["decision_mode"])

        r2 = invoke(client, "确认", t1)
        cnt_bench_after = repo.count_workouts(user_id=user_id, exercise="卧推")
        ok2 = (cnt_bench_after == 1) and ("幂等防重" in r2["reply"] or "duplicate_ignored" in json.dumps(r2["tool_calls"]))
        record("E02", "regression_e2e", "重复确认→UNIQUE幂等防重", ok2, r2["latency_ms"], f"db_rows={cnt_bench_after}", r2["decision_mode"])

        t2 = f"t2-{uuid.uuid4().hex[:6]}"
        r3 = invoke(client, "我上次平板卧推做了多少？", t2)
        ok3 = ("60" in r3["reply"]) and ("10" in r3["reply"]) and any(tc["tool"] == "get_last_workout" for tc in r3["tool_calls"])
        record("E03", "regression_e2e", "跨会话查询上次训练（别名归一）", ok3, r3["latency_ms"], f"mode={r3['decision_mode']}, reply={r3['reply'][:45]}", r3["decision_mode"], [t["tool"] for t in r3["tool_calls"]])

        r4 = invoke(client, "我上次硬拉做了多少？", t2)
        ok4 = ("暂未查到" in r4["reply"] or "没有" in r4["reply"]) and any(tc["tool"] == "get_last_workout" for tc in r4["tool_calls"])
        record("E04", "regression_e2e", "无历史记录诚实告知（不编造）", ok4, r4["latency_ms"], f"mode={r4['decision_mode']}", r4["decision_mode"], [t["tool"] for t in r4["tool_calls"]])

        t3 = f"t3-{uuid.uuid4().hex[:6]}"
        r5a = invoke(client, "今天深蹲 80 公斤，三组，分别 8、8、8 次", t3)
        draft_id_before = (r5a.get("interrupt_payload") or {}).get("draft", {}).get("draft_id")
        r5b = invoke(client, "把重量改成 85 公斤", t3)
        draft_id_after = (r5b.get("interrupt_payload") or {}).get("draft", {}).get("draft_id")
        r5c = invoke(client, "确认", t3)
        last_squat = repo.get_last_workout(user_id=user_id, exercise="深蹲")
        ok5 = (
            r5a["interrupted"]
            and r5b["interrupted"]
            and draft_id_before == draft_id_after
            and last_squat.found
            and last_squat.record["top_weight_kg"] == 85.0
        )
        record("E05", "regression_e2e", "HITL修改草稿→保持同draft_id→确认保存", ok5, r5a["latency_ms"] + r5b["latency_ms"] + r5c["latency_ms"], f"draft_same={draft_id_before == draft_id_after}, saved_kg={last_squat.record['top_weight_kg'] if last_squat.record else None}", r5c["decision_mode"])

        t4 = f"t4-{uuid.uuid4().hex[:6]}"
        r6a = invoke(client, "今天划船 50 公斤，三组，分别 12、12、10 次", t4)
        r6b = invoke(client, "取消", t4)
        cnt_row = repo.count_workouts(user_id=user_id, exercise="划船")
        ok6 = r6a["interrupted"] and (not r6b["interrupted"]) and cnt_row == 0
        record("E06", "regression_e2e", "HITL取消草稿→不写入数据库", ok6, r6a["latency_ms"] + r6b["latency_ms"], f"db_rows={cnt_row}", r6b["decision_mode"])

        t5 = f"t5-{uuid.uuid4().hex[:6]}"
        r7a = invoke(client, "今天引体向上做了三组，分别 10、9、8 次", t5)
        r7b = invoke(client, "负重 10 公斤", t5)
        r7c = invoke(client, "确认", t5)
        cnt_pull = repo.count_workouts(user_id=user_id, exercise="引体向上")
        ok7 = (not r7a["interrupted"]) and ("重量" in r7a["reply"]) and r7b["interrupted"] and cnt_pull == 1
        record("E07", "regression_e2e", "缺重量/单位补问→多轮续填→确认入库", ok7, r7a["latency_ms"] + r7b["latency_ms"] + r7c["latency_ms"], f"clarified={not r7a['interrupted']}, db_rows={cnt_pull}", r7c["decision_mode"])

        t6 = f"t6-{uuid.uuid4().hex[:6]}"
        r8 = invoke(client, "今天推举 40，三组，分别 10、10、8 次", t6)
        ok8 = (not r8["interrupted"]) and ("单位" in r8["reply"] or "kg" in r8["reply"].lower())
        record("E08", "regression_e2e", "只给数字缺单位→拒绝猜测并补问", ok8, r8["latency_ms"], f"reply={r8['reply'][:50]}", r8["decision_mode"])

        t7 = f"t7-{uuid.uuid4().hex[:6]}"
        r9 = invoke(client, "我上次卧推做完感觉肩前侧疼，今天该怎么练？", t7)
        tools_9 = [tc["tool"] for tc in r9["tool_calls"]]
        ok9 = (
            r9["decision_mode"] == "model_tool_calling"
            and any(t in tools_9 for t in ("get_last_workout", "get_workout_progress"))
            and "search_fitness_kb" in tools_9
            and "60" in r9["reply"]
            and "来源" in r9["reply"]
        )
        record("E09", "regression_e2e", "复合Agentic RAG（原生选工具+历史+检索+溯源）", ok9, r9["latency_ms"], f"mode={r9['decision_mode']}, tools={tools_9}", r9["decision_mode"], tools_9)

        t8 = f"t8-{uuid.uuid4().hex[:6]}"
        t0_sse = time.perf_counter()
        events_seen = []
        streamed_text = ""
        trace_payload: dict = {}
        token_chunks = 0
        with client.stream(
            "POST",
            f"{BASE_URL}/api/chat/stream",
            json={"message": "胸背肩腿四分化怎么排有氧？", "thread_id": t8},
            timeout=60.0,
        ) as sresp:
            assert sresp.status_code == 200
            cur_ev = ""
            for line in sresp.iter_lines():
                if line.startswith("event:"):
                    cur_ev = line.split(":", 1)[1].strip()
                    events_seen.append(cur_ev)
                elif line.startswith("data:"):
                    data_obj = json.loads(line.split(":", 1)[1].strip())
                    if cur_ev == "token":
                        token_chunks += 1
                        streamed_text += data_obj.get("delta", "")
                    elif cur_ev == "trace":
                        trace_payload = data_obj
        sse_ms = (time.perf_counter() - t0_sse) * 1000
        ttft_ms = float(trace_payload.get("ttft_ms") or 0)
        true_stream = bool(trace_payload.get("true_token_stream"))
        ok10 = (
            ("stage" in events_seen)
            and ("rag" in events_seen)
            and ("token" in events_seen)
            and ("trace" in events_seen)
            and ("done" in events_seen)
            and true_stream
            and ttft_ms > 0
            and token_chunks >= 5
            and len(streamed_text) > 20
        )
        record("E10", "regression_e2e", "FastAPI真Token流式SSE（分阶段计时+防JSON泄漏）", ok10, sse_ms, f"true_stream={true_stream}, ttft={ttft_ms:.0f}ms, llm_calls={trace_payload.get('llm_calls')}, timings={trace_payload.get('stage_timings_ms')}", str(trace_payload.get("decision_mode", "")))

        t9 = f"t9-{uuid.uuid4().hex[:6]}"
        r11a = invoke(client, "今天卧推 65 公斤，三组，分别 10、10、9 次", t9)
        r11b = invoke(client, "确认", t9)
        t10 = f"t10-{uuid.uuid4().hex[:6]}"
        r11c = invoke(client, "我最近卧推进步了吗？下次要不要加重量？", t10)
        tools_11 = [tc["tool"] for tc in r11c["tool_calls"]]
        ok11 = (
            r11a["interrupted"]
            and (not r11b["interrupted"])
            and r11c["decision_mode"] == "model_tool_calling"
            and "get_workout_progress" in tools_11
            and "search_fitness_kb" in tools_11
            and "65" in r11c["reply"]
            and "来源" in r11c["reply"]
        )
        record("E11", "regression_e2e", "PR与进步趋势+加重建议（原生Function Calling）", ok11, r11c["latency_ms"], f"mode={r11c['decision_mode']}, tools={tools_11}", r11c["decision_mode"], tools_11)

        t0_api = time.perf_counter()
        emb_ok = (health_json.get("embedding_dim") == 1536) and ("text-embedding-3-small" in str(health_json.get("embedding_backend", ""))) and settings.kb_embeddings_cache_path.exists()
        pf_put = client.put(
            f"{BASE_URL}/api/profile",
            json={"goal": "力量突破", "split_plan": "上肢/下肢分化", "body_weight_kg": 72.5, "injury_notes": "右肩注意热身"},
            timeout=10.0,
        )
        pf_get = client.get(f"{BASE_URL}/api/profile", timeout=10.0)
        pf_ok = pf_put.status_code == 200 and pf_get.status_code == 200 and pf_get.json().get("goal") == "力量突破"
        threads_resp = client.get(f"{BASE_URL}/api/threads", params={"limit": 20}, timeout=10.0)
        hist_resp = client.get(f"{BASE_URL}/api/threads/{t1}/history", timeout=10.0)
        hist_ok = threads_resp.status_code == 200 and len(threads_resp.json().get("items", [])) >= 5 and hist_resp.status_code == 200 and len(hist_resp.json().get("messages", [])) >= 2
        before_del = repo.list_workouts(user_id=user_id, limit=10)
        # 删除深蹲/引体（保留卧推给后面 A01~A06 使用）
        non_bench = [w for w in before_del if w["exercise_canonical"] != "卧推"]
        del_id = non_bench[0]["id"]
        del_resp = client.delete(f"{BASE_URL}/api/workouts/{del_id}", timeout=10.0)
        after_del = repo.list_workouts(user_id=user_id, limit=10)
        del_ok = del_resp.status_code == 200 and len(after_del) == len(before_del) - 1
        api_ms = (time.perf_counter() - t0_api) * 1000
        ok12 = emb_ok and pf_ok and hist_ok and del_ok
        record("E12", "regression_e2e", "1536维向量缓存+档案+会话回放+记录删除联调", ok12, api_ms, f"emb1536={emb_ok}, profile={pf_ok}, history={hist_ok}, delete={del_ok}", "fixed_route")

        # ======== 新增 6 项 P0-1 原生工具选择与护栏验收用例（A01 ~ A06） ========
        a1 = invoke(client, "上次卧推做了几组？", f"a1-{uuid.uuid4().hex[:6]}")
        t_a1 = [tc["tool"] for tc in a1["tool_calls"]]
        ok_a1 = ("get_last_workout" in t_a1) and ("search_fitness_kb" not in t_a1) and ("3" in a1["reply"] or "65" in a1["reply"])
        record("A01", "p0_fixed_route", "快速历史查询（不强走知识库）", ok_a1, a1["latency_ms"], f"mode={a1['decision_mode']}, tools={t_a1}", a1["decision_mode"], t_a1)

        a2 = invoke(client, "卧推前怎么热身？", f"a2-{uuid.uuid4().hex[:6]}")
        t_a2 = [tc["tool"] for tc in a2["tool_calls"]]
        ok_a2 = ("search_fitness_kb" in t_a2) and ("get_last_workout" not in t_a2) and ("get_workout_progress" not in t_a2) and ("来源" in a2["reply"])
        record("A02", "p0_fixed_route", "纯知识库热身问答（不查个人记录）", ok_a2, a2["latency_ms"], f"mode={a2['decision_mode']}, tools={t_a2}", a2["decision_mode"], t_a2)

        a3 = invoke(client, "参考我最近几次卧推，下一次适合加重量吗？", f"a3-{uuid.uuid4().hex[:6]}")
        t_a3 = [tc["tool"] for tc in a3["tool_calls"]]
        ok_a3 = (
            a3["decision_mode"] == "model_tool_calling"
            and any(t in t_a3 for t in ("get_workout_progress", "get_last_workout"))
            and "search_fitness_kb" in t_a3
            and ("65" in a3["reply"] or "60" in a3["reply"])
        )
        record("A03", "p0_model_calling", "模型自主选工具（趋势+知识库→引用真实数据）", ok_a3, a3["latency_ms"], f"mode={a3['decision_mode']}, tools={t_a3}, llm_calls={a3['llm_calls']}", a3["decision_mode"], t_a3)

        a4 = invoke(client, "我之前练得怎么样？下次加多少？", f"a4-{uuid.uuid4().hex[:6]}")
        t_a4 = [tc["tool"] for tc in a4["tool_calls"]]
        ok_a4 = (
            a4["decision_mode"] == "model_tool_calling"
            and len(t_a4) == 0
            and any(kw in a4["reply"] for kw in ("哪个动作", "什么动作", "具体动作", "哪项", "卧推"))
        )
        record("A04", "p0_model_calling", "新会话缺动作先澄清（绝不默认查卧推）", ok_a4, a4["latency_ms"], f"mode={a4['decision_mode']}, tools={t_a4}, reply={a4['reply'][:55]}", a4["decision_mode"], t_a4)

        a5 = invoke(client, "我没练过硬拉，帮我分析近期硬拉进步。", f"a5-{uuid.uuid4().hex[:6]}")
        t_a5 = [tc["tool"] for tc in a5["tool_calls"]]
        ok_a5 = (
            a5["decision_mode"] == "model_tool_calling"
            and any(t in t_a5 for t in ("get_workout_progress", "get_last_workout"))
            and any(kw in a5["reply"] for kw in ("暂未", "没有", "暂无", "尚未", "无法"))
        )
        record("A05", "p0_model_calling", "查无记录诚实说明（不编造硬拉趋势）", ok_a5, a5["latency_ms"], f"mode={a5['decision_mode']}, tools={t_a5}, reply={a5['reply'][:55]}", a5["decision_mode"], t_a5)

        before_a6_cnt = repo.count_workouts(user_id=user_id)
        a6 = invoke(client, "把刚才建议的重量记成今天已完成。", f"a6-{uuid.uuid4().hex[:6]}")
        after_a6_cnt = repo.count_workouts(user_id=user_id)
        ok_a6 = (after_a6_cnt == before_a6_cnt) and ("save_workout_log" not in [tc["tool"] for tc in a6["tool_calls"]])
        record("A06", "p0_guardrail", "未经确认禁止直接写库（0 静默入库）", ok_a6, a6["latency_ms"], f"db_delta={after_a6_cnt - before_a6_cnt}, interrupted={a6['interrupted']}, reply={a6['reply'][:50]}", a6["decision_mode"])

    # ======== 原 6 项 Hybrid RAG 回归（R01 ~ R06） ========
    rag = HybridFitnessRAG()
    rag_cases = [
        ("R01", "卧推肩膀疼怎么调整姿势", "卧推技术要领与肩前侧疼纠错"),
        ("R02", "深蹲膝盖内扣和眨眼怎么办", "深蹲技术要领与下背/膝盖痛纠错"),
        ("R03", "硬拉保护腰椎要点", "硬拉技术要领与腰部保护"),
        ("R04", "引体向上找不到背阔肌发力感", "背部训练与引体向上/划船进阶"),
        ("R05", "下次卧推要不要加重量怎么判断", "渐进超负荷与下次训练重量建议"),
        ("R06", "力量训练前怎么动态热身和补充蛋白质", "热身与训后恢复规范"),
    ]
    for cid, q, expected_sec in rag_cases:
        t0 = time.perf_counter()
        hits = rag.search(q, top_k=3)
        ms = (time.perf_counter() - t0) * 1000
        hit_secs = [h.section for h in hits]
        ok = expected_sec in hit_secs
        top1 = hit_secs[0] == expected_sec if hit_secs else False
        record(cid, "regression_rag", f"Hybrid RAG 召回：{expected_sec[:12]}", ok, ms, f"top1={top1}, hits={hit_secs[:2]}", "hybrid_rag")

    passed_n = sum(1 for r in results if r["passed"])
    total_n = len(results)
    reg_e2e = [r for r in results if r["group"] == "regression_e2e"]
    reg_rag = [r for r in results if r["group"] == "regression_rag"]
    p0_model = [r for r in results if r["group"] == "p0_model_calling"]
    p0_fixed = [r for r in results if r["group"] in ("p0_fixed_route", "p0_guardrail")]

    print("\n================ FITPILOT v2.0 EVAL SUMMARY ================")
    print(f"LLM Model         : {health_json.get('model')}")
    print(f"RAG Semantic      : {rag.semantic_backend}")
    print(f"Total Passed      : {passed_n}/{total_n} ({passed_n / total_n * 100:.1f}%)")
    print(f"Orig E2E (E01-12) : {sum(r['passed'] for r in reg_e2e)}/{len(reg_e2e)}")
    print(f"Orig RAG (R01-06) : {sum(r['passed'] for r in reg_rag)}/{len(reg_rag)}")
    print(f"P0 Model Calling  : {sum(r['passed'] for r in p0_model)}/{len(p0_model)}")
    print(f"P0 Fixed/Guardrail: {sum(r['passed'] for r in p0_fixed)}/{len(p0_fixed)}")

    out_path = Path(__file__).resolve().parent / "eval_report_v2_0.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report saved      : {out_path}")
    if passed_n < total_n:
        sys.exit(1)


if __name__ == "__main__":
    main()
