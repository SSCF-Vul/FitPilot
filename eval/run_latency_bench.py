"""
FitPilot 分阶段耗时与首字延迟（TTFT）对照压测脚本（严格遵循同模型/同输入/同网络前后对照原则）：
- 3 类固定问题：历史查询 / 知识问答 / 复合建议
- 每类跑 N=5 次（区分第 1 次冷态与第 2~5 次暖态），记录客户端视角 first_stage_ms / first_token_ms / done_ms，
  以及服务端 trace 返回的 ttft_ms / latency_ms / stage_timings_ms / llm_calls / token_usage。
- 使用独立合成测试用户并自动初始化 2 条卧推记录，不修改任何真实用户数据。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:8080"

BENCH_QUERIES = [
    ("history_query", "我上次卧推做了几组？"),
    ("knowledge_qa", "卧推前怎么热身？"),
    ("composite_advice", "参考我最近几次卧推，下一次适合加重量吗？"),
]


def seed_synthetic_user(client: httpx.Client, user_id: str) -> None:
    seed_rows = [
        {
            "user_id": user_id,
            "exercise": "卧推",
            "workout_date": "2026-12-20",
            "weight": 60.0,
            "unit": "kg",
            "reps_per_set": [10, 9, 8],
            "notes": "bench_seed_1",
        },
        {
            "user_id": user_id,
            "exercise": "卧推",
            "workout_date": "2026-12-25",
            "weight": 65.0,
            "unit": "kg",
            "reps_per_set": [10, 10, 9],
            "notes": "bench_seed_2",
        },
    ]
    for row in seed_rows:
        r = client.post(f"{BASE_URL}/api/workouts/manual", json=row, timeout=15.0)
        r.raise_for_status()


def run_one_sse(client: httpx.Client, message: str, thread_id: str, user_id: str) -> dict:
    t0 = time.perf_counter()
    first_stage_ms: float | None = None
    first_token_ms: float | None = None
    done_ms: float | None = None
    token_chunks = 0
    reply_text = ""
    trace_obj: dict = {}
    error_msg: str | None = None

    try:
        with client.stream(
            "POST",
            f"{BASE_URL}/api/chat/stream",
            json={"message": message, "thread_id": thread_id, "user_id": user_id},
            timeout=65.0,
        ) as resp:
            resp.raise_for_status()
            cur_ev = ""
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    cur_ev = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    now_ms = round((time.perf_counter() - t0) * 1000, 1)
                    data = json.loads(line.split(":", 1)[1].strip())
                    if cur_ev == "stage" and first_stage_ms is None:
                        first_stage_ms = now_ms
                    elif cur_ev == "token":
                        delta = data.get("delta", "")
                        if delta:
                            if first_token_ms is None:
                                first_token_ms = now_ms
                            token_chunks += 1
                            reply_text += delta
                    elif cur_ev == "trace":
                        trace_obj = data
                    elif cur_ev == "done":
                        done_ms = now_ms
                    elif cur_ev == "error":
                        error_msg = data.get("message", "sse error")
    except Exception as ex:
        error_msg = str(ex)
        done_ms = round((time.perf_counter() - t0) * 1000, 1)

    if done_ms is None:
        done_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "ok": error_msg is None and len(reply_text.strip()) > 0,
        "error": error_msg,
        "client_first_stage_ms": first_stage_ms,
        "client_first_token_ms": first_token_ms,
        "client_done_ms": done_ms,
        "server_ttft_ms": trace_obj.get("ttft_ms"),
        "server_latency_ms": trace_obj.get("latency_ms"),
        "true_token_stream": trace_obj.get("true_token_stream"),
        "decision_mode": trace_obj.get("decision_mode"),
        "intent": trace_obj.get("intent"),
        "llm_calls": trace_obj.get("llm_calls"),
        "tool_names": [tc.get("tool") for tc in (trace_obj.get("tool_calls") or [])],
        "stage_timings_ms": trace_obj.get("stage_timings_ms"),
        "token_usage": trace_obj.get("token_usage"),
        "token_chunks": token_chunks,
        "reply_len": len(reply_text),
        "reply_preview": reply_text[:110].replace("\n", " "),
    }


def summarize_group(runs: list[dict]) -> dict:
    ok_runs = [r for r in runs if r["ok"]]
    ft_vals = [r["client_first_token_ms"] for r in ok_runs if r["client_first_token_ms"] is not None]
    done_vals = [r["client_done_ms"] for r in ok_runs if r["client_done_ms"] is not None]
    warm_ft = [r["client_first_token_ms"] for r in ok_runs[1:] if r["client_first_token_ms"] is not None]
    warm_done = [r["client_done_ms"] for r in ok_runs[1:] if r["client_done_ms"] is not None]
    return {
        "n_total": len(runs),
        "n_ok": len(ok_runs),
        "n_fail": len(runs) - len(ok_runs),
        "cold_first_token_ms": runs[0]["client_first_token_ms"] if runs else None,
        "cold_done_ms": runs[0]["client_done_ms"] if runs else None,
        "median_first_token_ms": round(statistics.median(ft_vals), 1) if ft_vals else None,
        "median_done_ms": round(statistics.median(done_vals), 1) if done_vals else None,
        "warm_median_first_token_ms": round(statistics.median(warm_ft), 1) if warm_ft else None,
        "warm_median_done_ms": round(statistics.median(warm_done), 1) if warm_done else None,
        "raw_first_token_ms": ft_vals,
        "raw_done_ms": done_vals,
    }


def main() -> None:
    global BASE_URL
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="e.g. baseline_v1_2 or after_v2_0")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--base-url", default=BASE_URL)
    args = parser.parse_args()

    BASE_URL = args.base_url.rstrip("/")

    user_id = f"bench-{args.tag}-{uuid.uuid4().hex[:6]}"
    with httpx.Client(trust_env=False) as client:
        # Ensure visitor session cookie if server issues one
        client.get(f"{BASE_URL}/health", timeout=10.0)
        s = client.get(f"{BASE_URL}/api/session", timeout=10.0)
        if s.status_code == 200 and s.json().get("user_id"):
            user_id = s.json()["user_id"]
        health = client.get(f"{BASE_URL}/health", timeout=10.0).json()
        seed_synthetic_user(client, user_id)

        report = {
            "tag": args.tag,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "health": {
                "model": health.get("model"),
                "embedding_backend": health.get("embedding_backend"),
            },
            "runs_per_query": args.runs,
            "groups": {},
        }

        for q_key, q_text in BENCH_QUERIES:
            print(f"\n=== [{args.tag}] {q_key}: {q_text} ===")
            runs = []
            for idx in range(args.runs):
                tid = f"bench-{q_key}-{idx}-{uuid.uuid4().hex[:6]}"
                res = run_one_sse(client, q_text, tid, user_id)
                runs.append(res)
                print(
                    f"  Run {idx+1}/{args.runs}: ok={res['ok']} | "
                    f"first_stage={res['client_first_stage_ms']}ms | "
                    f"first_token={res['client_first_token_ms']}ms | "
                    f"done={res['client_done_ms']}ms | "
                    f"mode={res['decision_mode']} | tools={res['tool_names']}"
                )
            summary = summarize_group(runs)
            print(
                f"  -> Summary: ok={summary['n_ok']}/{summary['n_total']} | "
                f"median_TTFT={summary['median_first_token_ms']}ms | "
                f"median_done={summary['median_done_ms']}ms"
            )
            report["groups"][q_key] = {
                "query": q_text,
                "summary": summary,
                "runs": runs,
            }

    out_path = Path(__file__).resolve().parent / f"latency_{args.tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
