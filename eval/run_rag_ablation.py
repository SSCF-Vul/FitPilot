"""
FitPilot P1-4 混合检索三组消融对照实验（固定知识库、固定切块、固定 30 题、固定 Top-3）：
- 组 1：BM25 词法检索
- 组 2：纯稠密向量（text-embedding-3-small 1536维）
- 组 3：BM25 + 稠密向量 + RRF 融合
严格记录每条查询实际使用的后端（绝不把 TF-IDF 降级算作稠密向量结果），并区分 dev / holdout 与 5 题无答案拒答。
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fitpilot_app.rag import HybridFitnessRAG


def evaluate_mode(rag: HybridFitnessRAG, cases: list[dict], mode: str, top_k: int = 3) -> dict:
    in_kb_rows = []
    out_kb_rows = []
    dense_fallback_count = 0

    for c in cases:
        # 消融测试关闭查询缓存以测量真实单次延迟（同时可记录真实后端）
        chunks, metrics = rag.search_with_metrics(
            query=c["query"],
            top_k=top_k,
            mode=mode,  # type: ignore[arg-type]
            use_cache=False,
        )
        if mode in ("dense", "hybrid") and not metrics["used_dense"]:
            dense_fallback_count += 1

        hit_sections = [h.section for h in chunks]
        acceptable = c["acceptable_sections"]
        row = {
            "id": c["id"],
            "split": c["split"],
            "category": c["category"],
            "query": c["query"],
            "acceptable": acceptable,
            "hits": hit_sections,
            "backend": metrics["backend"],
            "used_dense": metrics["used_dense"],
            "fallback_used": metrics["fallback_used"],
            "latency_ms": metrics["total_ms"],
            "embedding_ms": metrics["embedding_ms"],
            "top_bm25_score": metrics["top_bm25_score"],
            "top_semantic_score": metrics["top_semantic_score"],
            "low_confidence": metrics["low_confidence"],
        }

        if acceptable:
            top1 = bool(hit_sections and hit_sections[0] in acceptable)
            hit3 = any(sec in acceptable for sec in hit_sections[:3])
            rr = 0.0
            for rank_idx, sec in enumerate(hit_sections[:3], start=1):
                if sec in acceptable:
                    rr = 1.0 / rank_idx
                    break
            row["top1"] = top1
            row["hit3"] = hit3
            row["rr"] = round(rr, 4)
            in_kb_rows.append(row)
        else:
            # 无答案题：检索门控标为 low_confidence 或未命中高置信度片段
            row["refusal_flagged"] = bool(metrics["low_confidence"] or len(hit_sections) == 0)
            out_kb_rows.append(row)

    def _agg(rows: list[dict]) -> dict:
        n = len(rows)
        lats = [r["latency_ms"] for r in rows]
        return {
            "n": n,
            "top1_hits": sum(1 for r in rows if r["top1"]),
            "top1_rate": round(sum(1 for r in rows if r["top1"]) / n * 100, 1) if n else 0.0,
            "hit3_hits": sum(1 for r in rows if r["hit3"]),
            "hit3_rate": round(sum(1 for r in rows if r["hit3"]) / n * 100, 1) if n else 0.0,
            "mrr": round(sum(r["rr"] for r in rows) / n, 4) if n else 0.0,
            "avg_latency_ms": round(sum(lats) / n, 2) if n else 0.0,
            "median_latency_ms": round(statistics.median(lats), 2) if n else 0.0,
        }

    dev_rows = [r for r in in_kb_rows if r["split"] == "dev"]
    holdout_rows = [r for r in in_kb_rows if r["split"] == "holdout"]
    refusal_hits = sum(1 for r in out_kb_rows if r["refusal_flagged"])

    return {
        "mode": mode,
        "semantic_backend": rag.semantic_backend if mode != "bm25" else "bm25_only",
        "dense_fallback_count": dense_fallback_count,
        "all_in_kb": _agg(in_kb_rows),
        "dev_in_kb": _agg(dev_rows),
        "holdout_in_kb": _agg(holdout_rows),
        "out_of_kb": {
            "n": len(out_kb_rows),
            "low_confidence_flagged": refusal_hits,
            "flag_rate": round(refusal_hits / len(out_kb_rows) * 100, 1) if out_kb_rows else 0.0,
        },
        "in_kb_details": in_kb_rows,
        "out_of_kb_details": out_kb_rows,
    }


def main() -> None:
    ds_path = Path(__file__).resolve().parent / "rag_eval_dataset.json"
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    rag = HybridFitnessRAG()
    print(f"Loaded {len(cases)} RAG eval cases | KB chunks={len(rag.chunks)} | Backend={rag.semantic_backend}")

    report = {
        "kb_file": dataset["kb_file"],
        "kb_chunks": len(rag.chunks),
        "total_cases": len(cases),
        "in_kb_cases": sum(1 for c in cases if c["acceptable_sections"]),
        "out_of_kb_cases": sum(1 for c in cases if not c["acceptable_sections"]),
        "modes": {},
    }

    for mode in ("bm25", "dense", "hybrid"):
        print(f"\n>>> Running RAG ablation mode: {mode} ...")
        res = evaluate_mode(rag, cases, mode=mode, top_k=3)
        report["modes"][mode] = res
        a = res["all_in_kb"]
        h = res["holdout_in_kb"]
        o = res["out_of_kb"]
        print(
            f"  [{mode:6s}] All({a['n']}): Top-1={a['top1_hits']}/{a['n']} ({a['top1_rate']}%), "
            f"Hit@3={a['hit3_hits']}/{a['n']} ({a['hit3_rate']}%), MRR={a['mrr']}, "
            f"Median={a['median_latency_ms']}ms | Holdout({h['n']}): Top-1={h['top1_rate']}%, MRR={h['mrr']} | "
            f"Out-of-KB flagged={o['low_confidence_flagged']}/{o['n']} | dense_fallback={res['dense_fallback_count']}"
        )

    out_path = Path(__file__).resolve().parent / "rag_ablation_v2_0.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved RAG ablation report -> {out_path}")


if __name__ == "__main__":
    main()
