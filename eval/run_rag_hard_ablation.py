from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from fitpilot_app.rag import HybridFitnessRAG
from eval.run_rag_ablation import evaluate_mode


def main() -> None:
    ds_path = ROOT / "eval" / "rag_hard_dataset.json"
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    cases = ds["cases"]
    rag = HybridFitnessRAG()
    print(f"Loaded {len(cases)} HARD cases | KB chunks={len(rag.chunks)} | Backend={rag.semantic_backend}")

    report = {
        "kb_file": ds["kb_file"],
        "kb_chunks": len(rag.chunks),
        "total_cases": len(cases),
        "modes": {},
    }
    for mode in ("bm25", "dense", "hybrid"):
        res = evaluate_mode(rag, cases, mode=mode, top_k=3)
        report["modes"][mode] = res
        a = res["all_in_kb"]
        o = res["out_of_kb"]
        print(
            f"\n[{mode:6s}] HardInKB({a['n']}): Top-1={a['top1_hits']}/{a['n']} ({a['top1_rate']}%), "
            f"Hit@3={a['hit3_hits']}/{a['n']} ({a['hit3_rate']}%), MRR={a['mrr']}, "
            f"Median={a['median_latency_ms']}ms | OutOfKB flagged={o['low_confidence_flagged']}/{o['n']} | fallback={res['dense_fallback_count']}"
        )
        for cat in ("zero_lexical", "adversarial_sibling", "short_jargon"):
            sub = [r for r in res["in_kb_details"] if r["category"] == cat]
            t1 = sum(1 for r in sub if r["top1"])
            h3 = sum(1 for r in sub if r["hit3"])
            print(f"   - {cat:20s}: Top-1={t1}/{len(sub)}, Hit@3={h3}/{len(sub)}")
        misses = [r for r in res["in_kb_details"] if not r["top1"]]
        if misses:
            print(f"   Top-1 Misses ({len(misses)}):")
            for e in misses:
                print(f"     {e['id']} [{e['category']}] Q={e['query']}")
                print(f"        expect={e['acceptable'][0]} -> got={e['hits']}")

    out_path = ROOT / "eval" / "rag_hard_ablation_v2_1.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved HARD ablation report -> {out_path}")


if __name__ == "__main__":
    main()
