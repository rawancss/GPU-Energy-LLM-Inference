"""
E2b - choose the "best setup" per model from the E2 results (no GPU needed).

Best setup = highest output throughput whose median ITL still meets the RELAXED SLO
of the BF16 model (the same latency promise to users, whatever the precision).

    python experiments/e2_select_best.py          # writes results/best_setup.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402

KEYS = ["model", "precision", "batch", "replicas", "sharing"]


def select(slo_name="relaxed") -> dict:
    bopt = json.loads((C.RESULTS / "bopt.json").read_text())
    s = summarize(load_runs("e2"), KEYS)
    best = {}
    for m, g in s.groupby("model"):
        slo = bopt[m]["bf16"][slo_name]["slo_ms"]
        ok = g[g["itl_p50_ms"] <= slo]
        if ok.empty:
            continue
        r = ok.loc[ok["output_tok_s"].idxmax()]
        best[m] = {"precision": r["precision"], "batch": int(r["batch"]),
                   "replicas": int(r["replicas"]), "sharing": r["sharing"],
                   "output_tok_s": float(r["output_tok_s"]), "itl_p50_ms": float(r["itl_p50_ms"]),
                   "slo_ms": slo}
    return best


if __name__ == "__main__":
    best = select()
    (C.RESULTS / "best_setup.json").write_text(json.dumps(best, indent=2))
    for m, b in best.items():
        print(f"{m:12s} -> {b['precision']} B={b['batch']} R={b['replicas']} {b['sharing']} "
              f"({b['output_tok_s']:.0f} tok/s, ITL {b['itl_p50_ms']:.1f} ms <= {b['slo_ms']:.1f})")
    print("-> results/best_setup.json")
