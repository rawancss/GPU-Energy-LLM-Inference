"""
E1b - apply the Batching Configuration Advisor to the E1 results (no GPU needed).

    python experiments/e1_bca.py                 # writes results/bopt.json
    python experiments/e1_bca.py --criterion absolute

results/bopt.json is read by E2 (replication) to cap each replica's batch size.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from analysis.bca import compute_all  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterion", choices=["absolute", "marginal"], default="absolute")
    a = ap.parse_args()
    df = load_runs("e1")
    if df.empty:
        sys.exit("No E1 results found in results/e1/")
    s = summarize(df, ["model", "precision", "batch"])
    res = compute_all(s, a.criterion)
    (C.RESULTS / "bopt.json").write_text(json.dumps(res, indent=2))
    for m, d in res.items():
        for p, v in d.items():
            print(f"{m:12s} {p:7s} Bopt strict={v['strict']['bopt']:4d} "
                  f"({v['strict']['thr_pct_of_max']:.0f}% of max)  "
                  f"relaxed={v['relaxed']['bopt']:4d} ({v['relaxed']['thr_pct_of_max']:.0f}%)")
    print("-> results/bopt.json")


if __name__ == "__main__":
    main()
