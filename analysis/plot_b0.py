"""
B0 baseline (OPT-1.3B, FP16): validation against Recasens et al. + the energy that they did
not measure.

    Table B0-1  per batch size: throughput, % of max, KV-cache use, ITL, power, J/token, tok/J
    Table B0-2  this setup vs the paper: Bopt, % of max throughput at Bopt, KV use at Bopt
    Figure B0   (a) throughput (% of max) and KV-cache use vs batch, paper point marked
                (b) energy per token and mean power vs batch
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.bca import bopt_for  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import plt, save_fig, save_table  # noqa: E402

PAPER = C.PAPER2_OPT13


def main():
    df = load_runs("b0")
    if df.empty:
        print("B0: no results")
        return
    s = summarize(df, ["model", "precision", "batch"]).sort_values("batch").reset_index(drop=True)
    tmax = s["output_tok_s"].max()
    s["thr_pct_of_max"] = 100 * s["output_tok_s"] / tmax

    # ---------------- Table B0-1 ----------------
    t1 = pd.DataFrame({
        "Batch": s["batch"].astype(int),
        "Throughput (tok/s)": s["output_tok_s"],
        "% of max throughput": s["thr_pct_of_max"],
        "KV cache used, max (%)": s.get("kv_usage_max_pct", np.nan),
        "ITL P50 (ms)": s["itl_p50_ms"],
        "Mean power (W)": s["avg_power_W"],
        "Energy (mJ/token)": s["mJ_per_tok"],
        "tok/J": s["tok_per_J"],
        "Repeats": s["n_reps"],
    })
    save_table(t1, "tableB0_1_baseline_opt",
               "B0 baseline: OPT-1.3B, FP16, ShareGPT, one replica, default clock, 350 W "
               "(median of repeats).")

    # ---------------- Table B0-2: comparison with the paper ----------------
    rows = []
    for name, factor in C.SLO_FACTORS.items():
        b = bopt_for(s, factor)
        at = s[s["batch"] == b["bopt"]].iloc[0]
        rows.append({"SLO": name, "Bopt (this setup)": b["bopt"], "Bopt (paper)": PAPER["bopt"],
                     "% of max at Bopt (this setup)": b["thr_pct_of_max"],
                     "% of max at Bopt (paper)": PAPER["thr_pct_of_max_at_bopt"],
                     "KV used at Bopt (this setup, %)": at.get("kv_usage_max_pct", np.nan),
                     "KV used at Bopt (paper, %)": PAPER["kv_usage_pct_at_bopt"],
                     "Energy at Bopt (mJ/token)": at["mJ_per_tok"]})
    if (s["batch"] == PAPER["bopt"]).any():
        at = s[s["batch"] == PAPER["bopt"]].iloc[0]
        rows.append({"SLO": f"same batch as paper (B = {PAPER['bopt']})",
                     "Bopt (this setup)": PAPER["bopt"], "Bopt (paper)": PAPER["bopt"],
                     "% of max at Bopt (this setup)": at["thr_pct_of_max"],
                     "% of max at Bopt (paper)": PAPER["thr_pct_of_max_at_bopt"],
                     "KV used at Bopt (this setup, %)": at.get("kv_usage_max_pct", np.nan),
                     "KV used at Bopt (paper, %)": PAPER["kv_usage_pct_at_bopt"],
                     "Energy at Bopt (mJ/token)": at["mJ_per_tok"]})
    save_table(pd.DataFrame(rows), "tableB0_2_validation_vs_paper",
               "Validation against Recasens et al. (OPT-1.3B, FP16). Absolute throughput is "
               "not expected to match (different GPU); the shape of the curve is.")

    # ---------------- Figure B0 ----------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    a1.plot(s["batch"], s["thr_pct_of_max"], "o-", color="#2ca02c", label="throughput (% of max)")
    if "kv_usage_max_pct" in s:
        a1.plot(s["batch"], s["kv_usage_max_pct"], "s--", color="#7f7f7f", ms=4,
                label="KV cache used (%)")
    a1.scatter([PAPER["bopt"]], [PAPER["thr_pct_of_max_at_bopt"]], marker="*", s=180,
               color="black", zorder=5, label="paper: throughput at B=96")
    a1.scatter([PAPER["bopt"]], [PAPER["kv_usage_pct_at_bopt"]], marker="*", s=180,
               facecolor="white", edgecolor="black", zorder=5, label="paper: KV used at B=96")
    a1.set_xscale("log", base=2)
    a1.set_ylim(0, 105)
    a1.set_xlabel("Max batch size (--max-num-seqs)")
    a1.set_ylabel("%")
    a1.set_title("(a) Validation vs Recasens et al.", fontsize=10)
    a1.legend(fontsize=7.5, loc="center right")

    a2.plot(s["batch"], s["mJ_per_tok"], "o-", color="#d62728", label="energy per token")
    a2.set_xscale("log", base=2)
    a2.set_yscale("log")
    a2.set_xlabel("Max batch size (--max-num-seqs)")
    a2.set_ylabel("Energy per token (mJ)")
    ax2 = a2.twinx()
    ax2.plot(s["batch"], s["avg_power_W"], "s--", color="#7f7f7f", ms=4, label="mean power")
    ax2.set_ylabel("Mean GPU power (W)")
    ax2.grid(False)
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")
    a2.set_title("(b) New: energy of the same curve", fontsize=10)
    fig.suptitle(f"B0 baseline - OPT-1.3B FP16 on {C.GPU['name']} (median of repeats)",
                 fontsize=11, y=1.03)
    fig.tight_layout()
    save_fig(fig, "figB0_baseline_opt")


if __name__ == "__main__":
    main()
