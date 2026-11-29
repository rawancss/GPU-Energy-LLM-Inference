"""
E2 figures and tables.
    Table 6   replication results (main table, Paper 2 Table IV style)
    Table 7   maximum replicas that fit, per model x precision (MPS)
    Figure 12 throughput and tok/J vs number of replicas (MPS vs time-slicing)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import (MODEL_LABEL, MODEL_ORDER, PREC_COLOR, PREC_LABEL,  # noqa: E402
                            PREC_ORDER, plt, save_fig, save_table)

KEYS = ["model", "precision", "batch", "replicas", "sharing"]


def main():
    df = load_runs("e2")
    if df.empty:
        print("E2: no results")
        return
    s = summarize(df, KEYS)
    models = [m for m in MODEL_ORDER if m in set(s["model"])]

    # ---------------- Table 6 ----------------
    rows = []
    for m in models:
        g = s[s.model == m]
        base = g[(g.precision == "bf16") & (g.batch == C.MAX_BATCH) & (g.replicas == 1)]
        T0 = base["output_tok_s"].iloc[0] if len(base) else float("nan")
        g = g.assign(_p=g.precision.map(PREC_ORDER.index)).sort_values(
            ["_p", "batch", "replicas", "sharing"], ascending=[True, False, True, True])
        for _, r in g.iterrows():
            rows.append({
                "Model": MODEL_LABEL[m], "Precision": PREC_LABEL[r.precision],
                "Batch": "MAX" if r.batch == C.MAX_BATCH else f"Bopt={int(r.batch)}",
                "Replicas": int(r.replicas),
                "Sharing": "-" if r.replicas == 1 else ("MPS" if r.sharing == "mps" else "Time-slice"),
                "Throughput (tok/s)": r.output_tok_s,
                "Gain vs BF16 MAX (%)": 100 * (r.output_tok_s / T0 - 1),
                "TTFT P50/P99 (ms)": f"{r.ttft_p50_ms:.0f} / {r.ttft_p99_ms:.0f}",
                "ITL P50/P99 (ms)": f"{r.itl_p50_ms:.1f} / {r.itl_p99_ms:.1f}",
                "E2E P50 (s)": r.e2e_p50_s,
                "KV used (%)": r.get("kv_usage_max_pct", float("nan")),
                "Avg power (W)": r.avg_power_W,
                "tok/J": r.tok_per_J,
            })
    save_table(pd.DataFrame(rows), "table6_replication",
               "Replication results (E2): median of repeats. Gain is relative to one BF16 "
               "replica at MAX batch.")

    # ---------------- Table 7 ----------------
    f = C.RESULTS / "e2_max_replicas.json"
    if f.exists():
        maxr = json.loads(f.read_text())
        rows = []
        for m in models:
            row = {"Model": MODEL_LABEL[m]}
            for p in PREC_ORDER:
                v = maxr.get(m, {}).get(p, {})
                row[PREC_LABEL[p]] = max((d.get("mps", 1) for d in v.values()), default="-")
            rows.append(row)
        save_table(pd.DataFrame(rows), "table7_max_replicas",
                   f"Maximum replicas that fit in {C.GPU['mem_gb']} GB at Bopt (MPS).")

    # ---------------- Figure 12 ----------------
    fig, axes = plt.subplots(2, len(models), figsize=(3.3 * len(models), 5.6), squeeze=False,
                             sharex="col")
    for j, m in enumerate(models):
        g = s[(s.model == m) & (s.batch != C.MAX_BATCH)]
        base = s[(s.model == m) & (s.precision == "bf16") & (s.batch == C.MAX_BATCH)]
        for p in PREC_ORDER:
            for mode, ls in [("mps", "-"), ("timeslice", "--")]:
                c = g[(g.precision == p) & ((g.sharing == mode) | (g.replicas == 1))]
                # use the most common Bopt (relaxed) for the line
                if c.empty:
                    continue
                b = c.groupby("batch")["replicas"].max().idxmax()
                c = c[c.batch == b].sort_values("replicas")
                lab = f"{PREC_LABEL[p]} {'MPS' if mode == 'mps' else 'time-slice'}"
                axes[0][j].plot(c.replicas, c.output_tok_s / 1e3, ls=ls, marker="o", ms=3.5,
                                color=PREC_COLOR[p], label=lab)
                axes[1][j].plot(c.replicas, c.tok_per_J, ls=ls, marker="o", ms=3.5,
                                color=PREC_COLOR[p])
        if len(base):
            axes[0][j].axhline(base.output_tok_s.iloc[0] / 1e3, color="black", lw=1, ls=":")
            axes[1][j].axhline(base.tok_per_J.iloc[0], color="black", lw=1, ls=":")
        axes[0][j].set_title(MODEL_LABEL[m])
        axes[1][j].set_xlabel("Replicas on one GPU")
    axes[0][0].set_ylabel("Output throughput (k tok/s)")
    axes[1][0].set_ylabel("Energy efficiency (tok/J)")
    from matplotlib.ticker import MaxNLocator
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Replication at Bopt vs one large batch "
                 "(dotted = BF16, 1 replica, MAX batch)", y=1.01)
    save_fig(fig, "fig12_replicas_throughput_energy")


if __name__ == "__main__":
    main()
