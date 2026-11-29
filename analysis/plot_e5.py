"""
E5 figure: latency under realistic (Poisson) load.
    Figure 5  P99 TTFT and P99 ITL vs request rate, baseline vs best setup
    Table 16  the same numbers + achieved throughput
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import MODEL_LABEL, MODEL_ORDER, plt, save_fig, save_table  # noqa: E402

SETUP_STYLE = {"baseline": ("#7f7f7f", "--"), "best": ("#ff7f0e", "-")}


def main():
    df = load_runs("e5")
    if df.empty:
        print("E5: no results")
        return
    df["rate"] = df["rate"].astype(str)
    s = summarize(df, ["model", "setup", "rate"])
    order = [str(r) for r in C.REQUEST_RATES]
    s["_x"] = s["rate"].map(order.index)
    models = [m for m in MODEL_ORDER if m in set(s.model)]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for m, marker in zip(models, "osD^"):
        for setup, (col, ls) in SETUP_STYLE.items():
            c = s[(s.model == m) & (s.setup == setup)].sort_values("_x")
            if c.empty:
                continue
            lab = f"{MODEL_LABEL[m]} {setup}"
            axes[0].plot(c._x, c.ttft_p99_ms, ls=ls, marker=marker, color=col, ms=4, label=lab)
            axes[1].plot(c._x, c.itl_p99_ms, ls=ls, marker=marker, color=col, ms=4, label=lab)
    for ax, t in zip(axes, ["P99 time to first token (ms)", "P99 inter-token latency (ms)"]):
        ax.set_xticks(range(len(order)), [r if r != "inf" else "all at once" for r in order])
        ax.set_xlabel("Request rate (req/s, Poisson)")
        ax.set_ylabel(t)
        ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle("Latency under load: baseline (dashed) vs best setup (solid)", y=1.02)
    save_fig(fig, "fig5_latency_vs_rate")

    rows = [{"Model": MODEL_LABEL[r.model], "Setup": r.setup, "Rate (req/s)": r.rate,
             "Achieved (req/s)": r.req_s, "Output (tok/s)": r.output_tok_s,
             "TTFT P99 (ms)": r.ttft_p99_ms, "ITL P99 (ms)": r.itl_p99_ms, "tok/J": r.tok_per_J}
            for r in s.sort_values(["model", "setup", "_x"]).itertuples()]
    save_table(pd.DataFrame(rows), "table16_latency_under_load",
               "Latency and throughput under Poisson arrivals (E5).")


if __name__ == "__main__":
    main()
