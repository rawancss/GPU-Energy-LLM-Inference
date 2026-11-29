"""
Figure 15 - energy side of E1: efficiency (tok/J), energy per token and GPU power vs batch,
for every precision. Table 18 - the same numbers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import (MODEL_LABEL, PREC_COLOR, PREC_LABEL, PREC_MARKER,  # noqa: E402
                            PREC_ORDER, plt, save_fig, save_table)


def main(model=C.MAIN_MODEL):
    d = load_runs("e1")
    if d.empty:
        print("E1: no results")
        return
    s = summarize(d[d.model == model], ["precision", "batch"])
    precs = [p for p in PREC_ORDER if p in set(s.precision)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for p in precs:
        c = s[s.precision == p].sort_values("batch")
        kw = dict(color=PREC_COLOR[p], marker=PREC_MARKER[p], ms=4, label=PREC_LABEL[p])
        axes[0].plot(c.batch, c.tok_per_J, **kw)
        axes[1].plot(c.batch, c.mJ_per_tok, **kw)
        axes[2].plot(c.batch, c.avg_power_W, **kw)
        axes[2].plot(c.batch, c.peak_power_W, color=PREC_COLOR[p], ls=":", lw=1)
    axes[2].axhline(C.DEFAULT_POWER_CAP, color="black", ls="--", lw=0.8)
    axes[2].text(1, C.DEFAULT_POWER_CAP + 5, f"power cap {C.DEFAULT_POWER_CAP} W", fontsize=8)
    axes[0].set_ylabel("Energy efficiency (tok/J), higher = better")
    axes[1].set_ylabel("Energy per output token (mJ), lower = better")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("GPU power (W): solid = mean, dotted = P99")
    axes[2].set_ylim(0, C.GPU["tdp_w"] * 1.12)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Batch size")
    axes[0].legend(frameon=False)
    fig.suptitle(f"{MODEL_LABEL[model]}: energy in E1 (default clock, 1 replica)", y=1.02)
    save_fig(fig, f"fig15_e1_energy_{model}")

    cols = ["precision", "batch", "avg_batch_per_replica", "tok_per_J", "mJ_per_tok",
            "mJ_per_tok_dyn", "avg_power_W", "peak_power_W", "sm_clock_MHz", "pct_power_capped",
            "pct_thermal"]
    t = s[[c for c in cols if c in s]].copy()
    t["precision"] = t.precision.map(PREC_LABEL)
    t = t.sort_values(["precision", "batch"])
    save_table(t.rename(columns={"precision": "Precision", "batch": "Batch",
                                 "tok_per_J": "tok/J", "mJ_per_tok": "Energy (mJ/tok)",
                                 "mJ_per_tok_dyn": "Dynamic energy (mJ/tok)",
                                 "avg_power_W": "Avg power (W)", "peak_power_W": "P99 power (W)",
                                 "sm_clock_MHz": "SM clock (MHz)",
                                 "avg_batch_per_replica": "Effective batch",
                                 "pct_power_capped": "Power-capped samples (%)",
                                 "pct_thermal": "Thermal-limited samples (%)"}),
               "table18_e1_energy", f"Energy results of E1, {MODEL_LABEL[model]}. Effective "
               f"batch = mean number of running requests in the measured window (the last "
               f"wave of requests drains); capped/thermal = share of power samples in which the "
               f"driver lowered the clock because of the power limit / temperature.")


if __name__ == "__main__":
    main()
