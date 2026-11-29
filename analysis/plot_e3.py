"""
E3 figures and tables.
    Table 8   energy under SM clock locking (requested vs actual clock)
    Table 9   power cap: configured vs actual (does the cap ever bind?)
    Figure 3  Pareto frontier: throughput vs tok/J, clock points vs cap points
    Figure 4  power over time, baseline vs best setup, with the cap levels
Also writes results/e3_optimal_clock.json (energy-optimal clock with <= 5 % throughput loss).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import (MODEL_LABEL, MODEL_ORDER, PREC_LABEL, plt, save_fig,  # noqa: E402
                            save_table)

KEYS = ["model", "setup", "knob", "sm_clock", "power_cap"]
SETUP_COLOR = {"baseline": "#7f7f7f", "best": "#ff7f0e"}
MAX_LOSS_PCT = 5.0


def _clk_sort(v):
    return 10_000 if v == "default" else int(float(v))


def _clk(v):
    return "default" if v == "default" else str(int(float(v)))


def main():
    df = load_runs("e3")
    if df.empty:
        print("E3: no results")
        return
    s = summarize(df, KEYS)
    s["power_cap"] = s["power_cap"].astype(int)
    models = [m for m in MODEL_ORDER if m in set(s["model"])]
    optimal = {}

    # ---------------- Table 8 ----------------
    rows = []
    for m in models:
        for setup in ["baseline", "best"]:
            g = s[(s.model == m) & (s.setup == setup) & (s.knob == "clock")]
            if g.empty:
                continue
            g = g.assign(_k=g.sm_clock.map(_clk_sort)).sort_values("_k", ascending=False)
            ref = g[g.sm_clock == "default"].iloc[0]
            for _, r in g.iterrows():
                loss = 100 * (1 - r.output_tok_s / ref.output_tok_s)
                rows.append({
                    "Model": MODEL_LABEL[m], "Setup": setup,
                    "SM clock req / actual (MHz)": f"{_clk(r.sm_clock)} / {r.sm_clock_MHz:.0f}",
                    "Avg power (W)": r.avg_power_W, "Throughput (tok/s)": r.output_tok_s,
                    "Throughput loss (%)": loss, "Energy (mJ/tok)": r.mJ_per_tok,
                    "tok/J": r.tok_per_J,
                    "Energy saving (%)": 100 * (1 - r.mJ_per_tok / ref.mJ_per_tok),
                    "ITL P50 (ms)": r.itl_p50_ms,
                })
            ok = g[(1 - g.output_tok_s / ref.output_tok_s) * 100 <= MAX_LOSS_PCT]
            o = ok.loc[ok.tok_per_J.idxmax()]
            optimal.setdefault(m, {})[setup] = {
                "sm_clock": _clk(o.sm_clock), "tok_per_J": float(o.tok_per_J),
                "output_tok_s": float(o.output_tok_s),
                "saving_pct": float(100 * (1 - o.mJ_per_tok / ref.mJ_per_tok))}
    save_table(pd.DataFrame(rows), "table8_clock_locking",
               "Energy under SM clock locking (E3), power cap at default. Savings and "
               "losses are relative to the default (unlocked) clock of the same setup.")
    (C.RESULTS / "e3_optimal_clock.json").write_text(json.dumps(optimal, indent=2))

    # ---------------- Table 9 ----------------
    rows = []
    for m in models:
        for setup in ["baseline", "best"]:
            g = s[(s.model == m) & (s.setup == setup) & (s.sm_clock == "default")]
            for _, r in g.sort_values("power_cap", ascending=False).iterrows():
                rows.append({
                    "Model": MODEL_LABEL[m], "Setup": setup,
                    "Configured cap (W)": int(r.power_cap),
                    "Actual avg power (W)": r.avg_power_W,
                    "Actual peak power (W)": r.peak_power_W,
                    "Actual SM clock (MHz)": r.sm_clock_MHz,
                    "Cap reached?": "yes" if r.peak_power_W >= 0.97 * r.power_cap else "no",
                    "Power-capped samples (%)": r.get("pct_power_capped", float("nan")),
                    "Thermal-limited samples (%)": r.get("pct_thermal", float("nan")),
                    "Throughput (tok/s)": r.output_tok_s, "tok/J": r.tok_per_J,
                })
    save_table(pd.DataFrame(rows), "table9_power_cap",
               "Power cap: configured vs actual behaviour (E3). 'Cap reached' = P99 power "
               ">= 97 % of the cap; capped / thermal = share of samples in which the driver "
               "reported the power limit / temperature as the reason for lowering the clock.")

    # ---------------- Figure 3: Pareto ----------------
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        for setup in ["baseline", "best"]:
            col = SETUP_COLOR[setup]
            c = s[(s.model == m) & (s.setup == setup) & (s.knob == "clock")]
            c = c.assign(_k=c.sm_clock.map(_clk_sort)).sort_values("_k")
            if not c.empty:
                ax.plot(c.output_tok_s / 1e3, c.tok_per_J, "-o", color=col, ms=4,
                        label=f"{setup}: clock lock")
                for _, r in c.iterrows():
                    ax.annotate(_clk(r.sm_clock), (r.output_tok_s / 1e3, r.tok_per_J),
                                fontsize=6.5, xytext=(3, 3), textcoords="offset points")
            p = s[(s.model == m) & (s.setup == setup) & (s.knob == "cap")]
            if not p.empty:
                ax.scatter(p.output_tok_s / 1e3, p.tok_per_J, marker="x", s=45, color=col,
                           label=f"{setup}: power cap")
                for _, r in p.iterrows():
                    ax.annotate(f"{int(r.power_cap)} W", (r.output_tok_s / 1e3, r.tok_per_J),
                                fontsize=6.5, xytext=(3, -9), textcoords="offset points",
                                color=col)
        ax.set_title(MODEL_LABEL[m])
        ax.set_xlabel("Output throughput (k tok/s)")
    axes[0][0].set_ylabel("Energy efficiency (tok/J)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Clock locking vs power capping: up and to the right is better", y=1.03)
    save_fig(fig, "fig3_pareto_clock_vs_cap")

    # ---------------- Figure 4: power timeline ----------------
    m = C.MAIN_MODEL if C.MAIN_MODEL in models else models[0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for setup in ["baseline", "best"]:
        runs = df[(df.model == m) & (df.setup == setup) & (df.sm_clock == "default")
                  & (df.power_cap == C.DEFAULT_POWER_CAP) & (df.rep == 0)]
        if runs.empty:
            continue
        r = runs.iloc[0]
        pw = pd.read_csv(C.RESULTS / "e3" / r.run / "power.csv")
        pw = pw[(pw.t >= r.bench_start) & (pw.t <= r.bench_end)]
        lab = "baseline (BF16, 1 replica, MAX)" if setup == "baseline" else \
            f"best ({PREC_LABEL[r.precision]}, {int(r.replicas)} replicas, B={int(r.batch)})"
        ax.plot(pw.t - r.bench_start, pw.power_W, color=SETUP_COLOR[setup], lw=0.9, label=lab)
    for cap in C.POWER_CAPS:
        ax.axhline(cap, color="black", ls="--", lw=0.7)
        ax.text(1.01, cap, f"cap {cap} W", fontsize=7, va="center",
                transform=ax.get_yaxis_transform())
    ax.set_xlabel("Time since benchmark start (s)")
    ax.set_ylabel("GPU board power (W)")
    ax.set_ylim(0, C.GPU["tdp_w"] * 1.08)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"{MODEL_LABEL[m]}: power during decode vs the cap levels")
    save_fig(fig, "fig4_power_timeline")


if __name__ == "__main__":
    main()
