"""
E1 figures and tables.
    Figure 1  throughput vs batch size (one panel per model, line per precision,
              IQR band, Bopt marked, predicted knee from E0 dotted)
    Figure 2  throughput vs KV-cache usage (Paper 2, Fig. 3 style)
    Figure 11 marginal efficiency vs batch (how BCA finds the knee)
    Table 5   plateau and Bopt per model x precision
    Table 15  predicted (E0) vs measured knee
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.bca import compute_all, marginal_efficiency  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import (MODEL_LABEL, MODEL_ORDER, PREC_COLOR, PREC_LABEL,  # noqa: E402
                            PREC_MARKER, PREC_ORDER, plt, save_fig, save_table)


def main():
    df = load_runs("e1")
    if df.empty:
        print("E1: no results")
        return
    s = summarize(df, ["model", "precision", "batch"])
    bopt = compute_all(s)
    pred_f = C.RESULTS / "roofline_prediction.json"
    pred = json.loads(pred_f.read_text())["models"] if pred_f.exists() else {}
    models = [m for m in MODEL_ORDER if m in set(s["model"])]

    # ---------------- Figure 1 ----------------
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.4), squeeze=False)
    for ax, m in zip(axes[0], models):
        for p in PREC_ORDER:
            c = s[(s.model == m) & (s.precision == p)].sort_values("batch")
            if c.empty:
                continue
            y, e = c["output_tok_s"] / 1e3, c["output_tok_s_iqr"] / 2e3
            ax.plot(c["batch"], y, marker=PREC_MARKER[p], ms=4, color=PREC_COLOR[p],
                    label=PREC_LABEL[p])
            ax.fill_between(c["batch"], y - e, y + e, color=PREC_COLOR[p], alpha=0.15, lw=0)
            if m in bopt and p in bopt[m]:
                b = bopt[m][p]["relaxed"]["bopt"]
                yb = c.loc[c["batch"] == b, "output_tok_s"].iloc[0] / 1e3
                ax.scatter([b], [yb], s=110, facecolor="none", edgecolor=PREC_COLOR[p], lw=1.6,
                           zorder=5)
            if m in pred and p in pred[m]:
                ax.axvline(pred[m][p]["b_knee"], color=PREC_COLOR[p], ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_title(MODEL_LABEL[m])
        ax.set_xlabel("Max batch size (--max-num-seqs)")
    axes[0][0].set_ylabel("Output throughput (k tok/s)")
    axes[0][0].legend(title="circle = Bopt (relaxed)\ndotted = predicted knee", fontsize=8,
                      title_fontsize=7.5)
    fig.suptitle(f"Throughput plateau on {C.GPU['name']} (median of repeats, band = IQR)",
                 y=1.03)
    save_fig(fig, "fig1_throughput_vs_batch")

    # ---------------- Figure 2 ----------------
    if "kv_usage_max_pct" in s:
        fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.2),
                                 squeeze=False)
        for ax, m in zip(axes[0], models):
            for p in PREC_ORDER:
                c = s[(s.model == m) & (s.precision == p)].sort_values("batch")
                if c.empty:
                    continue
                ax.plot(c["kv_usage_max_pct"], c["output_tok_s"] / 1e3, marker=PREC_MARKER[p],
                        ms=4, color=PREC_COLOR[p], label=PREC_LABEL[p])
            ax.set_title(MODEL_LABEL[m])
            ax.set_xlabel("Peak KV-cache usage (%)")
            ax.set_xlim(0, 105)
        axes[0][0].set_ylabel("Output throughput (k tok/s)")
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Most of the KV cache buys little extra throughput", y=1.03)
        save_fig(fig, "fig2_throughput_vs_kv_usage")

    # ---------------- Figure 11: marginal efficiency ----------------
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.0), squeeze=False)
    for ax, m in zip(axes[0], models):
        for p in PREC_ORDER:
            c = s[(s.model == m) & (s.precision == p)]
            if c.empty:
                continue
            c = marginal_efficiency(c)
            ax.plot(c["batch"], c["eff"], marker=PREC_MARKER[p], ms=4, color=PREC_COLOR[p],
                    label=PREC_LABEL[p])
        ax.axhline(C.BCA_EPSILON, color="black", ls="--", lw=1)
        ax.text(1.1, C.BCA_EPSILON * 1.15, f"eps = {C.BCA_EPSILON}", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(MODEL_LABEL[m])
        ax.set_xlabel("Batch size")
    axes[0][0].set_ylabel("Gain per added request / T(1)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("BCA stops where the marginal gain falls below eps", y=1.03)
    save_fig(fig, "fig11_bca_marginal_efficiency")

    # ---------------- Table 5 ----------------
    rows = []
    for m in models:
        for p in PREC_ORDER:
            c = s[(s.model == m) & (s.precision == p)]
            if c.empty or m not in bopt or p not in bopt[m]:
                continue
            cmax = c[c["batch"] == c["batch"].max()].iloc[0]
            v = bopt[m][p]
            bs, br = v["strict"]["bopt"], v["relaxed"]["bopt"]
            cb = c[c["batch"] == br].iloc[0]
            weights_gb = C.weight_bytes(m, p, "memory") / 1e9
            rows.append({
                "Model": MODEL_LABEL[m], "Precision": PREC_LABEL[p],
                "MAX batch": int(cmax["batch"]),
                "Throughput at MAX (tok/s)": cmax["output_tok_s"],
                "Bopt strict / relaxed": f"{bs} / {br}",
                "Throughput at Bopt (% of MAX)": 100 * cb["output_tok_s"] / cmax["output_tok_s"],
                "KV used at Bopt (%)": cb.get("kv_usage_max_pct", np.nan),
                "ITL at Bopt vs MAX (%)": 100 * (cb["itl_p50_ms"] / cmax["itl_p50_ms"] - 1),
                "Memory freed (GB)": (1 - cb.get("kv_usage_max_pct", np.nan) / 100)
                * (C.GPU["mem_gb"] * C.GPU_MEM_TOTAL_FRACTION - weights_gb),
            })
    save_table(pd.DataFrame(rows), "table5_plateau_bopt",
               "Throughput plateau and BCA-optimal batch size (E1). Memory freed is an "
               "estimate: unused share of the KV-cache pool at Bopt.")

    # ---------------- Table 15: predicted vs measured knee ----------------
    if pred:
        rows = []
        for m in models:
            for p in PREC_ORDER:
                if m in pred and p in pred[m] and m in bopt and p in bopt[m]:
                    pk, mk = pred[m][p]["b_knee"], bopt[m][p]["relaxed"]["bopt"]
                    rows.append({"Model": MODEL_LABEL[m], "Precision": PREC_LABEL[p],
                                 "Predicted knee B (E0)": pk, "Measured Bopt (E1)": mk,
                                 "Measured / predicted": mk / pk})
        save_table(pd.DataFrame(rows), "table15_knee_predicted_vs_measured",
                   "Analytical knee (memory-traffic model) vs measured BCA knee.")


if __name__ == "__main__":
    main()
