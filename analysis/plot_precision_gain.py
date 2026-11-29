"""
Figure 14 - FP8 vs BF16 at every batch size (E1): how big is the difference, step by step.
    (a) throughput bars per batch size, BF16 next to each FP8 level, % gain written on top
    (b) % change vs BF16 for throughput, ITL and tok/J along the batch sizes
    Table 17 - the same numbers
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import (MODEL_LABEL, PREC_COLOR, PREC_LABEL, PREC_ORDER,  # noqa: E402
                            plt, save_fig, save_table)


def main(model=C.MAIN_MODEL):
    d = load_runs("e1")
    if d.empty:
        print("E1: no results")
        return
    s = summarize(d[d.model == model], ["precision", "batch"])
    base = s[s.precision == "bf16"].set_index("batch")
    precs = [p for p in PREC_ORDER if p in set(s.precision)]
    fp8 = [p for p in precs if p != "bf16"]
    batches = sorted(base.index)
    x = np.arange(len(batches))

    rows = []
    for p in fp8:
        g = s[s.precision == p].set_index("batch")
        for b in batches:
            if b not in g.index:
                continue
            rows.append({"Precision": PREC_LABEL[p], "Batch": b,
                         "BF16 (tok/s)": base.loc[b, "output_tok_s"],
                         f"FP8 (tok/s)": g.loc[b, "output_tok_s"],
                         "Throughput gain (%)": 100 * (g.loc[b, "output_tok_s"] /
                                                       base.loc[b, "output_tok_s"] - 1),
                         "ITL change (%)": 100 * (g.loc[b, "itl_p50_ms"] /
                                                  base.loc[b, "itl_p50_ms"] - 1),
                         "tok/J gain (%)": 100 * (g.loc[b, "tok_per_J"] /
                                                  base.loc[b, "tok_per_J"] - 1)})
    t = pd.DataFrame(rows)
    save_table(t, "table17_fp8_vs_bf16_per_batch",
               f"FP8 vs BF16 at every batch size, {MODEL_LABEL[model]} (E1, median of repeats).")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.25, 1]})
    w = 0.8 / len(precs)
    for i, p in enumerate(precs):
        g = s[s.precision == p].set_index("batch").reindex(batches)
        xs = x + (i - (len(precs) - 1) / 2) * w
        ax1.bar(xs, g.output_tok_s / 1e3, w, color=PREC_COLOR[p], label=PREC_LABEL[p])
        if p != "bf16":
            for xi, b in zip(xs, batches):
                v = g.loc[b, "output_tok_s"]
                if np.isfinite(v):
                    gain = 100 * (v / base.loc[b, "output_tok_s"] - 1)
                    ax1.text(xi, v / 1e3 * 1.06, f"{gain:+.0f}%", ha="center", va="bottom",
                             fontsize=7.5, color=PREC_COLOR[p], fontweight="bold",
                             rotation=90 if len(fp8) > 1 else 0)
    ax1.set_yscale("log")
    ax1.set_ylim(0.1, s.output_tok_s.max() / 1e3 * 3)
    ax1.set_ylabel("Output throughput (k tok/s, log scale)")
    ax1.legend(loc="upper left", frameon=False)
    ax1.set_title(f"{MODEL_LABEL[model]}: FP8 vs BF16 at every batch size "
                  "(label = throughput gain over BF16)")

    styles = {"Throughput gain (%)": ("-", "o"), "tok/J gain (%)": ("--", "s"),
              "ITL change (%)": (":", "^")}
    for p in fp8:
        tt = t[t.Precision == PREC_LABEL[p]].set_index("Batch").reindex(batches)
        for col, (ls, mk) in styles.items():
            ax2.plot(x, tt[col], ls=ls, marker=mk, ms=4, color=PREC_COLOR[p],
                     label=f"{PREC_LABEL[p]}: {col.replace(' (%)', '')}")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("Change vs BF16 (%)")
    ax2.set_xticks(x, [str(b) for b in batches])
    ax2.set_xlabel("Batch size (--max-num-seqs)")
    ax2.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax2.set_title("Above 0 = better for throughput and tok/J;  below 0 = faster for ITL",
                  fontsize=9, color="#555555")
    save_fig(fig, f"fig14_fp8_vs_bf16_per_batch_{model}")
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
