"""
E4 table: accuracy of FP8 vs BF16 (Table 10) + Figure 13 (accuracy change bars).
Reads lm-evaluation-harness JSON files under results/e4/<model>_<precision>/.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.style import (MODEL_LABEL, MODEL_ORDER, PREC_COLOR, PREC_LABEL,  # noqa: E402
                            PREC_ORDER, plt, save_fig, save_table)

METRICS = {  # column -> (task, list of metric keys to try)
    "GSM8K (%)": ("gsm8k", ["exact_match,strict-match", "exact_match,flexible-extract"]),
    "MMLU (%)": ("mmlu", ["acc,none"]),
    "WikiText-2 PPL": ("wikitext", ["word_perplexity,none"]),
}


def read_scores(folder: Path) -> dict:
    res = {}
    for f in folder.rglob("results*.json"):
        res.update(json.loads(f.read_text()).get("results", {}))
    out = {}
    for col, (task, keys) in METRICS.items():
        v = next((res[task][k] for k in keys if task in res and k in res[task]), np.nan)
        out[col] = v * 100 if "%" in col and v == v else v
    return out


def main():
    base = C.RESULTS / "e4"
    if not base.exists():
        print("E4: no results")
        return
    rows = []
    for m in MODEL_ORDER:
        ref = None
        for p in PREC_ORDER:
            d = base / f"{m}_{p}"
            if not d.exists():
                continue
            sc = read_scores(d)
            if p == "bf16":
                ref = sc
            row = {"Model": MODEL_LABEL[m], "Precision": PREC_LABEL[p], **sc}
            for col in ["GSM8K (%)", "MMLU (%)"]:
                row[f"Delta {col.split()[0]} (pts)"] = sc[col] - ref[col] if ref else np.nan
            row["Delta PPL (%)"] = 100 * (sc["WikiText-2 PPL"] / ref["WikiText-2 PPL"] - 1) \
                if ref else np.nan
            rows.append(row)
    if not rows:
        print("E4: no results")
        return
    t = pd.DataFrame(rows)
    save_table(t, "table10_accuracy",
               "Accuracy of FP8 vs BF16 (E4, lm-evaluation-harness, 5-shot GSM8K and MMLU).")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    fp8 = t[t.Precision != "BF16"]
    models = list(dict.fromkeys(fp8.Model))
    x = np.arange(len(models))
    for ax, col in zip(axes, ["Delta GSM8K (pts)", "Delta MMLU (pts)"]):
        levels = [p for p in ["fp8w", "fp8kv", "fp8wkv"] if PREC_LABEL[p] in set(fp8.Precision)]
        w = 0.8 / max(1, len(levels))
        for i, p in enumerate(levels):
            v = [fp8[(fp8.Model == mm) & (fp8.Precision == PREC_LABEL[p])][col].mean()
                 for mm in models]
            ax.bar(x + (i - (len(levels) - 1) / 2) * w, v, w, color=PREC_COLOR[p],
                   label=PREC_LABEL[p])
        ax.axhline(-1, color="black", ls="--", lw=0.8)
        ax.text(len(models) - 0.5, -1.1, "H6 limit (-1 pt)", fontsize=7, ha="right", va="top")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, models, rotation=15)
        ax.set_title(col.replace("Delta", "Change in").replace("(pts)", "vs BF16 (points)"))
    axes[0].legend(fontsize=8)
    save_fig(fig, "fig13_accuracy_change")


if __name__ == "__main__":
    main()
