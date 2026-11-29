"""
E6b - decode-only energy per token (differential method, see experiments/e6b_decode_energy.py).

    python analysis/plot_e6b.py
Outputs
    tables/table21_decode_energy.csv/.tex   decode-only mJ/token, tok/J, ms/token, power,
                                            and how much of a full episode the prefill took
    figures/fig16_decode_energy.pdf/.png    decode-only mJ/token by batch and precision
load_e6b() is also used by plot_e6.py for Table 20 (energy per byte removed).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.style import PREC_COLOR, PREC_LABEL, PREC_ORDER, plt, save_fig, save_table  # noqa: E402

KEYS = ["model", "precision", "batch", "sm_clock"]
COLS = ["mJ_per_tok_decode", "tok_per_J_decode", "tau_decode_ms", "power_decode_W",
        "mJ_per_tok_gross", "prefill_share_pct"]


def load_e6b(summary: bool = True) -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted((C.RESULTS / "e6b").glob("*/result.json"))]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["sm_clock"] = df["sm_clock"].astype(object).where(df["sm_clock"].notna(), "default")
    if not summary:
        return df
    g = df.groupby(KEYS, sort=False)[COLS]
    med = g.median()
    iqr = (g.quantile(0.75) - g.quantile(0.25)).add_suffix("_iqr")
    out = med.join(iqr).reset_index()
    out["n_reps"] = g.size().values
    return out


def main():
    s = load_e6b()
    if s.empty:
        raise FileNotFoundError("no results/e6b/*/result.json")
    order = {p: i for i, p in enumerate(PREC_ORDER)}
    s = s.sort_values(["model", "sm_clock", "batch", "precision"],
                      key=lambda c: c.map(order) if c.name == "precision" else c.astype(str)
                      if c.name == "sm_clock" else c)
    t = s[KEYS + ["mJ_per_tok_decode", "mJ_per_tok_decode_iqr", "tok_per_J_decode",
                  "tau_decode_ms", "power_decode_W", "prefill_share_pct", "n_reps"]].copy()
    # saving vs BF16 at the same batch and clock
    base = s[s.precision == "bf16"].set_index(["model", "batch", "sm_clock"])["mJ_per_tok_decode"]
    t["Saving vs BF16 (%)"] = [
        100 * (1 - r.mJ_per_tok_decode / base.get((r.model, r.batch, r.sm_clock), np.nan))
        for r in s.itertuples()]
    t["precision"] = t["precision"].map(PREC_LABEL)
    t = t.rename(columns={"mJ_per_tok_decode": "Decode mJ/token", "mJ_per_tok_decode_iqr": "IQR",
                          "tok_per_J_decode": "tok/J", "tau_decode_ms": "ms/token",
                          "power_decode_W": "Mean power (W)",
                          "prefill_share_pct": "Prefill share of episode (%)"})
    save_table(t, "table21_decode_energy",
               f"Decode-only energy per token, E(L,N) - E(L,1) over B(N-1) tokens "
               f"(L = {C.DECODE_IN_LEN}, N = {C.DECODE_OUT_LEN}; median of the repeats).")

    d = s[s.sm_clock == "default"]
    if d.empty:
        return
    for mk, g in d.groupby("model"):
        batches = sorted(g.batch.unique())
        precs = [p for p in PREC_ORDER if p in set(g.precision)]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        w = 0.8 / len(precs)
        for i, p in enumerate(precs):
            gp = g[g.precision == p].set_index("batch").reindex(batches)
            x = np.arange(len(batches)) + (i - (len(precs) - 1) / 2) * w
            ax.bar(x, gp["mJ_per_tok_decode"], w, yerr=gp["mJ_per_tok_decode_iqr"] / 2,
                   color=PREC_COLOR[p], label=PREC_LABEL[p], capsize=2)
        ax.set_xticks(np.arange(len(batches)), [f"B = {b}" for b in batches])
        ax.set_yscale("log")
        ax.set_ylabel("Decode-only energy (mJ/token)")
        ax.legend(fontsize=8, ncol=len(precs))
        ax.set_title(f"{mk}: decode-only energy per token (E6b)", fontsize=9)
        save_fig(fig, "fig16_decode_energy" + ("" if mk == C.MAIN_MODEL else f"_{mk}"))


if __name__ == "__main__":
    main()
