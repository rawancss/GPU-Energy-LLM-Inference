"""
The two summary exhibits of the thesis.
    Table 13  ablation: what each technique adds (throughput and tok/J, step by step)
    Figure 8  waterfall of tok/J from baseline to final setup
    Table 11  hypothesis verdicts with the key number for each (suggested verdict:
              CHECK IT YOURSELF before it goes into the thesis)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.parse import load_runs, summarize  # noqa: E402
from analysis.style import MODEL_LABEL, PREC_LABEL, plt, save_fig, save_table  # noqa: E402


def _load(name):
    f = C.RESULTS / name
    return json.loads(f.read_text()) if f.exists() else {}


def ablation(m, e2, e3, bopt, best, opt):
    def pick(p, b, R=1, mode=None):
        g = e2[(e2.model == m) & (e2.precision == p) & (e2.batch == b) & (e2.replicas == R)]
        if mode:
            g = g[g.sharing == mode]
        return g.iloc[0] if len(g) else None

    b = {p: bopt[m][p]["relaxed"]["bopt"] for p in bopt.get(m, {})}
    steps = [("Baseline: BF16, 1 replica, MAX batch", pick("bf16", C.MAX_BATCH)),
             ("+ BCA (Bopt)", pick("bf16", b.get("bf16"))),
             ("+ FP8 weights", pick("fp8w", b.get("fp8w"))),
             ("+ FP8 KV cache", pick("fp8wkv", b.get("fp8wkv")))]
    if m in best:
        bs = best[m]
        steps.append((f"+ Replication ({bs['replicas']} x {PREC_LABEL[bs['precision']]}, "
                      f"{bs['sharing'].upper()})",
                      pick(bs["precision"], bs["batch"], bs["replicas"], bs["sharing"])))
    if m in opt and "best" in opt[m]:
        clk = opt[m]["best"]["sm_clock"]
        g = e3[(e3.model == m) & (e3.setup == "best") & (e3.knob == "clock")
               & (e3.sm_clock.map(lambda v: "default" if v == "default" else str(int(float(v)))) == str(clk))]
        steps.append((f"+ SM clock lock ({clk} MHz)", g.iloc[0] if len(g) else None))
    slo = bopt[m]["bf16"]["relaxed"]["slo_ms"]
    rows, prev = [], None
    for i, (name, r) in enumerate(steps):
        if r is None:
            continue
        rows.append({"Step": i, "Configuration": name,
                     "Throughput (tok/s)": r.output_tok_s,
                     "Delta throughput (%)": np.nan if prev is None else
                     100 * (r.output_tok_s / prev.output_tok_s - 1),
                     "tok/J": r.tok_per_J,
                     "Delta tok/J (%)": np.nan if prev is None else
                     100 * (r.tok_per_J / prev.tok_per_J - 1),
                     "ITL P99 (ms)": r.itl_p99_ms,
                     "Meets SLO?": "yes" if r.itl_p50_ms <= slo else "no"})
        prev = r
    t = pd.DataFrame(rows)
    if len(t) > 1:
        first, last = t.iloc[0], t.iloc[-1]
        t.loc[len(t)] = {"Step": "", "Configuration": "Total gain, last step vs baseline",
                         "Throughput (tok/s)": np.nan,
                         "Delta throughput (%)": 100 * (last["Throughput (tok/s)"] /
                                                        first["Throughput (tok/s)"] - 1),
                         "tok/J": np.nan,
                         "Delta tok/J (%)": 100 * (last["tok/J"] / first["tok/J"] - 1),
                         "ITL P99 (ms)": np.nan, "Meets SLO?": ""}
    return t


def waterfall(t, m):
    steps = t[t.Step != ""]
    vals = steps["tok/J"].to_numpy()
    labels = [c.split("(")[0].strip().replace("Baseline: ", "Baseline\n") for c in
              steps.Configuration]
    fig, ax = plt.subplots(figsize=(1.25 * len(vals) + 1.5, 3.6))
    ax.bar(0, vals[0], color="#7f7f7f")
    ax.text(0, vals[0], f"{vals[0]:.2f}", ha="center", va="bottom", fontsize=8)
    for i in range(1, len(vals)):
        d = vals[i] - vals[i - 1]
        ax.bar(i, d, bottom=vals[i - 1], color="#2ca02c" if d >= 0 else "#d62728")
        ax.text(i, max(vals[i], vals[i - 1]), f"{100 * d / vals[i - 1]:+.0f}%", ha="center",
                va="bottom", fontsize=8)
    ax.bar(len(vals), vals[-1], color="#ff7f0e")
    ax.text(len(vals), vals[-1], f"{vals[-1]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(vals) + 1), labels + ["Final"], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("Energy efficiency (tok/J)")
    ax.set_title(f"{MODEL_LABEL[m]}: tok/J gained by each technique "
                 f"({vals[-1] / vals[0]:.1f}x overall)")
    save_fig(fig, f"fig8_waterfall_{m}")


def hypotheses(e1, e2, e3, bopt, best, opt, maxr):
    m = C.MAIN_MODEL
    rows = []

    def add(h, text, ev, verdict, key):
        rows.append({"ID": h, "Hypothesis": text, "Evidence": ev,
                     "Suggested verdict": verdict, "Key number": key})

    try:
        s = summarize(e1, ["model", "precision", "batch"])
        mx = s[(s.model == m) & (s.batch == s.batch.max())].set_index("precision")
        r = mx.loc["fp8wkv", "output_tok_s"] / mx.loc["bf16", "output_tok_s"]
        add("H1", "FP8 KV lifts the plateau", "Table 5, Fig. 1, Table 12",
            "Accepted" if r > 1.1 else "Rejected",
            f"plateau x{r:.2f}; Bopt {bopt[m]['bf16']['relaxed']['bopt']} -> "
            f"{bopt[m]['fp8wkv']['relaxed']['bopt']}")
    except Exception as e:
        add("H1", "FP8 KV lifts the plateau", "Table 5", "n/a", str(e)[:40])
    try:
        big = [k for k in ["llama3.1-8b", "qwen3-14b"] if k in maxr]
        txt = "; ".join(f"{MODEL_LABEL[k]} {max(v.get('mps', 1) for v in maxr[k]['bf16'].values())}"
                        f" -> {max(v.get('mps', 1) for v in maxr[k]['fp8wkv'].values())}"
                        for k in big)
        gain = any(max(v.get('mps', 1) for v in maxr[k]['fp8wkv'].values()) >
                   max(v.get('mps', 1) for v in maxr[k]['bf16'].values()) for k in big)
        add("H2", "FP8 enables replication of 8B/14B", "Table 7",
            "Accepted" if gain else "Rejected", "max replicas BF16 -> FP8: " + txt)
    except Exception as e:
        add("H2", "FP8 enables replication of 8B/14B", "Table 7", "n/a", str(e)[:40])
    try:
        b0 = e2[(e2.model == m) & (e2.precision == "bf16") & (e2.batch == C.MAX_BATCH)
                & (e2.replicas == 1)].iloc[0]
        g = (best[m]["output_tok_s"] / b0.output_tok_s - 1) * 100
        add("H3", "FP8 + replication beats BF16 MAX", "Table 6",
            "Accepted" if g > 0 else "Rejected", f"throughput {g:+.1f} % at relaxed SLO")
        bs = best[m]
        rb = e2[(e2.model == m) & (e2.precision == bs["precision"]) & (e2.batch == bs["batch"])
                & (e2.replicas == bs["replicas"]) & (e2.sharing == bs["sharing"])].iloc[0]
        add("H4", "Replication raises W but improves tok/J", "Tables 6 and 8",
            "Accepted" if rb.avg_power_W > b0.avg_power_W and rb.tok_per_J > b0.tok_per_J
            else "Partly",
            f"power {b0.avg_power_W:.0f} -> {rb.avg_power_W:.0f} W; tok/J "
            f"{b0.tok_per_J:.2f} -> {rb.tok_per_J:.2f}")
    except Exception as e:
        add("H3/H4", "replication", "Table 6", "n/a", str(e)[:40])
    try:
        sv = opt[m]["best"]["saving_pct"]
        caps = summarize(e3, ["model", "setup", "knob", "sm_clock", "power_cap"])
        caps = caps[(caps.model == m) & (caps.knob == "cap")]
        bind = (caps.peak_power_W >= 0.97 * caps.power_cap.astype(float)).any()
        add("H5", "Clock locking beats power capping on PCIe", "Tables 8 and 9, Fig. 3",
            "Accepted" if sv > 5 else "Partly",
            f"{sv:.0f} % energy saved at {opt[m]['best']['sm_clock']} MHz; cap binds: "
            f"{'yes' if bind else 'no'}")
    except Exception as e:
        add("H5", "clock vs cap", "Tables 8-9", "n/a", str(e)[:40])
    f = C.TABLES / "table10_accuracy.csv"
    if f.exists():
        a = pd.read_csv(f)
        worst = a[["Delta GSM8K (pts)", "Delta MMLU (pts)"]].min().min()
        add("H6", "FP8 accuracy loss <= 1 point", "Table 10",
            "Accepted" if worst >= -1 else "Rejected", f"worst change {worst:+.2f} pts")
    save_table(pd.DataFrame(rows), "table11_hypotheses",
               "Hypothesis verdicts. Suggested verdicts are automatic - review each one.")


def main():
    e1, e2r, e3r = load_runs("e1"), load_runs("e2"), load_runs("e3")
    bopt, best, opt, maxr = (_load("bopt.json"), _load("best_setup.json"),
                             _load("e3_optimal_clock.json"), _load("e2_max_replicas.json"))
    if e2r.empty or not bopt:
        print("ablation: needs E1 (bopt.json) and E2 results")
        return
    e2 = summarize(e2r, ["model", "precision", "batch", "replicas", "sharing"])
    e3 = summarize(e3r, ["model", "setup", "knob", "sm_clock", "power_cap"]) \
        if not e3r.empty else pd.DataFrame(columns=["model", "setup", "knob", "sm_clock"])
    for m in [C.MAIN_MODEL, "llama3.1-8b"]:
        if m not in bopt:
            continue
        t = ablation(m, e2, e3, bopt, best, opt)
        save_table(t, f"table13_ablation_{m}",
                   f"Ablation for {MODEL_LABEL[m]}: what each technique adds. Steps 0-4 at "
                   "the default clock (E2); the clock step from E3.")
        if len(t) > 2:
            waterfall(t, m)
    hypotheses(e1, e2, e3r, bopt, best, opt, maxr)


if __name__ == "__main__":
    main()
