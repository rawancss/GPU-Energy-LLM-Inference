"""
E0 - Analytical roofline and knee-point prediction (Phase 0.5, NO GPU needed).

Run on your laptop before renting:
    python experiments/e0_roofline_analytical.py            # uses numbers in config.py
    python experiments/e0_roofline_analytical.py --from-hub # reads each model's config.json
                                                             # (needs internet + huggingface_hub)
Outputs
    tables/table14_roofline_prediction.csv/.tex   predicted AI, ridge, knee per model x precision
    figures/fig9_roofline_analytical.pdf          H100 PCIe roofline with GEMM + attention points
    figures/fig10_predicted_throughput.pdf        modelled throughput vs batch (memory model)
    results/roofline_prediction.json              predicted knee, read later by plot_e1.py

Model (memory traffic per decode step, all prompts in the batch):
    W        = weight bytes read per decode step (config.weight_bytes: linear layers in the
               chosen precision + lm_head in BF16, which --quantization fp8 does not quantize)
    kv_tok   = 2 x layers x kv_heads x head_dim x bytes_per_kv
    t_mem(B) = (W + B x S x kv_tok) / BW
    t_cmp(B) = FLOPs(B) / peak_flops
    t(B)     = max(t_mem, t_cmp)            (roofline)
    T(B)     = B / t(B)                     tokens per second
    B_knee   = W / (S x kv_tok)             KV traffic equals weight traffic
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.style import (PREC_COLOR, PREC_LABEL, MODEL_LABEL,  # noqa: E402
                            plt, save_fig, save_table)

PREC_ORDER = C.MAIN_PRECISIONS          # BF16, FP8-W, FP8-KV, FP8-W+KV (no FP16 here)


def load_arch(from_hub: bool) -> dict:
    arch = {k: dict(v) for k, v in C.MODELS.items()}
    if not from_hub:
        return arch
    from huggingface_hub import hf_hub_download
    for k, m in arch.items():
        cfg = json.load(open(hf_hub_download(m["hf"], "config.json")))
        m["layers"] = cfg["num_hidden_layers"]
        m["q_heads"] = cfg["num_attention_heads"]
        m["kv_heads"] = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
        m["head_dim"] = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
        print(f"{k}: {m['layers']} layers, {m['q_heads']} q-heads, "
              f"{m['kv_heads']} kv-heads, head_dim {m['head_dim']}")
    return arch


def model_terms(m: dict, prec: str, S: float, mk: str) -> dict:
    p = C.PRECISIONS[prec]
    W = C.weight_bytes(mk, prec, "read")     # bytes read per step; lm_head stays BF16 in FP8-W
    kv_tok = 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * p["kv_bytes"]
    g = m["q_heads"] / m["kv_heads"]
    peak = C.GPU["peak_flops"][p["compute"]]
    ridge = peak / C.GPU["bw_bytes_s"]
    # FLOPs per decode step per sequence: GEMMs 2*params, attention 4*layers*q_heads*hd*S
    attn_flops_seq = 4 * m["layers"] * m["q_heads"] * m["head_dim"] * S
    return dict(W=W, kv_tok=kv_tok, g=g, peak=peak, ridge=ridge,
                gemm_flops_seq=2 * m["params"], attn_flops_seq=attn_flops_seq,
                ai_attn=2 * g / p["kv_bytes"],
                b_knee=W / (S * kv_tok),
                b_gemm_ridge=ridge * p["w_bytes"] / 2)


def throughput(t: dict, B: np.ndarray, S: float) -> np.ndarray:
    t_mem = (t["W"] + B * S * t["kv_tok"]) / C.GPU["bw_bytes_s"]
    t_cmp = B * (t["gemm_flops_seq"] + t["attn_flops_seq"]) / t["peak"]
    return B / np.maximum(t_mem, t_cmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-hub", action="store_true")
    ap.add_argument("--context", type=float, default=C.AVG_CONTEXT_TOKENS,
                    help="average context length S in tokens")
    args = ap.parse_args()
    S = args.context
    arch = load_arch(args.from_hub)

    rows, pred = [], {}
    for mk, m in arch.items():
        for prec in PREC_ORDER:
            t = model_terms(m, prec, S, mk)
            B = np.array([1, 32, 256], dtype=float)
            T = throughput(t, B, S)
            rows.append({
                "Model": MODEL_LABEL[mk], "Precision": PREC_LABEL[prec],
                "Weights read per step (GB)": t["W"] / 1e9,
                "KV per token (KB)": t["kv_tok"] / 1e3,
                "Ridge (FLOP/B)": t["ridge"],
                "AI GEMM @B=32": 2 * 32 / C.PRECISIONS[prec]["w_bytes"],
                "AI attention": t["ai_attn"],
                "GEMM compute-bound at B": t["b_gemm_ridge"],
                "Predicted knee B": t["b_knee"],
                "T(1) tok/s": T[0], "T(32) tok/s": T[1], "T(256) tok/s": T[2],
                "Plateau T(inf) tok/s": C.GPU["bw_bytes_s"] / (S * t["kv_tok"]),
            })
            pred.setdefault(mk, {})[prec] = {"b_knee": t["b_knee"],
                                             "ai_attn": t["ai_attn"],
                                             "ridge": t["ridge"]}
    df = pd.DataFrame(rows)
    save_table(df, "table14_roofline_prediction",
               f"Analytical roofline and knee prediction on {C.GPU['name']} "
               f"(S = {S:.0f} tokens). Upper bounds: CPU overhead and cache misses are ignored.")
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "roofline_prediction.json").write_text(json.dumps(
        {"context_tokens": S, "gpu": C.GPU, "models": pred}, indent=2))
    print(df[["Model", "Precision", "AI attention", "Predicted knee B",
              "Plateau T(inf) tok/s"]].round(1).to_string(index=False))

    # ---------------- Figure 9: roofline ----------------
    m = arch[C.MAIN_MODEL]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ai = np.logspace(-1, 4, 400)
    bw = C.GPU["bw_bytes_s"]
    for comp, ls in [("bf16", "-"), ("fp8", "--")]:
        peak = C.GPU["peak_flops"][comp]
        ax.plot(ai, np.minimum(ai * bw, peak) / 1e12, color="black", ls=ls, lw=1.2,
                label=f"{comp.upper()} roof ({peak / 1e12:.0f} TFLOPS)")
        ax.axvline(peak / bw, color="black", ls=":", lw=0.8)
        ax.text(peak / bw * 1.06, 0.13, f"ridge {peak / bw:.0f}", fontsize=8, rotation=90,
                ha="left", va="bottom")
    # sizes shrink so points that coincide show as concentric rings:
    #   GEMMs read the weights:  BF16 = FP8-KV,  FP8-W = FP8-W+KV
    #   attention reads the KV:  BF16 = FP8-W,   FP8-KV = FP8-W+KV
    size = {"bf16": 150, "fp8w": 90, "fp8kv": 60, "fp8wkv": 30}
    for prec in PREC_ORDER:
        t = model_terms(m, prec, S, C.MAIN_MODEL)
        wb = C.PRECISIONS[prec]["w_bytes"]
        for Bv, mk in [(1, "o"), (32, "s"), (256, "D")]:
            x = 2 * Bv / wb
            ax.scatter(x, min(x * bw, t["peak"]) / 1e12, color=PREC_COLOR[prec], marker=mk,
                       s=size[prec], edgecolor="white", lw=0.8, zorder=3)
        x = t["ai_attn"]
        ax.scatter(x, x * bw / 1e12, color=PREC_COLOR[prec], marker="*", s=size[prec] * 1.8,
                   edgecolor="black", lw=0.5, zorder=4)
    # say in words which points coincide
    ax.annotate("attention, BF16 KV\n(BF16 and FP8-W)", (4, 4 * bw / 1e12), xytext=(1.2, 40),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate("attention, FP8 KV\n(FP8-KV and FP8-W+KV)", (8, 8 * bw / 1e12), xytext=(10, 3),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.text(45, 12, "GEMMs coincide in pairs (same weight bytes):\nBF16 = FP8-KV, FP8-W = FP8-W+KV", fontsize=8,
            color="#555555", bbox=dict(fc="white", ec="none", pad=1), zorder=5)
    from matplotlib.lines import Line2D
    handles = ax.get_legend_handles_labels()[0][:2] + [
        Line2D([], [], color=PREC_COLOR[p], marker="o", ls="", label=PREC_LABEL[p])
        for p in PREC_ORDER] + [
        Line2D([], [], color="gray", marker=mk, ls="", label=lab)
        for mk, lab in [("o", "GEMM, B=1"), ("s", "GEMM, B=32"), ("D", "GEMM, B=256"),
                        ("*", "Attention (any B)")]]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
              frameon=False)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 5000)
    ax.set_ylim(0.1, 3000)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Attainable performance (TFLOPS)")
    ax.set_title(f"Decode stays memory-bound on {C.GPU['name']} ({MODEL_LABEL[C.MAIN_MODEL]})")
    save_fig(fig, "fig9_roofline_analytical")

    # ---------------- Figure 10: predicted throughput vs batch ----------------
    fig, axes = plt.subplots(1, len(arch), figsize=(3.2 * len(arch), 3.2), sharey=False)
    Bs = np.unique(np.logspace(0, np.log2(C.MAX_BATCH), 200, base=2).round())
    for ax, (mk, m) in zip(np.atleast_1d(axes), arch.items()):
        for prec in PREC_ORDER:
            t = model_terms(m, prec, S, mk)
            ax.plot(Bs, throughput(t, Bs, S) / 1e3, color=PREC_COLOR[prec],
                    label=PREC_LABEL[prec])
            ax.axvline(t["b_knee"], color=PREC_COLOR[prec], ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_title(MODEL_LABEL[mk])
        ax.set_xlabel("Batch size")
    np.atleast_1d(axes)[0].set_ylabel("Predicted throughput (k tok/s)")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Memory-traffic model (upper bound). Dotted line = predicted knee, where "
                 "throughput reaches half its memory ceiling", y=1.03)
    save_fig(fig, "fig10_predicted_throughput")


if __name__ == "__main__":
    main()
