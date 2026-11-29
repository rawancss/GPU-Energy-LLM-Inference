"""
E6 tables and figure from Nsight Compute exports.
    results/e6/ncu_<model>_<prec>_b<B>.csv      attention kernel: bytes + time (1 replay pass)
    results/e6/ncudetail_<model>_<prec>_b<B>.csv  attention kernel: cache hits, stalls
    results/e6/ncu_all_<model>_<prec>_b<B>.csv  ALL kernels of a few decode steps

    Table 12  attention-kernel metrics: DRAM bytes, DRAM %-of-peak, stall on memory, cache hits
    Figure 7  measured roofline: attention kernels per precision, batch 1 / 64 / 256
    Table 19  DRAM bytes per generated token (whole decode step), measured vs analytic
    Table 20  energy per byte removed: Delta decode J/token (E6b) / Delta bytes/token (E6) vs BF16

Attention FLOPs are computed analytically (4 x q_heads x head_dim x S x B per layer launch),
because tensor-core FLOP counters are not reliable for these kernels; the BYTES and TIME
are measured by ncu. S = PROFILE_CONTEXT (late decode steps, set by --launch-skip in
e6_profile.sh). State this in the thesis.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from analysis.style import PREC_COLOR, PREC_LABEL, plt, save_fig, save_table  # noqa: E402

_SET = C.RESULTS / "e6" / "profile_settings.json"
_settings = json.loads(_SET.read_text()) if _SET.exists() else {"in_len": C.DECODE_IN_LEN, "out_len": C.DECODE_OUT_LEN}
# average context at the profiled point (middle of generation, see e6_profile.sh)
PROFILE_CONTEXT = _settings["in_len"] + _settings["out_len"] // 2
ATTN_RE = re.compile(r"(?:attn|attention|flash|paged)", re.I)
# kernels that match ATTN_RE but are NOT the attention computation: the KV-cache write
# (reshape_and_cache_flash), block copies, rotary. Kept narrow on purpose: FlashInfer's decode
# kernel is called e.g. BatchDecodeWithPagedKVCacheKernel, which contains "Cache".
NOT_ATTN_RE = re.compile(r"reshape_and_cache|concat_and_cache|copy_blocks|swap_blocks|rotary", re.I)


def attention_kernel(k: pd.DataFrame) -> str | None:
    """Name of THE attention decode kernel in an ncu export: matches ATTN_RE, is not a
    cache-write kernel, and is launched most often (ties: longest total time)."""
    names = k["kernel"].astype(str)
    c = k[names.str.contains(ATTN_RE) & ~names.str.contains(NOT_ATTN_RE)]
    if c.empty:
        return None
    g = c.groupby("kernel").agg(n=("kernel", "size"), t=("time_s", "sum"))
    return g.sort_values(["n", "t"], ascending=False).index[0]
MIN_REMOVED_PCT = 5.0
FILE_RE = r"_(.+)_(bf16|fp8w|fp8kv|fp8wkv)_b(\d+)\.csv"
UNIT = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9,
        "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1, "%": 1, "": 1}
COLS = {
    "time_s": "gpu__time_duration.sum",
    "dram_read_B": "dram__bytes_read.sum",
    "dram_write_B": "dram__bytes_write.sum",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "stall_mem_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
}


def read_ncu(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=0, dtype=str)
    units = raw.iloc[0]                       # second line of ncu raw csv = units
    df = raw.iloc[1:].reset_index(drop=True)
    if "ID" in df:          # launch order: the whole-step trimming relies on it
        df = df.assign(_id=pd.to_numeric(df["ID"], errors="coerce")).sort_values(
            "_id", kind="stable").drop(columns="_id").reset_index(drop=True)
    out = pd.DataFrame({"kernel": df.get("Kernel Name", "")})
    for k, col in COLS.items():
        if col in df:
            f = UNIT.get(str(units[col]).strip() if pd.notna(units[col]) else "", 1)
            out[k] = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce") * f
    return out


def main():
    bytes_per_token()
    files = sorted(f for f in (C.RESULTS / "e6").glob("ncu_*.csv")
                   if not f.name.startswith("ncu_all_"))
    if not files:
        print("E6: no ncu attention csv files")
        return
    rows = []
    for f in files:
        mt = re.match("ncu" + FILE_RE, f.name)
        if not mt:
            continue
        mk, p, B = mt.group(1), mt.group(2), int(mt.group(3))
        k = read_ncu(f)
        if k.empty:
            continue
        m = C.MODELS[mk]
        flops = 4 * m["q_heads"] * m["head_dim"] * PROFILE_CONTEXT * B
        name = attention_kernel(k)
        if name is None:
            print(f"E6: no attention kernel in {f.name} (only cache-write kernels?) - check ATTN_REGEX")
            continue
        n_launch = int((k["kernel"] == name).sum())
        k = k[k["kernel"] == name].median(numeric_only=True)
        # cache hits / stalls / SM use come from the separate detail run (several passes)
        fd = f.with_name("ncudetail_" + f.name[len("ncu_"):])
        if fd.exists():
            kd = read_ncu(fd)
            kd = kd[kd["kernel"] == name].median(numeric_only=True)
            for col in ["l1_hit_pct", "l2_hit_pct", "stall_mem_pct", "sm_pct", "warps_active_pct"]:
                if col in kd and pd.notna(kd[col]):
                    k[col] = kd[col]
        bytes_ = k.get("dram_read_B", np.nan) + k.get("dram_write_B", 0)
        fb = f.with_name("backend_" + f.name[len("ncu_"):-4] + ".json")
        backend = json.loads(fb.read_text()).get("attention_backend") if fb.exists() else None
        rows.append({"model": mk, "precision": p, "batch": B,
                     "backend": backend or "–", "kernel": name[:40], "launches": n_launch,
                     "AI (FLOP/byte)": flops / bytes_,
                     "Achieved (TFLOPS)": flops / k["time_s"] / 1e12,
                     "Kernel time (us)": k["time_s"] * 1e6,
                     "DRAM bytes (MB)": bytes_ / 1e6,
                     "DRAM throughput (% peak)": k.get("dram_pct", np.nan),
                     "Stall on memory (%)": k.get("stall_mem_pct", np.nan),
                     "L1 hit (%)": k.get("l1_hit_pct", np.nan),
                     "L2 hit (%)": k.get("l2_hit_pct", np.nan)})
    t = pd.DataFrame(rows).sort_values(["model", "precision", "batch"])
    save_table(t.assign(precision=t.precision.map(PREC_LABEL)), "table12_attention_profile",
               "Attention decode kernel, Nsight Compute (median over the launches of the attention "
               "kernel itself; cache-write kernels excluded; middle of generation). FLOPs "
               "analytic, bytes and time measured.")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ai = np.logspace(-1, 4, 300)
    bw = C.GPU["bw_bytes_s"]
    for comp, ls in [("bf16", "-"), ("fp8", "--")]:
        pk = C.GPU["peak_flops"][comp]
        ax.plot(ai, np.minimum(ai * bw, pk) / 1e12, "k", ls=ls, lw=1.1,
                label=f"{comp.upper()} roof")
    for p in t.precision.unique():
        c = t[t.precision == p]
        ax.scatter(c["AI (FLOP/byte)"], c["Achieved (TFLOPS)"], color=PREC_COLOR[p], s=50,
                   label=f"attention, {PREC_LABEL[p]}", zorder=3)
        # points that land on the same spot share one label ("B=64, 256")
        key = c[["AI (FLOP/byte)", "Achieved (TFLOPS)"]].apply(np.log10).round(1)
        for _, grp in c.groupby([key.iloc[:, 0], key.iloc[:, 1]]):
            r = grp.iloc[0]
            ax.annotate("B=" + ", ".join(str(b) for b in sorted(grp.batch)),
                        (r["AI (FLOP/byte)"], r["Achieved (TFLOPS)"]),
                        fontsize=7, xytext=(6, -3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Achieved performance (TFLOPS)")
    ax.set_title("Measured attention kernels sit far below the ridge")
    ax.legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig7_roofline_measured")


def bytes_per_token() -> None:
    """Table 19 (+ Table 20 when E6b exists): DRAM bytes moved per generated token.

    The ALL-kernel export covers a few decode steps, but starts and ends in the middle of a
    step. It is trimmed to WHOLE steps with the attention kernel, which runs once per layer
    per step: from attention launch a_0 to launch a_(k*layers), every kernel of a step is
    counted exactly k times, wherever a_0 falls inside the step (lm_head, sampling, ...).
        bytes/token = (DRAM read + write of the kernels in [a_0, a_(k*layers))) / (k x batch)
    The analytic value (weights + KV cache read once per step) is shown next to it as a check.
    """
    files = sorted((C.RESULTS / "e6").glob("ncu_all_*.csv"))
    rows = []
    for f in files:
        mt = re.match("ncu_all" + FILE_RE, f.name)
        if not mt:
            continue
        mk, p, B = mt.group(1), mt.group(2), int(mt.group(3))
        k = read_ncu(f)
        if k.empty or "dram_read_B" not in k:
            continue
        m, pr = C.MODELS[mk], C.PRECISIONS[p]
        name = attention_kernel(k)
        if name is None:
            print(f"E6: no attention kernel found in {f.name} - check ATTN_RE")
            continue
        pos = np.flatnonzero((k["kernel"] == name).to_numpy())
        steps = (len(pos) - 1) // m["layers"]
        if steps < 1:
            print(f"E6: {f.name} covers less than one whole decode step - raise COUNT_ALL")
            continue
        win = k.iloc[pos[0]:pos[steps * m["layers"]]]
        per_step = win["kernel"].value_counts()
        if (per_step % steps).any():
            print(f"E6 WARNING {f.name}: some kernels do not repeat a whole number of times "
                  f"per step ({steps} steps) - check the profiled window")
        total = win["dram_read_B"].sum() + win.get("dram_write_B", pd.Series(0)).sum()
        w_bytes = C.weight_bytes(mk, p, "read")
        kv_tok = 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * pr["kv_bytes"]
        analytic = (w_bytes + B * PROFILE_CONTEXT * kv_tok) / B
        rows.append({"model": mk, "precision": p, "batch": B,
                     "decode steps in window": steps,
                     "kernels per step": len(win) / steps,
                     "DRAM bytes per step (GB)": total / steps / 1e9,
                     "Bytes per token (MB)": total / steps / B / 1e6,
                     "Analytic bytes per token (MB)": analytic / 1e6,
                     "Measured / analytic": (total / steps / B) / analytic})
    if not rows:
        print("E6: no ncu_all csv files (bytes per token)")
        return
    t = pd.DataFrame(rows).sort_values(["model", "batch", "precision"])
    save_table(t.assign(precision=t.precision.map(PREC_LABEL)), "table19_bytes_per_token",
               f"DRAM bytes per generated token, whole decode step (Nsight Compute, context "
               f"about {PROFILE_CONTEXT} tokens), trimmed to whole decode steps. Analytic = weights "
               f"read per step (embedding/lm_head stay BF16) + KV cache, read once.")

    # Table 20: link bytes to joules with E6b - decode-only J/token on the SAME cells
    # (model, precision, batch, same L/N workload, default clock). E1 is NOT used here:
    # its joules include prefill, while E6 counts decode bytes only.
    try:
        from analysis.plot_e6b import load_e6b
        e6b = load_e6b()
    except Exception:
        e6b = pd.DataFrame()
    if e6b.empty:
        print("E6: no E6b results yet - Table 20 needs experiments/e6b_decode_energy.py")
        return
    e6b = e6b[e6b.sm_clock == "default"]
    j = t.merge(e6b[["model", "precision", "batch", "mJ_per_tok_decode"]],
                on=["model", "precision", "batch"], how="inner")
    out = []
    for (mk, B), g in j.groupby(["model", "batch"]):
        base = g[g.precision == "bf16"]
        if base.empty:
            continue
        b0 = base.iloc[0]
        for _, r in g[g.precision != "bf16"].iterrows():
            d_bytes = (b0["Bytes per token (MB)"] - r["Bytes per token (MB)"]) * 1e6
            d_j = (b0["mJ_per_tok_decode"] - r["mJ_per_tok_decode"]) / 1000
            removed_pct = 100 * d_bytes / (b0["Bytes per token (MB)"] * 1e6)
            out.append({"model": mk, "batch": B, "precision": PREC_LABEL[r.precision],
                        "Bytes removed per token (MB)": d_bytes / 1e6,
                        "Bytes removed (%)": removed_pct,
                        "Decode energy saved per token (mJ)": d_j * 1000,
                        "Decode energy saved (%)": 100 * d_j / (b0["mJ_per_tok_decode"] / 1000),
                        # only meaningful when a real share of the bytes was removed;
                        # below MIN_REMOVED_PCT the ratio is noise divided by almost zero
                        "Energy per byte removed (pJ/byte)":
                            1e12 * d_j / d_bytes if removed_pct >= MIN_REMOVED_PCT else np.nan})
    if out:
        save_table(pd.DataFrame(out), "table20_energy_per_byte",
                   "Decode energy saved per byte removed, relative to BF16 at the same batch "
                   "size (decode-only J/token from E6b, bytes/token from E6, same workload).")


if __name__ == "__main__":
    main()
