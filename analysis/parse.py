"""
parse.py - turn raw run folders into one pandas DataFrame per experiment.

Each run folder (results/<exp>/<run_id>/) holds:
    meta.json      settings of the run (model, precision, batch, replicas, clock, ...)
    bench.json     `vllm bench serve` result
    power.csv      NVML samples every 50 ms
    metrics.csv    vLLM /metrics samples (running requests, KV-cache usage)

load_runs("e1")            -> one row per run (every repeat)
summarize(df, keys)        -> one row per configuration: median + IQR of the repeats
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # numpy 2.x / 1.x

BENCH_MAP = {
    "output_tok_s": "output_throughput",
    "total_tok_s": "total_token_throughput",
    "req_s": "request_throughput",
    "duration_s": "duration",
    "out_tokens": "total_output_tokens",
    "in_tokens": "total_input_tokens",
    "ttft_p50_ms": "median_ttft_ms",
    "ttft_p99_ms": "p99_ttft_ms",
    "itl_p50_ms": "median_itl_ms",
    "itl_p99_ms": "p99_itl_ms",
    "tpot_p50_ms": "median_tpot_ms",
    "tpot_p99_ms": "p99_tpot_ms",
    "e2e_p50_ms": "median_e2el_ms",
    "e2e_p99_ms": "p99_e2el_ms",
}


def idle_power() -> float:
    f = C.RESULTS / "idle_power.json"
    return json.loads(f.read_text())["idle_power_W"] if f.exists() else float("nan")


def _window(run: Path, meta: dict, bench: dict) -> tuple[float, float, str]:
    """The time window in which requests were actually being served.

    bench_start/bench_end are when the `vllm bench serve` PROCESS started and ended. The
    process first loads the ShareGPT file and tokenizes the prompts (several seconds with an
    idle GPU) and saves the result at the end. Counting that idle time would add idle energy
    to every run, more for short runs (small batches) than for long ones.

    So: end = last /metrics sample with requests running, start = end - bench duration
    (the benchmark's own timer). Falls back to the process times if /metrics is missing.
    """
    t0, t1 = meta["bench_start"], meta["bench_end"]
    dur = bench.get("duration")
    f = run / "metrics.csv"
    if f.exists() and dur:
        m = pd.read_csv(f)
        busy = m[(m["t"] >= t0) & (m["t"] <= t1) & (m["running"] > 0)]
        if len(busy) >= 2:
            end = float(busy["t"].max())
            return max(t0, end - float(dur)), end, "serving"
    return t0, t1, "process"


def _energy(run: Path, t0: float, t1: float) -> dict:
    """Energy of the window.

    Main value: the GPU's cumulative hardware energy counter (end - start). NVML's power
    reading on A100/H100 is an average over only part of the runtime (Yang et al., SC24), while
    the counter accumulates continuously; over runs of tens of seconds its mJ resolution does
    not matter. The 50 ms power samples are still integrated with the trapezoid rule
    (Equation 3.2) as a cross-check and for the power timeline / peak power. If the counter
    is missing (old driver), the trapezoid becomes the main value.
    """
    p = pd.read_csv(run / "power.csv")
    w = p[(p["t"] >= t0) & (p["t"] <= t1)]
    if len(w) < 2:
        return {}
    e_trapz = float(_trapz(w["power_W"], w["t"]))
    e_counter = (w["energy_mJ"].iloc[-1] - w["energy_mJ"].iloc[0]) / 1000.0
    ok_counter = bool(np.isfinite(e_counter) and e_counter > 0)
    e_main = e_counter if ok_counter else e_trapz
    out = {
        "energy_J": e_main,
        "energy_source": "counter" if ok_counter else "trapezoid",
        "energy_counter_J": e_counter if ok_counter else np.nan,
        "energy_trapz_J": e_trapz,
        "energy_check_diff_pct": 100 * (e_trapz - e_counter) / e_counter if ok_counter else np.nan,
        "window_s": float(w["t"].iloc[-1] - w["t"].iloc[0]),
        "n_power_samples": len(w),
        "sample_interval_ms": 1000 * float(np.median(np.diff(w["t"]))),
        "avg_power_W": e_main / max(1e-9, float(w["t"].iloc[-1] - w["t"].iloc[0])),
        "peak_power_W": w["power_W"].quantile(0.99),
        "sm_clock_MHz": w["sm_MHz"].median(),
        "mem_clock_MHz": w["mem_MHz"].median(),
        "temp_max_C": w["temp_C"].max(),
        "mem_used_GB": w["mem_used_GB"].max(),
        "power_limit_W": w["power_limit_W"].median(),
        "gpu_util_pct": w["gpu_util_pct"].mean(),
        "cpu_pct": w["cpu_pct"].mean() if "cpu_pct" in w else np.nan,
    }
    if "clk_reasons" in w:
        r = pd.to_numeric(w["clk_reasons"], errors="coerce")
        r = r[r >= 0].astype("int64")
        if len(r):
            out["pct_power_capped"] = 100 * ((r & 0x4) > 0).mean()          # SW power cap
            out["pct_thermal"] = 100 * ((r & (0x20 | 0x40)) > 0).mean()     # SW + HW thermal
            out["pct_hw_slowdown"] = 100 * ((r & (0x8 | 0x80)) > 0).mean()  # HW slowdown / brake
    if "power_inst_W" in w and w["power_inst_W"].notna().any():
        out["peak_power_inst_W"] = w["power_inst_W"].quantile(0.99)
        out["energy_trapz_inst_J"] = float(_trapz(w["power_inst_W"].interpolate(), w["t"]))
    return out


def _vllm_metrics(run: Path, t0: float, t1: float) -> dict:
    f = run / "metrics.csv"
    if not f.exists():
        return {}
    m = pd.read_csv(f)
    m = m[(m["t"] >= t0) & (m["t"] <= t1)]
    if m.empty:
        return {}
    busy = m[m["running"] > 0]
    kv = m["kv_usage"]
    kv = kv * 100 if kv.max() <= 1.0 else kv          # 0-1 -> %
    return {
        "avg_batch_per_replica": busy["running"].mean() if len(busy) else 0.0,
        "kv_usage_max_pct": kv.max(),
        "kv_usage_mean_pct": kv.mean(),
    }


def load_runs(exp: str) -> pd.DataFrame:
    rows = []
    for run in sorted((C.RESULTS / exp).glob("*")):
        if not (run / "meta.json").exists() or not (run / "bench.json").exists():
            continue
        meta = json.loads((run / "meta.json").read_text())
        bench = json.loads((run / "bench.json").read_text())
        row = dict(meta)
        row["run"] = run.name
        for k, src in BENCH_MAP.items():
            row[k] = bench.get(src, np.nan)
        t0, t1, how = _window(run, meta, bench)
        row["energy_window"] = how
        row.update(_energy(run, t0, t1))
        row.update(_vllm_metrics(run, t0, t1))
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    bad = df[df.get("energy_check_diff_pct", pd.Series(dtype=float)).abs() > C.ENERGY_CHECK_WARN_PCT]
    if len(bad):
        print(f"WARNING {exp}: {len(bad)} runs where hardware energy counter and trapezoid "
              f"differ by more than {C.ENERGY_CHECK_WARN_PCT}% (column energy_check_diff_pct)")
    df["e2e_p50_s"] = df["e2e_p50_ms"] / 1000
    df["tok_per_J"] = df["out_tokens"] / df["energy_J"]
    df["mJ_per_tok"] = 1000 * df["energy_J"] / df["out_tokens"]
    p_idle = idle_power()
    df["energy_dyn_J"] = df["energy_J"] - p_idle * df["window_s"]
    df["mJ_per_tok_dyn"] = 1000 * df["energy_dyn_J"] / df["out_tokens"]
    for col in ["sm_clock", "power_cap"]:
        if col in df:
            df[col] = df[col].astype(object).where(df[col].notna(), "default")
    return df


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median of the repeats + IQR columns (<metric>_iqr) for each configuration."""
    num = [c for c in df.select_dtypes("number").columns if c not in keys + ["rep"]]
    g = df.groupby(keys, dropna=False, sort=False)[num]
    med = g.median()
    iqr = (g.quantile(0.75) - g.quantile(0.25)).add_suffix("_iqr")
    out = med.join(iqr).reset_index()
    out["n_reps"] = g.size().values
    return out
