"""
E6b - Decode-only energy per token, measured by difference (no profiler).

Why: E1 measures SERVING energy (prefill + decode, chunked prefill always on in vLLM V1),
while E6 counts the DRAM bytes of DECODE steps only. Dividing one by the other would mix
phases. E6b measures decode-only joules on exactly the E6 cells, so that
    energy per byte removed = (J/token_decode of BF16 - of FP8) / (bytes/token removed, E6)
compares like with like (Table 20).

Method (same prompts, same batch, all requests submitted together):
    full episode : B prompts of L input tokens, N output tokens each
    one  episode : the same B prompts, 1 output token each      (= prefill + 1st token)
    E_decode     = E(full) - E(one)          prefill cancels out
    J/token_dec  = E_decode / (B x (N - 1))
    tau_dec      = (t_full - t_one) / (B x (N - 1))    seconds per decode token
L = config.DECODE_IN_LEN, N = config.DECODE_OUT_LEN (220 / 210): mean decode context
L + N/2 = 325 tokens, the same as E0 and E6.

Energy = the GPU's hardware energy counter read right before and after each episode
(llm.generate returns after the GPU has finished). Episodes alternate full/one (ABAB) to
cancel slow drifts (temperature), and are repeated until the full episodes add up to at
least MIN_FULL_S seconds. One "rep" = one such measurement; REPEATS reps per cell.
CUDA graphs stay ON (as in serving). DRAM bytes do not depend on graphs, so E6's eager
profile still applies.

    python experiments/e6b_decode_energy.py                       # Qwen3-4B, 4 precisions, B=1,64,256
    python experiments/e6b_decode_energy.py --clocks default 1185 780   # optional: under SM clock locking
    python experiments/e6b_decode_energy.py --dry-run

Resumable: a finished rep has results/e6b/<run>/result.json.
"""
import argparse
import csv
import json
import subprocess
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402

EXP = "e6b"
BATCHES = [1, 64, 256]          # = E6
MIN_FULL_S = 30.0               # total duration of the full episodes per rep
MIN_EPISODES = 3                # at least this many full and one episodes per rep
REPEATS = 3


def energy_j(h) -> float:
    import pynvml
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0


def episode(llm, prompts, params, h) -> tuple[float, float, int]:
    e0, t0 = energy_j(h), time.time()
    outs = llm.generate(prompts, params, use_tqdm=False)
    t1, e1 = time.time(), energy_j(h)
    toks = sum(len(o.outputs[0].token_ids) for o in outs)
    return e1 - e0, t1 - t0, toks


def applied_clock(power_csv: Path, full_rows) -> dict:
    """What the GPU actually ran at during the full episodes: median SM clock, mean power,
    and the share of samples in which the driver limited the clock by power or temperature."""
    import pandas as pd
    try:
        w = pd.read_csv(power_csv)
    except Exception:
        return {}
    mask = False
    for _, ts, dt, _, _ in full_rows:
        mask = mask | ((w["t"] >= ts) & (w["t"] <= ts + dt))
    w = w[mask]
    if w.empty:
        return {}
    out = {"sm_clock_applied_MHz": float(w["sm_MHz"].median()),
           "temp_max_C": float(w["temp_C"].max())}
    if "clk_reasons" in w:
        r = pd.to_numeric(w["clk_reasons"], errors="coerce")
        r = r[r >= 0].astype("int64")
        if len(r):
            out["pct_power_capped"] = float(100 * ((r & 0x4) > 0).mean())
            out["pct_thermal"] = float(100 * ((r & 0x60) > 0).mean())
    return out


def measure_cell(llm, h, m, p, B, clock, rep, L, N):
    from vllm import SamplingParams
    rid = common.run_id(m=m, p=p, b=B, clk=clock, rep=rep)
    out = C.RESULTS / EXP / rid
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    prompts = [{"prompt_token_ids": [100 + ((i + rep) % 1000)] * L} for i in range(B)]
    full = SamplingParams(max_tokens=N, ignore_eos=True, temperature=0.0)
    one = SamplingParams(max_tokens=1, ignore_eos=True, temperature=0.0)
    episode(llm, prompts, full, h)          # warm-up: CUDA graphs for this batch, caches
    episode(llm, prompts, one, h)

    logger = subprocess.Popen([sys.executable, str(C.ROOT / "power_logger.py"),
                               str(out / "power.csv"), str(C.GPU_INDEX)])
    time.sleep(1.0)
    rows, t_full = [], 0.0
    while t_full < MIN_FULL_S or sum(r[0] == "full" for r in rows) < MIN_EPISODES:
        for kind, params in (("full", full), ("one", one)):
            ts = time.time()
            e, dt, toks = episode(llm, prompts, params, h)
            rows.append((kind, ts, dt, e, toks))
            if kind == "full":
                t_full += dt
    logger.send_signal(signal.SIGTERM)
    logger.wait()

    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "t_start", "duration_s", "energy_J", "out_tokens"])
        w.writerows(rows)
    fl = [r for r in rows if r[0] == "full"]
    on = [r for r in rows if r[0] == "one"]
    mean = lambda xs: sum(xs) / len(xs)
    e_full, e_one = mean([r[3] for r in fl]), mean([r[3] for r in on])
    t_f, t_o = mean([r[2] for r in fl]), mean([r[2] for r in on])
    dec_tokens = B * (N - 1)
    res = {"exp": EXP, "model": m, "precision": p, "batch": B, "sm_clock": clock, "rep": rep,
           "in_len": L, "out_len": N, "episodes_full": len(fl), "episodes_one": len(on),
           "E_full_J": e_full, "E_one_J": e_one, "t_full_s": t_f, "t_one_s": t_o,
           "E_decode_J": e_full - e_one, "t_decode_s": t_f - t_o,
           "mJ_per_tok_decode": 1000 * (e_full - e_one) / dec_tokens,
           "tok_per_J_decode": dec_tokens / (e_full - e_one),
           "tau_decode_ms": 1000 * (t_f - t_o) / dec_tokens,
           "power_decode_W": (e_full - e_one) / (t_f - t_o),
           "mJ_per_tok_gross": 1000 * e_full / (B * N),
           "prefill_share_pct": 100 * e_one / e_full,
           "max_num_batched_tokens": C.MAX_NUM_BATCHED_TOKENS,
           "gpu": C.GPU["name"]}
    res.update(applied_clock(out / "power.csv", [r for r in rows if r[0] == "full"]))
    (out / "result.json").write_text(json.dumps(res, indent=2))
    common.log(f"E6b {rid}: {res['mJ_per_tok_decode']:.2f} mJ/token decode, "
               f"{res['tau_decode_ms']:.3f} ms/token, prefill {res['prefill_share_pct']:.1f}% of full")


def run_precision(a, p, clocks, L, N):
    """Worker: one vLLM engine for one precision (a fresh process per precision, because
    vLLM does not always give all GPU memory back when an engine is deleted)."""
    import pynvml
    from vllm import LLM
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(C.GPU_INDEX)
    llm = LLM(model=C.MODELS[a.model]["hf"], max_num_seqs=max(a.batches),
              max_model_len=C.MODELS[a.model].get("max_model_len", C.MAX_MODEL_LEN),
              enable_prefix_caching=False, gpu_memory_utilization=C.GPU_MEM_TOTAL_FRACTION,
              max_num_batched_tokens=C.MAX_NUM_BATCHED_TOKENS,
              seed=0, **C.ENGINE_ARGS[p])
    for clk in clocks:
        if clk is not None:
            common.log(f"E6b: SM clock locked at {common.lock_sm_clock(clk)} MHz")
        try:
            for B in a.batches:
                for r in range(a.repeats):
                    measure_cell(llm, h, a.model, p, B, clk, r, L, N)
                    time.sleep(C.COOLDOWN_S)
        finally:
            if clk is not None:
                common.lock_sm_clock(None)
    pynvml.nvmlShutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MAIN_MODEL)
    ap.add_argument("--precisions", nargs="+", default=C.MAIN_PRECISIONS)
    ap.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    ap.add_argument("--clocks", nargs="+", default=["default"],
                    help="'default' and/or SM clocks in MHz (optional clock-locking test)")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)        # internal: one precision
    a = ap.parse_args()
    L, N = C.DECODE_IN_LEN, C.DECODE_OUT_LEN
    clocks = [None if c == "default" else int(c) for c in a.clocks]

    if a.worker:
        run_precision(a, a.worker, clocks, L, N)
        return
    if a.dry_run:
        for p in a.precisions:
            for clk in clocks:
                for B in a.batches:
                    print(f"{a.model} {p} clock={clk or 'default'} B={B}: L={L} N={N}, "
                          f"{a.repeats} reps x >= {MIN_FULL_S:.0f} s of full episodes")
        return

    common.reset_gpu_state()
    for p in a.precisions:
        todo = [1 for clk in clocks for B in a.batches for r in range(a.repeats)
                if not (C.RESULTS / EXP / common.run_id(m=a.model, p=p, b=B, clk=clk, rep=r)
                        / "result.json").exists()]
        if not todo:
            continue
        common.wait_gpu_free()
        cmd = [sys.executable, __file__, "--worker", p, "--model", a.model,
               "--batches", *map(str, a.batches), "--clocks", *a.clocks,
               "--repeats", str(a.repeats)]
        logf = C.LOGS / f"e6b_{a.model}_{p}.log"
        logf.parent.mkdir(parents=True, exist_ok=True)
        with open(logf, "a") as lf:              # show the worker's output AND keep it
            w = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in w.stdout:
                sys.stdout.write(line)
                lf.write(line)
            rc = w.wait()
        if rc != 0:
            common.log(f"E6b: worker for {p} failed (exit {rc}); rerun to resume")
        backend = common.attention_backend_from_log(logf)
        for f in (C.RESULTS / EXP).glob(f"{common.run_id(m=a.model, p=p)}_*/result.json"):
            res = json.loads(f.read_text())
            if res.get("attention_backend") is None:
                res["attention_backend"] = backend
                f.write_text(json.dumps(res, indent=2))
        common.log(f"E6b {p}: attention backend {backend or 'not found in log'}")
    print("-> results/e6b/*/result.json ; analysis: python analysis/plot_e6b.py")


if __name__ == "__main__":
    main()
