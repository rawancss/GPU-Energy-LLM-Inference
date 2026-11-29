"""
Synthetic results for a DRY RUN of the whole analysis pipeline - no GPU needed.

    THESIS_OUT=/tmp/thesis_dry python tests/make_fake_results.py
    THESIS_OUT=/tmp/thesis_dry python analysis/make_all.py

Writes run folders in exactly the format the real experiments produce, from a toy
performance/power model. THE NUMBERS ARE FAKE: use this only to check that every
script, table and figure works before you pay for GPU hours.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import config as C  # noqa: E402
import common  # noqa: E402

rng = np.random.default_rng(0)
S, OUT_TOK, IN_TOK = C.AVG_CONTEXT_TOKENS, C.DECODE_OUT_LEN, C.DECODE_IN_LEN
BW = C.GPU["bw_bytes_s"] * 0.6                     # achieved bandwidth
IDLE = 62.0


def terms(m, p):
    md, pr = C.MODELS[m], C.PRECISIONS[p]
    W = C.weight_bytes(m, p, "read")
    kv = 2 * md["layers"] * md["kv_heads"] * md["head_dim"] * pr["kv_bytes"]
    return W, kv


def perf(m, p, B, R=1, mode="timeslice", clk=None, cap=C.DEFAULT_POWER_CAP):
    W, kv = terms(m, p)
    mem_free = C.GPU["mem_gb"] * 1e9 * C.GPU_MEM_TOTAL_FRACTION / R - W - 3e9
    if mem_free <= 0:
        return None
    b_eff = min(B, mem_free / (1.6 * S * kv))           # KV capacity limits the batch
    attn_ineff = 1.0 if p != "fp8w" else 1.05
    t_g = (W + b_eff * S * kv * 1.8 * attn_ineff) / BW  # attention reads are inefficient
    f = 1755 if clk is None else clk
    t_g *= 1 + 0.35 * max(0.0, 1185 / f - 1)
    cpu = 0.002 + 0.00004 * b_eff
    share = 0.85 if mode == "mps" else 1.0
    step = max(R * t_g * share, t_g + cpu)
    T = R * b_eff / step
    util = min(1.0, R * t_g / step)
    P = IDLE + (95 + 0.25 * min(b_eff * R, 600)) * util * (f / 1755) ** 1.3
    if P > cap:
        T *= (cap / P) ** 0.6
        P = cap * 0.98
    n = lambda x, s=0.01: x * (1 + rng.normal(0, s))  # noqa: E731
    return dict(T=n(T), itl=n(step * 1000), P=n(P), b_eff=b_eff,
                kv_pct=min(100, 100 * b_eff * S * kv / mem_free), clk=f)


def write_run(exp, rid, meta, r, num_prompts=C.NUM_PROMPTS):
    d = C.RESULTS / exp / rid
    d.mkdir(parents=True, exist_ok=True)
    out_tok = num_prompts * OUT_TOK
    dur = out_tok / r["T"]
    t0 = 1.7e9 + rng.uniform(0, 1e6)
    ttft = r["itl"] * (3 + rng.uniform(0, 2))
    bench = {"duration": dur, "completed": num_prompts, "total_input_tokens": num_prompts * IN_TOK,
             "total_output_tokens": out_tok, "request_throughput": num_prompts / dur,
             "output_throughput": r["T"], "total_token_throughput": r["T"] * (1 + IN_TOK / OUT_TOK),
             "median_ttft_ms": ttft, "p99_ttft_ms": ttft * 4, "median_itl_ms": r["itl"],
             "p99_itl_ms": r["itl"] * 1.6, "median_tpot_ms": r["itl"], "p99_tpot_ms": r["itl"] * 1.3,
             "median_e2el_ms": r["itl"] * OUT_TOK + ttft, "p99_e2el_ms": r["itl"] * OUT_TOK * 1.5}
    (d / "bench.json").write_text(json.dumps(bench))
    ts = np.arange(t0 - 12, t0 + dur + 4, 0.05)        # 50 ms samples, like power_logger
    pw = r["P"] + rng.normal(0, 4, len(ts))
    pw[(ts < t0) | (ts > t0 + dur)] = IDLE
    energy = 5e9 + np.cumsum(pw * 0.05 * 1000)
    with open(d / "power.csv", "w") as f:
        f.write("t,power_W,power_inst_W,energy_mJ,sm_MHz,mem_MHz,temp_C,mem_used_GB,power_limit_W,gpu_util_pct,clk_reasons\n")
        for t, p, e in zip(ts, pw, energy):
            f.write(f"{t:.3f},{p:.2f},{p + rng.normal(0, 10):.2f},{e:.0f},{r['clk']},1593,{45 + p / 20:.0f},70,"
                    f"{meta['power_cap']},90,{4 if p > 0.97 * meta['power_cap'] else 0}\n")
    with open(d / "metrics.csv", "w") as f:
        f.write("t,port,running,kv_usage\n")
        for t in ts[::20]:                              # /metrics every 1 s
            busy = t0 <= t <= t0 + dur
            for i in range(meta.get("replicas", 1)):
                f.write(f"{t:.3f},{8001 + i},{r['b_eff'] if busy else 0:.1f},"
                        f"{r['kv_pct'] / 100 if busy else 0:.3f}\n")
    # the bench PROCESS starts ~8 s before the first request (loads + tokenizes ShareGPT)
    # and ends ~2 s after the last one: parse._window must cut these idle seconds away
    meta = dict(meta, bench_start=t0 - 8, bench_end=t0 + dur + 2, num_prompts=num_prompts,
                request_rate="inf", ok=True, gpu=C.GPU["name"])
    (d / "meta.json").write_text(json.dumps(meta))


def main():
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "idle_power.json").write_text(json.dumps({"idle_power_W": IDLE}))
    py = [sys.executable]
    env = dict(os.environ)
    root = Path(__file__).resolve().parents[1]

    # B0 baseline (OPT-1.3B FP16)
    for b in C.BATCH_SIZES:
        for rep in range(C.REPEATS["b0"]):
            r = perf(C.BASELINE_MODEL, C.BASELINE_PRECISION, b)
            if r:
                write_run("b0", common.run_id(m=C.BASELINE_MODEL, p=C.BASELINE_PRECISION, b=b,
                                              rep=rep),
                          {"exp": "b0", "model": C.BASELINE_MODEL,
                           "precision": C.BASELINE_PRECISION, "batch": b, "replicas": 1,
                           "sharing": "timeslice", "sm_clock": None, "power_cap": 350,
                           "rep": rep}, r)

    # E1
    for m in C.MODELS:
        for p in C.PRECISIONS:
            for b in C.BATCH_SIZES:
                for rep in range(C.REPEATS["e1"]):
                    r = perf(m, p, b)
                    if r:
                        write_run("e1", common.run_id(m=m, p=p, b=b, rep=rep),
                                  {"exp": "e1", "model": m, "precision": p, "batch": b,
                                   "replicas": 1, "sharing": "timeslice", "sm_clock": None,
                                   "power_cap": 350, "rep": rep}, r)
    subprocess.run(py + [str(root / "experiments/e1_bca.py")], env=env, check=True)
    bopt = json.loads((C.RESULTS / "bopt.json").read_text())

    # E2
    maxr = {}
    for m in C.MODELS:
        for p in C.PRECISIONS:
            cfgs = [(C.MAX_BATCH, 1, "timeslice", "max")]
            for slo in ["strict", "relaxed"]:
                b = bopt[m][p][slo]["bopt"]
                cfgs.append((b, 1, "timeslice", slo))
                for mode in C.SHARING_MODES:
                    R_fit = 1
                    for R in range(2, C.MAX_REPLICAS_TRY + 1):
                        if perf(m, p, b, R, mode) is None or \
                                perf(m, p, b, R, mode)["b_eff"] < 0.9 * b:
                            break
                        R_fit = R
                        cfgs.append((b, R, mode, slo))
                    maxr.setdefault(m, {}).setdefault(p, {}).setdefault(slo, {})[mode] = R_fit
            for b, R, mode, slo in set(cfgs):
                for rep in range(C.REPEATS["e2"]):
                    write_run("e2", common.run_id(m=m, p=p, b=b, R=R, s=mode, rep=rep),
                              {"exp": "e2", "model": m, "precision": p, "batch": b,
                               "replicas": R, "sharing": mode, "slo": slo, "sm_clock": None,
                               "power_cap": 350, "rep": rep}, perf(m, p, b, R, mode))
    (C.RESULTS / "e2_max_replicas.json").write_text(json.dumps(maxr, indent=2))
    subprocess.run(py + [str(root / "experiments/e2_select_best.py")], env=env, check=True)
    best = json.loads((C.RESULTS / "best_setup.json").read_text())

    # E3
    for m in C.MODELS:
        setups = {"baseline": dict(precision="bf16", batch=C.MAX_BATCH, replicas=1,
                                   sharing="timeslice")}
        if m in best:
            setups["best"] = {k: best[m][k] for k in ["precision", "batch", "replicas", "sharing"]}
        pts = [("clock", c, 350) for c in C.SM_CLOCKS] + [("cap", None, w) for w in C.POWER_CAPS[1:]]
        for setup, cfg in setups.items():
            for knob, clk, cap in pts:
                for rep in range(C.REPEATS["e3"]):
                    r = perf(m, cfg["precision"], cfg["batch"], cfg["replicas"], cfg["sharing"],
                             clk, cap)
                    write_run("e3", common.run_id(m=m, setup=setup, clk=clk, cap=cap, rep=rep),
                              {"exp": "e3", "model": m, "setup": setup, "knob": knob, **cfg,
                               "sm_clock": clk, "power_cap": cap, "rep": rep}, r)

    # E4 (lm-eval style JSON)
    base_acc = {"qwen3-1.7b": (0.69, 0.62), "qwen3-4b": (0.83, 0.70),
                "llama3.1-8b": (0.77, 0.68), "qwen3-14b": (0.89, 0.78)}
    for m, (g, mm) in base_acc.items():
        for p, d in [("bf16", 0), ("fp8w", -0.003), ("fp8kv", -0.005), ("fp8wkv", -0.008)]:
            out = C.RESULTS / "e4" / f"{m}_{p}" / "fewshot" / "x"
            out.mkdir(parents=True, exist_ok=True)
            (out / "results_1.json").write_text(json.dumps({"results": {
                "gsm8k": {"exact_match,strict-match": g + d + rng.normal(0, .002)},
                "mmlu": {"acc,none": mm + d / 2}}}))
            out = C.RESULTS / "e4" / f"{m}_{p}" / "ppl" / "x"
            out.mkdir(parents=True, exist_ok=True)
            (out / "results_1.json").write_text(json.dumps({"results": {
                "wikitext": {"word_perplexity,none": 12 * (1 - 2 * d)}}}))

    # E5
    for m in [C.MAIN_MODEL, "llama3.1-8b"]:
        setups = {"baseline": dict(precision="bf16", batch=C.MAX_BATCH, replicas=1,
                                   sharing="timeslice"),
                  "best": {k: best[m][k] for k in ["precision", "batch", "replicas", "sharing"]}}
        for setup, cfg in setups.items():
            full = perf(m, cfg["precision"], cfg["batch"], cfg["replicas"], cfg["sharing"])
            for rate in C.REQUEST_RATES:
                for rep in range(C.REPEATS["e5"]):
                    r = dict(full)
                    if rate != "inf":
                        load = min(0.95, rate * OUT_TOK / full["T"])
                        r["T"] = rate * OUT_TOK
                        r["itl"] = full["itl"] * (0.35 + 0.65 * load)
                    write_run("e5", common.run_id(m=m, setup=setup, rate=rate, rep=rep),
                              {"exp": "e5", "model": m, "setup": setup, **cfg,
                               "sm_clock": None, "power_cap": 350, "rate": str(rate),
                               "rep": rep}, r, num_prompts=600)

    # E6 (ncu raw csv: header row + units row)
    e6 = C.RESULTS / "e6"
    e6.mkdir(parents=True, exist_ok=True)
    md = C.MODELS[C.MAIN_MODEL]
    for p in C.MAIN_PRECISIONS:
        kvb = C.PRECISIONS[p]["kv_bytes"]
        for B in [1, 64, 256]:
            bytes_ = 2 * md["kv_heads"] * md["head_dim"] * 461 * B * kvb * 1.4
            t = bytes_ / (BW * (0.3 if B == 1 else 0.8))
            hdr = ["ID", "Kernel Name"] + [c for c in [
                "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
                "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                "lts__t_sector_hit_rate.pct", "l1tex__t_sector_hit_rate.pct",
                "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]]
            units = ["", "", "usecond", "Mbyte", "Kbyte", "%", "%", "%", "%"]
            with open(e6 / f"ncu_{C.MAIN_MODEL}_{p}_b{B}.csv", "w") as f:
                f.write(",".join(f'"{h}"' for h in hdr) + "\n")
                f.write(",".join(f'"{u}"' for u in units) + "\n")
                for i in range(10):          # the regex also catches the KV-write kernel
                    if i % 2:
                        f.write(f'"{i}","reshape_and_cache_flash_kernel","3.00","0.200","200.0",'
                                f'"5","50.0","50.0","10"\n')
                        continue
                    f.write(f'"{i}","flash_fwd_splitkv_kernel",'
                            f'"{t * 1e6:.2f}","{bytes_ / 1e6:.3f}","{bytes_ * 0.01 / 1e3:.1f}",'
                            f'"{30 if B == 1 else 85}","{2.0:.1f}","{9.0:.1f}","{55 if B == 1 else 78}"\n')
    # E6 attention detail run (cache hits, stalls) - separate file, may use several passes
    for p in C.MAIN_PRECISIONS:
        for B in [1, 64, 256]:
            with open(e6 / f"ncudetail_{C.MAIN_MODEL}_{p}_b{B}.csv", "w") as f:
                f.write('"ID","Kernel Name","lts__t_sector_hit_rate.pct","l1tex__t_sector_hit_rate.pct",'
                        '"smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"\n"","","%","%","%"\n')
                for i in range(10):
                    nm = "reshape_and_cache_flash_kernel" if i % 2 else "flash_fwd_splitkv_kernel"
                    f.write(f'"{i}","{nm}","{3.0 if i % 2 == 0 else 50}","{11.0 if i % 2 == 0 else 50}",'
                            f'"{60 if B == 1 else 80}"\n')
    # E6 all-kernel window: 6 decode steps, per layer 12 kernels incl. one attention kernel
    (e6 / "profile_settings.json").write_text(json.dumps({"in_len": C.DECODE_IN_LEN, "out_len": C.DECODE_OUT_LEN}))
    S6 = C.DECODE_IN_LEN + C.DECODE_OUT_LEN // 2
    for p in C.MAIN_PRECISIONS:
        pr = C.PRECISIONS[p]
        for B in [1, 64, 256]:
            vh2 = md["vocab"] * md["hidden"] * 2                    # lm_head, BF16
            w_layer = (C.weight_bytes(C.MAIN_MODEL, p, "read") - vh2) / md["layers"]
            kv_layer = 2 * md["kv_heads"] * md["head_dim"] * S6 * B * pr["kv_bytes"]
            hdr = ["ID", "Kernel Name", "gpu__time_duration.sum", "dram__bytes_read.sum",
                   "dram__bytes_write.sum"]
            seq = []                                   # one decode step, in launch order
            for layer in range(md["layers"]):
                for k in range(12):
                    if k == 4:
                        seq.append(("reshape_and_cache_flash_kernel", 4e3 * B))
                    elif k == 5:
                        seq.append(("flash_fwd_splitkv_kernel", kv_layer * 1.05))
                    elif k in (1, 7, 9, 10):
                        seq.append(("sm90_gemm_kernel", w_layer / 4 * 1.02))
                    else:
                        seq.append(("elementwise_kernel", 2e4 * B))
            seq.append(("lm_head_gemm_kernel", vh2 * 1.01))
            seq.append(("sampling_kernel", 1e5 * B))
            # the profiled window starts and ends in the MIDDLE of a step (as with ncu)
            win = (seq * 8)[137:137 + 6 * len(seq) + 250]
            with open(e6 / f"ncu_all_{C.MAIN_MODEL}_{p}_b{B}.csv", "w") as f:
                f.write(",".join(f'"{h}"' for h in hdr) + "\n")
                f.write('"","","usecond","byte","byte"\n')
                for i, (name, rd) in enumerate(win):
                    f.write(f'"{i}","{name}","{rd / BW * 1e6:.2f}","{rd:.0f}","{rd * 0.02:.0f}"\n')
    # E6b: decode-only energy (differential), same cells as E6
    L, N = C.DECODE_IN_LEN, C.DECODE_OUT_LEN
    for p in C.MAIN_PRECISIONS:
        pr = C.PRECISIONS[p]
        for B in [1, 64, 256]:
            step_bytes = C.weight_bytes(C.MAIN_MODEL, p, "read") + B * S6 * 2 * md["layers"] * md["kv_heads"] \
                * md["head_dim"] * pr["kv_bytes"]
            t_step = step_bytes / (BW * (0.35 if B == 1 else 0.75)) + 0.004
            for rep in range(3):
                pw = (160 if B == 1 else 290) * (1 + rng.normal(0, 0.01))
                t_full = t_step * (N - 1) + 0.02 * B
                t_one = 0.02 * B + 0.01
                e_one, e_full = pw * t_one, pw * t_full
                dec = B * (N - 1)
                rid = f"m-{C.MAIN_MODEL.replace('-', '')}_p-{p}_b-{B}_clk-def_rep-{rep}"
                out = C.RESULTS / "e6b" / rid
                out.mkdir(parents=True, exist_ok=True)
                (out / "result.json").write_text(json.dumps({
                    "exp": "e6b", "model": C.MAIN_MODEL, "precision": p, "batch": B,
                    "sm_clock": None, "rep": rep, "in_len": L, "out_len": N,
                    "E_full_J": e_full, "E_one_J": e_one, "t_full_s": t_full, "t_one_s": t_one,
                    "E_decode_J": e_full - e_one, "t_decode_s": t_full - t_one,
                    "mJ_per_tok_decode": 1000 * (e_full - e_one) / dec,
                    "tok_per_J_decode": dec / (e_full - e_one),
                    "tau_decode_ms": 1000 * (t_full - t_one) / dec,
                    "power_decode_W": pw, "mJ_per_tok_gross": 1000 * e_full / (B * N),
                    "prefill_share_pct": 100 * e_one / e_full}))
    print(f"synthetic results written to {C.RESULTS}")


if __name__ == "__main__":
    main()
