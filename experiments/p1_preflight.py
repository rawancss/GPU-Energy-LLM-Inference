"""
Phase 1b - SOFTWARE PREFLIGHT: prove that every version and every flag works together
before the real experiments start. About 15-25 minutes on the GPU.

    python experiments/p1_preflight.py            # all checks
    python experiments/p1_preflight.py --quick    # versions + flags only (~1 min, no model)

It uses a tiny model (Qwen3-0.6B) so it is fast, but it runs the SAME code paths as the
real experiments: vllm serve with each precision, vllm bench serve, nginx, MPS with 2
replicas, NVML energy, clock locking, power cap, lm-eval and Nsight Compute permissions.

Result: results/preflight_report.txt  -> every line must say PASS before you start E1.
When everything passes:  pip freeze > requirements.lock.txt  and commit it to GitHub.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

SMOKE_KEY = "smoke-qwen3-0.6b"
C.MODELS[SMOKE_KEY] = {"hf": "Qwen/Qwen3-0.6B", "params": 0.6e9, "layers": 28,
                       "q_heads": 16, "kv_heads": 8, "head_dim": 128}
C.COOLDOWN_S = 5            # no long cool-down during the smoke test
C.WARMUP_PROMPTS = 5

import common  # noqa: E402
from analysis.parse import BENCH_MAP  # noqa: E402

REPORT = C.RESULTS / "preflight_report.txt"
SMOKE_DIR = C.RESULTS / "p1_preflight"
results = []


def record(ok, name, detail=""):
    ok = None if ok is None else bool(ok)      # numpy.bool_ -> bool
    tag = "PASS" if ok is True else ("WARN" if ok is None else "FAIL")
    line = f"{tag}  {name}" + (f"  -- {detail}" if detail else "")
    print(line, flush=True)
    results.append(line)
    return ok


def run(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except FileNotFoundError:
        return 127, "not found"
    except subprocess.TimeoutExpired:
        return 124, "timeout"


# ---------------------------------------------------------------------------
# 1. versions
# ---------------------------------------------------------------------------
def check_versions():
    info = {}
    code, out = run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                     "--format=csv,noheader"])
    record(code == 0, "nvidia-smi works", out.strip())
    if code == 0:
        name, drv, cap = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        info.update(gpu=name, driver=drv, compute_cap=cap)
        record(float(cap) >= 8.9, "GPU supports FP8 (compute capability >= 8.9)", cap)
    _, out = run(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    drv_cuda = m.group(1) if m else "?"
    info["driver_max_cuda"] = drv_cuda

    try:
        import torch
        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
        record(torch.cuda.is_available(), "PyTorch sees the GPU",
               f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
        if drv_cuda != "?" and torch.version.cuda:
            t_v = tuple(map(int, torch.version.cuda.split(".")[:2]))
            d_v = tuple(map(int, drv_cuda.split(".")[:2]))
            # same major version, newer minor = CUDA minor-version compatibility -> WARN only
            ok = True if t_v <= d_v else (None if t_v[0] == d_v[0] else False)
            record(ok, "driver is new enough for PyTorch's CUDA",
                   f"driver supports up to CUDA {drv_cuda}, torch needs {torch.version.cuda}")
    except Exception as e:
        record(False, "import torch", str(e)[:120])
    for mod in ["vllm", "transformers", "pynvml", "lm_eval", "pandas", "matplotlib"]:
        try:
            v = getattr(__import__(mod), "__version__", "installed")
            info[mod] = v
            record(True, f"python package {mod}", v)
        except Exception as e:
            record(False, f"python package {mod}", str(e)[:100])
    for tool, args in [("nginx", ["-v"]), ("nsys", ["--version"]), ("ncu", ["--version"]),
                       ("nvidia-cuda-mps-control", ["-h"])]:
        found = shutil.which(tool) is not None
        record(found if tool not in ("nsys", "ncu") else (True if found else None),
               f"tool {tool}", "found" if found else "missing")
        if found:
            info[tool] = run([tool, *args])[1].strip().splitlines()[-1][:80] if tool != \
                "nvidia-cuda-mps-control" else "ok"
    record(C.SHAREGPT_PATH.exists(), "ShareGPT dataset", str(C.SHAREGPT_PATH))
    info["python"] = sys.version.split()[0]
    (C.RESULTS / "versions.json").write_text(json.dumps(info, indent=2))
    return info


# ---------------------------------------------------------------------------
# 2. every CLI flag the experiments use exists in THIS vLLM version
# ---------------------------------------------------------------------------
def _help(cmd):
    for extra in (["--help=all"], ["--help"]):
        code, out = run(cmd + extra, timeout=180)
        if code == 0 and "--" in out:
            return out
    return ""


def check_flags():
    serve_help = _help([C.VLLM_BIN, "serve"])
    bench_help = _help([C.VLLM_BIN, "bench", "serve"])
    record(bool(serve_help), "vllm serve --help")
    record(bool(bench_help), "vllm bench serve --help")
    serve_flags = set()
    for p in C.PRECISIONS:
        serve_flags |= {t for t in common.serve_cmd(SMOKE_KEY, p, 8001, 8, 0.5)
                        if t.startswith("--")}
    bench_flags = {t for t in common._bench_cmd(SMOKE_KEY, 10, "inf", Path("/tmp"))
                   if t.startswith("--")}
    for f in sorted(serve_flags):
        record(f in serve_help, f"vllm serve flag {f}")
    for f in sorted(bench_flags):
        record(f in bench_help, f"vllm bench serve flag {f}")
    kv_line = next((ln for ln in serve_help.splitlines() if "--kv-cache-dtype" in ln), "")
    if "fp8" not in kv_line:   # choices may be printed on the next lines
        i = serve_help.find("--kv-cache-dtype")
        kv_line = serve_help[i:i + 400]
    record("fp8" in kv_line, "--kv-cache-dtype accepts fp8")


# ---------------------------------------------------------------------------
# 3. end-to-end smoke runs with the tiny model
# ---------------------------------------------------------------------------
def _metric_names(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            return r.read().decode()
    except Exception:
        return ""


def _check_run(out: Path, label: str, expect_clock=None):
    bj = out / "bench.json"
    if not record(bj.exists(), f"{label}: bench finished", str(out)):
        log = out / "bench_stdout.txt"
        if log.exists():
            print(log.read_text()[-1500:])
        return
    b = json.loads(bj.read_text())
    missing = [src for src in BENCH_MAP.values() if src not in b]
    record(not missing, f"{label}: bench.json has every field parse.py reads",
           "missing: " + ", ".join(missing) if missing else "")
    import pandas as pd
    pw = pd.read_csv(out / "power.csv")
    record(pw["energy_mJ"].notna().any() and pw["energy_mJ"].diff().sum() > 0,
           f"{label}: NVML energy counter", f"{len(pw)} samples")
    if expect_clock:
        meta = json.loads((out / "meta.json").read_text())
        w = pw[(pw.t >= meta["bench_start"]) & (pw.t <= meta["bench_end"])]
        clk = w["sm_MHz"].median()
        record(abs(clk - expect_clock) <= 60, f"{label}: locked clock is honoured",
               f"requested {expect_clock} MHz, measured {clk:.0f} MHz")


def smoke_serving():
    common.reset_gpu_state()
    for p in C.PRECISIONS:
        label = f"serve {p}"
        try:
            with common.serving(SMOKE_KEY, p, replicas=1, max_num_seqs=16,
                                tag=f"preflight_{p}") as ports:
                record(True, f"{label}: server started")
                if p == "bf16":
                    txt = _metric_names(ports[0])
                    for names in (common.MetricsPoller.NAMES_RUNNING,
                                  common.MetricsPoller.NAMES_KV):
                        record(any(n in txt for n in names), f"/metrics has {names[0]}",
                               "" if any(n in txt for n in names) else
                               "update NAMES_* in common.MetricsPoller")
                out = SMOKE_DIR / f"r1_{p}"
                common.measure(out, {"exp": "preflight", "model": SMOKE_KEY, "precision": p,
                                     "rep": 0}, SMOKE_KEY, ports, num_prompts=40)
                _check_run(out, label)
        except common.ReplicaStartError as e:
            record(False, f"{label}: server started", str(e))

    # 2 replicas with MPS, then the clock lock while serving
    try:
        with common.serving(SMOKE_KEY, "fp8wkv", replicas=2, max_num_seqs=16, sharing="mps",
                            tag="preflight_mps") as ports:
            record(True, "2 replicas + MPS + nginx started", f"ports {ports}")
            out = SMOKE_DIR / "r2_mps"
            common.measure(out, {"exp": "preflight", "model": SMOKE_KEY, "replicas": 2,
                                 "rep": 0}, SMOKE_KEY, ports, num_prompts=40)
            _check_run(out, "2 replicas MPS")
            m = __import__("pandas").read_csv(out / "metrics.csv")
            # a port counts only if it actually had requests RUNNING (the poller writes a row
            # for every healthy port, even an idle one)
            busy = m[m["running"] > 0].groupby("port")["running"].mean()
            record(len(busy) == 2, "requests reached BOTH replicas",
                   "average running requests per port: " +
                   ", ".join(f"{int(k)}={v:.1f}" for k, v in busy.items()))
            f = common.lock_sm_clock(1185)
            out = SMOKE_DIR / "r2_mps_clock"
            common.measure(out, {"exp": "preflight", "model": SMOKE_KEY, "rep": 0},
                           SMOKE_KEY, ports, num_prompts=60)
            _check_run(out, "clock lock", expect_clock=f)
    except common.ReplicaStartError as e:
        record(False, "2 replicas + MPS + nginx started", str(e))
    except Exception as e:
        record(False, "clock lock / MPS", str(e)[:150])
    finally:
        common.reset_gpu_state()

    try:
        common.set_power_cap(250)
        _, out = run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"])
        record(abs(float(out.strip().splitlines()[0]) - 250) < 1, "power cap applied", out.strip())
    except Exception as e:
        record(False, "power cap applied", str(e)[:120])
    finally:
        common.reset_gpu_state()


def smoke_lm_eval():
    args = ("pretrained=Qwen/Qwen3-0.6B,dtype=bfloat16,quantization=fp8,kv_cache_dtype=fp8,"
            "gpu_memory_utilization=0.5,max_model_len=2048")
    code, out = run(["lm_eval", "--model", "vllm", "--model_args", args, "--tasks", "gsm8k",
                     "--limit", "5", "--batch_size", "auto",
                     "--output_path", str(SMOKE_DIR / "lm_eval")], timeout=1200)
    record(code == 0, "lm-eval runs with vLLM + FP8", "" if code == 0 else out[-300:])


def smoke_ncu():
    if not shutil.which("ncu"):
        record(None, "Nsight Compute permission", "ncu not installed (only needed for E6)")
        return
    prog = "import torch; a=torch.randn(2048,2048,device='cuda'); [a@a for _ in range(3)]; " \
           "torch.cuda.synchronize()"
    code, out = run(["ncu", "--metrics", "dram__bytes_read.sum", "--launch-count", "1",
                     sys.executable, "-c", prog], timeout=300)
    perm = "ERR_NVGPUCTRPERM" in out
    record(code == 0 and not perm, "Nsight Compute can read GPU counters",
           "permission denied: ask provider or run ncu with sudo" if perm else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="versions and flags only")
    a = ap.parse_args()
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("== 1. versions ==")
    check_versions()
    print("== 2. vLLM flags used by the experiments ==")
    check_flags()
    if not a.quick:
        shutil.rmtree(SMOKE_DIR, ignore_errors=True)   # never reuse old smoke results
        print("== 3. end-to-end smoke runs (tiny model) ==")
        smoke_serving()
        print("== 4. lm-eval ==")
        smoke_lm_eval()
        print("== 5. Nsight Compute ==")
        smoke_ncu()
    n_fail = sum(r.startswith("FAIL") for r in results)
    summary = (f"\n{len(results)} checks, {n_fail} FAIL, "
               f"{sum(r.startswith('WARN') for r in results)} WARN, "
               f"{(time.time() - t0) / 60:.1f} min")
    REPORT.write_text("\n".join(results) + summary + "\n")
    print(summary)
    print(f"report -> {REPORT}")
    if n_fail == 0:
        print("All good. Now:  pip freeze > requirements.lock.txt  and commit it.")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
