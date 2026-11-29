"""
common.py - shared machinery for all experiments.

  * GPU control: SM clock locking, power capping (nvidia-smi, needs sudo)
  * MPS daemon start/stop
  * Launching R vLLM replicas (one process per replica, own port)
  * nginx round-robin router on port 8000 in front of the replicas
  * NVML power logger + vLLM /metrics poller around every measured run
  * `vllm bench serve` runs, with resume (a finished run is never repeated)

Every experiment script only combines these pieces.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import config as C

# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
C.LOGS.mkdir(parents=True, exist_ok=True)
_RUNNER_LOG = C.LOGS / "runner.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(_RUNNER_LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, sudo=False, check=True, **kw) -> subprocess.CompletedProcess:
    if sudo and C.USE_SUDO:
        cmd = ["sudo", "-n"] + list(cmd)
    log("$ " + " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=check, text=True, capture_output=True, **kw)


def run_id(**kw) -> str:
    """Deterministic folder name from the run settings, e.g. m-qwen3-4b_p-bf16_b-32_rep-0"""
    parts = []
    for k, v in kw.items():
        v = "def" if v is None else str(v)
        parts.append(f"{k}-{re.sub(r'[^A-Za-z0-9.]+', '', v)}")
    return "_".join(parts)


def is_done(out_dir: Path) -> bool:
    return (out_dir / "bench.json").exists() and (out_dir / "meta.json").exists()


# ----------------------------------------------------------------------------
# GPU control (clock locking, power cap)
# ----------------------------------------------------------------------------
def supported_sm_clocks() -> list[int]:
    r = sh(["nvidia-smi", "-i", str(C.GPU_INDEX),
            "--query-supported-clocks=graphics", "--format=csv,noheader,nounits"], check=False)
    vals = sorted({int(x) for x in re.findall(r"\d+", r.stdout)})
    return vals


def snap_clock(mhz: int) -> int:
    clocks = supported_sm_clocks()
    return min(clocks, key=lambda c: abs(c - mhz)) if clocks else mhz


def lock_sm_clock(mhz: int | None) -> int | None:
    """Lock SM clock (None = reset to default boost). Returns the value requested."""
    if mhz is None:
        sh(["nvidia-smi", "-i", str(C.GPU_INDEX), "-rgc"], sudo=True)
        return None
    f = snap_clock(mhz)
    sh(["nvidia-smi", "-i", str(C.GPU_INDEX), "-lgc", f"{f},{f}"], sudo=True)
    return f


def set_power_cap(watts: int) -> None:
    sh(["nvidia-smi", "-i", str(C.GPU_INDEX), "-pl", str(watts)], sudo=True)


def reset_gpu_state(strict: bool = False) -> None:
    """Default clock + default power limit. Without sudo this fails; experiments that do not
    change clocks (E1, E2, E4) only warn, E3 calls it with strict=True and stops."""
    try:
        lock_sm_clock(None)
        set_power_cap(C.DEFAULT_POWER_CAP)
    except subprocess.CalledProcessError as e:
        if strict:
            raise
        log(f"WARNING: could not reset clocks/power limit ({e.stderr.strip() if e.stderr else e}); "
            f"continuing with the current GPU settings")


def gpu_mem_used_gb() -> float:
    r = sh(["nvidia-smi", "-i", str(C.GPU_INDEX), "--query-gpu=memory.used",
            "--format=csv,noheader,nounits"], check=False)
    try:
        return float(r.stdout.strip().splitlines()[0]) / 1024
    except Exception:
        return 0.0


def wait_gpu_free(limit_gb=2.0, timeout=180) -> None:
    t0 = time.time()
    while gpu_mem_used_gb() > limit_gb and time.time() - t0 < timeout:
        time.sleep(3)


# ----------------------------------------------------------------------------
# MPS
# ----------------------------------------------------------------------------
def mps_env() -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(C.GPU_INDEX)
    env["CUDA_MPS_PIPE_DIRECTORY"] = C.MPS_PIPE_DIR
    env["CUDA_MPS_LOG_DIRECTORY"] = C.MPS_LOG_DIR
    return env


def start_mps() -> None:
    Path(C.MPS_PIPE_DIR).mkdir(parents=True, exist_ok=True)
    Path(C.MPS_LOG_DIR).mkdir(parents=True, exist_ok=True)
    sh(["nvidia-cuda-mps-control", "-d"], env=mps_env())
    time.sleep(2)


def stop_mps() -> None:
    subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True,
                   env=mps_env(), capture_output=True)
    time.sleep(2)


# ----------------------------------------------------------------------------
# nginx router
# ----------------------------------------------------------------------------
NGINX_DIR = Path("/tmp/nginx_thesis")


def _nginx_conf(ports: list[int]) -> Path:
    NGINX_DIR.mkdir(parents=True, exist_ok=True)
    for d in ["cb", "proxy", "fcgi", "uwsgi", "scgi"]:
        (NGINX_DIR / d).mkdir(exist_ok=True)
    servers = "\n".join(f"    server 127.0.0.1:{p};" for p in ports)
    conf = f"""
worker_processes auto;
pid {NGINX_DIR}/nginx.pid;
error_log {NGINX_DIR}/error.log warn;
events {{ worker_connections 8192; }}
http {{
  access_log off;
  client_body_temp_path {NGINX_DIR}/cb;
  proxy_temp_path {NGINX_DIR}/proxy;
  fastcgi_temp_path {NGINX_DIR}/fcgi;
  uwsgi_temp_path {NGINX_DIR}/uwsgi;
  scgi_temp_path {NGINX_DIR}/scgi;
  upstream vllm_replicas {{
{servers}
    keepalive 512;
  }}
  server {{
    listen {C.ROUTER_PORT};
    location / {{
      proxy_pass http://vllm_replicas;
      proxy_http_version 1.1;
      proxy_set_header Connection "";
      proxy_buffering off;
      proxy_read_timeout 3600s;
      proxy_send_timeout 3600s;
    }}
  }}
}}
"""
    path = NGINX_DIR / "nginx.conf"
    path.write_text(conf)
    return path


def start_router(ports: list[int]) -> None:
    conf = _nginx_conf(ports)
    stop_router()
    sh(["nginx", "-p", str(NGINX_DIR), "-e", str(NGINX_DIR / "error.log"), "-c", str(conf)])
    time.sleep(1)


def stop_router() -> None:
    conf = NGINX_DIR / "nginx.conf"
    if conf.exists():
        subprocess.run(["nginx", "-p", str(NGINX_DIR), "-e", str(NGINX_DIR / "error.log"),
                        "-c", str(conf), "-s", "stop"], capture_output=True)
        time.sleep(1)


# ----------------------------------------------------------------------------
# vLLM replicas
# ----------------------------------------------------------------------------
class ReplicaStartError(RuntimeError):
    """A replica did not start (usually: not enough GPU memory)."""


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def serve_cmd(model_key, precision, port, max_num_seqs, mem_util) -> list[str]:
    """The exact `vllm serve` command every experiment uses (also checked by p1_preflight)."""
    return [C.VLLM_BIN, "serve", C.MODELS[model_key]["hf"], "--port", str(port),
            *C.PRECISIONS[precision]["flags"],
            "--max-model-len", str(C.MODELS[model_key].get("max_model_len", C.MAX_MODEL_LEN)),
            "--max-num-seqs", str(max_num_seqs),
            "--gpu-memory-utilization", f"{mem_util:.3f}",
            *C.EXTRA_SERVE_FLAGS]


def _launch_one(model_key, precision, port, max_num_seqs, mem_util, env, tag):
    cmd = serve_cmd(model_key, precision, port, max_num_seqs, mem_util)
    logf = open(C.LOGS / f"{tag}_replica{port}.log", "w")
    log("launch: " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    p._logfile = logf  # keep a handle so we can close it later
    return p


_BACKEND = {}          # port -> attention backend reported in that server's log


def attention_backend_from_log(path) -> str | None:
    """vLLM logs the attention backend it picked, e.g. 'Using FlashAttention backend' or
    'Using FLASHINFER backend'. It decides the FP8-KV path, so it is saved in meta.json."""
    try:
        txt = Path(path).read_text(errors="ignore")
    except OSError:
        return None
    m = re.findall(r"Using ([A-Za-z0-9_ .\-]+?) backend", txt)
    return m[-1].strip() if m else None


def _wait_ready(p, port, timeout) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:          # process died (e.g. OOM)
            return False
        if _healthy(port):
            return True
        time.sleep(5)
    return False


def _kill(p) -> None:
    if p.poll() is None:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            p.wait(timeout=60)
        except Exception:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
    try:
        p._logfile.close()
    except Exception:
        pass


@contextmanager
def serving(model_key: str, precision: str, replicas: int = 1,
            max_num_seqs: int = C.MAX_BATCH, sharing: str = "timeslice", tag: str = "run"):
    """
    Start `replicas` vLLM servers (+ MPS if sharing == 'mps') + nginx on port 8000.
    Yields the list of replica ports. Always tears everything down on exit.
    Raises ReplicaStartError if any replica fails to start (memory limit reached).
    """
    mem_util = C.GPU_MEM_TOTAL_FRACTION / replicas
    use_mps = sharing == "mps" and replicas >= 1
    env = mps_env() if use_mps else os.environ.copy()
    if not use_mps:
        env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    procs, ports = [], []
    stop_router()
    stop_mps()                      # make sure no stale daemon is around
    wait_gpu_free()
    try:
        if use_mps:
            start_mps()
        for i in range(replicas):
            port = C.REPLICA_BASE_PORT + i
            p = _launch_one(model_key, precision, port, max_num_seqs, mem_util, env, tag)
            procs.append(p)
            ports.append(port)
            # start replicas ONE AT A TIME: vLLM measures free memory at start-up
            if not _wait_ready(p, port, C.SERVER_START_TIMEOUT_S):
                raise ReplicaStartError(f"replica {i + 1}/{replicas} on port {port} failed "
                                        f"(see logs/{tag}_replica{port}.log)")
            p._logfile.flush()
            _BACKEND[port] = attention_backend_from_log(C.LOGS / f"{tag}_replica{port}.log")
            log(f"replica {i + 1}/{replicas} ready on :{port} "
                f"(attention backend: {_BACKEND[port] or 'not found in log'})")
        start_router(ports)
        yield ports
    finally:
        stop_router()
        for p in procs:
            _kill(p)
        if use_mps:
            stop_mps()
        wait_gpu_free()


# ----------------------------------------------------------------------------
# measurement: power logger + /metrics poller + vllm bench serve
# ----------------------------------------------------------------------------
class MetricsPoller(threading.Thread):
    """Polls each replica's /metrics: running requests (actual batch) and KV-cache use."""

    NAMES_RUNNING = ("vllm:num_requests_running",)
    NAMES_KV = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")

    def __init__(self, ports, out_csv, interval=C.METRICS_POLL_S):
        super().__init__(daemon=True)
        self.ports, self.out_csv, self.interval = ports, out_csv, interval
        self._stop_evt = threading.Event()

    @staticmethod
    def _value(text, names):
        total, found = 0.0, False
        for line in text.splitlines():
            if line.startswith("#"):
                continue
            for n in names:
                if line.startswith(n + "{") or line.startswith(n + " "):
                    try:
                        total += float(line.rsplit(" ", 1)[1])
                        found = True
                    except ValueError:
                        pass
        return total if found else float("nan")

    def run(self):
        with open(self.out_csv, "w") as f:
            f.write("t,port,running,kv_usage\n")
            while not self._stop_evt.is_set():
                for port in self.ports:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics",
                                                    timeout=2) as r:
                            txt = r.read().decode()
                        f.write(f"{time.time():.3f},{port},"
                                f"{self._value(txt, self.NAMES_RUNNING)},"
                                f"{self._value(txt, self.NAMES_KV)}\n")
                    except Exception:
                        pass
                f.flush()
                self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=10)


def _bench_cmd(model_key, num_prompts, rate, out_dir: Path, filename="bench.json"):
    return [C.VLLM_BIN, "bench", "serve", "--backend", "vllm",
            "--model", C.MODELS[model_key]["hf"],
            "--base-url", f"http://127.0.0.1:{C.ROUTER_PORT}",
            "--dataset-name", "sharegpt", "--dataset-path", str(C.SHAREGPT_PATH),
            "--num-prompts", str(num_prompts), "--request-rate", str(rate),
            "--seed", "0", "--save-result", "--result-dir", str(out_dir),
            "--result-filename", filename, *C.BENCH_EXTRA_FLAGS]


def warmup(model_key: str, n: int = C.WARMUP_PROMPTS) -> None:
    tmp = C.LOGS / "warmup"
    tmp.mkdir(exist_ok=True)
    subprocess.run(_bench_cmd(model_key, n, "inf", tmp, "warmup.json"),
                   capture_output=True, text=True)


def measure(out_dir: Path, meta: dict, model_key: str, ports: list[int],
            num_prompts: int = C.NUM_PROMPTS, rate="inf", do_warmup=True) -> bool:
    """One measured run. Skips if it already exists. Returns True on success."""
    out_dir = Path(out_dir)
    if is_done(out_dir):
        log(f"skip (done): {out_dir}")
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    if do_warmup:
        # fill every replica's batch at least twice, so all batch shapes / CUDA graphs are hot
        full = int(meta.get("batch") or 0) * int(meta.get("replicas") or 1)
        warmup(model_key, min(1000, max(C.WARMUP_PROMPTS, 2 * full)))

    logger = subprocess.Popen([sys.executable, str(C.ROOT / "power_logger.py"),
                               str(out_dir / "power.csv"), str(C.GPU_INDEX)])
    poller = MetricsPoller(ports, out_dir / "metrics.csv")
    poller.start()
    time.sleep(3)
    t_start = time.time()
    r = subprocess.run(_bench_cmd(model_key, num_prompts, rate, out_dir),
                       capture_output=True, text=True)
    t_end = time.time()
    time.sleep(3)
    poller.stop()
    logger.send_signal(signal.SIGTERM)
    logger.wait(timeout=30)
    (out_dir / "bench_stdout.txt").write_text(r.stdout + "\n" + r.stderr)

    ok = r.returncode == 0 and (out_dir / "bench.json").exists()
    meta = dict(meta, bench_start=t_start, bench_end=t_end, num_prompts=num_prompts,
                max_num_batched_tokens=C.MAX_NUM_BATCHED_TOKENS,
                attention_backend=_BACKEND.get(ports[0]) if ports else None,
                request_rate=str(rate), ok=ok, gpu=C.GPU["name"])
    if ok:
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        log(f"done: {out_dir.name}")
    else:
        log(f"FAILED bench: {out_dir} (see bench_stdout.txt)")
    time.sleep(C.COOLDOWN_S)
    return ok


IDLE_WINDOW_S = 10        # length of one idle window
IDLE_SETTLE_S = 10        # first seconds dropped (GPU still leaving a busy P-state)
IDLE_CV_WARN_PCT = 5.0    # windows varying more than this -> GPU probably not idle


def idle_stats(df, window_s=IDLE_WINDOW_S, settle_s=IDLE_SETTLE_S) -> dict:
    """Robust idle power from a power_logger CSV.

    The trace is cut into fixed windows; each window gives its mean power.
    Reported idle power = MEDIAN of the window means, so a short spike
    (a driver task, another process waking up) moves one window, not the result.
    The spread across windows (std, CV) tells how stable idle really is.
    """
    import numpy as np
    t = df["t"].to_numpy() - df["t"].iloc[0]
    keep = t >= settle_s
    t, p = t[keep] - settle_s, df["power_W"].to_numpy()[keep]
    dt = float(np.median(np.diff(t)))
    win = (t // window_s).astype(int)
    full = [w for w in np.unique(win) if (win == w).sum() >= 0.8 * window_s / dt]
    means = np.array([p[win == w].mean() for w in full])
    if len(means) < 3:
        raise RuntimeError(f"only {len(means)} full idle windows; record longer")
    med, sd = float(np.median(means)), float(means.std(ddof=1))
    mad = float(np.median(np.abs(means - med))) * 1.4826   # robust std: ignores one odd window
    return {"idle_power_W": med,
            "idle_min_window_W": float(means.min()),
            "idle_max_window_W": float(means.max()),
            "idle_std_W": sd,
            "idle_cv_pct": 100 * sd / med,
            "idle_robust_cv_pct": 100 * mad / med,
            "n_windows": int(len(means)),
            "window_s": window_s, "settle_s": settle_s,
            "sample_interval_ms": dt * 1000}


def measure_idle_power(seconds=130) -> float:
    """Record idle power (no servers running). Saves results/idle_power.json.

    seconds includes the settle period: 130 s -> 10 s dropped + 12 windows of 10 s.
    """
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if busy:
        log(f"WARNING: processes are using the GPU, idle power will be too high:\n{busy}")
    out = C.RESULTS / "idle"
    out.mkdir(parents=True, exist_ok=True)
    logger = subprocess.Popen([sys.executable, str(C.ROOT / "power_logger.py"),
                               str(out / "power.csv"), str(C.GPU_INDEX)])
    time.sleep(seconds)
    logger.send_signal(signal.SIGTERM)
    logger.wait()
    import pandas as pd
    s = idle_stats(pd.read_csv(out / "power.csv"))
    s.update(t=time.time(), gpu_processes=busy or None)
    (C.RESULTS / "idle_power.json").write_text(json.dumps(s, indent=2))
    log(f"idle power = {s['idle_power_W']:.1f} W (median of {s['n_windows']} x "
        f"{s['window_s']} s windows; range {s['idle_min_window_W']:.1f}-"
        f"{s['idle_max_window_W']:.1f} W, CV {s['idle_cv_pct']:.1f}%, "
        f"robust CV {s['idle_robust_cv_pct']:.1f}%)")
    if s["idle_max_window_W"] > 1.10 * s["idle_power_W"]:
        log("note: at least one window was >10% above the median (a short spike); "
            "the median ignores it")
    if s["idle_robust_cv_pct"] > IDLE_CV_WARN_PCT or busy:
        log("WARNING: idle power is not stable - check that nothing else runs on the GPU "
            "and repeat:  python -c 'import common; common.measure_idle_power()'")
    return s["idle_power_W"]
