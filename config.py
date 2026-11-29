"""
config.py - one place for every setting of the thesis experiments.

Edit this file (not the experiment scripts) when something changes:
GPU specs, models, levels of each factor, paths, or vLLM flag names.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths  (set THESIS_OUT=/some/dir to write everything elsewhere, e.g. for the
#         synthetic dry-run in tests/)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("THESIS_OUT", ROOT))
RESULTS = OUT / "results"             # raw runs: results/<experiment>/<run_id>/
FIGURES = OUT / "figures"             # matplotlib output (PDF + PNG)
TABLES = OUT / "tables"               # CSV + LaTeX tables for the thesis
LOGS = OUT / "logs"                   # vLLM / nginx / MPS logs

# ShareGPT file (download before renting the GPU, see README)
SHAREGPT_PATH = ROOT / "data" / "ShareGPT_V3_unfiltered_cleaned_split.json"

# --------------------------------------------------------------------------
# GPU: NVIDIA H100 PCIe 80 GB (datasheet values, dense = no sparsity)
# Check yours with:  nvidia-smi -q
# --------------------------------------------------------------------------
GPU = {
    "name": "H100 PCIe 80GB",
    "mem_gb": 80,
    "bw_bytes_s": 2.0e12,          # HBM2e, 2.0 TB/s
    "peak_flops": {                # dense tensor-core peaks
        "bf16": 756e12,
        "fp8": 1513e12,
    },
    "tdp_w": 350,
}
GPU_INDEX = 0

# --------------------------------------------------------------------------
# Models (architecture numbers are used by the analytical roofline).
# VERIFY each against the model's config.json on Hugging Face:
#   num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim,
#   vocab_size, hidden_size, tie_word_embeddings
# params = ALL parameters (embedding and lm_head included).
# --------------------------------------------------------------------------
MODELS = {
    "qwen3-1.7b": {"hf": "Qwen/Qwen3-1.7B", "params": 1.7e9,
                    "layers": 28, "q_heads": 16, "kv_heads": 8, "head_dim": 128,
                    "vocab": 151936, "hidden": 2048, "tied": True},
    "qwen3-4b":   {"hf": "Qwen/Qwen3-4B", "params": 4.0e9,
                    "layers": 36, "q_heads": 32, "kv_heads": 8, "head_dim": 128,
                    "vocab": 151936, "hidden": 2560, "tied": True},
    "llama3.1-8b": {"hf": "meta-llama/Llama-3.1-8B-Instruct", "params": 8.0e9,
                    "layers": 32, "q_heads": 32, "kv_heads": 8, "head_dim": 128,
                    "vocab": 128256, "hidden": 4096, "tied": False},
    "qwen3-14b":  {"hf": "Qwen/Qwen3-14B", "params": 14.8e9,
                    "layers": 40, "q_heads": 40, "kv_heads": 8, "head_dim": 128,
                    "vocab": 151936, "hidden": 5120, "tied": False},
}
MAIN_MODEL = "qwen3-4b"
# models the experiments run by default (the baseline/validation model runs only in B0)
STUDY_MODELS = ["qwen3-1.7b", "qwen3-4b", "llama3.1-8b", "qwen3-14b"]

# B0 baseline: reproduce Recasens et al. (Paper 2) on THIS setup before anything new.
# Same model, FP16, max-model-len 2048, ShareGPT - then add energy, which they did not measure.
MODELS["opt-1.3b"] = {"hf": "facebook/opt-1.3b", "params": 1.3e9, "layers": 24,
                      "q_heads": 32, "kv_heads": 32, "head_dim": 64, "max_model_len": 2048,
                      "vocab": 50272, "hidden": 2048, "tied": True}
BASELINE_MODEL = "opt-1.3b"
BASELINE_PRECISION = "fp16"
# published values for OPT-1.3B (Recasens et al., CLOUD 2025) used for the comparison
PAPER2_OPT13 = {"bopt": 96, "thr_pct_of_max_at_bopt": 83.13, "kv_usage_pct_at_bopt": 16.32}

# --------------------------------------------------------------------------
# Precision levels -> vLLM flags, bytes per weight, bytes per KV value
# --------------------------------------------------------------------------
PRECISIONS = {
    # 2 x 2 design: weights {BF16, FP8} x KV cache {BF16, FP8}
    "bf16":     {"flags": ["--dtype", "bfloat16"],
                 "w_bytes": 2, "kv_bytes": 2, "compute": "bf16"},
    "fp8w":     {"flags": ["--dtype", "bfloat16", "--quantization", "fp8"],
                 "w_bytes": 1, "kv_bytes": 2, "compute": "fp8"},
    "fp8kv":    {"flags": ["--dtype", "bfloat16", "--kv-cache-dtype", "fp8"],
                 "w_bytes": 2, "kv_bytes": 1, "compute": "bf16"},
    "fp8wkv":   {"flags": ["--dtype", "bfloat16", "--quantization", "fp8",
                           "--kv-cache-dtype", "fp8"],
                 "w_bytes": 1, "kv_bytes": 1, "compute": "fp8"},
}
PRECISIONS["fp16"] = {"flags": ["--dtype", "float16"], "w_bytes": 2, "kv_bytes": 2,
                      "compute": "bf16"}          # Paper 2 used FP16 (B0 baseline only)
# the four precisions every experiment runs by default
MAIN_PRECISIONS = ["bf16", "fp8w", "fp8kv", "fp8wkv"]

# the same settings as Python keyword arguments for vllm.LLM(...) (E4 lm-eval, E6 profiling)
ENGINE_ARGS = {
    "bf16":   {"dtype": "bfloat16"},
    "fp8w":   {"dtype": "bfloat16", "quantization": "fp8"},
    "fp8kv":  {"dtype": "bfloat16", "kv_cache_dtype": "fp8"},
    "fp8wkv": {"dtype": "bfloat16", "quantization": "fp8", "kv_cache_dtype": "fp8"},
    "fp16":   {"dtype": "float16"},
}


def weight_bytes(model: str, precision: str, kind: str = "read") -> float:
    """Bytes of the weights.

    vLLM's --quantization fp8 quantizes the LINEAR layers only: the input embedding and
    lm_head stay in BF16 (2 bytes). In Qwen3-4B they are one tied matrix of
    vocab x hidden = 151,936 x 2,560 = 389 M parameters = 0.78 GB, so FP8-W weights are
    about 4.4 GB, not 4.0 GB.
        kind="memory": everything stored on the GPU (R_max in E2)
        kind="read"  : bytes read per decode step = linear layers + lm_head; the input
                       embedding is only gathered row by row (negligible), so an UNTIED
                       input embedding is not counted (roofline, E0, Table 19)
    """
    m, p = MODELS[model], PRECISIONS[precision]
    vh = m["vocab"] * m["hidden"]
    n_emb = 1 if m["tied"] else 2                 # embedding matrices stored
    linear = m["params"] - n_emb * vh
    if kind == "memory":
        return linear * p["w_bytes"] + n_emb * vh * 2
    return linear * p["w_bytes"] + vh * 2         # lm_head read once per step


PRECISION_LABEL = {"fp16": "FP16", "bf16": "BF16", "fp8w": "FP8-W", "fp8kv": "FP8-KV",
                   "fp8wkv": "FP8-W+KV"}
PRECISION_COLOR = {"fp16": "#2ca02c", "bf16": "#7f7f7f", "fp8w": "#1f77b4",
                   "fp8kv": "#9467bd", "fp8wkv": "#ff7f0e"}

# --------------------------------------------------------------------------
# Factor levels
# --------------------------------------------------------------------------
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 512]     # E1
MAX_BATCH = 512                                          # "MAX" setting
SM_CLOCKS = [None, 1590, 1185, 780, 390]                  # E3, None = default boost
POWER_CAPS = [350, 300, 250, 200]                         # E3, 350 = default
DEFAULT_POWER_CAP = 350
REQUEST_RATES = [1, 2, 4, 8, 16, "inf"]                   # E5
SHARING_MODES = ["mps", "timeslice"]                      # E2 (R >= 2)
MAX_REPLICAS_TRY = 8                                      # E2 hard upper bound
E2_PRECISIONS = ["bf16", "fp8wkv"]                        # E2: baseline + expected best of E1
REPLICA_OVERHEAD_GB = 1.5   # per vLLM process: CUDA context, activations, CUDA graphs (estimate)

# Repeats
REPEATS = {"b0": 3, "e1": 3, "e2": 5, "e3": 5, "e5": 3}

# BCA settings (Paper 2)
BCA_EPSILON = 0.1
SLO_REF_BATCH = 32            # SLO = factor x ITL at batch 32
SLO_FACTORS = {"strict": 2.0, "relaxed": 4.0}

# Workload
NUM_PROMPTS = 2000
MAX_MODEL_LEN = 4096
GPU_MEM_TOTAL_FRACTION = 0.90   # split between replicas: 0.90 / R
# Mean ShareGPT lengths measured in the preliminary E1 runs (thesis Table 3-4). The same
# values are used by E0 (roofline), E6 (ncu profile) and E6b (decode-only energy), so that
# bytes, predictions and joules all refer to the same decode context.
DECODE_IN_LEN = 220
DECODE_OUT_LEN = 210
AVG_CONTEXT_TOKENS = DECODE_IN_LEN + DECODE_OUT_LEN / 2   # mean context during decode = 325

# Energy window and cross-check
ENERGY_CHECK_WARN_PCT = 3.0     # counter vs trapezoid; preliminary data showed <= 2.8%

# Prompts per run in E1 / B0: small batches are slow, so they get fewer prompts:
#   n = min(NUM_PROMPTS, max(100, PROMPTS_PER_BATCH x B)), the FIRST n of the same seeded sample.
# The last wave drains (fewer than B requests running), so the analysis reports the
# EFFECTIVE batch (mean running requests in the window) next to the nominal one.
PROMPTS_PER_BATCH = 10
METRICS_POLL_S = 0.2            # /metrics polling period; sets the precision of the window end

# Timing
COOLDOWN_S = 30
SERVER_START_TIMEOUT_S = 900
WARMUP_PROMPTS = 32

# --------------------------------------------------------------------------
# vLLM / tools (check flag names against your pinned vLLM version!)
# --------------------------------------------------------------------------
VLLM_BIN = "vllm"
ROUTER_PORT = 8000
REPLICA_BASE_PORT = 8001
# --no-enable-prefix-caching: vLLM caches the prompt prefixes it has already seen. The
# warm-up and every repeat send the SAME ShareGPT prompts, so with caching ON later runs
# would skip prefill and look cheaper than the first one. OFF = every run does the same work.
# --max-num-batched-tokens: tokens one engine step may process. With chunked prefill
# (always on in vLLM V1) it sets the size of the prefill chunks, so it is FIXED here (and
# in the offline E6/E6b engines) instead of left to a version-dependent default.
MAX_NUM_BATCHED_TOKENS = 8192
EXTRA_SERVE_FLAGS = ["--seed", "0", "--no-enable-prefix-caching",
                     "--max-num-batched-tokens", str(MAX_NUM_BATCHED_TOKENS)]
# --ignore-eos: every request generates its full ShareGPT output length, so BF16 and
# FP8 runs produce exactly the same number of tokens (FP8 could otherwise stop earlier
# or later and bias tokens/s and tokens/J).
BENCH_EXTRA_FLAGS = ["--percentile-metrics", "ttft,tpot,itl,e2el",
                     "--metric-percentiles", "50,99", "--ignore-eos"]
MPS_PIPE_DIR = "/tmp/nvidia-mps"
MPS_LOG_DIR = "/tmp/nvidia-mps-log"
USE_SUDO = True   # clock locking / power limits need root
