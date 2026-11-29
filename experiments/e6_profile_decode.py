"""
E6 helper - fixed decode workload for profiling. Run under nsys or ncu by e6_profile.sh.
Default config.DECODE_IN_LEN input / DECODE_OUT_LEN output tokens per prompt (220 / 210,
the measured ShareGPT means); E6b uses the same lengths, so bytes and joules match.

    python experiments/e6_profile_decode.py <batch> <bf16|fp8w|fp8kv|fp8wkv> [model_key]

enforce_eager=True turns off CUDA graphs so every kernel is visible to the profiler.
NEVER use profiled runs for throughput or energy numbers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

import os  # noqa: E402

B = int(sys.argv[1])
prec = sys.argv[2]
model_key = sys.argv[3] if len(sys.argv) > 3 else C.MAIN_MODEL
IN_LEN = int(os.environ.get("IN_LEN", C.DECODE_IN_LEN))
OUT_LEN = int(os.environ.get("OUT_LEN", C.DECODE_OUT_LEN))

from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model=C.MODELS[model_key]["hf"], max_num_seqs=B,
          max_model_len=C.MODELS[model_key].get("max_model_len", C.MAX_MODEL_LEN),
          enforce_eager=True, enable_prefix_caching=False,
          max_num_batched_tokens=C.MAX_NUM_BATCHED_TOKENS,
          gpu_memory_utilization=0.85, seed=0, **C.ENGINE_ARGS[prec])
prompts = [{"prompt_token_ids": [100 + (i % 1000)] * IN_LEN} for i in range(B)]
params = SamplingParams(max_tokens=OUT_LEN, ignore_eos=True, temperature=0.0)
llm.generate(prompts[:min(B, 4)], SamplingParams(max_tokens=8))     # warm-up
llm.generate(prompts, params)
print("profiled decode done")
