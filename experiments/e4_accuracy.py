"""
E4 - Accuracy of FP8 vs BF16 with lm-evaluation-harness (Phase 5).

    python experiments/e4_accuracy.py                      # all models x precisions
    python experiments/e4_accuracy.py --models qwen3-4b --limit 200   # quick, subset
Results: results/e4/<model>_<precision>/...  (parsed by analysis/plot_e4.py)

Same vLLM flags as serving, so accuracy matches what the benchmark served.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402

TASKS_FEWSHOT = "gsm8k,mmlu"     # 5-shot
TASKS_PPL = "wikitext"           # perplexity, no few-shot


def model_args(m: str, p: str) -> str:
    """vLLM engine settings for lm-eval: the same precision options as the served model."""
    a = [f"pretrained={C.MODELS[m]['hf']}", "gpu_memory_utilization=0.85",
         f"max_model_len={C.MODELS[m].get('max_model_len', C.MAX_MODEL_LEN)}", "seed=0"]
    a += [f"{k}={v}" for k, v in C.ENGINE_ARGS[p].items()]   # dtype, quantization, kv_cache_dtype
    return ",".join(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.STUDY_MODELS)
    ap.add_argument("--precisions", nargs="+", default=C.MAIN_PRECISIONS)
    ap.add_argument("--limit", type=int, default=None, help="examples per task (subset)")
    a = ap.parse_args()
    common.reset_gpu_state()
    for m in a.models:
        for p in a.precisions:
            for tasks, shots, tag in [(TASKS_FEWSHOT, 5, "fewshot"), (TASKS_PPL, None, "ppl")]:
                out = C.RESULTS / "e4" / f"{m}_{p}" / tag
                if list(out.rglob("results*.json")):
                    common.log(f"skip (done): {out}")
                    continue
                out.mkdir(parents=True, exist_ok=True)
                cmd = ["lm_eval", "--model", "vllm", "--model_args", model_args(m, p),
                       "--tasks", tasks, "--batch_size", "auto", "--output_path", str(out)]
                if shots:
                    cmd += ["--num_fewshot", str(shots)]
                if a.limit and tag == "fewshot":
                    cmd += ["--limit", str(a.limit)]
                common.log("$ " + " ".join(cmd))
                with open(out / "lm_eval.log", "w") as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    main()
