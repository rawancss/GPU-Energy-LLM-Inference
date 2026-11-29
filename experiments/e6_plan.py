"""
E6 helper: read the nsys kernel summary of one (precision, batch) run and print
    <attention regex for ncu> <kernels per forward pass>
so that e6_profile.sh profiles THE attention kernel (not the KV-cache write kernel, whose
name also contains "flash") and places the all-kernel window in whole decode steps.

    python experiments/e6_plan.py results/e6/kern_qwen3-4b_bf16_b64 36
Every forward pass (prefill chunk or decode step) launches the attention kernel once per
layer, so: forward passes = attention launches / layers, and
           kernels per pass = all kernel launches / forward passes.
Prints nothing (exit 1) if the summary is missing or no attention kernel is found; the
shell script then keeps its defaults.
"""
import glob
import re
import sys

import pandas as pd

ATTN = re.compile(r"attn|attention|flash|paged", re.I)
# NOT the attention computation: the KV-cache write and block copies. Kept narrow on purpose:
# FlashInfer's decode kernel is called e.g. BatchDecodeWithPagedKVCacheKernel ("Cache"!).
NOT_ATTN = re.compile(r"reshape_and_cache|concat_and_cache|copy_blocks|swap_blocks|rotary", re.I)


def base_name(full: str) -> str:
    s = re.sub(r"^void\s+", "", str(full).strip())
    s = re.split(r"[<(]", s, maxsplit=1)[0]
    return s.split("::")[-1].strip()


def main():
    prefix, layers = sys.argv[1], int(sys.argv[2])
    files = sorted(glob.glob(prefix + "*.csv"))
    if not files:
        sys.exit(1)
    k = pd.read_csv(files[0])
    name_col = "Name" if "Name" in k else k.columns[-1]
    k["Instances"] = pd.to_numeric(k["Instances"], errors="coerce")
    k["base"] = k[name_col].map(base_name)
    cand = k[k["base"].str.contains(ATTN) & ~k["base"].str.contains(NOT_ATTN)]
    if cand.empty:
        sys.exit(1)
    # the attention kernel = most launches, then most total time
    tcol = [c for c in k.columns if c.startswith("Total Time")][0]
    att = cand.sort_values(["Instances", tcol], ascending=False).iloc[0]
    passes = att["Instances"] / layers
    per_pass = int(round(k["Instances"].sum() / passes))
    print(f"regex:{re.escape(att['base'])} {per_pass}")


if __name__ == "__main__":
    main()
