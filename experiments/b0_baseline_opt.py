"""
B0 - BASELINE: reproduce Recasens et al. ("Mind the Memory Gap", CLOUD 2025) on THIS setup,
then add what they did not measure: energy.  Run it after Phase 1, BEFORE E1.

Same setting as the paper:  OPT-1.3B, FP16, --max-model-len 2048, ShareGPT, one replica,
batch sweep 1 ... 512.  Every run also records GPU power every 50 ms (as in all experiments).

What it shows (analysis/plot_b0.py):
  1. VALIDATION  - the throughput curve has the same shape as in the paper: it stops rising
                   at a similar batch size, with most of the KV cache still empty
                   (paper: B = 96 gives 83.13 % of max throughput using 16.32 % of the KV cache).
  2. EXTENSION   - the same curve in J/token: what the memory-bound plateau costs in energy.
  3. STARTING POINT - the energy and throughput every later experiment improves on.

    python experiments/b0_baseline_opt.py --dry-run     # print the plan
    python experiments/b0_baseline_opt.py               # run (resumable)
    python analysis/plot_b0.py                          # Table B0-1, B0-2, Figure B0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402

EXP = "b0"


def prompts_for(batch: int) -> int:
    # same rule as E1: small batches are slow, so fewer prompts (each run lasts minutes)
    return min(C.NUM_PROMPTS, max(100, C.PROMPTS_PER_BATCH * batch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", type=int, default=C.BATCH_SIZES)
    ap.add_argument("--repeats", type=int, default=C.REPEATS["b0"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m, p = C.BASELINE_MODEL, C.BASELINE_PRECISION

    print(f"B0 baseline: {m} {p}, {len(a.batches)} batch sizes x {a.repeats} repeats")
    if a.dry_run:
        for b in a.batches:
            print(f"  B={b:4d}  prompts={prompts_for(b)}")
        print("  command:", " ".join(common.serve_cmd(m, p, C.REPLICA_BASE_PORT, a.batches[0],
                                                      C.GPU_MEM_TOTAL_FRACTION)))
        return

    common.reset_gpu_state()
    for b in a.batches:
        todo = [r for r in range(a.repeats)
                if not common.is_done(C.RESULTS / EXP / common.run_id(m=m, p=p, b=b, rep=r))]
        if not todo:
            continue
        common.log(f"B0 {m} {p} B={b}: repeats {todo}")
        try:
            with common.serving(m, p, replicas=1, max_num_seqs=b, tag=f"b0_{b}") as ports:
                for r in todo:
                    rid = common.run_id(m=m, p=p, b=b, rep=r)
                    common.measure(C.RESULTS / EXP / rid,
                                   {"exp": EXP, "model": m, "precision": p, "batch": b,
                                    "replicas": 1, "sharing": "timeslice", "sm_clock": None,
                                    "power_cap": C.DEFAULT_POWER_CAP, "rep": r},
                                   m, ports, num_prompts=prompts_for(b))
        except common.ReplicaStartError as e:
            common.log(f"B0 skip B={b}: {e}")
    print("Next: python analysis/plot_b0.py")


if __name__ == "__main__":
    main()
