"""
E1 - Throughput plateau: batch-size sweep, 1 replica, default clock (Phase 2).

For every model x precision x batch size B:
    start 1 vLLM server with --max-num-seqs B  ->  2000 ShareGPT prompts (fewer at small B)
    record throughput, latency, power, energy, actual batch and KV-cache use.

    python experiments/e1_batch_sweep.py                         # everything
    python experiments/e1_batch_sweep.py --models qwen3-4b       # main model first
    python experiments/e1_batch_sweep.py --dry-run               # print the plan only

Resumable: finished runs are skipped, so you can stop and restart at any time.
Next step: python experiments/e1_bca.py   (computes Bopt from these results)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402

EXP = "e1"


def prompts_for(batch: int) -> int:
    # small batches are slow; scale prompts so each run lasts minutes, not an hour
    return min(C.NUM_PROMPTS, max(100, C.PROMPTS_PER_BATCH * batch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.STUDY_MODELS)
    ap.add_argument("--precisions", nargs="+", default=C.MAIN_PRECISIONS)
    ap.add_argument("--batches", nargs="+", type=int, default=C.BATCH_SIZES)
    ap.add_argument("--repeats", type=int, default=C.REPEATS["e1"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    plan = [(m, p, b) for m in a.models for p in a.precisions for b in a.batches]
    print(f"E1: {len(plan)} configurations x {a.repeats} repeats")
    if a.dry_run:
        for m, p, b in plan:
            print(f"  {m:12s} {p:7s} B={b:4d}  prompts={prompts_for(b)}")
        return

    common.reset_gpu_state()
    for m, p, b in plan:
        todo = [r for r in range(a.repeats)
                if not common.is_done(C.RESULTS / EXP / common.run_id(m=m, p=p, b=b, rep=r))]
        if not todo:
            continue
        common.log(f"E1 {m} {p} B={b}: repeats {todo}")
        try:
            with common.serving(m, p, replicas=1, max_num_seqs=b, tag=f"e1_{m}_{p}_{b}") as ports:
                for r in todo:
                    rid = common.run_id(m=m, p=p, b=b, rep=r)
                    common.measure(C.RESULTS / EXP / rid,
                                   {"exp": EXP, "model": m, "precision": p, "batch": b,
                                    "replicas": 1, "sharing": "timeslice", "sm_clock": None,
                                    "power_cap": C.DEFAULT_POWER_CAP, "rep": r},
                                   m, ports, num_prompts=prompts_for(b))
        except common.ReplicaStartError as e:
            common.log(f"E1 skip {m} {p} B={b}: {e}")


if __name__ == "__main__":
    main()
