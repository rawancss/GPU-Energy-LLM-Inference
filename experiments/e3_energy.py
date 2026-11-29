"""
E3 - Energy: SM clock locking vs power capping (Phase 4).

For every model, two setups:
    baseline : BF16, 1 replica, MAX batch, time-slicing
    best     : from results/best_setup.json (FP8 + Bopt + replicas)
Clock sweep (power cap at default) and power-cap sweep (clock at default).
The servers start ONCE per setup; only the clock / cap changes between runs.

    python experiments/e3_energy.py --models qwen3-4b
    python experiments/e3_energy.py --dry-run
Needs sudo for nvidia-smi -lgc / -pl. Clocks and cap are reset at the end.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402

EXP = "e3"


def setups_for(m: str, best: dict) -> dict:
    s = {"baseline": {"precision": "bf16", "batch": C.MAX_BATCH, "replicas": 1,
                      "sharing": "timeslice"}}
    if m in best:
        b = best[m]
        s["best"] = {k: b[k] for k in ["precision", "batch", "replicas", "sharing"]}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.STUDY_MODELS)
    ap.add_argument("--clocks", nargs="+", default=[str(c) for c in C.SM_CLOCKS])
    ap.add_argument("--caps", nargs="+", type=int, default=C.POWER_CAPS)
    ap.add_argument("--repeats", type=int, default=C.REPEATS["e3"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    clocks = [None if c in ("None", "default") else int(c) for c in a.clocks]

    best = json.loads((C.RESULTS / "best_setup.json").read_text())
    # (knob, sm_clock, power_cap): clock sweep at default cap, cap sweep at default clock
    points = [("clock", c, C.DEFAULT_POWER_CAP) for c in clocks] + \
             [("cap", None, w) for w in a.caps if w != C.DEFAULT_POWER_CAP]

    for m in a.models:
        for setup, cfg in setups_for(m, best).items():
            if a.dry_run:
                print(f"{m} {setup} {cfg}: {len(points)} points x {a.repeats} repeats")
                continue
            try:
                with common.serving(m, cfg["precision"], replicas=cfg["replicas"],
                                    max_num_seqs=cfg["batch"], sharing=cfg["sharing"],
                                    tag=f"e3_{m}_{setup}") as ports:
                    for knob, clk, cap in points:
                        requested = None
                        for r in range(a.repeats):
                            rid = common.run_id(m=m, setup=setup, clk=clk, cap=cap, rep=r)
                            out = C.RESULTS / EXP / rid
                            if common.is_done(out):
                                continue
                            if r == 0 or requested is None:
                                common.set_power_cap(cap)
                                requested = common.lock_sm_clock(clk)
                            common.measure(out, {"exp": EXP, "model": m, "setup": setup,
                                                 "knob": knob, **cfg,
                                                 "sm_clock": requested, "power_cap": cap,
                                                 "rep": r}, m, ports)
                        common.reset_gpu_state()
            except common.ReplicaStartError as e:
                common.log(f"E3 skip {m} {setup}: {e}")
            finally:
                common.reset_gpu_state()


if __name__ == "__main__":
    main()
