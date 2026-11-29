"""
E5 - Latency under realistic load: Poisson arrivals at fixed request rates (Phase 6).

Compares, per model:
    baseline : BF16, 1 replica, MAX batch, default clock
    best     : results/best_setup.json, at the energy-optimal clock from E3
               (pass it with --best-clock, e.g. 1185; default = no lock)

    python experiments/e5_latency_load.py --models qwen3-4b llama3.1-8b --best-clock 1185
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402
from experiments.e3_energy import setups_for  # noqa: E402

EXP = "e5"


def prompts_for(rate) -> int:
    if rate == "inf":
        return C.NUM_PROMPTS
    return int(min(C.NUM_PROMPTS, max(300, 120 * float(rate))))   # ~2-5 min per run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[C.MAIN_MODEL, "llama3.1-8b"])
    ap.add_argument("--rates", nargs="+", default=[str(r) for r in C.REQUEST_RATES])
    ap.add_argument("--best-clock", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=C.REPEATS["e5"])
    a = ap.parse_args()
    best = json.loads((C.RESULTS / "best_setup.json").read_text())

    for m in a.models:
        for setup, cfg in setups_for(m, best).items():
            clk = a.best_clock if setup == "best" else None
            try:
                with common.serving(m, cfg["precision"], replicas=cfg["replicas"],
                                    max_num_seqs=cfg["batch"], sharing=cfg["sharing"],
                                    tag=f"e5_{m}_{setup}") as ports:
                    requested = common.lock_sm_clock(clk)
                    for rate in a.rates:
                        for r in range(a.repeats):
                            rid = common.run_id(m=m, setup=setup, rate=rate, rep=r)
                            common.measure(C.RESULTS / EXP / rid,
                                           {"exp": EXP, "model": m, "setup": setup, **cfg,
                                            "sm_clock": requested,
                                            "power_cap": C.DEFAULT_POWER_CAP,
                                            "rate": rate, "rep": r},
                                           m, ports, num_prompts=prompts_for(rate), rate=rate)
            except common.ReplicaStartError as e:
                common.log(f"E5 skip {m} {setup}: {e}")
            finally:
                common.reset_gpu_state()


if __name__ == "__main__":
    main()
