"""
Phase 1 - sanity + noise check: the same configuration 5 times, report the spread.
If throughput or energy vary by more than ~3 %, find the cause before running E1.

    python experiments/p1_noise_check.py

Same settings as an E1 run (BF16, batch 256, NUM_PROMPTS = 2,000 prompts, so each run lasts
about as long as in E1). Runs 0-2 share one server; the server is then RESTARTED and runs
3-4 use the new one, because E1 starts a fresh server for every configuration and the noise
must include that source too. The CV of mJ/token is the "noise ruler" of the thesis.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402
from analysis.parse import load_runs  # noqa: E402

BATCH = 256
GROUPS = [range(0, 3), range(3, 5)]      # server 1: reps 0-2, server 2: reps 3-4


def main():
    exp = "p1_noise"
    common.reset_gpu_state()
    for g, reps in enumerate(GROUPS):
        with common.serving(C.MAIN_MODEL, "bf16", replicas=1, max_num_seqs=BATCH,
                            tag=f"{exp}_server{g}") as ports:
            for rep in reps:
                rid = common.run_id(m=C.MAIN_MODEL, p="bf16", b=BATCH, rep=rep)
                common.measure(C.RESULTS / exp / rid,
                               {"exp": exp, "model": C.MAIN_MODEL, "precision": "bf16",
                                "replicas": 1, "batch": BATCH, "sharing": "timeslice",
                                "sm_clock": None, "power_cap": C.DEFAULT_POWER_CAP,
                                "rep": rep, "server": g},
                               C.MAIN_MODEL, ports, num_prompts=C.NUM_PROMPTS)
    df = load_runs(exp)
    for col in ["output_tok_s", "mJ_per_tok", "tok_per_J", "avg_power_W", "window_s"]:
        s = df[col]
        print(f"{col:14s} mean={s.mean():10.2f}  CV={100 * s.std() / s.mean():5.2f} %")
    if "server" in df:
        by = df.groupby("server")["mJ_per_tok"].median()
        print("mJ/token median per server:", ", ".join(f"{k}: {v:.2f}" for k, v in by.items()))
    print("OK if every CV is below ~3 %. Write the CV of mJ_per_tok in Table 3-6.")


if __name__ == "__main__":
    main()
