"""
E2 - Model replication at Bopt, with MPS and with time-slicing (Phase 3).

For every model x precision:
    1. reference: 1 replica at MAX batch (the deployment most people use)
    2. 1 replica at Bopt (strict and relaxed SLO)
    3. R = 2, 3, ... replicas at Bopt up to R_max (estimate below) or until a replica no
       longer starts, once with MPS and once with time-slicing

R_max = floor( 0.90 x 80 GB / (W + overhead + Bopt x KV per request) )
    W = weights in memory (config.weight_bytes, embedding/lm_head in BF16),
    overhead = config.REPLICA_OVERHEAD_GB,
    KV per request = KV per token x (DECODE_IN_LEN + DECODE_OUT_LEN).
A replica can START with less KV than Bopt requests need (vLLM then queues requests and
the real batch is smaller than Bopt), so the estimate is used as the upper bound.
Needs results/bopt.json from experiments/e1_bca.py.

    python experiments/e2_replication.py --models qwen3-4b
    python experiments/e2_replication.py --dry-run

Writes results/e2_max_replicas.json (Table 7). Resumable.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import common  # noqa: E402

EXP = "e2"
MAXR_FILE = C.RESULTS / "e2_max_replicas.json"


def r_max_estimate(m: str, p: str, batch: int) -> tuple[int, float]:
    mod, prec = C.MODELS[m], C.PRECISIONS[p]
    w_gb = C.weight_bytes(m, p, "memory") / 1e9        # embedding / lm_head stay BF16
    kv_tok = 2 * mod["layers"] * mod["kv_heads"] * mod["head_dim"] * prec["kv_bytes"]
    kv_req_gb = kv_tok * (C.DECODE_IN_LEN + C.DECODE_OUT_LEN) / 1e9
    per_replica = w_gb + C.REPLICA_OVERHEAD_GB + batch * kv_req_gb
    avail = C.GPU["mem_gb"] * C.GPU_MEM_TOTAL_FRACTION
    return max(1, int(avail // per_replica)), per_replica


def run_config(m, p, batch, R, sharing, slo, repeats) -> bool:
    """Returns False if the replicas did not fit."""
    todo = [r for r in range(repeats) if not common.is_done(
        C.RESULTS / EXP / common.run_id(m=m, p=p, b=batch, R=R, s=sharing, rep=r))]
    if not todo:
        return True
    common.log(f"E2 {m} {p} B={batch} R={R} {sharing} ({slo}): repeats {todo}")
    try:
        with common.serving(m, p, replicas=R, max_num_seqs=batch, sharing=sharing,
                            tag=f"e2_{m}_{p}_{batch}_{R}_{sharing}") as ports:
            for r in todo:
                rid = common.run_id(m=m, p=p, b=batch, R=R, s=sharing, rep=r)
                common.measure(C.RESULTS / EXP / rid,
                               {"exp": EXP, "model": m, "precision": p, "batch": batch,
                                "replicas": R, "sharing": sharing, "slo": slo,
                                "sm_clock": None, "power_cap": C.DEFAULT_POWER_CAP, "rep": r},
                               m, ports)
        return True
    except common.ReplicaStartError as e:
        common.log(f"E2 does not fit: {m} {p} B={batch} R={R} {sharing}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.STUDY_MODELS)
    ap.add_argument("--precisions", nargs="+", default=C.E2_PRECISIONS)
    ap.add_argument("--ignore-rmax", action="store_true",
                    help="try up to MAX_REPLICAS_TRY even above the R_max estimate")
    ap.add_argument("--modes", nargs="+", default=C.SHARING_MODES)
    ap.add_argument("--repeats", type=int, default=C.REPEATS["e2"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    bopt = json.loads((C.RESULTS / "bopt.json").read_text())
    maxr = json.loads(MAXR_FILE.read_text()) if MAXR_FILE.exists() else {}
    if not a.dry_run:
        common.reset_gpu_state()

    for m in a.models:
        for p in a.precisions:
            if m not in bopt or p not in bopt[m]:
                common.log(f"no Bopt for {m} {p} - run E1 first")
                continue
            if a.dry_run:
                for slo, v in bopt[m][p].items():
                    rmax, gb = r_max_estimate(m, p, v["bopt"])
                    print(f"{m} {p} {slo}: Bopt={v['bopt']}  per replica ~{gb:.1f} GB  "
                          f"-> R = 1..{rmax}")
                continue
            run_config(m, p, C.MAX_BATCH, 1, "timeslice", "max", a.repeats)
            done_batches = set()
            for slo, v in bopt[m][p].items():
                b = v["bopt"]
                if b in done_batches:          # strict and relaxed gave the same Bopt
                    continue
                done_batches.add(b)
                run_config(m, p, b, 1, "timeslice", slo, a.repeats)
                rmax, gb = r_max_estimate(m, p, b)
                top = C.MAX_REPLICAS_TRY if a.ignore_rmax else min(C.MAX_REPLICAS_TRY, rmax)
                common.log(f"E2 {m} {p} Bopt={b}: ~{gb:.1f} GB per replica -> R_max estimate {rmax}")
                for mode in a.modes:
                    R_fit = 1
                    for R in range(2, top + 1):
                        if not run_config(m, p, b, R, mode, slo, a.repeats):
                            break
                        R_fit = R
                    maxr.setdefault(m, {}).setdefault(p, {}).setdefault(slo, {})[mode] = R_fit
                    maxr[m][p][slo]["r_max_estimate"] = rmax
                    MAXR_FILE.write_text(json.dumps(maxr, indent=2))
    print("-> results/e2_max_replicas.json")


if __name__ == "__main__":
    main()
