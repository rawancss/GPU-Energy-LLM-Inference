"""
bca.py - Batching Configuration Advisor (Recasens et al., CLOUD 2025, Eq. 2).

DEFAULT = Paper 2's Equation 2 exactly ("absolute"):
    Bopt = argmax T(B)  subject to  (i)  L(B) <= SLO,  SLO = factor x ITL(32)
                                          (strict 2x, relaxed 4x)
                                    (ii) T(B) / (B x T(1)) > eps
Implemented as written: every measured B is checked against both constraints, and the
feasible B with the highest T(B) is returned.
criterion="marginal" is OUR variant (not in the paper): it stops at the first batch step
whose ADDED throughput is below eps x T(1) x (added requests). Report it only as a
sensitivity / alternative, and say so in the thesis.
"""
import numpy as np
import pandas as pd

import config as C


def bopt_for(curve: pd.DataFrame, slo_factor: float, eps: float = C.BCA_EPSILON,
             criterion: str = "absolute", itl_col: str = "itl_p50_ms",
             thr_col: str = "output_tok_s") -> dict:
    c = curve.sort_values("batch").reset_index(drop=True)
    T1 = c.loc[c["batch"] == c["batch"].min(), thr_col].iloc[0]
    ref = c.loc[(c["batch"] - C.SLO_REF_BATCH).abs().idxmin(), itl_col]
    slo = slo_factor * ref
    if criterion == "marginal":
        # our variant: stop at the first step whose ADDED throughput is too small
        best = int(c["batch"].iloc[0])
        for i in range(1, len(c)):
            b, b_prev = c.loc[i, "batch"], c.loc[i - 1, "batch"]
            eff = (c.loc[i, thr_col] - c.loc[i - 1, thr_col]) / (T1 * (b - b_prev))
            if c.loc[i, itl_col] > slo or eff < eps:
                break
            best = int(b)
    else:
        # Eq. 2: among ALL batch sizes that satisfy both constraints, the one with the
        # highest throughput (ties -> the smaller batch, which has lower latency)
        eff = c[thr_col] / (T1 * c["batch"])
        ok = c[(c[itl_col] <= slo) & (eff > eps)]
        if ok.empty:                      # nothing meets the SLO: fall back to batch 1
            ok = c.iloc[[0]]
        best = int(ok.sort_values([thr_col, "batch"], ascending=[False, True])["batch"].iloc[0])
    row = c[c["batch"] == best].iloc[0]
    rmax = c.loc[c[thr_col].idxmax()]
    return {"bopt": best, "slo_ms": float(slo),
            "thr_at_bopt": float(row[thr_col]), "thr_max": float(rmax[thr_col]),
            "batch_at_thr_max": int(rmax["batch"]),
            "thr_pct_of_max": float(100 * row[thr_col] / rmax[thr_col])}


def compute_all(summary: pd.DataFrame, criterion="absolute") -> dict:
    """summary: E1 summarized per (model, precision, batch). Returns nested dict."""
    out = {}
    for (m, p), curve in summary.groupby(["model", "precision"]):
        if curve["batch"].nunique() < 3:
            continue
        out.setdefault(m, {})[p] = {name: bopt_for(curve, f, criterion=criterion)
                                    for name, f in C.SLO_FACTORS.items()}
    return out


def marginal_efficiency(curve: pd.DataFrame, thr_col="output_tok_s") -> pd.DataFrame:
    c = curve.sort_values("batch").reset_index(drop=True).copy()
    T1 = c[thr_col].iloc[0]
    c["eff"] = np.r_[np.nan, np.diff(c[thr_col]) / (T1 * np.diff(c["batch"]))]
    return c
