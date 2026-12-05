"""Population Stability Index and two-sample KS drift checks.

PSI = sum (a_i - e_i) ln(a_i / e_i) over reference-decile bins (missing values form
their own bin). < 0.10 normal, 0.10-0.25 potential drift, > 0.25 significant drift.
Drift is a change in inputs; it does not by itself prove the model has degraded.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

MIN_SAMPLE = 100
ACTIONS = {
    "Normal": "No action beyond routine monitoring.",
    "Potential drift": "Investigate the feature's source and watch labelled errors and coverage.",
    "Significant drift": "Check data pipeline and market regime; compare labelled error/coverage; "
                         "recalibrate or retrain if they have deteriorated.",
}


def psi(reference, current, bins: int = 10) -> float:
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    finite = ref[np.isfinite(ref)]
    if ref.size == 0 or cur.size == 0 or finite.size == 0:
        raise ValueError("reference and current samples must be non-empty")
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1))[1:-1])

    def shares(x):
        ok = x[np.isfinite(x)]
        counts = np.bincount(np.searchsorted(edges, ok, side="right"), minlength=edges.size + 1)
        counts = np.append(counts, x.size - ok.size)
        return (counts + 0.5) / (x.size + 0.5 * counts.size)   # additive smoothing

    e, a = shares(ref), shares(cur)
    return float(np.sum((a - e) * np.log(a / e)))


def classify(value: float) -> str:
    return "Normal" if value < 0.10 else "Potential drift" if value <= 0.25 else "Significant drift"


def drift_report(reference, current, features) -> dict:
    if len(current) < MIN_SAMPLE:
        return {"status": "Insufficient data", "n_current": int(len(current)), "features": [],
                "note": f"At least {MIN_SAMPLE} current rows are needed for a stable PSI."}
    rows = []
    for f in features:
        r, c = reference[f].to_numpy(float), current[f].to_numpy(float)
        v = psi(r, c)
        rf, cf = r[np.isfinite(r)], c[np.isfinite(c)]
        ks = ks_2samp(rf, cf) if rf.size and cf.size else None
        status = classify(v)
        rows.append({"feature": f, "psi": v, "status": status,
                     "ks_statistic": float(ks.statistic) if ks else None,
                     "reference_mean": float(rf.mean()) if rf.size else None,
                     "current_mean": float(cf.mean()) if cf.size else None,
                     "explanation": f"{f}: distribution shift PSI={v:.3f} versus the training window.",
                     "action": ACTIONS[status]})
    rows.sort(key=lambda x: -x["psi"])
    order = ["Normal", "Potential drift", "Significant drift"]
    return {"status": max((r["status"] for r in rows), key=order.index), "n_reference": int(len(reference)),
            "n_current": int(len(current)), "features": rows,
            "note": "Input drift is a warning signal, not proof of model degradation."}
