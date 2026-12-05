"""Leakage-controlled training, model comparison and conformal calibration.

Splits (time x issuer):
  issuers: 70% train group, 15% unseen-calibration group, 15% unseen-test group
  months : fit 1-22 | validation 23-26 | calibration 27-31 | test 32-36
Models are fitted only on (train issuers, fit months), selected only on validation,
calibrated only on calibration months and reported only on test months.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config.settings import COVERAGE_LEVELS, MIN_CALIBRATION, SEED
from ..monitoring.metrics import by_month
from ..preprocessing.cleaning import load_and_validate
from ..preprocessing.feature_engineering import (FEATURES, MONOTONE, add_comparable_features,
                                                 add_instrument_features, bond_features)
from ..uncertainty.calibration import cluster_bootstrap_coverage, interval_metrics
from ..uncertainty.conformal import conformal_quantile, cqr_scores, normalized_scores
from ..uncertainty.quantile import fit_quantile_pair, predict_pair
from ..valuation.comparable_analysis import ComparablePool
from ..valuation.curve import CurveStore
from .evaluation import evaluate, price_per_100

log = logging.getLogger(__name__)
SIGMA_FLOOR = 0.0003
SELECTED = "hist_gb_monotone"


def split_issuers(issuers, seed: int) -> dict[str, set]:
    names = np.array(sorted(set(issuers)))
    np.random.default_rng(seed).shuffle(names)
    a, b = int(0.70 * names.size), int(0.85 * names.size)
    return {"train": set(names[:a]), "cal_unseen": set(names[a:b]), "test_unseen": set(names[b:])}


def make_splits(df: pd.DataFrame, groups: dict) -> dict[str, pd.DataFrame]:
    months = np.sort(df.observation_date.unique())
    n = months.size
    if n < 12:
        raise ValueError("at least 12 distinct observation dates are required for time-aware splits")
    cut = [months[int(round(n * f))] for f in (22 / 36, 26 / 36, 31 / 36)]
    window = np.select([df.observation_date < c for c in cut], ["fit", "val", "cal"], "test")
    g = lambda w, k: df[(window == w) & df.issuer.isin(groups[k])]
    return {"fit": g("fit", "train"), "val": g("val", "train"), "cal_seen": g("cal", "train"),
            "cal_unseen": g("cal", "cal_unseen"), "test_seen": g("test", "train"),
            "test_unseen": g("test", "test_unseen")}


def _hgb(monotone: bool, seed: int):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
        monotonic_cst=[MONOTONE.get(f, 0) if monotone else 0 for f in FEATURES])


def candidates(seed: int) -> dict:
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(1.0)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                       RandomForestRegressor(200, min_samples_leaf=5, max_features=0.6,
                                                             n_jobs=-1, random_state=seed)),
        "hist_gb": _hgb(False, seed),
        "hist_gb_monotone": _hgb(True, seed),
    }


def matrix_table(fit: pd.DataFrame) -> dict:
    """Deterministic baseline: median training spread by rating notch, interpolated across gaps."""
    med = fit.groupby("notch").spread.median().sort_index()
    return {"notch": med.index.to_numpy(float), "spread": np.maximum.accumulate(med.to_numpy())}


def matrix_predict(table: dict, notch) -> np.ndarray:
    return np.interp(notch, table["notch"], table["spread"])


def schedules_for(frame: pd.DataFrame, curves: CurveStore) -> list:
    return [bond_features(r, curves)[1] for r in frame.to_dict("records")]


def train(data_path, curves_path, bundle_path, metrics_path, seed: int = SEED) -> dict:
    t0 = time.perf_counter()
    result = load_and_validate(data_path)
    curves = CurveStore(pd.read_csv(curves_path))
    df = add_instrument_features(result.clean, curves)
    df = df[df.spread.notna()].reset_index(drop=True)
    if len(df) < 1000:
        raise ValueError("at least 1000 labelled observations are required for training")
    groups = split_issuers(df.issuer, seed)
    pool = ComparablePool(df[df.issuer.isin(groups["train"])])
    df = add_comparable_features(df, pool)
    splits = make_splits(df, groups)
    t_pre = time.perf_counter() - t0
    for k, v in splits.items():
        if len(v) < 30:
            raise ValueError(f"split '{k}' has only {len(v)} rows")
    processed = bundle_path.parent / "splits"
    processed.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(processed / f"{name}.csv", index=False)
    fit, val = splits["fit"], splits["val"]
    X, y = fit[FEATURES], fit.spread.to_numpy()
    table = matrix_table(fit)
    comp_or_matrix = lambda f: np.where(f.comp_spread.notna(), f.comp_spread, matrix_predict(table, f.notch))

    t1 = time.perf_counter()
    models = {k: m.fit(X, y) for k, m in candidates(seed).items()}
    predictors = {"matrix_baseline": lambda f: matrix_predict(table, f.notch), "comparables": comp_or_matrix,
                  **{k: (lambda f, m=m: m.predict(f[FEATURES])) for k, m in models.items()}}
    sched = {k: schedules_for(splits[k], curves) for k in ("val", "cal_seen", "cal_unseen", "test_seen", "test_unseen")}
    comparison = {name: {k: evaluate(splits[k], sched[k], p(splits[k])) for k in ("val", "test_seen", "test_unseen")}
                  for name, p in predictors.items()}
    best_ml = min(models, key=lambda k: comparison[k]["val"]["spread_bps"]["mae"])
    served = SELECTED
    gap = comparison[served]["val"]["spread_bps"]["mae"] / comparison[best_ml]["val"]["spread_bps"]["mae"] - 1
    # The monotone model is served by design (coherent stress/rating responses); record what it costs.
    log.info("monotone model vs best validation model %s: %+.1f%% MAE", best_ml, gap * 100)
    model = models[served]

    # Difficulty model from issuer-grouped out-of-fold residuals
    oof = np.zeros(len(fit))
    for tr, te in GroupKFold(5).split(X, y, fit.issuer):
        oof[te] = _hgb(True, seed).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    sigma_model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=60,
        random_state=seed).fit(X, np.abs(y - oof))
    sigma = lambda f: np.maximum(sigma_model.predict(f[FEATURES]), SIGMA_FLOOR)

    scores = {}
    for grp in ("seen", "unseen"):
        c = splits[f"cal_{grp}"]
        scores[grp] = np.sort(normalized_scores(c.spread.to_numpy(), model.predict(c[FEATURES]), sigma(c)))

    uncertainty: dict = {}
    pairs = {lvl: fit_quantile_pair(X, y, lvl, seed) for lvl in COVERAGE_LEVELS}
    for lvl in COVERAGE_LEVELS:
        key = f"{lvl:.2f}"
        uncertainty[key] = {}
        for grp in ("seen", "unseen"):
            c, t = splits[f"cal_{grp}"], splits[f"test_{grp}"]
            yt, mu, sg = t.spread.to_numpy(), model.predict(t[FEATURES]), sigma(t)
            qn = conformal_quantile(scores[grp], lvl)
            qa = conformal_quantile(np.abs(c.spread - model.predict(c[FEATURES])), lvl)
            lo_c, hi_c = predict_pair(pairs[lvl], c[FEATURES])
            lo_t, hi_t = predict_pair(pairs[lvl], t[FEATURES])
            qc = conformal_quantile(cqr_scores(c.spread.to_numpy(), lo_c, hi_c), lvl)
            intervals = {"normalized_conformal (served)": (mu - qn * sg, mu + qn * sg),
                         "absolute_conformal": (mu - qa, mu + qa),
                         "quantile_raw": (lo_t, hi_t),
                         "cqr": (np.minimum(lo_t - qc, hi_t + qc), np.maximum(lo_t - qc, hi_t + qc))}
            res = {}
            for name, (lo, hi) in intervals.items():
                m = interval_metrics(yt * 1e4, lo * 1e4, hi * 1e4)
                m["coverage_issuer_bootstrap_95"] = cluster_bootstrap_coverage((yt >= lo) & (yt <= hi), t.issuer, seed)
                plo = price_per_100(t, sched[f"test_{grp}"], hi)
                phi = price_per_100(t, sched[f"test_{grp}"], lo)
                m["mean_price_width_per_100"] = float(np.mean(phi - plo))
                res[name] = m
            res["n_calibration"] = int(len(c))
            uncertainty[key][grp] = res

    # Labelled monitoring history on the test window
    q90 = {g: conformal_quantile(scores[g], 0.90) for g in scores}
    hist = []
    for grp in ("seen", "unseen"):
        t = splits[f"test_{grp}"]
        mu, sg = model.predict(t[FEATURES]), sigma(t)
        hist.append(pd.DataFrame({
            "observation_date": t.observation_date, "bond_id": t.bond_id, "group": grp,
            "actual": t.market_price / t.face_value * 100,
            "predicted": price_per_100(t, sched[f"test_{grp}"], mu),
            "covered": np.abs(t.spread - mu) <= q90[grp] * sg}))
    history = pd.concat(hist, ignore_index=True)
    # Diagnostic only: shuffle cal+test months so calibration and evaluation ARE exchangeable
    both = pd.concat([splits["cal_seen"], splits["test_seen"]], ignore_index=True)
    sc = normalized_scores(both.spread.to_numpy(), model.predict(both[FEATURES]), sigma(both))
    rng, n_cal, covs = np.random.default_rng(seed), len(splits["cal_seen"]), []
    for _ in range(200):
        perm = rng.permutation(len(sc))
        covs.append(np.mean(sc[perm[n_cal:]] <= conformal_quantile(sc[perm[:n_cal]], 0.90)))
    diagnostic = {"nominal": 0.90, "mean_coverage_shuffled": float(np.mean(covs)),
                  "mean_score_calibration_window": float(np.mean(sc[:n_cal])),
                  "mean_score_test_window": float(np.mean(sc[n_cal:]))}
    t_train = time.perf_counter() - t1

    digest = hashlib.sha256(open(data_path, "rb").read()).hexdigest()
    synthetic = "data_source" in result.clean and bool((result.clean.data_source == "SYNTHETIC").all())
    meta = {
        "model_version": f"1.0.0+{digest[:8]}.s{seed}", "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_sha256": digest, "dataset_label": "SYNTHETIC" if synthetic else "user supplied",
        "served_model": served, "best_validation_ml_model": best_ml, "monotone_validation_cost": round(float(gap), 4), "seed": seed, "features": FEATURES,
        "split_rows": {k: int(len(v)) for k, v in splits.items()},
        "split_dates": {k: [str(v.observation_date.min().date()), str(v.observation_date.max().date())] for k, v in splits.items()},
        "issuers": {k: len(v) for k, v in groups.items()},
        "calibration_warnings": [f"{g}: only {len(s)} calibration points (< {MIN_CALIBRATION})"
                                 for g, s in scores.items() if len(s) < MIN_CALIBRATION],
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "machine": platform.machine()},
    }
    numeric = X.select_dtypes("number")
    bundle = {
        "model": model, "sigma_model": sigma_model, "sigma_floor": SIGMA_FLOOR, "scores": scores,
        "quantile_pairs": pairs, "matrix": table, "train_issuers": groups["train"],
        "ranges": {f: (float(numeric[f].min()), float(numeric[f].max())) for f in FEATURES},
        "volume_ref": float(np.nanpercentile(np.expm1(fit.log_volume_90d), 95)),
        "pool": pool.frame, "curves": curves, "reference": X.reset_index(drop=True),
        "recent": splits["test_seen"][FEATURES].reset_index(drop=True), "history": history, "meta": meta,
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bundle_path.with_suffix(".tmp")
    joblib.dump(bundle, tmp, compress=3)
    tmp.replace(bundle_path)
    metrics = {"meta": meta, "data_quality": result.report, "comparison": comparison,
               "uncertainty": uncertainty, "exchangeability_diagnostic": diagnostic, "monthly": by_month(history),
               "timings_seconds": {"preprocessing": round(t_pre, 2), "training_and_evaluation": round(t_train, 2),
                                   "total": round(time.perf_counter() - t0, 2)}}
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))
    return metrics
