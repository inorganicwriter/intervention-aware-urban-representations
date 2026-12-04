"""Admission gates for outcome x estimator x specification combinations.

Computed on post-period labels of real and pseudo-treated units:

* ``fake_mean_sd`` - |mean pseudo-treated label| / sd(real labels): estimator bias;
* ``pretrend_gap_sd`` - (real - pseudo) mean held-out placebo / sd(real): a
  treated-specific pre-trend (flagged for sensitivity analysis, not dropped);
* ``reliability`` - 1 - var(pseudo) / var(real): an SE-free signal share
  (a lower bound when pseudo-treated cells are noisier than treated ones);
* ``learnability_gap`` - leave-city ridge CV correlation of real minus
  pseudo-treated labels on the same pre-opening features: the part that can
  be heterogeneity of the station effect rather than predictable error.

Status is ``fail`` when bias, reliability or learnability fail, ``flag`` when
only the pre-trend gap exceeds its threshold, otherwise ``pass``; constant
labels are ``degenerate`` and fewer than 30 labels per side ``insufficient``.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec

GROUP = ["event_type", "estimator", "outcome", "transform", "anticipation", "period_unit"]


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _city_folds(cities: pd.Series, n_folds: int) -> np.ndarray:
    unique = sorted(cities.unique(), key=lambda c: hashlib.sha256(str(c).encode()).hexdigest())
    fold_of = {city: i % n_folds for i, city in enumerate(unique)}
    return cities.map(fold_of).to_numpy(dtype=int)


def ridge_cv_r(x: np.ndarray, y: np.ndarray, cities: pd.Series, n_folds: int,
               alphas=(1.0, 10.0, 100.0, 1000.0)) -> float | None:
    """Leave-city-group CV correlation of the best ridge penalty."""
    if len(y) < 50 or cities.nunique() < n_folds:
        return None
    folds = _city_folds(cities.reset_index(drop=True), n_folds)
    best = None
    for alpha in alphas:
        oof = np.empty_like(y)
        for fold in range(n_folds):
            held = folds == fold
            xm, ym = x[~held].mean(axis=0), y[~held].mean()
            xc = x[~held] - xm
            beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y[~held] - ym))
            oof[held] = (x[held] - xm) @ beta + ym
        mse = float(np.mean((oof - y) ** 2))
        if best is None or mse < best[0]:
            best = (mse, oof)
    return _pearson(y, best[1])


def gate_table(labels: pd.DataFrame, features: pd.DataFrame | None,
               spec: DesignSpec = DEFAULT_SPEC) -> pd.DataFrame:
    """One row per combination with gate statistics and status."""
    g = spec.gates
    rows = []
    if "event_type" not in labels:
        labels = labels.assign(event_type="opening")
    for key, part in labels.groupby(GROUP, dropna=False):
        row = dict(zip(GROUP, key, strict=True))
        post = part.loc[part["kind"].eq("post")]
        real = post.loc[~post["is_fake"], "label"].dropna()
        fake = post.loc[post["is_fake"], "label"].dropna()
        row.update(n_real=len(real), n_fake=len(fake))
        if len(real) < 30 or len(fake) < 30:
            row["status"] = "insufficient"
            rows.append(row)
            continue
        sd_real = float(real.std())
        row["real_mean"], row["fake_mean"] = float(real.mean()), float(fake.mean())
        if not sd_real > 1e-12:
            row["status"] = "degenerate"  # constant labels, e.g. an outcome absent from the source
            rows.append(row)
            continue
        row["fake_mean_sd"] = abs(row["fake_mean"]) / sd_real if sd_real > 0 else np.inf
        row["reliability"] = 1 - float(fake.var()) / float(real.var()) if real.var() > 0 else -np.inf
        placebo = part.loc[part["kind"].eq("placebo")]
        p_real = placebo.loc[~placebo["is_fake"], "label"].dropna()
        p_fake = placebo.loc[placebo["is_fake"], "label"].dropna()
        if len(p_real) > 1 and len(p_fake) > 1:
            row["pretrend_gap_sd"] = abs(float(p_real.mean()) - float(p_fake.mean())) / sd_real
        if features is not None:
            for flag, name in ((False, "cv_r_real"), (True, "cv_r_fake")):
                data = post.loc[post["is_fake"].eq(flag) & post["label"].notna()
                                & post["unit_id"].isin(features.index)]
                if data.empty:
                    continue
                x = features.loc[data["unit_id"]].to_numpy(dtype=float)
                row[name] = ridge_cv_r(x, data["label"].to_numpy(float), data["city_key"], g.cv_folds)
            if row.get("cv_r_real") is not None and row.get("cv_r_fake") is not None:
                row["learnability_gap"] = row["cv_r_real"] - row["cv_r_fake"]
        failed = (
            row["fake_mean_sd"] > g.max_fake_mean_sd
            or row["reliability"] < g.min_reliability
            or ("learnability_gap" in row and row["learnability_gap"] < g.min_learnability_gap)
        )
        if failed:
            row["status"] = "fail"
        elif row.get("pretrend_gap_sd", 0.0) > g.max_pretrend_gap_sd:
            row["status"] = "flag"
        else:
            row["status"] = "pass"
        rows.append(row)
    return pd.DataFrame(rows)
