"""Out-of-fold predictions and metrics for baselines and external models.

Every baseline is trained twice per fold: on real labels (``train_on="real"``)
and on pseudo-treated labels (``train_on="placebo"``), whose metrics form the
placebo floor. Causal learners are trained on raw changes of treated (w=1)
versus pseudo-treated (w=0) cells; their placebo version splits the
pseudo-treated cells at random into w=1 and w=0.

Metrics, per seed, on held-out cities:

* ``skill`` - 1 - SSE / SSE of the training-fold mean;
* ``pearson`` - correlation of prediction and label;
* ``spearman_within`` - mean within-city rank correlation;
* ``uplift_label`` - mean label of the top ``q`` cells by prediction within each
  city minus the city mean (cell-weighted across cities);
* ``uplift_free`` - label-free targeting: within each city, raw change of the
  top ``q`` treated cells minus the rest, minus the same gap among
  pseudo-treated cells ranked by the same model. Only raw outcome changes
  enter, so it does not depend on how labels were constructed; the
  pseudo-treated gap removes trends that the ranking would pick up anyway.

Label metrics of ``train_on="real"`` use real cells, of ``"placebo"`` the
pseudo-treated cells. ``uplift_free`` always uses both.

Cell tables (``representation.cells``) add three optional unit columns:
``trainable`` (only these rows are fitted; others are predicted only, e.g. the
2022-23 extrapolation cells), ``weight`` (station weights for skill and
pearson) and ``role``. With ``role``, cells are ranked only against cells of
the same role, so "centre beats ring" earns no uplift, and ``uplift_centre``
ranks stations by their centre cell.

``retrieval_metrics`` scores an embedding by how well the responses of its
nearest neighbours match a cell's own responses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import models
from .tasks import Task, city_folds

LABEL_MODELS = {
    "train_mean": lambda seed: models.TrainMean(),
    "ridge": lambda seed: models.Ridge(),
    "knn": lambda seed: models.KNN(),
    "lightgbm": lambda seed: models.LightGBM(seed=seed),
}
CAUSAL_MODELS = {
    "t_learner": lambda seed: models.TLearner(lambda: models.LightGBM(seed=seed)),
    "x_learner": lambda seed: models.XLearner(lambda: models.LightGBM(seed=seed)),
    "causal_forest": lambda seed: models.CausalForest(seed=seed),
}


@dataclass(frozen=True)
class Baseline:
    model: str
    feature_set: str  # "state", "alphaearth", "state+alphaearth", "pretrend", "none"

    @property
    def kind(self) -> str:
        return "causal" if self.model in CAUSAL_MODELS else "label"

    @property
    def name(self) -> str:
        return self.model if self.feature_set == "none" else f"{self.model}[{self.feature_set}]"


def default_baselines(feature_sets: list[str], causal_forest: bool | None = None) -> list[Baseline]:
    """Trimmed main set: mean, pre-trend, ridge, LightGBM, X-learner, causal forest,
    and frozen AlphaEarth embeddings with a linear and a neighbour probe."""
    out = [Baseline("train_mean", "none"), Baseline("ridge", "pretrend"),
           Baseline("ridge", "state"), Baseline("lightgbm", "state"),
           Baseline("x_learner", "state")]
    if causal_forest if causal_forest is not None else models.CausalForest.available():
        out.append(Baseline("causal_forest", "state"))
    if "alphaearth" in feature_sets:
        out += [Baseline("ridge", "alphaearth"), Baseline("knn", "alphaearth"),
                Baseline("lightgbm", "state+alphaearth")]
    return out


def unit_folds(units: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Fold per unit; cities are assigned by their number of real cells."""
    real_cities = units.loc[~units["is_fake"], "city_key"]
    folds = city_folds(real_cities, n_folds, seed)
    return units["city_key"].map(folds)


def oof_predictions(task: Task, baseline: Baseline, n_folds: int = 5,
                    seeds=(0, 1, 2)) -> pd.DataFrame:
    units = task.units
    n = len(units)
    dynamic = task.has_dynamic_features(baseline.feature_set)
    x_static = None
    if baseline.feature_set == "none":
        x_static = np.zeros((n, 1))
    elif not dynamic:
        x_static = task.matrix(baseline.feature_set)
    target = units["target"].to_numpy(float)
    change = units["change"].to_numpy(float)
    fake = units["is_fake"].to_numpy(bool)
    trainable = units["trainable"].to_numpy(bool) if "trainable" in units else np.ones(n, bool)
    groups = pd.factorize(units["city_key"])[0]
    frames = []
    for seed in seeds:
        fold = unit_folds(units, n_folds, seed).to_numpy(float)
        for f in np.unique(fold[np.isfinite(fold)]):
            test = fold == f
            train = np.isfinite(fold) & ~test & trainable
            for train_on in ("real", "placebo"):
                arm = ~fake if train_on == "real" else fake
                if baseline.kind == "label":
                    rows = train & arm & np.isfinite(target)
                    if rows.sum() < 20:
                        continue
                    x = task.matrix(baseline.feature_set, fit_rows=rows) if dynamic else x_static
                    model = LABEL_MODELS[baseline.model](seed).fit(x[rows], target[rows], groups[rows])
                else:
                    rows = train & np.isfinite(change)
                    if train_on == "real":
                        w = ~fake
                    else:  # placebo: pseudo-treated cells split at random into two arms
                        rows = rows & fake
                        w = np.random.default_rng([seed, int(f)]).random(n) < 0.5
                    if (rows & w).sum() < 20 or (rows & ~w).sum() < 20:
                        continue
                    x = task.matrix(baseline.feature_set, fit_rows=rows) if dynamic else x_static
                    model = CAUSAL_MODELS[baseline.model](seed).fit(
                        x[rows], change[rows], w[rows].astype(int), groups[rows])
                mean_rows = train & arm & np.isfinite(target)
                frames.append(pd.DataFrame({
                    "unit_id": units.index[test], "seed": seed, "fold": int(f),
                    "train_on": train_on, "prediction": model.predict(x[test]),
                    "train_mean": float(target[mean_rows].mean()) if mean_rows.any() else np.nan,
                }))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["unit_id", "seed", "fold", "train_on", "prediction", "train_mean"])
    return out.assign(baseline=baseline.name, model=baseline.model, feature_set=baseline.feature_set)


def attach_train_mean(units: pd.DataFrame, oof: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Training-fold label mean for external predictions that lack it."""
    if "train_mean" in oof and oof["train_mean"].notna().all():
        return oof
    out = []
    trainable = units["trainable"] if "trainable" in units else True
    for (seed, train_on), part in oof.groupby(["seed", "train_on"]):
        fold = unit_folds(units, n_folds, int(seed))
        arm = (units["is_fake"] if train_on == "placebo" else ~units["is_fake"]) & trainable
        means = {f: units.loc[arm & fold.ne(f) & fold.notna(), "target"].mean()
                 for f in fold.dropna().unique()}
        part = part.copy()
        part["fold"] = part["unit_id"].map(fold).astype(float)
        part["train_mean"] = part["fold"].map(means)
        out.append(part)
    return pd.concat(out, ignore_index=True)


def _strata(frame: pd.DataFrame):
    """Ranking groups: city, and role when the table has one."""
    keys = ["city_key", "role"] if "role" in frame else ["city_key"]
    return frame.groupby(keys)


def _city_gap(frame: pd.DataFrame, value: str, q: float, min_city: int):
    """Cell-weighted mean over cities of mean(value | top q by prediction) - mean(value | rest)."""
    gaps, weights = [], []
    for _, city in _strata(frame):
        city = city.dropna(subset=[value, "prediction"])
        # A constant prediction ranks nothing; ties would follow row order.
        if len(city) < min_city or city["prediction"].std() <= 1e-12:
            continue
        top = city["prediction"].rank(method="first", ascending=False) <= max(1, round(q * len(city)))
        gaps.append(city.loc[top, value].mean() - city.loc[~top, value].mean())
        weights.append(len(city))
    return float(np.average(gaps, weights=weights)) if gaps else np.nan


def _top_uplift(frame: pd.DataFrame, q: float, min_city: int) -> float:
    """Mean label of the top q by prediction minus the stratum mean, cell-weighted."""
    top = []
    for _, c in _strata(frame):
        if len(c) >= min_city and c["prediction"].std() > 1e-12:
            k = max(1, round(q * len(c)))
            chosen = c["prediction"].rank(method="first", ascending=False) <= k
            top.append((c.loc[chosen, "target"].mean() - c["target"].mean(), len(c)))
    return float(np.average([t for t, _ in top], weights=[w for _, w in top])) if top else np.nan


def _weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    da, db = a - (w * a).sum(), b - (w * b).sum()
    denom = np.sqrt((w * da**2).sum() * (w * db**2).sum())
    return float((w * da * db).sum() / denom) if denom > 1e-12 else np.nan


def score(units: pd.DataFrame, oof: pd.DataFrame, q: float = 0.2, min_city: int = 10) -> pd.DataFrame:
    """Long table: seed, train_on, metric, value."""
    extra = [c for c in ("role", "weight") if c in units]
    data = oof.merge(units[["city_key", "is_fake", "target", "change", *extra]],
                     left_on="unit_id", right_index=True, how="inner")
    rows = []
    for (seed, train_on), part in data.groupby(["seed", "train_on"]):
        own = part.loc[part["is_fake"].eq(train_on == "placebo")].dropna(subset=["target", "prediction"])
        metrics = {}
        if len(own) >= 3:
            w = own["weight"].to_numpy(float) if "weight" in own else np.ones(len(own))
            sse = float((w * (own["target"] - own["prediction"]) ** 2).sum())
            sse_mean = float((w * (own["target"] - own["train_mean"]) ** 2).sum())
            metrics["skill"] = 1 - sse / sse_mean if sse_mean > 0 else np.nan
            if own["prediction"].std() > 1e-12 and w.sum() > 0:
                metrics["pearson"] = _weighted_corr(own["target"].to_numpy(float),
                                                    own["prediction"].to_numpy(float), w)
            within = [c["target"].corr(c["prediction"], method="spearman")
                      for _, c in own.groupby("city_key")
                      if len(c) >= min_city and c["prediction"].std() > 1e-12]
            metrics["spearman_within"] = float(np.nanmean(within)) if within else np.nan
            metrics["uplift_label"] = _top_uplift(own, q, min_city)
            if "role" in own:
                metrics["uplift_centre"] = _top_uplift(own.loc[own["role"].eq("centre")], q,
                                                       max(3, min_city // 2))
        real_gap = _city_gap(part.loc[~part["is_fake"]], "change", q, min_city)
        fake_gap = _city_gap(part.loc[part["is_fake"]], "change", q, min_city)
        metrics["uplift_free"] = real_gap - fake_gap
        metrics["uplift_free_real_gap"] = real_gap
        metrics["uplift_free_fake_gap"] = fake_gap
        rows += [{"seed": seed, "train_on": train_on, "metric": m, "value": v} for m, v in metrics.items()]
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and sd over seeds per task, baseline, train_on and metric, plus real-minus-placebo."""
    keys = [c for c in ("task", "baseline", "model", "feature_set") if c in metrics]
    summary = metrics.groupby([*keys, "metric", "train_on"])["value"].agg(["mean", "std"]).reset_index()
    wide = summary.pivot_table(index=[*keys, "metric"], columns="train_on", values="mean")
    wide.columns = [f"{c}_mean" for c in wide.columns]
    sd = summary.pivot_table(index=[*keys, "metric"], columns="train_on", values="std")
    sd.columns = [f"{c}_sd" for c in sd.columns]
    out = wide.join(sd).reset_index()
    if {"real_mean", "placebo_mean"} <= set(out.columns):
        out["excess_over_placebo"] = out["real_mean"] - out["placebo_mean"]
    return out


def retrieval_metrics(embedding, units: pd.DataFrame, target_columns: list[str],
                      n_folds: int = 5, seeds=(0, 1, 2), k: int = 10,
                      exclude_m: float = 2000.0, cell_m: float = 500.0,
                      fold_of: dict[int, dict[str, int]] | None = None) -> pd.DataFrame:
    """Do a cell's nearest neighbours in ``embedding`` respond like the cell itself?

    For every held-out city, each trainable cell is a query. Its response
    vector (``target_columns``, standardized by training-fold sd) is compared
    with the mean response of its ``k`` nearest neighbours:

    * ``cross_city`` - neighbours from the training cities;
    * ``same_city``  - neighbours from the same city, excluding every cell
      within ``exclude_m`` of the query (its own station's cells and
      overlapping neighbouring stations).

    Metric ``retrieval_r``: station-weighted Pearson between own and neighbour
    responses, averaged over outcomes. Real cells retrieve among real cells
    (``train_on="real"``), pseudo-treated among pseudo-treated
    (``"placebo"``), whose value is the floor.

    ``embedding`` is a frame indexed by unit_id, or a function
    ``(seed, fold) -> frame`` for a learned encoder trained without that fold.
    """
    from .models import Prep

    y_all = units[target_columns].to_numpy(float)
    w_all = units["weight"].to_numpy(float) if "weight" in units else np.ones(len(units))
    trainable = units["trainable"].to_numpy(bool) if "trainable" in units else np.ones(len(units), bool)
    fake = units["is_fake"].to_numpy(bool)
    city = units["city_key"].to_numpy()
    rc = units[["row", "col"]].to_numpy(float) * cell_m
    rows = []
    for seed in seeds:
        if fold_of is not None:
            fold = units["city_key"].map(fold_of[seed]).to_numpy(float)
        else:
            fold = unit_folds(units, n_folds, seed).to_numpy(float)
        for train_on, arm in (("real", ~fake), ("placebo", fake)):
            usable = arm & trainable & np.isfinite(fold)
            results = {"cross_city": ([], [], []), "same_city": ([], [], [])}
            for f in np.unique(fold[np.isfinite(fold)]):
                frame = embedding(seed, int(f)) if callable(embedding) else embedding
                x_all = frame.reindex(units.index).to_numpy(float)
                has = np.isfinite(x_all).any(axis=1)  # e.g. AlphaEarth only from 2017
                test = usable & has & (fold == f)
                train = usable & has & (fold != f)
                if test.sum() < 2 or train.sum() < k:
                    continue
                prep = Prep().fit(x_all[train])
                z_train, z_test = prep.transform(x_all[train]), prep.transform(x_all[test])
                sd = np.nanstd(y_all[train], axis=0)
                sd = np.where(sd > 1e-12, sd, 1.0)
                y_train, y_test = y_all[train] / sd, y_all[test] / sd
                # cross-city: neighbours among training cities
                d = (z_test**2).sum(1)[:, None] - 2 * z_test @ z_train.T + (z_train**2).sum(1)[None, :]
                idx = np.argpartition(d, k - 1, axis=1)[:, :k]
                results["cross_city"][0].append(y_test)
                results["cross_city"][1].append(np.nanmean(y_train[idx], axis=1))
                results["cross_city"][2].append(w_all[test])
                # same city: neighbours in the query's city beyond exclude_m
                test_idx = np.flatnonzero(test)
                for c in np.unique(city[test]):
                    members = test_idx[city[test_idx] == c]
                    if len(members) <= k:
                        continue
                    zc = z_test[np.searchsorted(test_idx, members)]
                    dc = (zc**2).sum(1)[:, None] - 2 * zc @ zc.T + (zc**2).sum(1)[None, :]
                    near = np.hypot(*(rc[members][:, None, :] - rc[members][None, :, :]).transpose(2, 0, 1))
                    dc[near <= exclude_m] = np.inf
                    ok = np.isfinite(dc).sum(1) >= k
                    if not ok.any():
                        continue
                    nb = np.argpartition(dc[ok], k - 1, axis=1)[:, :k]
                    yc = y_all[members] / sd
                    results["same_city"][0].append(yc[ok])
                    results["same_city"][1].append(np.nanmean(yc[nb], axis=1))
                    results["same_city"][2].append(w_all[members][ok])
            for mode, (own, nbr, w) in results.items():
                if not own:
                    continue
                own, nbr, w = np.vstack(own), np.vstack(nbr), np.concatenate(w)
                rs = []
                for j in range(own.shape[1]):
                    ok = np.isfinite(own[:, j]) & np.isfinite(nbr[:, j]) & (w > 0)
                    if ok.sum() >= 10:
                        rs.append(_weighted_corr(own[ok, j], nbr[ok, j], w[ok]))
                rows.append({"seed": seed, "train_on": train_on, "metric": f"retrieval_r_{mode}",
                             "value": float(np.nanmean(rs)) if rs else np.nan})
    return pd.DataFrame(rows)
