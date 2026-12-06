from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from urban_intervention.baselines import models
from urban_intervention.baselines.evaluate import (
    Baseline,
    attach_train_mean,
    default_baselines,
    oof_predictions,
    score,
    summarize,
)
from urban_intervention.baselines.tasks import (
    build_tasks,
    city_folds,
    pretrend_features,
    with_task_features,
)


def _synthetic_labels(n_cities=10, n_real=120, n_fake=60, leak=0.0, seed=0):
    """Effect tau = x0 on treated cells; a trend b * x1 hits treated and pseudo-treated alike.

    Labels are tau + noise (+ ``leak`` * trend, an estimator that fails to
    remove the trend); raw changes are trend + tau (treated) or trend (pseudo).
    """
    rng = np.random.default_rng(seed)
    rows, feats = [], []
    for c in range(n_cities):
        for i in range(n_real + n_fake):
            fake = i >= n_real
            uid = f"fake{i}@c{c}" if fake else f"{c}:{i}"
            x = rng.normal(size=4)
            trend = 0.8 * x[1]
            tau = 0.0 if fake else 0.6 * x[0]
            feats.append({"unit_id": uid, **{f"f{j}": x[j] for j in range(4)},
                          "activity_log@-4": 0.0, "activity_log@-3": trend / 2})
            for t in (1, 2):
                rows.append({
                    "unit_id": uid, "city_key": f"c{c}", "grid_id": f"g{c}_{i}", "is_fake": fake,
                    "kind": "post", "period_unit": "year", "estimator": "match",
                    "outcome": "activity_log", "transform": "normalized", "anticipation": 2,
                    "event_time": t,
                    "label": tau + leak * trend + rng.normal(scale=0.3),
                    "treated_change": trend + tau + rng.normal(scale=0.3),
                })
    return pd.DataFrame(rows), pd.DataFrame(feats).set_index("unit_id")


def _task(leak=0.0):
    labels, state = _synthetic_labels(leak=leak)
    (task,) = build_tasks(labels, {"state": state})
    return with_task_features(task)


def _summary(task, baseline, seeds=(0,)):
    oof = oof_predictions(task, baseline, n_folds=5, seeds=seeds)
    return score(task.units, oof).groupby(["train_on", "metric"])["value"].mean()


def test_city_folds_hold_out_whole_cities_and_vary_with_seed():
    cities = pd.Series([f"c{i}" for i in range(13) for _ in range(i + 1)])
    a, b = city_folds(cities, 5, 0), city_folds(cities, 5, 1)
    assert set(a) == set(cities) and set(a.values()) == set(range(5))
    sizes = pd.Series(cities.map(a)).value_counts()
    assert sizes.max() / sizes.min() < 2.5  # size-stratified
    assert a != b


def test_task_targets_average_post_labels_and_raw_changes():
    task = _task()
    units = task.units
    assert units["is_fake"].sum() == 600 and (~units["is_fake"]).sum() == 1200
    assert {"target", "change", "city_key"} <= set(units.columns)
    assert task.features["pretrend"].shape[1] == 1
    assert pretrend_features(task.features["state"], "bus_log").shape[1] == 0


@pytest.mark.parametrize("baseline", [Baseline("ridge", "state"), Baseline("lightgbm", "state"),
                                      Baseline("knn", "state")])
def test_label_models_learn_real_heterogeneity_above_placebo_floor(baseline):
    m = _summary(_task(), baseline)
    assert m["real", "pearson"] > 0.5
    assert m["real", "skill"] > 0.2
    assert m["placebo", "skill"] < 0.05  # pseudo-treated labels are pure noise
    assert m["real", "uplift_free"] > 0.3  # top cells really respond more in raw data


def test_causal_learner_never_sees_labels_but_recovers_effect():
    pytest.importorskip("lightgbm")
    m = _summary(_task(), Baseline("x_learner", "state"))
    assert m["real", "pearson"] > 0.5
    assert m["real", "uplift_free"] > 0.3
    assert abs(m["placebo", "uplift_free"]) < 0.25


def test_train_mean_has_no_skill_and_no_uplift():
    m = _summary(_task(), Baseline("train_mean", "none"))
    assert abs(m["real", "skill"]) < 0.02
    # A constant prediction ranks nothing, so uplift is undefined rather than row-order noise.
    assert np.isnan(m["real", "uplift_free"])


def test_placebo_floor_and_label_free_uplift_expose_trend_leakage():
    """A label that leaks the trend looks learnable, but only the effect survives both checks."""
    leaky = _task(leak=1.0)
    m = _summary(leaky, Baseline("ridge", "state"))
    assert m["placebo", "skill"] > 0.3  # the placebo floor rises: pseudo-treated labels are learnable
    # A ranking driven purely by the trend: real and pseudo-treated gaps cancel.
    units = leaky.units
    trend_only = pd.DataFrame({"unit_id": units.index, "seed": 0, "train_on": "real",
                               "prediction": leaky.features["state"].loc[units.index, "f1"].to_numpy()})
    scored = score(units, attach_train_mean(units, trend_only, 5)).set_index("metric")["value"]
    assert scored["uplift_free_real_gap"] > 0.5
    assert abs(scored["uplift_free"]) < 0.2


def test_summary_reports_excess_over_placebo():
    task = _task()
    oof = oof_predictions(task, Baseline("ridge", "state"), n_folds=5, seeds=(0, 1))
    metrics = score(task.units, oof).assign(task="t", baseline="ridge[state]")
    summary = summarize(metrics).set_index("metric")
    assert {"real_mean", "placebo_mean", "real_sd", "excess_over_placebo"} <= set(summary.columns)
    assert summary.loc["pearson", "excess_over_placebo"] > 0.4


def test_prep_imputes_missing_blocks_with_indicators():
    x = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, 5.0], [4.0, 7.0]])
    prep = models.Prep().fit(x)
    z = prep.transform(x)
    assert z.shape == (4, 3) and np.isfinite(z).all()
    assert list(z[:, 2]) == [1.0, 1.0, 0.0, 0.0]


def test_default_set_adds_alphaearth_probes_only_when_available():
    names = {b.name for b in default_baselines(["state"], causal_forest=False)}
    assert {"train_mean", "ridge[pretrend]", "ridge[state]", "lightgbm[state]", "x_learner[state]"} == names
    with_ae = {b.name for b in default_baselines(["state", "alphaearth"], causal_forest=False)}
    assert {"ridge[alphaearth]", "knn[alphaearth]", "lightgbm[state+alphaearth]"} <= with_ae


def test_retrieval_metrics_uses_explicit_fold_of_without_recomputing():
    from urban_intervention.baselines.evaluate import retrieval_metrics, unit_folds

    rng = np.random.default_rng(0)
    cities = [f"c{i}" for i in range(6)]
    counts = [30, 28, 26, 24, 22, 20]
    rows = []
    for ci, (c, cnt) in enumerate(zip(cities, counts, strict=True)):
        for j in range(cnt):
            rows.append({"unit_id": f"{c}_{j}", "city_key": c, "is_fake": False, "trainable": True,
                         "row": j * 10, "col": 0, "weight": 1.0, "y": float(rng.normal())})
    full = pd.DataFrame(rows).set_index("unit_id")
    # Skewed subset reverses city sizes so unit_folds(subset) would reassign cities.
    keep_n = {"c0": 10, "c1": 12, "c2": 14, "c3": 16, "c4": 18, "c5": 20}
    subset = pd.concat([full.loc[full["city_key"].eq(c)].head(keep_n[c]) for c in cities])
    full_folds = unit_folds(full, 3, 0).groupby(full["city_key"]).first().to_dict()
    sub_folds = unit_folds(subset, 3, 0).groupby(subset["city_key"]).first().to_dict()
    assert full_folds != sub_folds

    # Give each fold a distinct constant embedding so only matching fold_of produces finite retrieval.
    seen_folds = []

    def emb(seed, fold):
        seen_folds.append((seed, fold))
        return pd.DataFrame({"z0": rng.normal(size=len(subset))}, index=subset.index)

    out = retrieval_metrics(emb, subset, ["y"], n_folds=3, seeds=(0,), k=3, fold_of={0: full_folds})
    assert not out.empty
    assert set(seen_folds) == {(0, 0), (0, 1), (0, 2)}
