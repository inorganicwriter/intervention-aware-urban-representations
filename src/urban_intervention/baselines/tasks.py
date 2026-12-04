"""Unit-level prediction tasks, feature sets and shared leave-city folds.

A task is one ``(estimator, outcome, transform, anticipation)`` combination.
Each real or pseudo-treated unit contributes one row with

* ``target`` - the mean label over the requested event times (post-opening
  years by default), i.e. what a model is asked to predict;
* ``change`` - the unit's own raw change over the same event times relative
  to its matching-window baseline, with no controls. It feeds the label-free
  uplift metric and the panel-level causal learners, so neither depends on
  how labels were constructed.

Folds hold out whole cities and are shared by every baseline and by the
representation model (``write_folds``), so all methods see the same splits.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TASK_KEYS = ("estimator", "outcome", "transform", "anticipation")
ADMITTED = ("pass", "flag")


@dataclass
class Task:
    key: dict
    units: pd.DataFrame  # index unit_id: city_key, grid_id, is_fake, target, change
    features: dict[str, pd.DataFrame] = field(default_factory=dict)  # name -> unit_id x columns

    @property
    def name(self) -> str:
        return "/".join(str(self.key[k]) for k in TASK_KEYS)

    def has_dynamic_features(self, feature_set: str) -> bool:
        return feature_set != "none" and any(callable(self.features[name]) for name in feature_set.split("+"))

    def matrix(self, feature_set: str, fit_rows: np.ndarray | None = None) -> np.ndarray:
        """Feature matrix aligned to ``units``; ``a+b`` concatenates sets; NaN where missing.

        Callable entries receive ``units.index[fit_rows]`` (when provided) so
        unsupervised projections (e.g. street-view PCA) fit strictly on training rows.
        """
        fit_index = self.units.index[fit_rows] if fit_rows is not None else self.units.index
        parts = []
        for name in feature_set.split("+"):
            entry = self.features[name]
            frame = entry(fit_index) if callable(entry) else entry
            parts.append(frame.reindex(self.units.index))
        return pd.concat(parts, axis=1).to_numpy(dtype=float)


def unit_targets(labels: pd.DataFrame, key: dict, kinds: tuple[str, ...] = ("post",)) -> pd.DataFrame:
    """One row per unit: mean label and mean raw change over the selected event times."""
    rows = labels.loc[labels["kind"].isin(kinds) & labels["period_unit"].eq("year")]
    for k, v in key.items():
        rows = rows.loc[rows[k].eq(v)]
    unit_cols = ["unit_id", "city_key", "grid_id", "is_fake"]
    target = rows.groupby(unit_cols, dropna=False)["label"].mean().rename("target")
    match = labels.loc[labels["kind"].isin(kinds) & labels["period_unit"].eq("year")
                       & labels["estimator"].eq("match") & labels["outcome"].eq(key["outcome"])
                       & labels["transform"].eq(key["transform"])
                       & labels["anticipation"].eq(key["anticipation"])]
    if "treated_change" in match:
        change = match.groupby("unit_id")["treated_change"].mean().rename("change")
    else:
        change = pd.Series(dtype=float, name="change")
    out = target.reset_index().set_index("unit_id")
    out["change"] = change.reindex(out.index)
    out["is_fake"] = out["is_fake"].astype(bool)
    return out.loc[out["target"].notna()]


def build_tasks(labels: pd.DataFrame, features: dict[str, pd.DataFrame],
                gates: pd.DataFrame | None = None, estimators=None, outcomes=None,
                transforms=None, anticipations=None, kinds=("post",)) -> list[Task]:
    """Tasks for every requested combination; with ``gates``, admitted ones only."""
    annual = labels.loc[labels["period_unit"].eq("year")]
    combos = annual[list(TASK_KEYS)].drop_duplicates()
    for column, wanted in (("estimator", estimators), ("outcome", outcomes),
                           ("transform", transforms), ("anticipation", anticipations)):
        if wanted:
            combos = combos.loc[combos[column].isin(wanted)]
    if gates is not None:
        admitted = gates.loc[gates["status"].isin(ADMITTED) & gates["period_unit"].eq("year"),
                             list(TASK_KEYS)]
        combos = combos.merge(admitted.drop_duplicates(), on=list(TASK_KEYS))
    tasks = []
    for combo in combos.sort_values(list(TASK_KEYS)).to_dict("records"):
        units = unit_targets(labels, combo, kinds)
        if units["is_fake"].eq(False).sum() >= 30:
            tasks.append(Task(combo, units, features))
    return tasks


def pretrend_features(state: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """B0 input: the unit's own outcome change across the matching window.

    Columns of the state table are ``{outcome}@{relative year}``; outcomes
    outside the matching set have no pre-trend column and get an empty frame.
    """
    columns = sorted((c for c in state.columns if c.startswith(f"{outcome}@")),
                     key=lambda c: int(c.split("@")[1]))
    if len(columns) < 2:
        return pd.DataFrame(index=state.index)
    return (state[columns[-1]] - state[columns[0]]).rename("pretrend").to_frame()


def with_task_features(task: Task) -> Task:
    """Attach task-specific feature sets (currently the own-outcome pre-trend)."""
    features = dict(task.features)
    if "state" in features:
        features["pretrend"] = pretrend_features(features["state"], task.key["outcome"])
    return Task(task.key, task.units, features)


def load_alphaearth(root: Path, cities, units: pd.DataFrame) -> pd.DataFrame:
    """AlphaEarth bands (A00-A63) of each unit's grid, pre-opening product year only.

    Rows without an available pre-opening product are NaN (handled as missing
    by every model), never filled from a later year.
    """
    frames = []
    for city in sorted(set(cities)):
        path = Path(root) / f"{city}_alphaearth.parquet"
        if not path.exists():
            continue
        table = pd.read_parquet(path)
        proxy = (table["is_temporal_proxy"].astype(bool) if "is_temporal_proxy" in table
                 else pd.Series(False, index=table.index))
        table = table.loc[table["alphaearth_available"].astype(bool) & ~proxy]
        bands = [c for c in table.columns if c.startswith("A") and c[1:].isdigit()]
        table = table.assign(city_key=city, grid_id=table["grid_id"].astype(str))
        frames.append(table.drop_duplicates(["city_key", "grid_id"])[["city_key", "grid_id", *bands]])
    if not frames:
        return pd.DataFrame(index=units.index)
    bands_table = pd.concat(frames, ignore_index=True)
    joined = units[["city_key", "grid_id"]].reset_index().merge(
        bands_table, on=["city_key", "grid_id"], how="left")
    return joined.set_index("unit_id").drop(columns=["city_key", "grid_id"])


def city_folds(cities, n_folds: int, seed: int) -> dict[str, int]:
    """Seeded assignment of whole cities to folds, stratified on the number of units.

    Cities are ordered by size and cut into consecutive blocks of ``n_folds``;
    each block is dealt to the folds in a seeded random order, so every fold
    gets large and small cities and different seeds give different splits.
    """
    sizes = pd.Series(list(cities)).value_counts()
    tie = {c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest() for c in sizes.index}
    order = sorted(sizes.index, key=lambda c: (-int(sizes[c]), tie[c]))
    rng = np.random.default_rng(seed)
    folds = {}
    for start in range(0, len(order), n_folds):
        block = order[start:start + n_folds]
        for city, fold in zip(block, rng.permutation(n_folds)[:len(block)], strict=True):
            folds[city] = int(fold)
    return folds


def write_folds(cities, n_folds: int, seeds, path: Path) -> pd.DataFrame:
    """Persist the fold of every city for every seed, for the representation model to reuse."""
    rows = [{"seed": seed, "city_key": city, "fold": fold}
            for seed in seeds for city, fold in city_folds(cities, n_folds, seed).items()]
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame
