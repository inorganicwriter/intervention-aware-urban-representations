"""City-level orchestration of the label build.

For one city: harmonized panels, treated centre/ring cells, pseudo-treated
donors, shared two-stage controls per anticipation window, matched labels for
every outcome and transform, optional GSC / matrix-completion labels, and the
pre-opening features used by the learnability gate. Real and pseudo-treated
units pass through exactly the same code path.

First openings draw controls and pseudo-treated units from grids far from the
network. Line additions draw both, per cohort, from cells already served by a
station that see no new station or line in the window, so their label is the
added line's effect on an existing station area.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .estimators import (
    ControlSet,
    cohort_pool,
    matched_labels,
    select_controls,
    synthetic_cohort_effects,
    table_values,
)
from .panels import city_panels, viirs_monthly_table
from .placebo import pseudo_treated_units
from .spec import DEFAULT_SPEC, DesignSpec
from .timing import annual_window, censored, monthly_window
from .units import StaticFeatures, donor_mask, existing_station_donors

MATCH_OUTCOMES = ("activity_log", "daily_log", "leisure_log", "business_log", "public_log",
                  "viirs_avg_asinh")


def _subset(control_set: ControlSet, mask: np.ndarray) -> ControlSet:
    return ControlSet(
        control_set.units.loc[mask].reset_index(drop=True),
        control_set.controls[mask], control_set.static_distance[mask],
        control_set.history_distance[mask], control_set.pool[mask],
    )


def _label_outcomes(spec: DesignSpec):
    return [o for o in spec.outcomes if o.role in ("primary", "candidate", "robustness", "diagnostic")]


def run_city(
    root: Path,
    city: str,
    cells: pd.DataFrame,
    poi_counts_path: Path,
    spec: DesignSpec = DEFAULT_SPEC,
    estimators: tuple[str, ...] = ("match",),
    anticipations: tuple[int, ...] | None = None,
    monthly_viirs_root: Path | None = None,
    rng: np.random.Generator | None = None,
    runtime=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(labels, features)`` for one city."""
    root = Path(root)
    rng = rng or np.random.default_rng(spec.placebo.seed)
    universe = pd.read_parquet(root / "data/active/causal/grid_universe" / f"{city}.parquet")
    universe["grid_id"] = universe["grid_id"].astype(str)
    grids = pd.Index(universe["grid_id"])
    donor = donor_mask(universe, spec)
    donor_positions = np.flatnonzero(donor)
    statics = StaticFeatures(root, city, grids, donor, spec)
    panels = city_panels(root, city, grids, poi_counts_path, spec)
    monthly = viirs_monthly_table(monthly_viirs_root, city, grids) if monthly_viirs_root else None
    position = pd.Series(np.arange(len(grids)), index=grids)
    units = cells.loc[cells["city_key"].eq(city)].copy()
    units["grid_pos"] = units["grid_id"].map(position)
    units = units.dropna(subset=["grid_pos"]).assign(is_fake=False)
    units["grid_pos"] = units["grid_pos"].astype(int)
    if "event_type" not in units:
        units["event_type"] = "opening"
    # A label needs at least one post-opening year inside the data range. Events
    # after data_last_year - min(post) cannot be estimated and are left to a
    # later release instead of emitting all-NaN post rows.
    units = units.loc[units["opening_year"] <= spec.timing.data_last_year - min(spec.timing.post_years)]
    if units.empty:
        return pd.DataFrame(), pd.DataFrame(index=pd.Index([], name="unit_id"))
    openings = units.loc[units["event_type"].eq("opening")]
    additions = units.loc[units["event_type"].eq("line_addition")]
    fakes = pseudo_treated_units(statics, openings, donor_positions, city, rng, spec)
    all_units = pd.concat([openings, fakes], ignore_index=True)
    stations = _station_years(root, city) if not additions.empty else None
    match_tables = {o: (panels["raw"] if o == "viirs_avg_asinh" else panels["normalized"])[o]
                    for o in MATCH_OUTCOMES}
    anticipations = anticipations or (spec.timing.anticipation_years,)
    frames = []
    cohorts = [(int(y), g, donor_positions) for y, g in all_units.groupby("opening_year")]
    for opening_year, group in additions.groupby("opening_year"):
        window = annual_window(int(opening_year), spec)
        pool = np.flatnonzero(existing_station_donors(
            universe, stations, int(opening_year), window.year_of(min(window.labelled)),
            window.year_of(max(window.post)), spec))
        group_fakes = pseudo_treated_units(statics, group, pool, city, rng, spec)
        if not group_fakes.empty:
            group_fakes["unit_id"] = group_fakes["unit_id"].str.replace("fake", f"fake_la{opening_year}_", n=1)
        group = pd.concat([group, group_fakes], ignore_index=True)
        all_units = pd.concat([all_units, group], ignore_index=True)
        cohorts.append((int(opening_year), group, pool))
    for anticipation in anticipations:
        for opening_year, group, pool_positions in cohorts:
            window = annual_window(int(opening_year), spec, anticipation)
            if not window.estimable(spec.timing.data_first_year):
                continue
            control_set = select_controls(match_tables, MATCH_OUTCOMES, pool_positions,
                                          group.reset_index(drop=True), statics, window, spec,
                                          exclude_self=True)
            if control_set is None:
                continue
            for outcome in _label_outcomes(spec):
                if not window.estimable(outcome.first_valid_year):
                    continue
                transforms = ("normalized", "raw") if outcome.family == "poi" else ("raw",)
                for transform in transforms:
                    table = panels[transform].get(outcome.name)
                    if table is None:
                        continue
                    rows = matched_labels(table, outcome.name, control_set, window, spec)
                    if not rows.empty:
                        frames.append(rows.assign(family=outcome.family, transform=transform))
                    synthetic_target = outcome.role in ("primary", "robustness") and (
                        outcome.family == "viirs" or transform == "normalized"
                    )
                    # GSC/MC need at least four untreated pre-periods; openings
                    # before 2018 cannot supply them under the main window.
                    if synthetic_target and opening_year >= 2018:
                        for estimator in synthetic_estimators(estimators, outcome, int(opening_year),
                                                              anticipation, spec):
                            frames.append(_synthetic_rows(estimator, table, outcome, transform,
                                                          control_set, window, spec, runtime))
            if monthly is not None:
                for month, idx in control_set.units.groupby("opening_month").groups.items():
                    mask = control_set.units.index.isin(idx)
                    sub = _subset(control_set, mask)
                    mwindow = monthly_window(month, spec, anticipation)
                    rows = matched_labels(monthly, "viirs_avg_asinh", sub, mwindow, spec)
                    if not rows.empty:
                        frames.append(rows.assign(family="viirs", transform="raw"))
    labels = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    features = unit_features(panels["raw"], statics, all_units, spec)
    return labels, features


def synthetic_estimators(estimators, outcome, opening_year: int, anticipation: int,
                         spec: DesignSpec = DEFAULT_SPEC) -> list[str]:
    """GSC/MC estimators that apply to one outcome and opening cohort.

    GSC fits a factor loading per target. A POI target whose untreated years all
    predate the POI source change cannot identify its loading on that change and
    extrapolates (2018-19 openings reached |label| > 1000), so GSC is skipped
    there; MC shrinks toward common factors and is unaffected.
    """
    last_untreated = opening_year - anticipation - 1
    gsc_ok = outcome.family != "poi" or last_untreated >= spec.synthetic.poi_source_change_year
    return [e for e in estimators if e != "match" and (e != "gsc" or gsc_ok)]


def _station_years(root: Path, city: str) -> pd.DataFrame:
    """First-opening and line-addition years of every station in the city."""
    stations = pd.read_parquet(root / "data/active/reference/transit/canonical_station_events_resolved.parquet",
                               columns=["city_key", "station_event_id", "opening_year", "line_addition_date"])
    stations = stations.loc[stations["city_key"].eq(city)]
    return pd.DataFrame({
        "station_event_id": stations["station_event_id"].to_numpy(),
        "first_year": stations["opening_year"].astype(float).to_numpy(),
        "addition_year": pd.to_datetime(stations["line_addition_date"]).dt.year.astype(float).to_numpy(),
    })


def _synthetic_rows(estimator, table, outcome, transform, control_set, window, spec, runtime):
    records = []
    units = control_set.units
    pool = cohort_pool(control_set, spec.synthetic.cohort_pool_max)
    fitted = synthetic_cohort_effects(estimator, table, units["grid_pos"].to_numpy(dtype=int),
                                      pool, window, spec, runtime)
    for row, (effects, status) in enumerate(fitted):
        base = {c: units.loc[row, c] for c in units.columns if c != "grid_pos"}
        for relative in window.labelled:
            records.append({
                **base, "outcome": outcome.name, "family": outcome.family, "transform": transform,
                "estimator": estimator, "anticipation": window.anticipation,
                "period_unit": window.unit, "event_time": relative, "kind": window.kind(relative),
                "label": effects.get(relative, np.nan)
                if not censored(window, relative, spec, units.loc[row].get("post_treatment_censor_year"))
                else np.nan,
                "se": np.nan, "estimator_status": status,
            })
    return pd.DataFrame(records)


def unit_features(raw: dict[str, pd.DataFrame], statics: StaticFeatures, units: pd.DataFrame,
                  spec: DesignSpec = DEFAULT_SPEC) -> pd.DataFrame:
    """Identical pre-opening features for real and pseudo-treated units.

    Main-specification matching-window levels of the matching outcomes, the
    static covariates of the opening-month snapshot, and the ring offset.
    """
    rows = []
    for _, unit in units.iterrows():
        position = int(unit["grid_pos"])
        window = annual_window(int(unit["opening_year"]), spec)
        record = {"unit_id": unit["unit_id"], "d_row": unit.get("d_row", 0),
                  "d_col": unit.get("d_col", 0)}
        for outcome in MATCH_OUTCOMES:
            values = table_values(raw[outcome], np.array([position]),
                                  [window.calendar(r) for r in window.match])[0]
            for r, value in zip(window.match, values, strict=True):
                record[f"{outcome}@{r}"] = value
        static = statics.matrix(str(unit["opening_month"]))
        if static is not None:
            for i, value in enumerate(static[position]):
                record[f"static_{i}"] = float(value)
        rows.append(record)
    return pd.DataFrame(rows).set_index("unit_id")


def standardize_features(features: pd.DataFrame) -> pd.DataFrame:
    std = features.std()
    features = features.loc[:, std > 1e-8]
    standardized = (features - features.mean()) / features.std()
    missing = standardized.isna()
    indicators = missing.loc[:, missing.any()].astype(float).add_suffix(":missing")
    return pd.concat([standardized.fillna(0.0), indicators], axis=1)
