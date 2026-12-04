"""Build the per-cell table for the representation model.

Reads a causal label run (``labels_{city}.parquet`` with pseudo-treated cells)
and writes to ``--out``:

* ``cells.parquet``    - unit metadata, targets (``y:``), valid-year counts
  (``n:``), raw changes (``change:``), ``weight`` and ``sample``;
* ``state.parquet``    - S inputs, all cut at the end of opening-2;
* ``treatment.parquet``- T inputs (opening year, station type, lines,
  own-line accessibility gain, cell position);
* ``road.parquet``     - road network density. The source is a recent
  snapshot, not cut at opening-2, so it stays out of the main inputs;
* ``neighbours.parquet`` - levels at opening-4..-2 of the eight neighbours
  (the model's spatial tokens);
* ``targets.parquet``  - multi-task targets: every gate-passing estimator and
  outcome at post years 1-5 (``t:{estimator}:{outcome}:{k}``) and the matching
  SE (``se:{outcome}:{k}``).

See ``urban_intervention.representation.cells`` for the definitions.

    python scripts/representation/build_cell_table.py \
        --run-dir outputs/causal/labels_production --out data/active/cell_inputs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.causal.panels import city_panels  # noqa: E402
from urban_intervention.data.paths import REFERENCE_GRID_DIR  # noqa: E402
from urban_intervention.representation import cells as C  # noqa: E402, N812

LABEL_COLUMNS = [*C.UNIT_COLUMNS, "outcome", "transform", "estimator", "anticipation",
                 "period_unit", "event_time", "kind", "label", "treated_change", "se"]
STATION_TYPE = ["is_transfer_station", "is_terminal_station", "is_new_line", "is_extension",
                "stations_opened_same_month"]


def build_city(city: str, run_dir: Path, stations_all: pd.DataFrame, treatment_list: pd.DataFrame,
               passed: set[tuple[str, str]]):
    labels = pd.read_parquet(run_dir / f"labels_{city}.parquet")
    # First openings only: line additions are a different estimand (see causal_design.md).
    labels = labels.loc[labels["event_type"].eq("opening"), [c for c in LABEL_COLUMNS if c in labels]]
    units = C.cell_units(labels)
    targets = C.cell_targets(labels, units)
    units = units.join(targets, how="inner")
    y_cols = [f"y:{o}" for o in C.TARGETS]
    has_target = units[y_cols].notna().any(axis=1)
    units = units.loc[has_target]
    units["weight"] = C.station_weights(units, has_target.loc[units.index])
    units["sample"] = np.where(units["opening_year"] <= C.MAIN_LAST_YEAR, "main", "extrapolation")

    universe = pd.read_parquet(ROOT / "data/active/causal/grid_universe" / f"{city}.parquet",
                               columns=["grid_id"])
    grids = pd.Index(universe["grid_id"].astype(str))
    panels = city_panels(ROOT, city, grids, ROOT / "data/staging/poi" / f"{city}_poi_counts.parquet")
    state = C.history_features(panels, grids, units)
    neighbours = C.neighbour_histories(panels, grids, units)
    multitargets = C.cell_multitargets(labels, units, passed)
    location = C.grid_values(ROOT / "data/active/curated/location_features" / f"{city}_location.parquet",
                             units["grid_id"], ["dist_main_km", "dist_nearest_subcentre_km",
                                                "dist_nearest_centre_km"])
    state = state.join(np.log1p(location.clip(lower=0)).add_prefix("loc_"))
    state["population_log"] = C.population_at(
        ROOT / "data/active/curated/population" / f"{city}_pop.parquet", units)

    centroids = pd.read_parquet(REFERENCE_GRID_DIR / city / f"{city}_grids.parquet",
                                columns=["grid_id", "centroid_lon", "centroid_lat"])
    centroids = centroids.assign(grid_id=centroids["grid_id"].astype(str)).set_index("grid_id")
    stations = stations_all.loc[stations_all["city_key"].eq(city)]
    events = treatment_list.loc[treatment_list["city_key"].eq(city)]
    network, gains = C.transit_inputs(stations, units, centroids, events)
    state = state.join(network)

    access = pd.read_parquet(ROOT / "data/active/causal/accessibility_features"
                             / f"{city}_accessibility.parquet").set_index("treatment_order")
    open_lines = C.opening_lines(stations).set_axis(stations["station_event_id"])
    n_lines = events.set_index("treatment_order")["station_event_id"].map(open_lines.map(len))
    open_dt = pd.to_datetime(stations["opening_date"])
    add_dt = pd.to_datetime(stations["line_addition_date"], errors="coerce")
    later_add = (add_dt.notna() & (add_dt > open_dt)).set_axis(stations["station_event_id"])
    event_later_add = events.set_index("treatment_order")["station_event_id"].map(later_add).fillna(False)

    # Causal n_claims: only count opening events on or before the unit's own opening_year.
    ev_open = events.loc[events["event_type"].eq("opening")] if "event_type" in events else events
    ev_rc = ev_open["grid_id"].astype(str).str.extract(r"^g(\d+)x(\d+)$").astype(int)
    ev_r, ev_c = ev_rc[0].to_numpy(), ev_rc[1].to_numpy()
    ev_y = ev_open["opening_month"].astype(str).str[:4].astype(int).to_numpy()
    real_mask = ~units["is_fake"].astype(bool)
    causal_claims = pd.Series(np.nan, index=units.index, dtype=float)
    if real_mask.any():
        ur = units.loc[real_mask, "row"].to_numpy()
        uc = units.loc[real_mask, "col"].to_numpy()
        uy = units.loc[real_mask, "opening_year"].to_numpy()
        counts = ((np.abs(ur[:, None] - ev_r[None, :]) <= 1)
                  & (np.abs(uc[:, None] - ev_c[None, :]) <= 1)
                  & (ev_y[None, :] <= uy[:, None])).sum(axis=1)
        causal_claims.loc[real_mask] = np.maximum(counts, 1).astype(float)
    if (~real_mask).any():
        causal_claims.loc[~real_mask] = units.loc[~real_mask, "source_unit_id"].map(causal_claims).fillna(
            units.loc[~real_mask, "n_claims"]).astype(float)

    treatment = pd.DataFrame(index=units.index)
    treatment["opening_year"] = units["opening_year"].astype(float)
    for column in STATION_TYPE:
        treatment[column] = units["station_order"].map(access[column]).astype(float)
    treatment["n_lines"] = units["station_order"].map(n_lines).astype(float)
    # A station that only gained a second line in a later year was not a transfer at first opening.
    has_later_add = units["station_order"].map(event_later_add).fillna(False).to_numpy(bool)
    if "is_transfer_station" in treatment:
        treatment.loc[has_later_add, "is_transfer_station"] = (
            treatment.loc[has_later_add, "n_lines"] > 1
        ).astype(float)
    treatment["n_claims"] = causal_claims
    treatment = treatment.join(gains)
    treatment["pos_centre"] = units["role"].eq("centre").astype(float)
    treatment["pos_d_row"] = units["d_row"].astype(float)
    treatment["pos_d_col"] = units["d_col"].astype(float)

    road = C.grid_values(ROOT / "data/active/curated/road_network" / f"{city}_road_network.parquet",
                         units["grid_id"], ["road_density_km_per_km2", "intersection_density_per_km2"])
    keep_meta = [c for c in units.columns if c not in ("source_unit_id",)]
    return units[keep_meta], state, treatment, np.log1p(road.clip(lower=0)), neighbours, multitargets


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default="outputs/causal/labels_production")
    parser.add_argument("--out", default="data/active/cell_inputs")
    parser.add_argument("--cities", nargs="*", default=None)
    args = parser.parse_args(argv)
    run_dir, out = ROOT / args.run_dir, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cities = args.cities or sorted(p.stem.removeprefix("labels_") for p in run_dir.glob("labels_*.parquet"))
    stations = pd.read_parquet(ROOT / "data/active/reference/transit/canonical_station_events_resolved.parquet",
                               columns=["city_key", "station_event_id", "lines", "wgs84_lon", "wgs84_lat",
                                        "opening_date", "line_addition_date", "primary_design_excluded"])
    stations = stations.loc[stations["primary_design_excluded"].ne(True)]
    treatment_list = pd.read_csv(ROOT / "data/active/causal/treatment_unit_list.csv")
    gates = pd.read_csv(run_dir / "gates.csv")
    gates = gates.loc[gates["event_type"].eq("opening") & gates["period_unit"].eq("year")
                      & gates["transform"].eq(gates["outcome"].map(C.TARGETS)) & gates["status"].eq("pass")]
    passed = set(zip(gates["estimator"], gates["outcome"], strict=True))
    parts: dict[str, list] = {"cells": [], "state": [], "treatment": [], "road": [], "neighbours": [],
                              "targets": []}
    started = time.time()
    for city in cities:
        for name, frame in zip(parts, build_city(city, run_dir, stations, treatment_list, passed), strict=True):
            parts[name].append(frame)
        print(f"{city}: {len(parts['cells'][-1])} cells ({time.time() - started:.0f}s)", flush=True)
    tables = {name: pd.concat(frames) for name, frames in parts.items()}
    for name, table in tables.items():
        table.to_parquet(out / f"{name}.parquet")
    cells = tables["cells"]
    summary = {
        "run_dir": str(args.run_dir), "cities": len(cities), "cells": len(cells),
        "real_cells": int((~cells["is_fake"]).sum()), "fake_cells": int(cells["is_fake"].sum()),
        "stations": int(cells.loc[~cells["is_fake"], "station_key"].nunique()),
        "by_sample": {f"{s}/{'fake' if f else 'real'}": int(n)
                      for (s, f), n in cells.groupby(["sample", "is_fake"]).size().items()},
        "target_coverage": {c: int(cells[c].notna().sum()) for c in cells if c.startswith("y:")},
        "state_columns": list(tables["state"].columns),
        "treatment_columns": list(tables["treatment"].columns),
        "passed_estimator_outcomes": sorted(f"{e}:{o}" for e, o in passed),
        "seconds": round(time.time() - started, 1),
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("columns")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
