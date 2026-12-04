"""Pretraining samples from untreated grids: inputs as in the cell table, untreated dynamics as targets.

Each sample is a spatial-donor grid (>= 3 km from every station, not water)
with a pseudo opening year ``o``. Its inputs are built exactly like a labelled
cell's (``state`` columns cut at o-2 and the eight neighbour histories), and its
targets ``d:{outcome}:{k}`` are its change from the matching window (o-3, o-2)
to o+k minus the city's donor mean of the same change: what a treated cell's
matched controls subtract. Writes ``{out}/{city}.parquet``; finished cities are
skipped.

    python scripts/representation/build_pretrain_table.py --out data/active/pretrain_inputs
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
from urban_intervention.causal.units import donor_mask  # noqa: E402
from urban_intervention.data.paths import REFERENCE_GRID_DIR  # noqa: E402
from urban_intervention.representation import cells as C  # noqa: E402, N812


def build_city(city: str, stations: pd.DataFrame, args, rng: np.random.Generator) -> pd.DataFrame:
    universe = pd.read_parquet(ROOT / "data/active/causal/grid_universe" / f"{city}.parquet")
    grids = pd.Index(universe["grid_id"].astype(str))
    donors = donor_mask(universe)
    panels = city_panels(ROOT, city, grids, ROOT / "data/staging/poi" / f"{city}_poi_counts.parquet")

    pool = grids[donors]
    chosen = rng.choice(len(pool), size=min(args.cells_per_city, len(pool)), replace=False)
    years = np.arange(args.first_year, args.last_year + 1)
    picks = np.stack([rng.choice(years, size=args.years_per_cell, replace=False) for _ in chosen])
    units = pd.DataFrame({"city_key": city, "grid_id": np.repeat(pool[chosen], args.years_per_cell),
                          "opening_year": picks.ravel()})
    rc = units["grid_id"].str.extract(r"^g(\d+)x(\d+)$").astype(int)
    units["row"], units["col"] = rc[0].to_numpy(), rc[1].to_numpy()
    units.index = units["city_key"] + ":" + units["grid_id"] + ":" + units["opening_year"].astype(str)

    state = C.history_features(panels, grids, units)
    location = C.grid_values(ROOT / "data/active/curated/location_features" / f"{city}_location.parquet",
                             units["grid_id"], ["dist_main_km", "dist_nearest_subcentre_km",
                                                "dist_nearest_centre_km"])
    state = state.join(np.log1p(location.clip(lower=0)).add_prefix("loc_"))
    state["population_log"] = C.population_at(
        ROOT / "data/active/curated/population" / f"{city}_pop.parquet", units)
    centroids = pd.read_parquet(REFERENCE_GRID_DIR / city / f"{city}_grids.parquet",
                                columns=["grid_id", "centroid_lon", "centroid_lat"])
    centroids = centroids.assign(grid_id=centroids["grid_id"].astype(str)).set_index("grid_id")
    state = state.join(C.network_state(stations.loc[stations["city_key"].eq(city)], units, centroids))
    neighbours = C.neighbour_histories(panels, grids, units)
    targets = C.pretrain_targets(panels, grids, units, donors)
    table = units[["city_key", "grid_id", "opening_year", "row", "col"]].join(
        state.astype(np.float32)).join(neighbours).join(targets)
    return table.loc[targets.notna().any(axis=1)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/active/pretrain_inputs")
    parser.add_argument("--cities", nargs="*")
    parser.add_argument("--cells-per-city", type=int, default=10000)
    parser.add_argument("--years-per-cell", type=int, default=2)
    parser.add_argument("--first-year", type=int, default=2015)
    parser.add_argument("--last-year", type=int, default=2021)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    stations = pd.read_parquet(ROOT / "data/active/reference/transit/canonical_station_events_resolved.parquet",
                               columns=["city_key", "station_event_id", "lines", "wgs84_lon", "wgs84_lat",
                                        "opening_date", "line_addition_date", "primary_design_excluded"])
    stations = stations.loc[stations["primary_design_excluded"].ne(True)]
    cities = args.cities or sorted(p.stem for p in (ROOT / "data/active/causal/grid_universe").glob("*.parquet"))
    started = time.time()
    for i, city in enumerate(cities):
        target = out / f"{city}.parquet"
        if target.exists():
            continue
        table = build_city(city, stations, args, np.random.default_rng(args.seed + i))
        tmp = target.with_suffix(".tmp")
        table.to_parquet(tmp)
        tmp.replace(target)
        print(f"{city}: {len(table)} samples ({time.time() - started:.0f}s)", flush=True)
    (out / "manifest.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
