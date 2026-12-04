"""Build the treatment list from the resolved station events.

Two event types share one table:

- ``opening``: a station's first opening (2010 onwards), one per grid, from the
  stations eligible for the primary design;
- ``line_addition``: a later line reaching an existing transfer station
  (``line_addition_date``), estimated against other existing-station grids.

Grid assignment reuses the reviewed grid of the previous list for known
stations and otherwise takes the grid that contains the station point. The
previous list is archived before it is replaced.

Usage:
    python scripts/data/build_treatment_unit_list.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from urban_intervention.data.paths import RESOLVED_STATION_EVENTS  # noqa: E402

CAUSAL = ROOT / "data/active/causal"
LIST_PATH = CAUSAL / "treatment_unit_list.parquet"
ARCHIVE = ROOT / "data/archive/superseded/treatment_unit_list_before_first_opening_fix"
FIRST_YEAR, LAST_YEAR = 2010, 2025
COLUMNS = ["treatment_order", "event_type", "city_key", "grid_id", "station_event_id", "station_name",
           "wgs84_lon", "wgs84_lat", "opening_date", "opening_month", "first_opening_date",
           "competing_event_ids", "post_treatment_censor_year"]


def containing_grid(city: str, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    grids = pd.read_parquet(ROOT / f"data/active/reference/grids/{city}/{city}_grids.parquet",
                            columns=["grid_id", "lon_min", "lat_min", "lon_max", "lat_max",
                                     "centroid_lon", "centroid_lat"])
    tree = cKDTree(grids[["centroid_lon", "centroid_lat"]].to_numpy())
    _, idx = tree.query(np.column_stack([lon, lat]), k=4)
    out = []
    for point, candidates in zip(np.column_stack([lon, lat]), idx, strict=True):
        box = grids.iloc[candidates]
        inside = box[(box.lon_min <= point[0]) & (point[0] < box.lon_max)
                     & (box.lat_min <= point[1]) & (point[1] < box.lat_max)]
        out.append(str((inside if len(inside) else box).iloc[0]["grid_id"]))
    return np.asarray(out)


def main() -> int:
    stations = pd.read_parquet(RESOLVED_STATION_EVENTS)
    stations = stations.loc[~stations["primary_design_excluded"].astype(bool)].copy()
    previous = pd.read_parquet(LIST_PATH)
    known = previous.set_index("station_event_id")["grid_id"]
    stations["grid_id"] = stations["station_event_id"].map(known)
    for city, idx in stations.index[stations["grid_id"].isna()].groupby(stations.loc[stations["grid_id"].isna(), "city_key"]).items():
        part = stations.loc[idx]
        stations.loc[idx, "grid_id"] = containing_grid(city, part["wgs84_lon"].to_numpy(), part["wgs84_lat"].to_numpy())
    stations["first_opening_date"] = pd.to_datetime(stations["opening_date"])

    opening = stations.assign(event_type="opening", opening_date=stations["first_opening_date"])
    opening = opening.loc[opening["opening_date"].dt.year.between(FIRST_YEAR, LAST_YEAR)]
    duplicated = opening.duplicated(["city_key", "grid_id"], keep=False)
    if duplicated.any():
        raise RuntimeError(f"{int(duplicated.sum())} opening events share a grid: {opening.loc[duplicated, 'station_event_id'].tolist()}")
    addition = stations.loc[stations["line_addition_date"].notna()].assign(event_type="line_addition")
    addition["opening_date"] = pd.to_datetime(addition["line_addition_date"])
    addition = addition.loc[addition["opening_date"].dt.year.between(FIRST_YEAR, LAST_YEAR)]

    events = pd.concat([opening, addition], ignore_index=True)
    events["station_name"] = events["canonical_station_name"]
    events["opening_month"] = events["opening_date"].dt.to_period("M").astype(str)
    events["post_treatment_censor_year"] = pd.to_numeric(events.get("post_treatment_censor_year"), errors="coerce")
    events = events.sort_values(["opening_date", "city_key", "grid_id", "event_type", "station_event_id"],
                                kind="stable").reset_index(drop=True)
    events.insert(0, "treatment_order", range(1, len(events) + 1))
    events = events[COLUMNS]

    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name in ("treatment_unit_list.parquet", "treatment_unit_list.csv", "treatment_unit_list_metadata.json"):
        if (CAUSAL / name).exists() and not (ARCHIVE / name).exists():
            shutil.copy2(CAUSAL / name, ARCHIVE / name)
    events.to_parquet(LIST_PATH, index=False)
    events.to_csv(CAUSAL / "treatment_unit_list.csv", index=False, encoding="utf-8-sig")
    meta = {
        "source": str(RESOLVED_STATION_EVENTS.relative_to(ROOT)),
        "ordering": ["opening_date", "city_key", "grid_id", "event_type", "station_event_id"],
        "events": int(len(events)),
        "event_types": {str(k): int(v) for k, v in events["event_type"].value_counts().items()},
        "opening_years": [FIRST_YEAR, LAST_YEAR],
        "previous_list_archived": str(ARCHIVE.relative_to(ROOT)),
    }
    (CAUSAL / "treatment_unit_list_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    removed = set(previous["station_event_id"]) - set(opening["station_event_id"])
    print(f"openings removed from the previous list: {len(removed)}; "
          f"added: {len(set(opening['station_event_id']) - set(previous['station_event_id']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
