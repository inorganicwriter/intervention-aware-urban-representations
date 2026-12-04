"""Build the all-grid universe for unit-level matching and GSC.

No grid is selected as a control here. The output preserves every reference
grid and exposes treatment/contamination flags for later, event-specific audit.

Spatial exposure (distance to any station, exclusion reason) does not depend
on opening dates. When the original exposure tables are not present, the
existing universe files are the source and only the date-dependent columns are
refreshed: treated flags from the opening events and the nearest station's
opening year from the resolved station table.

``persistent_water`` marks grids whose median NDVI over 2019-2024 is at most
-0.05 (Sentinel-2; Landsat 8 where Sentinel-2 does not cover the grid). Sea,
lakes and wide rivers cannot receive a station and are not used as controls.
No station grid falls below the threshold (their minimum is about -0.02).
"""

from __future__ import annotations

import json

import pandas as pd

from urban_intervention.data.paths import (
    GRID_UNIVERSE_BY_CITY,
    GRID_UNIVERSE_DIR,
    GRID_UNIVERSE_METADATA,
    OUTPUT_HOUSING_DID_DIR,
    RESOLVED_STATION_EVENTS,
    SENTINEL2_DIR,
    STAGING_DIR,
    TREATMENT_UNIT_LIST,
)

EXPOSURE_DIR = OUTPUT_HOUSING_DID_DIR / "grid_spatial_exposure"
LANDSAT_DIR = STAGING_DIR / "gee" / "l8"
WATER_YEARS = range(2019, 2025)
WATER_NDVI = -0.05


def median_ndvi(city: str) -> pd.Series:
    """Median NDVI per grid over ``WATER_YEARS``: Sentinel-2, else Landsat 8."""
    s2 = pd.read_parquet(SENTINEL2_DIR / f"{city}_s2.parquet", columns=["grid_id", "year", "NDVI"])
    s2 = s2.loc[s2["year"].isin(WATER_YEARS)].assign(grid_id=lambda d: d["grid_id"].astype(str))
    out = s2.groupby("grid_id")["NDVI"].median()
    files = [LANDSAT_DIR / f"{city}_{year}.csv" for year in WATER_YEARS]
    if all(f.exists() for f in files):
        l8 = pd.concat([pd.read_csv(f, usecols=["grid_id", "NDVI"]) for f in files], ignore_index=True)
        l8 = l8.assign(grid_id=lambda d: d["grid_id"].astype(str)).groupby("grid_id")["NDVI"].median()
        out = out.combine_first(l8)
    return out


def main() -> None:
    treatments = pd.read_parquet(TREATMENT_UNIT_LIST, columns=["city_key", "grid_id", "event_type"])
    treatments = treatments.loc[treatments["event_type"].eq("opening"), ["city_key", "grid_id"]]
    station_year = pd.read_parquet(RESOLVED_STATION_EVENTS).set_index("station_event_id")["opening_year"]
    sources = sorted(EXPOSURE_DIR.glob("*.parquet")) or sorted(GRID_UNIVERSE_DIR.glob("*.parquet"))
    treated_keys = set(map(tuple, treatments.itertuples(index=False, name=None)))
    GRID_UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    city_rows: list[dict[str, object]] = []
    found_treatments = 0
    for path in sources:
        frame = pd.read_parquet(
            path,
            columns=[
                "city_key",
                "grid_id",
                "nearest_station_polygon_distance_m",
                "nearest_station_event_id",
                "nearest_station_opening_year",
                "station_containing_grid",
                "primary_spatial_exclusion_reason",
            ],
        )
        frame["nearest_station_opening_year"] = (
            frame["nearest_station_event_id"].map(station_year).fillna(frame["nearest_station_opening_year"])
        )
        if frame[["city_key", "grid_id"]].duplicated().any():
            raise RuntimeError(f"duplicate city-grid keys in {path}")
        keys = list(map(tuple, frame[["city_key", "grid_id"]].itertuples(index=False, name=None)))
        frame["is_experimental_grid"] = [key in treated_keys for key in keys]
        frame["is_nonexperimental_grid"] = ~frame["is_experimental_grid"]
        frame["known_station_contamination"] = frame["station_containing_grid"] | frame[
            "nearest_station_polygon_distance_m"
        ].lt(1_000)
        found_treatments += int(frame["is_experimental_grid"].sum())
        city = str(frame["city_key"].iloc[0])
        frame["median_ndvi_2019_2024"] = frame["grid_id"].astype(str).map(median_ndvi(city))
        frame["persistent_water"] = frame["median_ndvi_2019_2024"].le(WATER_NDVI)
        if (frame["persistent_water"] & frame["is_experimental_grid"]).any():
            raise RuntimeError(f"{city}: a station grid is classified as water")
        frame.to_parquet(GRID_UNIVERSE_DIR / f"{city}.parquet", index=False, compression="zstd")
        city_rows.append(
            {
                "city_key": city,
                "all_grids": len(frame),
                "experimental_grids": int(frame["is_experimental_grid"].sum()),
                "nonexperimental_grids": int(frame["is_nonexperimental_grid"].sum()),
                "known_station_contaminated_nonexperimental_grids": int(
                    (frame["is_nonexperimental_grid"] & frame["known_station_contamination"]).sum()
                ),
                "persistent_water_grids": int(frame["persistent_water"].sum()),
                "no_ndvi_grids": int(frame["median_ndvi_2019_2024"].isna().sum()),
            }
        )
    if found_treatments != len(treatments):
        raise RuntimeError(
            f"only {found_treatments} of {len(treatments)} treatment grids found in universe"
        )
    summary = pd.DataFrame(city_rows).sort_values("city_key")
    summary.to_csv(GRID_UNIVERSE_BY_CITY, index=False, encoding="utf-8-sig")
    metadata = {
        "schema": "counterfactual_grid_universe",
        "cities": len(summary),
        "all_grids": int(summary["all_grids"].sum()),
        "experimental_grids": int(summary["experimental_grids"].sum()),
        "nonexperimental_grids": int(summary["nonexperimental_grids"].sum()),
        "persistent_water_grids": int(summary["persistent_water_grids"].sum()),
        "water_rule": f"median NDVI {WATER_YEARS.start}-{WATER_YEARS.stop - 1} <= {WATER_NDVI} "
                      "(Sentinel-2, Landsat 8 where Sentinel-2 is missing)",
        "selection_performed": False,
        "note": "known_station_contamination is an audit flag, not a silent prefilter; "
                "persistent_water grids are excluded from donors by causal.units.donor_mask",
    }
    GRID_UNIVERSE_METADATA.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
