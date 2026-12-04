"""Download the Landsat 8 NDBI exports and build one calibrated NDBI series.

The old NDBI came from Landsat 8 for 2014-2017 and Sentinel-2 from 2018,
and the earlier Landsat values were computed on raw digital numbers. Here
Landsat 8 is re-exported from surface reflectance for every year
(``run_gee_sample_regions_exports.py --source l8``) and each city's Landsat
values are mapped onto the Sentinel-2 scale by quantile mapping fitted on the
land grid-years both sensors observe (2019-2024, NDVI > 0 in both). The
mapping is monotone, so it keeps each grid's rank within a year and changes
only the scale. ``NDBI`` takes calibrated Landsat to 2018 (the Sentinel-2 2018
composite covers only April to December) and Sentinel-2 from 2019.

Output ``data/active/curated/ndbi/{city}_ndbi.parquet`` with the curated schema
(``city, grid_id, year, NDBI``) plus ``source`` and ``NDBI_landsat`` (the
calibrated Landsat value for every year, kept as a single-sensor robustness
series). ``ndbi_calibration.csv`` reports the fit per city.

Usage:
    python scripts/collection/build_ndbi_calibrated.py --download-only
    python scripts/collection/build_ndbi_calibrated.py --build-only
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "src"))
from urban_intervention.config.project import ACTIVE_CITIES  # noqa: E402

PROJECT = "macro-city-engine"
BUCKET = "macro-city-engine-mit-summer-gee-staging"
GCS_PREFIX = "MIT_SUMMER_GEE_STAGING/l8"
RAW_DIR = BASE_DIR / "data" / "archive" / "staging" / "gee" / "l8"
S2_DIR = BASE_DIR / "data" / "active" / "curated" / "sentinel2"
OUT_DIR = BASE_DIR / "data" / "active" / "curated" / "ndbi"

LANDSAT_YEARS = (2014, 2015, 2016, 2017, 2018)  # Sentinel-2 2018 covers April-December only
OVERLAP_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
QUANTILES = np.linspace(0.0, 1.0, 1001)
DOWNLOAD_THREADS = 32


def download_all() -> int:
    import ee
    from google.cloud import storage

    ee.Initialize(project=PROJECT)
    client = storage.Client(project=PROJECT, credentials=ee.data.get_persistent_credentials())
    blobs = [b for b in client.bucket(BUCKET).list_blobs(prefix=f"{GCS_PREFIX}/") if b.name.endswith(".csv")]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    def fetch(blob) -> None:
        target = RAW_DIR / Path(blob.name).name
        for attempt in range(5):
            if target.exists() and target.stat().st_size == blob.size:
                return
            try:
                blob.download_to_filename(target, timeout=600)
            except Exception as error:  # network timeouts: retry the file
                print(f"  retry {blob.name} ({attempt + 1}/5): {type(error).__name__}", flush=True)
                target.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {blob.name}")

    # Single connections are slow from here; throughput scales with parallel downloads.
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        list(pool.map(fetch, blobs))
    print(f"{len(blobs)} Landsat 8 CSVs -> {RAW_DIR}")
    return len(blobs)


def landsat_panel(city: str) -> pd.DataFrame:
    files = sorted(RAW_DIR.glob(f"{city}_*.csv"))
    if not files:
        return pd.DataFrame(columns=["grid_id", "year", "NDBI"])
    frame = pd.concat([pd.read_csv(f, usecols=["grid_id", "year", "NDBI", "NDVI"]) for f in files], ignore_index=True)
    frame = frame.dropna(subset=["grid_id", "NDBI"]).assign(grid_id=lambda d: d["grid_id"].astype(str))
    if frame.duplicated(["grid_id", "year"]).any():
        raise ValueError(f"{city}: duplicate grid-year rows in Landsat 8 exports")
    return frame


def quantile_map(source: np.ndarray, target: np.ndarray):
    """Monotone map from the source distribution onto the target distribution."""
    qs, qt = np.quantile(source, QUANTILES), np.quantile(target, QUANTILES)
    return lambda values: np.interp(values, qs, qt)


def calibrate_city(city: str) -> tuple[pd.DataFrame, dict]:
    s2 = pd.read_parquet(S2_DIR / f"{city}_s2.parquet", columns=["grid_id", "year", "NDBI", "NDVI"])
    s2["grid_id"] = s2["grid_id"].astype(str)
    l8 = landsat_panel(city)
    if l8.empty:
        raise FileNotFoundError(f"{city}: no Landsat 8 exports under {RAW_DIR}")
    both = l8.merge(s2, on=["grid_id", "year"], suffixes=("_l8", "_s2"))
    both = both.loc[both["year"].isin(OVERLAP_YEARS)].dropna()
    # Fit on land only: over water both bands are near zero and the two sensors'
    # NDBI disagree in sign (coastal cities' grids include a lot of sea).
    both = both.loc[(both["NDVI_l8"] > 0) & (both["NDVI_s2"] > 0)]
    mapping = quantile_map(both["NDBI_l8"].to_numpy(), both["NDBI_s2"].to_numpy())
    l8["NDBI_landsat"] = mapping(l8["NDBI"].to_numpy())
    fitted = mapping(both["NDBI_l8"].to_numpy())
    report = {
        "city": city, "overlap_rows": len(both),
        "raw_r": float(np.corrcoef(both["NDBI_l8"], both["NDBI_s2"])[0, 1]),
        "raw_offset": float((both["NDBI_s2"] - both["NDBI_l8"]).mean()),
        "calibrated_mae": float(np.abs(fitted - both["NDBI_s2"]).mean()),
    }
    main = pd.concat([
        l8.loc[l8["year"].isin(LANDSAT_YEARS), ["grid_id", "year", "NDBI_landsat"]]
        .rename(columns={"NDBI_landsat": "NDBI"}).assign(source="landsat8_calibrated"),
        s2.loc[~s2["year"].isin(LANDSAT_YEARS), ["grid_id", "year", "NDBI"]].assign(source="sentinel2"),
    ], ignore_index=True)
    panel = main.merge(l8[["grid_id", "year", "NDBI_landsat"]], on=["grid_id", "year"], how="outer")
    panel.insert(0, "city", city)
    return panel.sort_values(["grid_id", "year"]).reset_index(drop=True), report


def build_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for city in ACTIVE_CITIES:
        panel, report = calibrate_city(city)
        panel.to_parquet(OUT_DIR / f"{city}_ndbi.parquet", index=False)
        reports.append(report)
        print(f"  {city}: r={report['raw_r']:.3f} offset={report['raw_offset']:+.3f} "
              f"mae={report['calibrated_mae']:.3f}", flush=True)
    pd.DataFrame(reports).to_csv(OUT_DIR / "ndbi_calibration.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if not args.build_only:
        download_all()
    if not args.download_only:
        build_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
