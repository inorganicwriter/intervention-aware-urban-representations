"""AlphaEarth embeddings for every cell of the per-cell table, at opening year - 2.

Covers real station cells and pseudo-treated cells alike. The product starts
in 2017, so openings before 2019 stay missing (``alphaearth_available=False``),
never filled from a later year. Each (grid, year) is reduced once over the
frozen 500 m grid polygon; results are cached per city so a rerun only fetches
what is missing.

Output: ``{cells}/alphaearth.parquet`` (``unit_id``, ``target_year``,
``alphaearth_available``, ``A00``-``A63``) and ``{cells}/alphaearth_cache/``.

    python scripts/collection/extract_cell_alphaearth.py --cells data/active/cell_inputs
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_alphaearth_embeddings as ae  # noqa: E402
from urban_intervention.data.paths import REFERENCE_GRID_DIR  # noqa: E402

CUT = -2
FIRST_YEAR = 2017
logger = logging.getLogger("cell_alphaearth")


def fetch(city: str, year: int, grids: pd.DataFrame) -> pd.DataFrame:
    """Mean bands over each grid polygon for one city-year batch."""
    import ee

    features = [ee.Feature(ee.Geometry.Polygon(ae.grid_polygon_coordinates(w), proj="EPSG:4326",
                                               geodesic=False), {"grid_id": g})
                for g, w in zip(grids["grid_id"], grids["geometry_wkt"], strict=True)]
    image = ee.ImageCollection(ae.ALPHAEARTH_COLLECTION).filterDate(
        f"{year}-01-01", f"{year + 1}-01-01").mosaic().select(ae.BANDS)
    for attempt in range(3):
        try:
            reduced = image.reduceRegions(collection=ee.FeatureCollection(features),
                                          reducer=ee.Reducer.mean(), scale=10, tileScale=2).getInfo()
            break
        except Exception as exc:  # network or quota; retry with backoff
            logger.warning("%s %d attempt %d: %s", city, year, attempt + 1, exc)
            time.sleep(2 * (attempt + 1))
    else:
        return pd.DataFrame()
    rows = []
    for f in reduced.get("features", []):
        props = f.get("properties", {})
        rows.append({"grid_id": props.get("grid_id"), "target_year": year,
                     **{b: props.get(b) for b in ae.BANDS}})
    return pd.DataFrame(rows)


def city_embeddings(city: str, wanted: pd.DataFrame, cache: Path, batch: int) -> pd.DataFrame:
    path = cache / f"{city}.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["grid_id", "target_year"])
    todo = wanted.merge(have[["grid_id", "target_year"]], how="left", indicator=True)
    todo = todo.loc[todo["_merge"].eq("left_only")].drop(columns="_merge")
    if not todo.empty:
        polygons = pd.read_parquet(REFERENCE_GRID_DIR / city / f"{city}_grids.parquet",
                                   columns=["grid_id", "geometry_wkt"])
        todo = todo.merge(polygons.assign(grid_id=polygons["grid_id"].astype(str)), on="grid_id")
        frames = [have]
        for year, group in todo.groupby("target_year"):
            for start in range(0, len(group), batch):
                frames.append(fetch(city, int(year), group.iloc[start:start + batch]))
        have = pd.concat([f for f in frames if not f.empty], ignore_index=True)
        have.to_parquet(path, index=False)
        logger.info("%s: %d grid-years cached", city, len(have))
    return have


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default="data/active/cell_inputs")
    parser.add_argument("--project", default="macro-city-engine")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--cities", nargs="*", default=None)
    args = parser.parse_args(argv)
    cells_dir = ROOT / args.cells
    cells = pd.read_parquet(cells_dir / "cells.parquet", columns=["city_key", "grid_id", "opening_year"])
    cells["target_year"] = cells["opening_year"] + CUT
    if args.cities:
        cells = cells.loc[cells["city_key"].isin(args.cities)]
    cache = cells_dir / "alphaearth_cache"
    cache.mkdir(exist_ok=True)
    ae.init_ee(args.project)
    import ee

    ee.data.setDeadline(120000)
    eligible = cells.loc[cells["target_year"] >= FIRST_YEAR]
    tables = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(city_embeddings, city,
                            g[["grid_id", "target_year"]].drop_duplicates(), cache, args.batch_size): city
                for city, g in eligible.groupby("city_key")}
        for job in as_completed(jobs):
            tables[jobs[job]] = job.result().assign(city_key=jobs[job])
    bands = pd.concat(tables.values(), ignore_index=True) if tables else pd.DataFrame()
    out = cells.reset_index()[["unit_id", "city_key", "grid_id", "target_year"]]
    out = out.merge(bands, on=["city_key", "grid_id", "target_year"], how="left")
    values = out[ae.BANDS].apply(pd.to_numeric, errors="coerce")
    out[ae.BANDS] = values
    out["alphaearth_available"] = np.isfinite(values.to_numpy(float)).all(axis=1)
    out.loc[~out["alphaearth_available"], ae.BANDS] = np.nan
    if not args.cities:
        out.to_parquet(cells_dir / "alphaearth.parquet", index=False)
    logger.info("cells %d, with embedding %d (%.1f%%)", len(out), out["alphaearth_available"].sum(),
                100 * out["alphaearth_available"].mean())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
