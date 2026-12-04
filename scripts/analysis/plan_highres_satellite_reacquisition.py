"""Prepare dated high-resolution image requests for the frozen STC grids.

This is an acquisition/coverage plan, not a downloaded image release. A provider
catalog footprint is not evidence of clear pixels, a granted data entitlement,
or a training-ready image. Missing event-years remain explicit in the plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import mapping, shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "data/active/satellite_event_sequences/satellite_sequence_index.parquet"
DEFAULT_OUTPUT = ROOT / "outputs/satellite_highres_20261023"
SKYSAT_COLLECTION = "SKYSAT/GEN-A/PUBLIC/ORTHO/RGB"
SKYSAT_DOCUMENTATION = (
    "https://developers.google.com/earth-engine/datasets/catalog/SKYSAT_GEN-A_PUBLIC_ORTHO_RGB"
)


def build_requests(index: pd.DataFrame, max_output_pixel_size_m: float = 1.0) -> pd.DataFrame:
    """Keep all six pretreatment years and validate the frozen spatial support."""
    if not 0 < max_output_pixel_size_m <= 1:
        raise ValueError("High-resolution requests require an output pixel size at most 1 metre")
    required = {
        "treatment_order", "city_key", "grid_id", "opening_month", "event_time",
        "target_year", "geometry_wkt", "grid_geometry_sha256", "crs",
    }
    if missing := required - set(index.columns):
        raise ValueError(f"Missing request identity fields: {sorted(missing)}")
    times = pd.to_numeric(index.event_time, errors="raise")
    if times.isna().any() or (times != times.astype(int)).any() or (times < -6).any():
        raise ValueError("Invalid event time; the state window is exactly -6 through -1")
    requests = index.loc[times.between(-6, -1)].copy()
    if requests.empty or requests.duplicated(["treatment_order", "target_year"]).any():
        raise ValueError("Empty or duplicate event-year requests")
    if requests.treatment_order.nunique() != index.treatment_order.nunique():
        raise ValueError("Every frozen event must retain its pretreatment request rows")
    openings = pd.to_datetime(requests.opening_month, utc=True, errors="raise")
    if openings.isna().any() or not requests.target_year.eq(openings.dt.year + requests.event_time).all():
        raise ValueError("Target year does not match the opening date and event time")
    for _, group in requests.groupby("treatment_order"):
        if set(group.event_time) != set(range(-6, 0)) or len(group) != 6:
            raise ValueError("Every event must retain exactly six pretreatment years")
        for key in ("city_key", "grid_id", "opening_month", "geometry_wkt", "grid_geometry_sha256", "crs"):
            if group[key].isna().any() or group[key].nunique() != 1:
                raise ValueError(f"Inconsistent or missing frozen identity: {key}")
    geometries: dict[int, tuple[float, float, float, float]] = {}
    for row in requests.drop_duplicates("treatment_order").itertuples():
        grid = wkt.loads(row.geometry_wkt)
        project = Transformer.from_crs("EPSG:4326", row.crs, always_xy=True).transform
        projected = transform(project, grid)
        xmin, ymin, xmax, ymax = projected.bounds
        if not grid.is_valid or abs(projected.area - 250_000) > 1:
            raise ValueError("Request geometry must be the frozen 500 metre grid")
        if abs(xmax - xmin - 500) > 0.05 or abs(ymax - ymin - 500) > 0.05:
            raise ValueError("Request geometry must be the frozen 500 metre grid")
        geometries[int(row.treatment_order)] = grid.bounds
    keep = list(required)
    requests = requests[sorted(keep)].sort_values(["city_key", "treatment_order", "event_time"])
    requests["window_start_inclusive"] = requests.target_year.map(lambda y: f"{int(y)}-01-01T00:00:00Z")
    requests["window_end_exclusive"] = requests.target_year.map(lambda y: f"{int(y) + 1}-01-01T00:00:00Z")
    if (pd.to_datetime(requests.window_end_exclusive, utc=True) >
            pd.to_datetime(requests.opening_month, utc=True)).any():
        raise ValueError("An image request reaches the opening date")
    requests["requested_max_output_pixel_size_m"] = float(max_output_pixel_size_m)
    requests["requested_product_types"] = "panchromatic|pansharpened_rgb"
    requests["requested_bands"] = "PAN (1 band) or pansharpened RGB (3 bands); do not synthesize SWIR"
    requests["target_output_dimensions"] = "500x500"
    requests["acquisition_status"] = "not_acquired"
    requests["training_ready"] = False
    requests["gf2_search_status"] = requests.target_year.map(
        lambda y: "requires_free_account_catalog_search" if y >= 2014 else "predates_gf2_archive"
    )
    for i, key in enumerate(("west", "south", "east", "north")):
        requests[key] = requests.treatment_order.map(lambda order, axis=i: geometries[int(order)][axis])
    return requests.reset_index(drop=True)


def acquisition_time(properties: dict) -> pd.Timestamp:
    """Use acquisition metadata/scene identity, never a basemap publication date."""
    scene_id = str(properties.get("scene_id", ""))
    match = re.search(r"_(\d{8}T\d{6}Z)(?:_|$)", scene_id)
    identity_time = pd.to_datetime(match[1], format="%Y%m%dT%H%M%SZ", utc=True) if match else None
    if properties.get("collectionStartTime"):
        timestamp = pd.to_datetime(properties["collectionStartTime"], utc=True, errors="raise")
    elif properties.get("time_start") is not None:
        timestamp = pd.to_datetime(properties["time_start"], unit="ms", utc=True, errors="raise")
    elif identity_time is not None:
        timestamp = identity_time
    else:
        raise ValueError("A source scene needs a verifiable acquisition date")
    if pd.isna(timestamp) or (identity_time is not None and timestamp.date() != identity_time.date()):
        raise ValueError("Source acquisition date disagrees with its scene identity")
    return timestamp


def match_public_catalog(requests: pd.DataFrame, catalog: dict) -> pd.DataFrame:
    """Return geometrical candidates only; pixel/cloud quality remains unverified."""
    columns = [
        "treatment_order", "city_key", "grid_id", "event_time", "target_year", "scene_id",
        "acquired_at_utc", "geometry_coverage_fraction", "pixel_quality_verified", "training_ready",
    ]
    rows = []
    projectors = {}
    grids = {}
    for feature in catalog.get("features", []):
        props = feature["properties"]
        acquired = acquisition_time(props)
        footprint = shape(feature["geometry"])
        if not footprint.is_valid:
            raise ValueError("Invalid source footprint")
        for row in requests.loc[requests.target_year.eq(acquired.year)].itertuples():
            key = int(row.treatment_order)
            if key not in grids:
                grids[key] = wkt.loads(row.geometry_wkt)
            grid = grids[key]
            if not grid.intersects(footprint):
                continue
            if row.crs not in projectors:
                projectors[row.crs] = Transformer.from_crs("EPSG:4326", row.crs, always_xy=True).transform
            project = projectors[row.crs]
            fraction = transform(project, grid.intersection(footprint)).area / transform(project, grid).area
            if fraction <= 0:
                continue
            rows.append({
                "treatment_order": key, "city_key": row.city_key, "grid_id": row.grid_id,
                "event_time": int(row.event_time), "target_year": int(row.target_year),
                "scene_id": props["scene_id"], "acquired_at_utc": acquired.isoformat(),
                "geometry_coverage_fraction": min(1.0, fraction),
                "pixel_quality_verified": False, "training_ready": False,
            })
    return pd.DataFrame(rows, columns=columns)


def query_skysat_catalog(project: str, bounds: list[float]) -> dict:
    import ee

    ee.Initialize(project=project)
    ee.data.setDeadline(60000)
    collection = ee.ImageCollection(SKYSAT_COLLECTION).filterBounds(ee.Geometry.Rectangle(bounds))
    count = collection.size().getInfo()
    if count > 5000:
        raise ValueError("Refuse an unexpectedly large public catalog request")
    return ee.FeatureCollection(collection.toList(count).map(lambda item: ee.Feature(
        ee.Image(item).geometry(), {
            "scene_id": ee.Image(item).get("system:index"),
            "time_start": ee.Image(item).get("system:time_start"),
            "collectionStartTime": ee.Image(item).get("collectionStartTime"),
        },
    ))).getInfo()


def write_plan(requests: pd.DataFrame, catalog: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    requests.to_parquet(output / "highres_event_year_requests.parquet", index=False)
    requests.drop(columns="geometry_wkt").to_csv(output / "highres_event_year_requests.csv", index=False)
    events = requests.drop_duplicates("treatment_order")
    features = [{
        "type": "Feature", "geometry": mapping(wkt.loads(row.geometry_wkt)),
        "properties": {"treatment_order": int(row.treatment_order), "city_key": row.city_key,
                       "grid_id": str(row.grid_id), "opening_month": str(row.opening_month),
                       "grid_geometry_sha256": row.grid_geometry_sha256},
    } for row in events.itertuples()]
    (output / "frozen_event_grids.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": features}, ensure_ascii=False), encoding="utf-8")
    city_year = requests.groupby(["city_key", "target_year"]).agg(
        event_count=("treatment_order", "size"), west=("west", "min"), south=("south", "min"),
        east=("east", "max"), north=("north", "max"),
    ).reset_index()
    city_year.to_csv(output / "city_year_search_requests.csv", index=False)
    candidates = match_public_catalog(requests, catalog)
    candidates.to_csv(output / "skysat_event_year_candidates.csv", index=False)
    catalog_text = json.dumps(catalog, sort_keys=True, ensure_ascii=False)
    (output / "skysat_public_catalog.geojson").write_text(catalog_text, encoding="utf-8")
    supported = candidates.loc[candidates.geometry_coverage_fraction.ge(0.8)]
    summary = {
        "created_at_utc": datetime.now(UTC).isoformat(), "artifact_kind": "acquisition_plan_not_image_release",
        "events": int(events.shape[0]), "cities": int(events.city_key.nunique()),
        "pretreatment_frames": int(len(requests)), "year_counts": {
            str(y): int(n) for y, n in requests.groupby("target_year").size().items()
        },
        "requested_max_output_pixel_size_m": float(requests.requested_max_output_pixel_size_m.max()),
        "accepted_product_types": ["panchromatic", "pansharpened_rgb"],
        "target_output_dimensions": "500x500",
        "missing_or_unacquired_frames": int(len(requests)), "new_images_downloaded": 0,
        "gf2_prelaunch_request_frames": int(requests.target_year.lt(2014).sum()),
        "gf2_catalog_search_pending_frames": int(requests.target_year.ge(2014).sum()),
        "skysat_public_catalog_scenes": len(catalog.get("features", [])),
        "skysat_geometrical_candidate_pairs": len(candidates),
        "skysat_candidate_frames_ge80pct": int(len(supported[["treatment_order", "target_year"]].drop_duplicates())),
        "skysat_catalog_sha256": hashlib.sha256(catalog_text.encode()).hexdigest(),
        "skysat_catalog_source": SKYSAT_COLLECTION, "skysat_documentation": SKYSAT_DOCUMENTATION,
        "training_ready": False,
    }
    (output / "highres_reacquisition_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "free_research_request_draft.md").write_text(
        "# 免费科研影像申请技术草案\n\n"
        "申请人、单位、联系方式和项目负责人由实际申请人填写；本文件没有对外提交。\n\n"
        f"研究对象：{summary['cities']}个城市、{summary['events']}个固定500米网格事件；"
        f"需求为{summary['pretreatment_frames']}个开通前年份位置，详见同目录CSV和GeoJSON。\n\n"
        "用途：地铁开通干预下城市状态表征与跨城响应迁移的非商业科研。\n\n"
        "优先申请输出像元间距约1米或更优的高分二号全色、全色融合RGB影像，两类产品均可接受。"
        "每景须附拍摄时间、传感器、产品类型、输出像元间距、原生各波段GSD、融合方式、"
        "坐标参考、覆盖足迹、质量标记及科研使用条款；原生分辨率用于复现和分层分析，"
        "不作为全色或融合产品的额外排除条件。\n\n"
        "时间约束：每张图必须位于对应请求的完整目标日历年且早于开通；无景保留缺失，"
        "不以开通后影像、现代底图或插值放大替补。高分二号发射前的请求另需更早的历史源，"
        "不能默认为该星可覆盖。\n\n"
        "阶段策略：先返回景号、拍摄日期及覆盖目录，再选32–64个覆盖不同城市和年份的网格试采；"
        "验收后按相同合同分批下载。公开影像源已筛查的覆盖证据见同目录audit文件。\n",
        encoding="utf-8",
    )
    return summary


def select_pilot_requests(requests: pd.DataFrame, pilot_csv: Path) -> pd.DataFrame:
    pilot_orders = pd.read_csv(pilot_csv, usecols=["treatment_order"])
    if pilot_orders.treatment_order.duplicated().any():
        raise ValueError("Pilot request list contains duplicate treatment orders")
    selected = requests.loc[requests.treatment_order.isin(pilot_orders.treatment_order)].copy()
    missing = set(pilot_orders.treatment_order) - set(selected.treatment_order)
    if missing or selected.treatment_order.nunique() != 64:
        raise ValueError(f"Pilot must contain 64 known events; missing={sorted(missing)}")
    if not selected.groupby("treatment_order").size().eq(6).all():
        raise ValueError("Every pilot event must retain six pretreatment requests")
    return selected.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-output-pixel-size-m", type=float, default=1.0)
    parser.add_argument("--pilot-request-csv", type=Path)
    parser.add_argument("--skysat-catalog", type=Path)
    parser.add_argument("--query-skysat", action="store_true")
    parser.add_argument("--gee-project", default="macro-city-engine")
    args = parser.parse_args()
    if args.query_skysat == bool(args.skysat_catalog):
        parser.error("Choose exactly one of --query-skysat or --skysat-catalog")
    requests = build_requests(pd.read_parquet(args.sequence_index), args.max_output_pixel_size_m)
    if args.pilot_request_csv:
        requests = select_pilot_requests(requests, args.pilot_request_csv)
    if args.query_skysat:
        bounds = [float(requests.west.min()), float(requests.south.min()),
                  float(requests.east.max()), float(requests.north.max())]
        catalog = query_skysat_catalog(args.gee_project, bounds)
    else:
        catalog = json.loads(args.skysat_catalog.read_text(encoding="utf-8"))
    summary = write_plan(requests, catalog, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
