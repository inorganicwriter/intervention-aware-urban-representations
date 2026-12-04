"""Validate and crop legally acquired 1 m PAN/RGB scenes into frozen grids.

Outputs are staging artifacts pending manual review, never training-ready releases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform_geom
from rasterio.warp import transform as transform_coordinates
from shapely import wkt
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as transform_geometry

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REQUESTS = ROOT / "outputs/satellite_highres_1m/pilot64_plan/highres_event_year_requests.parquet"
PRODUCT_BANDS = {"panchromatic": 1, "pansharpened_rgb": 3}
REQUIRED_MANIFEST_COLUMNS = {
    "treatment_order",
    "image_path",
    "acquired_at_utc",
    "product_type",
    "output_pixel_size_m",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def request_for_scene(requests: pd.DataFrame, order: int, acquired_at: pd.Timestamp) -> dict:
    matches = requests.loc[
        requests.treatment_order.eq(order) & requests.target_year.eq(acquired_at.year)
    ]
    if len(matches) != 1:
        raise ValueError(f"Scene must match exactly one request for event {order} and year {acquired_at.year}")
    row = matches.iloc[0].to_dict()
    opening = pd.to_datetime(row["opening_month"], utc=True)
    if not pd.Timestamp(f"{acquired_at.year}-01-01", tz="UTC") <= acquired_at < opening:
        raise ValueError("Scene acquisition date is outside its pretreatment request window")
    return row


def target_grid(row: dict) -> tuple[Affine, list[float]]:
    grid = wkt.loads(row["geometry_wkt"])
    project = Transformer.from_crs("EPSG:4326", row["crs"], always_xy=True).transform
    projected = transform_geometry(project, grid)
    xmin, ymin, xmax, ymax = projected.bounds
    if not np.allclose([xmax - xmin, ymax - ymin], 500, atol=0.05):
        raise ValueError("High-resolution import requires the frozen 500 metre grid")
    return Affine(1, 0, xmin, 0, -1, ymax), [xmin, ymin, xmax, ymax]


def source_pixel_size_m(src, target_crs: str) -> float:
    transform = src.transform
    if src.crs.is_projected:
        if src.crs.linear_units.lower() not in {"metre", "meter"}:
            raise ValueError(f"Unsupported projected source units: {src.crs.linear_units}")
        return max(float(np.hypot(transform.a, transform.b)), float(np.hypot(transform.d, transform.e)))
    x, y = transform * (src.width / 2, src.height / 2)
    xs, ys = transform_coordinates(
        src.crs,
        target_crs,
        [x, x + transform.a, x + transform.d],
        [y, y + transform.b, y + transform.e],
    )
    return max(
        float(np.hypot(xs[1] - xs[0], ys[1] - ys[0])),
        float(np.hypot(xs[2] - xs[0], ys[2] - ys[0])),
    )


def save_preview(path: Path, pixels: np.ndarray, valid: np.ndarray) -> None:
    values = pixels[:, valid]
    if not values.size:
        raise ValueError("Cannot preview an empty image")
    low, high = np.nanpercentile(values, [2, 98])
    scaled = np.clip((pixels - low) / max(float(high - low), 1e-6), 0, 1)
    scaled[:, ~valid] = 0
    array = (scaled * 255).round().astype(np.uint8)
    image = array[0] if array.shape[0] == 1 else np.moveaxis(array[:3], 0, -1)
    Image.fromarray(image).save(path)


def import_scene(
    row: dict,
    source_path: Path,
    product_type: str,
    acquired_at: pd.Timestamp,
    output_pixel_size_m: float,
    output: Path,
    min_valid_fraction: float = 0.8,
) -> dict:
    if product_type not in PRODUCT_BANDS:
        raise ValueError(f"Unsupported high-resolution product type: {product_type}")
    if not 0 < output_pixel_size_m <= 1:
        raise ValueError("High-resolution source output pixel size must be at most 1 metre")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    expected_bands = PRODUCT_BANDS[product_type]
    transform, bounds = target_grid(row)
    stem = f"{int(row['treatment_order']):06d}_{int(row['target_year'])}_{product_type}"
    image_path = output / "images" / row["city_key"] / f"{stem}.tif"
    preview_path = output / "previews" / row["city_key"] / f"{stem}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(source_path) as src:
        if src.crs is None:
            raise ValueError("Source raster must have a CRS")
        if src.count != expected_bands:
            raise ValueError(f"{product_type} requires exactly {expected_bands} source bands")
        measured_pixel_size = source_pixel_size_m(src, row["crs"])
        if measured_pixel_size > 1.05:
            raise ValueError(f"Source raster pixel size is {measured_pixel_size:.3f} m, above the 1 m contract")
        grid_geojson = transform_geom("EPSG:4326", src.crs, mapping(wkt.loads(row["geometry_wkt"])))
        grid = shape(grid_geojson)
        coverage = grid.intersection(box(*src.bounds)).area / grid.area
        if coverage < min_valid_fraction:
            raise ValueError(f"Source geometry covers only {coverage:.3f} of the frozen grid")
        with WarpedVRT(
            src,
            crs=row["crs"],
            transform=transform,
            width=500,
            height=500,
            resampling=Resampling.bilinear,
            src_nodata=src.nodata,
            nodata=0,
        ) as vrt:
            masked = vrt.read(masked=True)
        pixels = np.asarray(masked.filled(0), dtype=np.float32)
        valid = ~np.ma.getmaskarray(masked).any(axis=0) & np.isfinite(pixels).all(axis=0)
        valid_fraction = float(valid.mean())
        if valid_fraction < min_valid_fraction:
            raise ValueError(f"Source has only {valid_fraction:.3f} valid pixels")
        stack = np.concatenate([pixels, valid[None].astype(np.float32)], axis=0)
        temporary = image_path.with_suffix(".tif.tmp")
        with rasterio.open(
            temporary,
            "w",
            driver="GTiff",
            width=500,
            height=500,
            count=expected_bands + 1,
            dtype="float32",
            crs=row["crs"],
            transform=transform,
            nodata=np.nan,
            compress="deflate",
        ) as dst:
            dst.write(stack)
            names = ["pan"] if expected_bands == 1 else ["red", "green", "blue"]
            for index, name in enumerate([*names, "valid_mask"], 1):
                dst.set_band_description(index, name)
            dst.update_tags(
                treatment_order=int(row["treatment_order"]),
                grid_id=row["grid_id"],
                target_year=int(row["target_year"]),
                product_type=product_type,
                acquired_at_utc=acquired_at.isoformat(),
                grid_geometry_sha256=row["grid_geometry_sha256"],
            )
        temporary.replace(image_path)
    save_preview(preview_path, pixels, valid)
    return {
        "treatment_order": int(row["treatment_order"]),
        "city_key": row["city_key"],
        "grid_id": row["grid_id"],
        "target_year": int(row["target_year"]),
        "event_time": int(row["event_time"]),
        "acquired_at_utc": acquired_at.isoformat(),
        "product_type": product_type,
        "source_output_pixel_size_m": float(output_pixel_size_m),
        "measured_source_pixel_size_m": measured_pixel_size,
        "target_output_pixel_size_m": 1.0,
        "target_dimensions": "500x500",
        "target_bounds_projected": bounds,
        "valid_pixel_fraction": valid_fraction,
        "image_path": image_path.relative_to(output).as_posix(),
        "image_sha256": sha256_file(image_path),
        "preview_path": preview_path.relative_to(output).as_posix(),
        "source_path": str(source_path.resolve()),
        "source_sha256": sha256_file(source_path),
        "ingestion_status": "validated_pending_manual_review",
        "training_ready": False,
    }


def import_manifest(requests: pd.DataFrame, manifest: pd.DataFrame, source_root: Path, output: Path) -> dict:
    if missing := REQUIRED_MANIFEST_COLUMNS - set(manifest.columns):
        raise ValueError(f"Missing source manifest fields: {sorted(missing)}")
    output.mkdir(parents=True, exist_ok=False)
    accepted, rejected = [], []
    for position, source in manifest.iterrows():
        try:
            acquired = pd.to_datetime(str(source.acquired_at_utc), utc=True)
            row = request_for_scene(requests, int(source.treatment_order), acquired)
            record = import_scene(
                row,
                Path(source.image_path) if Path(source.image_path).is_absolute() else source_root / source.image_path,
                str(source.product_type),
                acquired,
                float(source.output_pixel_size_m),
                output,
            )
            record["source_metadata"] = {
                key: value for key, value in source.to_dict().items() if key not in REQUIRED_MANIFEST_COLUMNS
            }
            stem = f"{int(row['treatment_order']):06d}_{int(row['target_year'])}_{source.product_type}"
            record_path = output / "records" / row["city_key"] / f"{stem}.json"
            write_json(record_path, record)
            record["record_path"] = record_path.relative_to(output).as_posix()
            accepted.append(record)
        except (OSError, ValueError, TypeError, rasterio.errors.RasterioError) as exc:
            rejected.append({
                "manifest_row": int(position),
                "treatment_order": int(source.treatment_order),
                "image_path": str(source.image_path),
                "error": f"{type(exc).__name__}: {exc}",
                "training_ready": False,
            })
    frame = pd.DataFrame(accepted)
    frame.to_parquet(output / "highres_staging_index.parquet", index=False)
    if rejected:
        pd.DataFrame(rejected).to_csv(output / "rejected_sources.csv", index=False)
    audit = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "artifact_kind": "highres_staging_pending_manual_review",
        "manifest_rows": len(manifest),
        "validated_frames": len(accepted),
        "rejected_frames": len(rejected),
        "validated_events": int(frame.treatment_order.nunique()) if accepted else 0,
        "training_ready": False,
    }
    write_json(output / "highres_staging_audit.json", audit)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit = import_manifest(
        pd.read_parquet(args.requests),
        pd.read_csv(args.manifest),
        args.source_root.resolve(),
        args.output_dir,
    )
    print(json.dumps(audit, indent=2))
    return 0 if audit["rejected_frames"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
