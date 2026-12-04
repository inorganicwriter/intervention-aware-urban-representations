"""Frozen street-view features for the station cells, one row per panorama.

Run on the asset server, where the panoramas live. Reads the panorama index
(``streetview_server_index.parquet``: city, grid, panoid, capture month, source
path) and the cell table, keeps panoramas in real centre cells captured no
later than the end of opening-2 (the latest opening among the events of that
grid), and samples at most ``--per-cell-year`` panoramas per grid and capture
year. Each 2:1 equirectangular panorama is cut into four horizontal views of
the horizon band; a frozen DINOv2 encodes each view and the four class tokens
are averaged.

Output: ``{out}/{city}.parquet`` with ``city_key, grid_id, panoid,
capture_month, feature`` (float16) and ``{out}/{city}.failed.csv`` for images
that could not be read. Finished cities are skipped, so the run is resumable.

    python scripts/collection/extract_streetview_features.py \
        --index data/active/streetview_grid/streetview_server_index.parquet \
        --cells data/active/cell_inputs/cells.parquet \
        --out data/active/streetview_features --backbone dinov2_vitb14
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CUT = -2
CELL_COLUMNS = ["city_key", "grid_id", "row", "col", "d_row", "d_col", "is_fake", "opening_year"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def select(index: pd.DataFrame, cells: pd.DataFrame, per_cell_year: int, seed: int) -> pd.DataFrame:
    """Panoramas in every real station's centre cell captured by the end of opening-2."""
    real = cells.loc[~cells["is_fake"].astype(bool)]
    centre_grid = [f"g{int(r) - int(dr):05d}x{int(c) - int(dc):05d}" for r, c, dr, dc in
                   zip(real["row"], real["col"], real["d_row"], real["d_col"], strict=True)]
    centre = pd.DataFrame({"city_key": real["city_key"].to_numpy(), "grid_id": centre_grid,
                           "opening_year": real["opening_year"].to_numpy()})
    last = (centre.groupby(["city_key", "grid_id"])["opening_year"].max() + CUT).rename("last_year")
    index = index.join(last, on=["city_key", "grid_id"], how="inner")
    index["capture_year"] = pd.to_datetime(index["capture_date"], errors="coerce").dt.year
    index = index.loc[index["capture_year"] <= index["last_year"]]
    index = index.sample(frac=1.0, random_state=seed)
    index = index.groupby(["city_key", "grid_id", "capture_year"], sort=False).head(per_cell_year)
    return index.sort_values(["city_key", "grid_id", "capture_year"]).reset_index(drop=True)


class Panoramas(Dataset):
    """Four 224x224 views of the horizon band of each panorama."""

    def __init__(self, paths: list[str], size: int = 224):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            image = Image.open(self.paths[i]).convert("RGB")
            w, h = image.size
            band = image.crop((0, h // 4, w, 3 * h // 4))
            step = w // 4
            views = [band.crop((k * step, 0, (k + 1) * step, band.height)).resize((self.size, self.size))
                     for k in range(4)]
            x = torch.stack([torch.from_numpy(np.asarray(v, dtype=np.float32) / 255.0).permute(2, 0, 1)
                             for v in views])
            return (x - MEAN) / STD, True
        except Exception:  # unreadable or truncated file
            return torch.zeros(4, 3, self.size, self.size), False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True)
    parser.add_argument("--cells", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backbone", default="dinov2_vitb14")
    parser.add_argument("--per-cell-year", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cities", nargs="*")
    parser.add_argument("--path-column", default="source_asset_path")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(args.index, columns=["city_key", "grid_id", "panoid", "capture_date",
                                                  "capture_month", args.path_column])
    cells = pd.read_parquet(args.cells, columns=CELL_COLUMNS)
    chosen = select(index, cells, args.per_cell_year, args.seed)
    cities = args.cities or sorted(chosen["city_key"].unique())
    print(f"{len(chosen)} panoramas in {chosen['grid_id'].nunique()} cells, {len(cities)} cities", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if local_repo.is_dir():
        model = torch.hub.load(str(local_repo), args.backbone, source="local").to(device).eval()
    else:
        model = torch.hub.load("facebookresearch/dinov2", args.backbone).to(device).eval()
    started = time.time()
    for city in cities:
        target = out / f"{city}.parquet"
        if target.exists():
            continue
        part = chosen.loc[chosen["city_key"].eq(city)].reset_index(drop=True)
        loader = DataLoader(Panoramas(part[args.path_column].tolist()), batch_size=args.batch_size,
                            num_workers=args.workers)
        features, ok = [], []
        with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
            for x, good in loader:
                n = x.shape[0]
                z = model(x.view(-1, *x.shape[2:]).to(device)).float().view(n, 4, -1).mean(1)
                features.append(z.cpu().numpy().astype(np.float16))
                ok.append(good.numpy())
        features, ok = np.concatenate(features), np.concatenate(ok)
        part.loc[~ok, ["grid_id", "panoid", args.path_column]].to_csv(out / f"{city}.failed.csv", index=False)
        result = part.loc[ok, ["city_key", "grid_id", "panoid", "capture_month"]].copy()
        result["feature"] = list(features[ok])
        tmp = target.with_suffix(".tmp")
        result.to_parquet(tmp, index=False)
        tmp.replace(target)
        print(f"{city}: {ok.sum()}/{len(ok)} panoramas ({time.time() - started:.0f}s)", flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "index": args.index, "cells": args.cells, "backbone": args.backbone, "cut": CUT,
        "per_cell_year": args.per_cell_year, "seed": args.seed, "views": "4 horizon-band tiles, mean CLS",
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
