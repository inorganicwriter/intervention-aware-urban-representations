"""Train the cell-level representation model on the shared city folds.

For every seed and held-out fold the model is trained twice: on real cells
(``train_on="real"``) and on pseudo-treated cells (``"placebo"``, the floor).
Only ``sample="main"`` cells are fitted; all cells of the held-out cities are
predicted. Writes ``oof.parquet`` (for ``run_cell_eval.py --external``) and
``embeddings.parquet`` (z of every cell from each real-arm fold model, for
``--embedding``).

Input variants (``--inputs``): ``state`` (always), ``alphaearth``,
``satellite`` (the station's 1500 m composites at opening-4 and -2; real cells
only, so the placebo arm is skipped with it), ``streetview`` (``streetview.parquet``
from ``build_streetview_table.py``; pseudo-treated cells have none, so their
arm is fitted without it). ``--no-treatment`` drops T. ``--shuffle-streetview``
is the negative control for street view: each station gets the street view of
another station in the same city. ``--ensemble K`` averages K initializations.

    python scripts/representation/train_cell_model.py --inputs state alphaearth \
        --out outputs/representation/cell_model/state_ae
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.baselines.tasks import city_folds  # noqa: E402
from urban_intervention.representation.cell_model import Config, fit_predict  # noqa: E402
from urban_intervention.representation.cells import TARGETS, shuffle_by_station  # noqa: E402

SATELLITE_TIMES = (-4, -2)
BANDS = 6


def satellite_stack(cells_dir: Path, orders: np.ndarray) -> tuple[np.ndarray, pd.Series]:
    """(n_stations, 12, 51, 51) composites at opening-4 and -2, cached as npz."""
    cache = cells_dir / "satellite_1500m.npz"
    if cache.exists():
        data = np.load(cache)
        return data["images"].astype(np.float32), pd.Series(np.arange(len(data["orders"])),
                                                             index=data["orders"])
    import rasterio

    sat_dir = ROOT / "data/active/satellite_context_1500m"
    index = pd.read_parquet(sat_dir / "satellite_sequence_index.parquet")
    index = index.loc[index["event_time"].isin(SATELLITE_TIMES) & index["satellite_image_available"]]
    index = index.loc[index["treatment_order"].isin(orders)]
    keep = sorted(index["treatment_order"].unique())
    images = np.full((len(keep), BANDS * len(SATELLITE_TIMES), 51, 51), np.nan, np.float32)
    position = pd.Series(np.arange(len(keep)), index=keep)
    for row in index.itertuples(index=False):
        with rasterio.open(sat_dir / row.image_path) as src:
            array = src.read(out_shape=(src.count, 51, 51)).astype(np.float32)[:BANDS]
        k = SATELLITE_TIMES.index(int(row.event_time))
        images[position[row.treatment_order], k * BANDS:(k + 1) * BANDS] = array
    np.savez_compressed(cache, images=images.astype(np.float16), orders=np.asarray(keep))
    return images, position


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default="data/active/cell_inputs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--inputs", nargs="*", default=["state"])
    parser.add_argument("--no-treatment", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ensemble", type=int, default=1)
    parser.add_argument("--shuffle-streetview", action="store_true")
    parser.add_argument("--target-prefix", default="y", choices=["y", "change"],
                        help="Target column prefix: 'y' (causal effect) or 'change' (raw post-opening change)")
    args = parser.parse_args(argv)

    cells_dir, out = ROOT / args.cells, ROOT / args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    state = pd.read_parquet(cells_dir / "state.parquet").reindex(cells.index)
    if "alphaearth" in args.inputs:
        ae = pd.read_parquet(cells_dir / "alphaearth.parquet").set_index("unit_id")
        state = state.join(ae[[c for c in ae if c.startswith("A") and c[1:].isdigit()]])
    treatment = pd.read_parquet(cells_dir / "treatment.parquet").reindex(cells.index)
    y_causal = cells[[f"y:{o}" for o in TARGETS]].to_numpy(np.float32)
    y = cells[[f"{args.target_prefix}:{o}" for o in TARGETS]].to_numpy(np.float32)
    w = cells["weight"].to_numpy(np.float32)
    city = cells["city_key"].to_numpy()
    fake = cells["is_fake"].to_numpy(bool)
    trainable = (cells["sample"].eq("main").to_numpy() & np.isfinite(y_causal).any(axis=1)
                 & np.isfinite(y).any(axis=1) & (w > 0))
    images = image_index = None
    arms = ["real", "placebo"]
    if "satellite" in args.inputs:
        images, position = satellite_stack(cells_dir, cells["station_order"].unique())
        image_index = cells["station_order"].map(position).fillna(-1).astype(int).to_numpy(copy=True)
        image_index[fake] = -1
        arms = ["real"]
    streetview = None
    if "streetview" in args.inputs:
        table = pd.read_parquet(cells_dir / "streetview.parquet").reindex(cells.index)
        if args.shuffle_streetview:
            table = shuffle_by_station(table, cells, seed=0)
        streetview = table.to_numpy(np.float32)
    cfg = Config(use_treatment=not args.no_treatment, ensemble=args.ensemble)
    s, t = state.to_numpy(np.float32), treatment.to_numpy(np.float32)

    real_cities = cells.loc[~cells["is_fake"], "city_key"]
    oof, embeddings = [], []
    started = time.time()
    for seed in args.seeds:
        folds = cells["city_key"].map(city_folds(real_cities, args.folds, seed)).to_numpy(float)
        for f in range(args.folds):
            test = folds == f
            for arm in arms:
                arm_rows = fake if arm == "placebo" else ~fake
                train = trainable & arm_rows & np.isfinite(folds) & ~test
                arm_sv = None if arm == "placebo" else streetview
                pred, z = fit_predict(s, t, y, w, city, train, seed, cfg, images, image_index, args.device,
                                      arm_sv)
                rows = np.flatnonzero(test)
                for j, outcome in enumerate(TARGETS):
                    oof.append(pd.DataFrame({"unit_id": cells.index[rows], "seed": seed, "fold": f,
                                             "train_on": arm, "outcome": outcome,
                                             "prediction": pred[rows, j]}))
                if arm == "real":
                    frame = pd.DataFrame(z.astype(np.float32), columns=[f"z{i}" for i in range(z.shape[1])])
                    embeddings.append(frame.assign(unit_id=cells.index.to_numpy(), seed=seed, fold=f))
                print(f"seed {seed} fold {f} {arm}: {time.time() - started:.0f}s", flush=True)
    pd.concat(oof, ignore_index=True).to_parquet(out / "oof.parquet", index=False)
    pd.concat(embeddings, ignore_index=True).to_parquet(out / "embeddings.parquet", index=False)
    (out / "config.json").write_text(json.dumps({
        "cells": args.cells, "inputs": args.inputs, "treatment": not args.no_treatment,
        "shuffle_streetview": args.shuffle_streetview,
        "folds": args.folds, "seeds": args.seeds, "arms": arms, "config": asdict(cfg),
        "n_state": int(s.shape[1]), "n_treatment": int(t.shape[1]),
        "seconds": round(time.time() - started, 1),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
