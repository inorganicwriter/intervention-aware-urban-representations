"""Train the token-fusion response model (``station_model``) on the shared city folds.

Per seed and held-out fold: optional pretraining on untreated grids of the
training cities (``--pretrain``), then joint fine-tuning on real and
pseudo-treated cells of the main sample. Two arms, as for every method:

* ``real``    - real cells carry tau + bias, pseudo-treated cells bias only;
* ``placebo`` - only pseudo-treated cells: half of them (by unit id) play the
  role of real cells, so any "response" the model finds is noise. Scored on
  held-out pseudo-treated cells, this is the method's floor.

Outputs, in the layout ``run_cell_eval.py`` reads:

* ``oof.parquet``     - label prediction, mean over post years 1-3 of tau + bias(match);
* ``oof_tau.parquet`` - response only, mean over years 1-3 of tau;
* ``embeddings.parquet`` - z of every cell from each real-arm fold model.

    python scripts/representation/train_station_model.py --inputs alphaearth streetview \
        --pretrain data/active/pretrain_inputs --ensemble 5 --out outputs/representation/station_model/full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.baselines.tasks import city_folds  # noqa: E402
from urban_intervention.representation.cells import (  # noqa: E402
    ALL_POST_YEARS,
    ESTIMATORS,
    HISTORY,
    POST_YEARS,
    TARGETS,
    shuffle_by_station,
)
from urban_intervention.representation.station_model import (  # noqa: E402
    PretrainData,
    StationConfig,
    StationData,
    fit_station_model,
    pretrain_encoder,
    pretrain_masked_encoder,
)

OUTCOMES = list(TARGETS)
NB_COLUMNS = [[f"nb{j}:{o}@{r}" for o in OUTCOMES for r in HISTORY] for j in range(8)]


def tau_index(outcome: str, k: int) -> int:
    return OUTCOMES.index(outcome) * len(ALL_POST_YEARS) + ALL_POST_YEARS.index(k)


def load(cells_dir: Path, inputs: list[str], shuffle_streetview: bool = False,
         estimators: tuple[str, ...] = ESTIMATORS,
         target_mode: str = "yearly") -> tuple[pd.DataFrame, StationData, list[str]]:
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    state = pd.read_parquet(cells_dir / "state.parquet").reindex(cells.index)
    treatment = pd.read_parquet(cells_dir / "treatment.parquet").reindex(cells.index)
    neighbours = pd.read_parquet(cells_dir / "neighbours.parquet").reindex(cells.index)
    if target_mode == "mean3":
        y = cells[[f"y:{o}" for o in OUTCOMES]].to_numpy(np.float32)
        se = np.full_like(y, np.nan, dtype=np.float32)
        col_estimator = np.zeros(len(OUTCOMES), dtype=int)
        col_outcome = np.arange(len(OUTCOMES), dtype=int)
        col_tau = np.arange(len(OUTCOMES), dtype=int)
        n_tau = len(OUTCOMES)
    else:
        targets = pd.read_parquet(cells_dir / "targets.parquet").reindex(cells.index)
        tcols = [c for c in targets if c.startswith("t:") and c.split(":")[1] in estimators]
        parts = [c.split(":") for c in tcols]
        y = targets[tcols].to_numpy(np.float32)
        se = np.full((len(cells), len(tcols)), np.nan, np.float32)
        for j, (_, e, o, k) in enumerate(parts):
            if e == "match" and f"se:{o}:{k}" in targets:
                se[:, j] = targets[f"se:{o}:{k}"].to_numpy(np.float32)
        col_estimator = np.array([ESTIMATORS.index(e) for _, e, _, _ in parts])
        col_outcome = np.array([OUTCOMES.index(o) for _, _, o, _ in parts])
        col_tau = np.array([tau_index(o, int(k)) for _, _, o, k in parts])
        n_tau = len(OUTCOMES) * len(ALL_POST_YEARS)
    station = pd.factorize(cells["station_key"].where(~cells["is_fake"], cells.index.to_series()))[0]
    ae = sv = None
    if "alphaearth" in inputs:
        table = pd.read_parquet(cells_dir / "alphaearth.parquet").set_index("unit_id").reindex(cells.index)
        ae = table[[c for c in table if c.startswith("A") and c[1:].isdigit()]].to_numpy(np.float32)
    if "streetview" in inputs:
        table = pd.read_parquet(cells_dir / "streetview.parquet").reindex(cells.index)
        if shuffle_streetview:
            table = shuffle_by_station(table, cells, seed=0)
        sv = table.to_numpy(np.float32)
    pos = ((cells["d_row"].fillna(0).astype(int) + 1) * 3 + (cells["d_col"].fillna(0).astype(int) + 1)).clip(0, 8)
    data = StationData(
        s=state.to_numpy(np.float32),
        nb=np.stack([neighbours[cols].to_numpy(np.float32) for cols in NB_COLUMNS], axis=1),
        t=treatment.to_numpy(np.float32), y=y, se=se,
        group=station.astype(np.int64), w=cells["weight"].to_numpy(np.float32),
        city=cells["city_key"].to_numpy(),
        col_estimator=col_estimator, col_outcome=col_outcome, col_tau=col_tau,
        n_tau=n_tau, ae=ae, sv=sv, pos=pos.to_numpy(np.int64))
    return cells, data, list(state.columns)


def load_pretrain(path: Path, state_columns: list[str], max_rows: int | None, seed: int,
                  urban_only: bool = False) -> PretrainData:
    table = pd.concat([pd.read_parquet(p) for p in sorted(path.glob("*.parquet"))])
    if urban_only and "activity_log@-2" in table:
        table = table.loc[table["activity_log@-2"] > 0]
    if max_rows and len(table) > max_rows:
        table = table.sample(max_rows, random_state=seed)
    d_cols = [f"d:{o}:{k}" for o in OUTCOMES for k in ALL_POST_YEARS]
    return PretrainData(s=table[state_columns].to_numpy(np.float32),
                        nb=np.stack([table[cols].to_numpy(np.float32) for cols in NB_COLUMNS], axis=1),
                        d=table[d_cols].to_numpy(np.float32), city=table["city_key"].to_numpy())


def summarize(result: dict, data: StationData, rows: np.ndarray,
              opening_year: np.ndarray | None = None, last_data_year: int = 2024,
              target_mode: str = "yearly") -> tuple[np.ndarray, np.ndarray]:
    """(label prediction, tau) per outcome, averaged over ex-ante observable post years 1-3.

    Uses only ``opening_year + k <= last_data_year`` (known before opening) rather
    than test-set censoring/missingness patterns. Under ``mean3``, predictions are
    already the 6-outcome post-1-3 mean targets.
    """
    if target_mode == "mean3":
        tau = result["tau"][rows].astype(np.float32)
        label = (tau + result["bias"][rows]).astype(np.float32)
        return label, tau
    label = np.zeros((rows.sum(), len(OUTCOMES)), np.float32)
    tau = np.zeros_like(label)
    match = ESTIMATORS.index("match")
    if opening_year is not None:
        obs = (opening_year[rows, None] + np.asarray(POST_YEARS)[None, :]) <= last_data_year
        obs[~obs.any(axis=1)] = True
    else:
        obs = None
    for o, outcome in enumerate(OUTCOMES):
        idx = [tau_index(outcome, k) for k in POST_YEARS]
        cols = [np.flatnonzero((data.col_tau == i) & (data.col_estimator == match))[0] for i in idx]
        t = result["tau"][rows][:, idx]
        b = result["bias"][rows][:, cols]
        if obs is not None:
            years = obs
        else:
            years = np.ones_like(t, dtype=bool)
        tau[:, o] = (t * years).sum(1) / years.sum(1)
        label[:, o] = ((t + b) * years).sum(1) / years.sum(1)
    return label, tau


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default="data/active/cell_inputs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--inputs", nargs="*", default=[], help="alphaearth, streetview")
    parser.add_argument("--pretrain", default=None, help="directory from build_pretrain_table.py")
    parser.add_argument("--pretrain-mode", default="dynamics", choices=["dynamics", "masked"],
                        help="dynamics = predict untreated change; masked = t-2 spatial-structure reconstruction")
    parser.add_argument("--pretrain-urban-only", action="store_true",
                        help="filter pretrain controls to active urban grids (activity_log@-2 > 0)")
    parser.add_argument("--pretrain-max-rows", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--arms", nargs="*", default=["real", "placebo"])
    parser.add_argument("--shuffle-streetview", action="store_true",
                        help="negative control: each station gets another station's street view")
    parser.add_argument("--estimators", nargs="*", default=list(ESTIMATORS),
                        help="label estimators used as targets (ablation: match only)")
    parser.add_argument("--target-mode", default="yearly", choices=["yearly", "mean3"],
                        help="yearly = multi-year t:* columns; mean3 = 6-outcome y:* means (same as MLP)")
    parser.add_argument("--compact", action="store_true",
                        help="compact StationModel: 1-layer d=64, neighbour summary token, residual_own, "
                             "gated_context, single_head, MLP-matched regularization and equal fine-tune lr")
    parser.add_argument("--spatial", action="store_true",
                        help="spatial StationModel: MLP cell encoder (256->256->64) + gated 1-layer 3x3 "
                             "cross-cell Spatial Transformer (reduces to exact MLP when gate=0)")
    parser.add_argument("--metric-weight", type=float, default=0.0,
                        help="weight of cross-station response-similarity alignment loss on z")
    parser.add_argument("--fake-weight", type=float, default=None,
                        help="weight of the pseudo-treated loss (ablation: 0 = no bias separation)")
    parser.add_argument("--ensemble", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--pretrain-epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    cells_dir, out = ROOT / args.cells, ROOT / args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    if args.spatial:
        cfg = StationConfig(
            arch="spatial", spatial_hidden=256, n_heads=4, z_dim=64,
            dropout=0.1, weight_decay=1e-4, sv_dropout=0.2,
            lr=3e-4, encoder_lr=3e-4,
            single_head=True, fake_weight=0.0, metric_weight=args.metric_weight,
            ensemble=args.ensemble, pretrain_mode=args.pretrain_mode,
        )
    elif args.compact:
        cfg = StationConfig(
            d_model=64, n_heads=4, n_layers=1, z_dim=64,
            dropout=0.1, weight_decay=1e-4, sv_dropout=0.2,
            lr=3e-4, encoder_lr=3e-4,
            nb_mode="summary", residual_own=True, gated_context=True,
            single_head=True, fake_weight=0.0, metric_weight=args.metric_weight,
            ensemble=args.ensemble, pretrain_mode=args.pretrain_mode,
        )
    else:
        cfg = StationConfig(ensemble=args.ensemble, pretrain_mode=args.pretrain_mode,
                            metric_weight=args.metric_weight)
    if args.max_epochs:
        cfg.max_epochs = args.max_epochs
    if args.pretrain_epochs is not None:
        cfg.pretrain_epochs = args.pretrain_epochs
    if args.fake_weight is not None:
        cfg.fake_weight = args.fake_weight
    if args.target_mode == "yearly" and "match" not in args.estimators:
        raise SystemExit("--estimators must include match (the label being predicted)")
    cells, data, state_columns = load(cells_dir, args.inputs, args.shuffle_streetview,
                                      tuple(args.estimators), target_mode=args.target_mode)
    nbr_s_cols = tuple(i for i, c in enumerate(state_columns) if c.endswith(":nbr"))
    pre = (load_pretrain(ROOT / args.pretrain, state_columns, args.pretrain_max_rows, 0,
                         urban_only=args.pretrain_urban_only)
           if args.pretrain else None)

    fake = cells["is_fake"].to_numpy(bool)
    trainable = cells["sample"].eq("main").to_numpy() & np.isfinite(data.y).any(axis=1) & (data.w > 0)
    half = np.array([zlib.crc32(u.encode()) % 2 == 0 for u in cells.index])  # placebo arm's pseudo-real half
    real_cities = cells.loc[~cells["is_fake"], "city_key"]
    oof, oof_tau, embeddings, log = [], [], [], []
    started = time.time()
    for seed in args.seeds:
        fold_of = city_folds(real_cities, args.folds, seed)
        folds = cells["city_key"].map(fold_of).to_numpy(float)
        for f in range(args.folds):
            test = folds == f
            pretrained = None
            if cfg.pretrain_epochs > 0 and (pre is not None or cfg.pretrain_mode == "masked"):
                held_out = [c for c, k in fold_of.items() if k == f]
                pre_rows = ~np.isin(pre.city, held_out) if pre is not None else None
                if cfg.pretrain_mode == "masked":
                    train_data_rows = trainable & np.isfinite(folds) & ~test
                    pretrained = pretrain_masked_encoder(data, pre, pre_rows, train_data_rows,
                                                         seed * 100 + f, cfg, args.device,
                                                         nbr_s_cols=nbr_s_cols)
                elif pre is not None:
                    pretrained = pretrain_encoder(data, pre, pre_rows, seed * 100 + f, cfg, args.device)
            for arm in args.arms:
                if arm == "real":
                    train, real = trainable & np.isfinite(folds) & ~test, ~fake
                    arm_data = data
                else:
                    train = trainable & fake & np.isfinite(folds) & ~test
                    real = fake if (cfg.single_head or cfg.fake_weight == 0) else (fake & half)
                    arm_data = replace(data, sv=None) if cfg.single_head else data
                result = fit_station_model(arm_data, train, real, seed * 100 + f, cfg, pretrained, args.device)
                label, tau = summarize(result, arm_data, test, opening_year=cells["opening_year"].to_numpy(),
                                       target_mode=args.target_mode)
                ids = cells.index[test]
                for o, outcome in enumerate(OUTCOMES):
                    base = {"unit_id": ids, "seed": seed, "fold": f, "train_on": arm, "outcome": outcome}
                    oof.append(pd.DataFrame({**base, "prediction": label[:, o]}))
                    oof_tau.append(pd.DataFrame({**base, "prediction": tau[:, o]}))
                if arm == "real":
                    z = pd.DataFrame(result["z"].astype(np.float32), columns=[f"z{i}" for i in range(cfg.z_dim)])
                    embeddings.append(z.assign(unit_id=cells.index.to_numpy(), seed=seed, fold=f))
                entry = {"seed": seed, "fold": f, "arm": arm, "seconds": round(time.time() - started),
                         "pretrain_loss": pretrained["final_loss"] if pretrained else None}
                log.append(entry)
                print(entry, flush=True)
    pd.concat(oof, ignore_index=True).to_parquet(out / "oof.parquet", index=False)
    pd.concat(oof_tau, ignore_index=True).to_parquet(out / "oof_tau.parquet", index=False)
    if embeddings:
        pd.concat(embeddings, ignore_index=True).to_parquet(out / "embeddings.parquet", index=False)
    (out / "config.json").write_text(json.dumps({
        "cells": args.cells, "inputs": args.inputs, "shuffle_streetview": args.shuffle_streetview,
        "estimators": args.estimators,        "pretrain": args.pretrain, "folds": args.folds,
        "seeds": args.seeds, "arms": args.arms, "config": asdict(cfg), "n_targets": int(data.y.shape[1]),
        "pretrain_rows": None if pre is None else len(pre.city), "log": log,
        "seconds": round(time.time() - started, 1),
    }, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
