"""Baselines, external model predictions and retrieval on the per-cell table.

Inputs: ``--cells`` (from ``build_cell_table.py``; ``alphaearth.parquet`` is
used when present) and ``--gates`` for the sqrt(reliability) ceiling.

One task per target outcome. Only ``sample="main"`` cells (openings up to
2021) are fitted; ``extrapolation`` cells (2022-23) are predicted by the same
fold models and scored separately. Skill and pearson are station-weighted;
uplift ranks cells only against cells of the same role, and
``uplift_centre`` ranks stations by their centre cell. Every metric also has a
placebo version (trained and scored on pseudo-treated cells).

Retrieval compares raw feature sets and any ``--embedding name=path`` (columns
``seed``, ``fold``, ``unit_id`` and the embedding dimensions; each fold's
embedding must come from a model trained without that fold), both on all main
cells and on the AlphaEarth-covered subset so the comparison with AlphaEarth
uses the same cells.

Outputs in ``--out`` (refuses a non-empty directory): ``folds.csv``,
``oof.parquet``, ``metrics.csv``, ``summary.csv``, ``retrieval.csv``,
``manifest.json``.

    python scripts/representation/run_cell_eval.py --out outputs/representation/cell_eval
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

from urban_intervention.baselines.evaluate import (  # noqa: E402
    Baseline,
    attach_train_mean,
    oof_predictions,
    retrieval_metrics,
    score,
    summarize,
    unit_folds,
)
from urban_intervention.baselines.tasks import Task, write_folds  # noqa: E402
from urban_intervention.representation.cells import TARGETS  # noqa: E402

DEFAULT_BASELINES = [
    "train_mean", "ridge[rule]", "ridge[state]", "ridge[state+treatment]", "knn[state]",
    "lightgbm[state+treatment]", "x_learner[state+treatment]",
    "ridge[alphaearth]", "knn[alphaearth]", "lightgbm[state+treatment+alphaearth]",
]
RETRIEVAL_SETS = ["state", "alphaearth", "state+alphaearth"]
UNIT_KEEP = ["city_key", "grid_id", "is_fake", "role", "weight", "row", "col", "sample", "station_key"]


def load_features(cells_dir: Path, cells: pd.DataFrame) -> dict[str, pd.DataFrame]:
    state = pd.read_parquet(cells_dir / "state.parquet")
    treatment = pd.read_parquet(cells_dir / "treatment.parquet")
    features = {"state": state, "treatment": treatment,
                "road": pd.read_parquet(cells_dir / "road.parquet"),
                "rule": state[[c for c in state if c.startswith("loc_")]].join(
                    treatment[[c for c in treatment if c.startswith("pos_")]])}
    ae = cells_dir / "alphaearth.parquet"
    if ae.exists():
        table = pd.read_parquet(ae)
        bands = [c for c in table if c.startswith("A") and c[1:].isdigit()]
        features["alphaearth"] = table.set_index("unit_id")[bands].reindex(cells.index)
    sv = cells_dir / "streetview.parquet"
    if sv.exists():
        raw_sv = pd.read_parquet(sv).reindex(cells.index)
        features["streetview"] = lambda fit_index, raw=raw_sv: streetview_pcs(raw, fit_index=fit_index)
    return features


def streetview_pcs(table: pd.DataFrame, k: int = 32, fit_index=None) -> pd.DataFrame:
    """First ``k`` principal components of the mean street-view feature, plus count and lag.

    Fitted strictly on ``fit_index`` (training fold rows) so held-out test cities
    never enter the PCA subspace.
    """
    mean = table[[c for c in table if c.startswith("sv_mean_")]]
    has = mean.notna().all(axis=1)
    fit_mask = has if fit_index is None else (has & table.index.isin(fit_index))
    pcs = pd.DataFrame(np.nan, index=table.index, columns=[f"sv_pc{i}" for i in range(k)])
    if fit_mask.sum() >= 2:
        x_fit = mean.loc[fit_mask].to_numpy(float)
        mu = x_fit.mean(0)
        xc = x_fit - mu
        _, _, vt = np.linalg.svd(xc[np.random.default_rng(0).permutation(len(xc))[:20000]], full_matrices=False)
        n_comp = min(k, vt.shape[0])
        proj = (mean.loc[has].to_numpy(float) - mu) @ vt[:n_comp].T
        pcs.loc[has, [f"sv_pc{i}" for i in range(n_comp)]] = proj
    return pcs.join(table[["sv_log_count", "sv_lag_years"]])


def parse_baseline(value: str) -> Baseline:
    model, _, feature_set = value.partition("[")
    return Baseline(model, feature_set.rstrip("]") or "none")


def concat(features: dict[str, pd.DataFrame], name: str, index) -> pd.DataFrame:
    return pd.concat([features[p].reindex(index) for p in name.split("+")], axis=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default="data/active/cell_inputs")
    parser.add_argument("--gates", default="data/active/causal/releases/production/gates.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--baselines", nargs="*", default=None)
    parser.add_argument("--outcomes", nargs="*", default=list(TARGETS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--top-share", type=float, default=0.2)
    parser.add_argument("--external", nargs="*", default=[], help="name=path.parquet (oof predictions)")
    parser.add_argument("--embedding", nargs="*", default=[], help="name=path.parquet (seed, fold, unit_id, z*)")
    parser.add_argument("--no-retrieval", action="store_true")
    args = parser.parse_args(argv)

    cells_dir, out = ROOT / args.cells, ROOT / args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    cells["trainable"] = cells["sample"].eq("main")
    features = load_features(cells_dir, cells)
    baselines = [parse_baseline(b) for b in (args.baselines or DEFAULT_BASELINES)]
    baselines = [b for b in baselines if b.feature_set == "none"
                 or all(p in features for p in b.feature_set.split("+"))]
    externals = {n: pd.read_parquet(p) for n, _, p in (e.partition("=") for e in args.external)}
    real_cities = cells.loc[~cells["is_fake"], "city_key"]
    folds = write_folds(real_cities, args.folds, args.seeds, out / "folds.csv")

    oof_frames, metric_frames = [], []
    started = time.time()
    for outcome in args.outcomes:
        units = cells[UNIT_KEEP + ["trainable"]].assign(
            target=cells[f"y:{outcome}"], change=cells[f"change:{outcome}"]).dropna(subset=["target"])
        # Folds are assigned by city size; every task must see the same split.
        for seed in args.seeds:
            mine = unit_folds(units, args.folds, seed).groupby(units["city_key"]).first()
            shared = folds.loc[folds["seed"].eq(seed)].set_index("city_key")["fold"]
            if not mine.reindex(shared.index).eq(shared).all():
                raise SystemExit(f"{outcome}: city folds differ from folds.csv (seed {seed})")
        task = Task({"outcome": outcome}, units,
                    {k: (v if callable(v) else v.reindex(units.index)) for k, v in features.items()})
        predictions = []
        for baseline in baselines:
            oof = oof_predictions(task, baseline, args.folds, tuple(args.seeds))
            if not oof.empty:
                predictions.append((baseline.name, baseline.model, baseline.feature_set, oof))
                oof_frames.append(oof.assign(outcome=outcome))
        for name, frame in externals.items():
            part = frame.loc[frame["outcome"].eq(outcome)] if "outcome" in frame else frame
            if not part.empty:
                part = attach_train_mean(units, part, args.folds)
                predictions.append((name, name, "external", part))
        for name, model, feature_set, oof in predictions:
            for sample in ("main", "extrapolation"):
                scored = score(units.loc[units["sample"].eq(sample)], oof, args.top_share)
                metric_frames.append(scored.assign(task=outcome, sample=sample, baseline=name,
                                                   model=model, feature_set=feature_set))
        print(f"{outcome}: done ({time.time() - started:.0f}s)", flush=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.concat(oof_frames, ignore_index=True).to_parquet(out / "oof.parquet", index=False)
    summary = pd.concat([summarize(part).assign(sample=sample)
                         for sample, part in metrics.groupby("sample")], ignore_index=True)
    gates_path = ROOT / args.gates
    if gates_path.exists():
        gates = pd.read_csv(gates_path)
        gates = gates.loc[gates["event_type"].eq("opening") & gates["estimator"].eq("match")]
        rel = {o: gates.loc[gates["outcome"].eq(o) & gates["transform"].eq(t), "reliability"]
               for o, t in TARGETS.items()}
        ceiling = {o: float(np.sqrt(max(r.iloc[0], 0))) for o, r in rel.items() if len(r)}
        summary["pearson_ceiling"] = summary["task"].map(ceiling)
    summary.to_csv(out / "summary.csv", index=False)

    retrieval = []
    if not args.no_retrieval:
        main_units = cells.loc[cells["trainable"]]
        target_columns = [f"y:{o}" for o in args.outcomes]
        embeddings = {name: concat(features, name, cells.index) for name in RETRIEVAL_SETS
                      if all(p in features for p in name.split("+"))}
        for name, _, path in (e.partition("=") for e in args.embedding):
            table = pd.read_parquet(path)
            dims = [c for c in table if c not in ("seed", "fold", "unit_id")]
            groups = {key: g.set_index("unit_id")[dims] for key, g in table.groupby(["seed", "fold"])}
            embeddings[name] = lambda seed, fold, g=groups: g[(seed, fold)]
        subsets = {"all": main_units}
        if "alphaearth" in features:
            covered = features["alphaearth"].notna().any(axis=1)
            subsets["alphaearth_covered"] = main_units.loc[covered.reindex(main_units.index, fill_value=False)]
        shared_folds = {int(s): g.set_index("city_key")["fold"].to_dict() for s, g in folds.groupby("seed")}
        for subset, units in subsets.items():
            for name, embedding in embeddings.items():
                part = retrieval_metrics(embedding, units, target_columns, args.folds, tuple(args.seeds),
                                         fold_of=shared_folds)
                retrieval.append(part.assign(embedding=name, subset=subset))
        if retrieval:
            table = pd.concat(retrieval, ignore_index=True)
            table.to_csv(out / "retrieval.csv", index=False)
            print(table.groupby(["subset", "embedding", "metric", "train_on"])["value"].mean().unstack().round(3))
    (out / "manifest.json").write_text(json.dumps({
        "cells": str(args.cells), "outcomes": args.outcomes, "baselines": [b.name for b in baselines],
        "externals": list(externals), "embeddings": [e.partition("=")[0] for e in args.embedding],
        "feature_sets": list(features), "folds": args.folds, "seeds": args.seeds,
        "top_share": args.top_share, "seconds": round(time.time() - started, 1),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
