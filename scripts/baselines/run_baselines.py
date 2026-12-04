"""Run response-prediction baselines on a label run directory.

Inputs (``--run-dir``, as written by ``scripts/causal/run_causal.py``):
``labels_*.parquet``, ``features_*.parquet`` and optionally ``gates.csv``
(with ``--admitted-only`` only gate-admitted combinations are evaluated).

Outputs in ``--out`` (refuses to overwrite): ``folds.csv`` (the city folds for
every seed; the representation model must reuse them), ``oof.parquet``,
``metrics.csv`` (per seed), ``summary.csv`` (mean/sd over seeds, real vs
placebo) and ``manifest.json``.

External out-of-fold predictions (our model, the earlier model) are
scored with exactly the same metrics via ``--external name=path.parquet``;
the file needs ``unit_id``, ``seed``, ``train_on`` and ``prediction``, plus
``estimator``/``outcome``/``transform``/``anticipation`` when it covers several
tasks.

Example::

    python scripts/baselines/run_baselines.py --run-dir outputs/causal/run \
        --alphaearth-root data/active/alphaearth_grid --out outputs/baselines/run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.baselines.evaluate import (  # noqa: E402
    CAUSAL_MODELS,
    LABEL_MODELS,
    Baseline,
    attach_train_mean,
    default_baselines,
    oof_predictions,
    score,
    summarize,
)
from urban_intervention.baselines.tasks import (  # noqa: E402
    TASK_KEYS,
    build_tasks,
    load_alphaearth,
    with_task_features,
    write_folds,
)


def _load(run_dir: Path, prefix: str, index: bool) -> pd.DataFrame:
    files = sorted(run_dir.glob(f"{prefix}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {prefix}_*.parquet in {run_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=not index)


def _parse_baselines(values: list[str]) -> list[Baseline]:
    out = []
    for value in values:
        model, _, feature_set = value.partition("[")
        if model not in LABEL_MODELS and model not in CAUSAL_MODELS:
            raise SystemExit(f"unknown model {model!r}")
        out.append(Baseline(model, feature_set.rstrip("]") or "none"))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alphaearth-root", default=None)
    parser.add_argument("--baselines", nargs="*", default=None,
                        help="e.g. ridge[state] lightgbm[state+alphaearth] train_mean; default: trimmed main set")
    parser.add_argument("--estimators", nargs="*", default=["match"])
    parser.add_argument("--outcomes", nargs="*", default=None)
    parser.add_argument("--transforms", nargs="*", default=["normalized", "raw"])
    parser.add_argument("--anticipations", nargs="*", type=int, default=[1])
    parser.add_argument("--admitted-only", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--top-share", type=float, default=0.2)
    parser.add_argument("--external", nargs="*", default=[], help="name=path.parquet")
    args = parser.parse_args(argv)

    run_dir, out = Path(args.run_dir), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    labels = _load(run_dir, "labels", index=False)
    labels["grid_id"] = labels["grid_id"].astype(str)
    features = {"state": _load(run_dir, "features", index=True)}
    unit_table = labels.drop_duplicates("unit_id").set_index("unit_id")[["city_key", "grid_id"]]
    if args.alphaearth_root:
        features["alphaearth"] = load_alphaearth(Path(args.alphaearth_root),
                                                 unit_table["city_key"].unique(), unit_table)
    gates = pd.read_csv(run_dir / "gates.csv") if args.admitted_only else None
    tasks = build_tasks(labels, features, gates, args.estimators, args.outcomes,
                        args.transforms, args.anticipations)
    baselines = _parse_baselines(args.baselines) if args.baselines else default_baselines(list(features))
    externals = {}
    for item in args.external:
        name, _, path = item.partition("=")
        externals[name] = pd.read_parquet(path)

    real_cities = labels.loc[~labels["is_fake"].astype(bool)].drop_duplicates("unit_id")["city_key"]
    write_folds(real_cities, args.folds, args.seeds, out / "folds.csv")
    oof_frames, metric_frames = [], []
    started = time.time()
    for task in tasks:
        task = with_task_features(task)
        for baseline in baselines:
            if any(part not in task.features for part in baseline.feature_set.split("+")
                   if baseline.feature_set != "none"):
                continue
            oof = oof_predictions(task, baseline, args.folds, tuple(args.seeds))
            if oof.empty:
                continue
            oof = oof.assign(task=task.name, **task.key)
            oof_frames.append(oof)
            metric_frames.append(score(task.units, oof, args.top_share).assign(
                task=task.name, baseline=baseline.name, model=baseline.model,
                feature_set=baseline.feature_set))
        for name, external in externals.items():
            part = external
            for key in TASK_KEYS:
                if key in part:
                    part = part.loc[part[key].eq(task.key[key])]
            if part.empty:
                continue
            part = attach_train_mean(task.units, part, args.folds)
            metric_frames.append(score(task.units, part, args.top_share).assign(
                task=task.name, baseline=name, model=name, feature_set="external"))
        print(f"{task.name}: done ({time.time() - started:.0f}s)", flush=True)
    if not metric_frames:
        raise SystemExit("no task produced predictions (fewer than two cities with labels?)")
    metrics = pd.concat(metric_frames, ignore_index=True)
    pd.concat(oof_frames, ignore_index=True).to_parquet(out / "oof.parquet", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summarize(metrics).to_csv(out / "summary.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "run_dir": str(run_dir), "tasks": [t.name for t in tasks],
        "baselines": [b.name for b in baselines], "externals": list(externals),
        "folds": args.folds, "seeds": args.seeds, "top_share": args.top_share,
        "admitted_only": args.admitted_only, "feature_sets": list(features),
        "seconds": round(time.time() - started, 1),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
