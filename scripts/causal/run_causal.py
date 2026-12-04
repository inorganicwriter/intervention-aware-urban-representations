"""Staged command line for the causal response labels.

Stages (each resumable, none overwrites an existing result):

  rebuild-poi  raw Amap records -> per-year type-code class counts -> city panels
  labels       per-city matched (and optional GSC/MC) labels for real and
               pseudo-treated centre/ring cells, plus learnability features
  gates        admission statistics per outcome x estimator x specification
  release      label release with manifest and spec digest
  spec         print the frozen design specification and its digest

Example (local POI rebuild, then labels on the server copy):

  python scripts/causal/run_causal.py rebuild-poi --raw-root "E:/Data/高德poi数据" \\
      --extracted-root E:/Data/poi_extracted --out data/staging/poi
  python scripts/causal/run_causal.py labels --poi-counts-dir data/staging/poi \\
      --run-dir outputs/causal/run1 --estimators match gsc mc --anticipation all
  python scripts/causal/run_causal.py gates --run-dir outputs/causal/run1
  python scripts/causal/run_causal.py release --run-dir outputs/causal/run1 \\
      --release-dir data/active/causal/releases/labels
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.causal import poi_rebuild  # noqa: E402
from urban_intervention.causal.gates import gate_table  # noqa: E402
from urban_intervention.causal.pipeline import run_city, standardize_features  # noqa: E402
from urban_intervention.causal.release import write_release  # noqa: E402
from urban_intervention.causal.spec import DEFAULT_SPEC  # noqa: E402
from urban_intervention.causal.units import treated_cells  # noqa: E402


def _cities(value: list[str] | None) -> list[str]:
    from urban_intervention.config.project import ACTIVE_CITIES

    return list(ACTIVE_CITIES) if not value or value == ["all"] else value


def _years(value: str) -> list[int]:
    if "-" in value:
        start, end = value.split("-")
        return list(range(int(start), int(end) + 1))
    return [int(v) for v in value.split(",")]


def cmd_spec(args) -> int:
    print(json.dumps({"digest": DEFAULT_SPEC.digest(), "spec": DEFAULT_SPEC.to_dict()},
                     ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_rebuild_poi(args) -> int:
    cities = _cities(args.cities)
    years = _years(args.years)
    for year in years:
        path = poi_rebuild.rebuild_year(Path(args.raw_root), year, cities, Path(args.out),
                                        Path(args.extracted_root) if args.extracted_root else None)
        print(f"{year}: {path}", flush=True)
    poi_rebuild.assemble_city_panels(Path(args.out), years)
    return 0


def cmd_labels(args) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = DEFAULT_SPEC
    treatment = pd.read_parquet(ROOT / "data/active/causal/treatment_unit_list.parquet")
    cells = treated_cells(treatment, spec)
    anticipations = (
        (spec.timing.anticipation_years, *spec.timing.robustness_anticipation_years)
        if args.anticipation == "all" else (int(args.anticipation),)
    )
    config_path = run_dir / "run_config.json"
    replace = [e for e in args.estimators if e != "match"] if args.replace else []
    if args.replace:
        # Only the named estimators are recomputed; match/other rows stay as they were.
        if not replace:
            raise SystemExit("--replace needs a non-match estimator, e.g. --estimators gsc")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        anticipations = tuple(config["anticipations"])  # same windows as the original run
        entry = {"estimators": replace, "spec_digest": spec.digest()}
        if entry not in config.setdefault("replaced", []):  # parallel workers write the same entry
            config["replaced"].append(entry)
        config["spec_digest"] = spec.digest()
    else:
        config = {"spec_digest": spec.digest(), "estimators": args.estimators,
                  "anticipations": anticipations, "poi_counts_dir": args.poi_counts_dir,
                  "monthly_viirs_root": args.monthly_viirs_root}
    for city in _cities(args.cities):
        target = run_dir / f"labels_{city}.parquet"
        marker = run_dir / "replaced" / f"{city}.{'_'.join(replace)}.done"
        # Seeded by city name, so cities can run in separate processes in any order.
        city_rng = np.random.default_rng([spec.placebo.seed, zlib.crc32(city.encode())])
        if args.replace:
            if not target.exists():
                raise FileNotFoundError(f"{target}: --replace needs the existing labels")
            if marker.exists():
                print(f"{city}: {replace} already replaced, skipped", flush=True)
                continue
        elif target.exists():
            print(f"{city}: exists, skipped", flush=True)
            continue
        labels, features = run_city(
            ROOT, city, cells, Path(args.poi_counts_dir) / f"{city}_poi_counts.parquet", spec,
            estimators=tuple(args.estimators), anticipations=anticipations,
            monthly_viirs_root=Path(args.monthly_viirs_root) if args.monthly_viirs_root else None,
            rng=city_rng,
        )
        if args.replace:
            old = pd.read_parquet(target)
            fresh = labels.loc[labels["estimator"].isin(replace)] if not labels.empty else labels
            labels = pd.concat([old.loc[~old["estimator"].isin(replace)], fresh], ignore_index=True)
        else:
            features.to_parquet(run_dir / f"features_{city}.parquet")
        labels.to_parquet(target.with_suffix(".tmp"), index=False)
        target.with_suffix(".tmp").replace(target)  # a killed run never leaves a partial file
        if args.replace:
            marker.parent.mkdir(exist_ok=True)
            marker.touch()
        print(f"{city}: {labels['unit_id'].nunique() if not labels.empty else 0} units", flush=True)
    config_tmp = config_path.with_name(f"{config_path.name}.{os.getpid()}.tmp")
    config_tmp.write_text(json.dumps(config, indent=2), encoding="utf-8")
    os.replace(config_tmp, config_path)
    return 0


def _load(run_dir: Path, prefix: str) -> pd.DataFrame:
    files = sorted(run_dir.glob(f"{prefix}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {prefix}_*.parquet in {run_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=prefix == "labels")


def cmd_gates(args) -> int:
    run_dir = Path(args.run_dir)
    labels = _load(run_dir, "labels")
    features = standardize_features(_load(run_dir, "features"))
    gates = gate_table(labels, features, DEFAULT_SPEC)
    gates.to_csv(run_dir / "gates.csv", index=False)
    print(gates.to_string(index=False))
    return 0


def cmd_release(args) -> int:
    run_dir = Path(args.run_dir)
    labels = _load(run_dir, "labels")
    gates = pd.read_csv(run_dir / "gates.csv")
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    if config["spec_digest"] != DEFAULT_SPEC.digest():
        raise ValueError("Run was produced under a different spec digest")
    write_release(Path(args.release_dir), labels, gates, DEFAULT_SPEC, inputs=config)
    print(f"release written to {args.release_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("spec")
    p.set_defaults(func=cmd_spec)
    p = sub.add_parser("rebuild-poi")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--extracted-root")
    p.add_argument("--out", required=True)
    p.add_argument("--years", default="2012-2024")
    p.add_argument("--cities", nargs="*")
    p.set_defaults(func=cmd_rebuild_poi)
    p = sub.add_parser("labels")
    p.add_argument("--poi-counts-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cities", nargs="*")
    p.add_argument("--estimators", nargs="+", default=["match"], choices=["match", "gsc", "mc"])
    p.add_argument("--anticipation", default="main", help="'main', 'all' or an integer")
    p.add_argument("--monthly-viirs-root", help="project root holding the monthly VIIRS cache")
    p.add_argument("--replace", action="store_true",
                   help="recompute only the given non-match estimators in existing city label files")
    p.set_defaults(func=cmd_labels)
    p = sub.add_parser("gates")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=cmd_gates)
    p = sub.add_parser("release")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--release-dir", required=True)
    p.set_defaults(func=cmd_release)
    args = parser.parse_args()
    if args.command == "labels" and args.anticipation == "main":
        args.anticipation = str(DEFAULT_SPEC.timing.anticipation_years)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
