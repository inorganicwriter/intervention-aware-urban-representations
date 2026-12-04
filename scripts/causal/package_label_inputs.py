"""Pack the code and data the causal label run needs into one tar for the server.

    python scripts/causal/package_label_inputs.py --output outputs/server_bundles/causal_labels.tar

On the server: ``tar -xf causal_labels.tar -C <dir>`` and run
``bash scripts/causal/run_labels_server.sh`` inside ``<dir>``. The tar holds
paths relative to the project root and ``bundle_manifest.json`` with the
SHA-256 of every data file; ``--verify <dir>`` rechecks an unpacked bundle.
``--code-only`` packs just the code, to update a server that already has the data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ["src/urban_intervention", "scripts/causal/run_causal.py", "scripts/causal/run_labels_server.sh",
        "scripts/causal/rerun_gsc_server.sh", "scripts/causal/package_label_inputs.py", "pyproject.toml"]
DATA = [
    "data/active/causal/treatment_unit_list.parquet",
    "data/active/causal/grid_universe",
    "data/active/causal/transit_snapshots",
    "data/active/curated/location_features",
    "data/active/curated/viirs_annual_aggregated",
    "data/active/reference/transit/canonical_station_events_resolved.parquet",
    "data/staging/poi/poi_gaps.csv",
    "data/staging/poi/*_poi_counts.parquet",
]


def files(entries: list[str]) -> list[Path]:
    out = []
    for entry in entries:
        matches = sorted(ROOT.glob(entry)) if "*" in entry else [ROOT / entry]
        for path in matches:
            if path.is_dir():
                out += sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            elif path.is_file():
                out.append(path)
            else:
                raise FileNotFoundError(path)
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(directory: Path) -> int:
    manifest = json.loads((directory / "bundle_manifest.json").read_text(encoding="utf-8"))
    bad = [name for name, digest in manifest["data"].items()
           if not (directory / name).is_file() or sha256(directory / name) != digest]
    print(f"{len(manifest['data']) - len(bad)}/{len(manifest['data'])} data files verified")
    for name in bad:
        print("mismatch:", name)
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path, help="check an unpacked bundle instead of packing")
    parser.add_argument("--code-only", action="store_true", help="pack the code without the data")
    args = parser.parse_args()
    if args.verify:
        return verify(args.verify)
    if not args.output:
        parser.error("--output or --verify is required")
    sys.path.insert(0, str(ROOT / "src"))
    from urban_intervention.causal.spec import DEFAULT_SPEC
    from urban_intervention.config.project import ACTIVE_CITIES

    missing = [c for c in ACTIVE_CITIES if not (ROOT / f"data/staging/poi/{c}_poi_counts.parquet").exists()]
    if missing:
        raise FileNotFoundError(f"POI panels missing for {missing}")
    code, data = files(CODE), [] if args.code_only else files(DATA)
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "spec_digest": DEFAULT_SPEC.digest(),
        "cities": list(ACTIVE_CITIES),
        "data": {p.relative_to(ROOT).as_posix(): sha256(p) for p in data},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w") as tar:
        for path in code + data:
            tar.add(path, arcname=path.relative_to(ROOT).as_posix())
        payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        # A code update must not overwrite the data manifest already on the server.
        info = tarfile.TarInfo("code_manifest.json" if args.code_only else "bundle_manifest.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    size = args.output.stat().st_size / 1e9
    print(f"{args.output}: {len(code)} code + {len(data)} data files, {size:.2f} GB, spec {manifest['spec_digest'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
