"""Label release.

A release directory holds ``labels.parquet`` (real units only, every
specification), ``gates.csv``, ``pseudo_treated_summary.csv`` and
``manifest.json`` with the spec, its digest and row counts. An existing
release is never modified. The representation layer reads it through
``scripts/representation/build_cell_table.py``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec

LABEL_COLUMNS = [
    "unit_id", "treatment_order", "event_type", "city_key", "grid_id", "role", "d_row", "d_col",
    "distance_cells", "n_claims", "opening_month", "family", "outcome", "transform",
    "estimator", "anticipation", "period_unit", "event_time", "kind", "label", "se",
]
ADMITTED = ("pass", "flag")


def write_release(output_dir: Path, labels: pd.DataFrame, gates: pd.DataFrame,
                  spec: DesignSpec = DEFAULT_SPEC, inputs: dict | None = None) -> Path:
    output_dir = Path(output_dir)
    if (output_dir / "manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite release {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if "event_type" not in labels:
        labels = labels.assign(event_type="opening")
    real = labels.loc[~labels["is_fake"].astype(bool)]
    keys = ["event_type", "estimator", "outcome", "transform", "anticipation", "period_unit"]
    status = gates[[*keys, "status"]] if not gates.empty else pd.DataFrame(columns=[*keys, "status"])
    real = real.merge(status, on=keys, how="left").rename(columns={"status": "gate_status"})
    extra = [c for c in real.columns if c.startswith("label_") or c in ("gate_status", "static_distance_main")]
    real[[c for c in LABEL_COLUMNS if c in real.columns] + extra].to_parquet(
        output_dir / "labels.parquet", index=False
    )
    gates.to_csv(output_dir / "gates.csv", index=False)
    fake = labels.loc[labels["is_fake"].astype(bool)]
    fake.groupby(keys + ["kind"], dropna=False)["label"].agg(["count", "mean", "std"]).reset_index().to_csv(
        output_dir / "pseudo_treated_summary.csv", index=False
    )
    manifest = {
        "version": spec.version,
        "spec_digest": spec.digest(),
        "spec": spec.to_dict(),
        "created_utc": datetime.now(UTC).isoformat(),
        "rows": {"labels": int(len(real)), "pseudo_treated": int(len(fake))},
        "units": int(real["unit_id"].nunique()),
        "stations": int(real["treatment_order"].nunique()),
        "inputs": inputs or {},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    return output_dir
