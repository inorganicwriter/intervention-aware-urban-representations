"""Per-cell street-view inputs from the extracted panorama features.

Reads ``{features}/{city}.parquet`` (``extract_streetview_features.py``) and the
cell table, and writes ``{cells}/streetview.parquet`` indexed by ``unit_id``
(see ``cells.streetview_inputs``: centre-cell panoramas captured by the end of
opening-2, shared by all real cells of the station; pseudo-treated cells NaN).

    python scripts/representation/build_streetview_table.py \
        --features data/active/streetview_features --cells data/active/cell_inputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.representation import cells as C  # noqa: E402, N812


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/active/streetview_features")
    parser.add_argument("--cells", default="data/active/cell_inputs")
    args = parser.parse_args(argv)
    cells_dir = ROOT / args.cells
    units = pd.read_parquet(cells_dir / "cells.parquet")
    parts = []
    for path in sorted((ROOT / args.features).glob("*.parquet")):
        city = path.stem
        features = pd.read_parquet(path)
        part = units.loc[units["city_key"].eq(city)]
        if len(features) and len(part):
            parts.append(C.streetview_inputs(features, part))
    table = pd.concat(parts).reindex(units.index)
    table.to_parquet(cells_dir / "streetview.parquet")
    real = ~units["is_fake"].astype(bool)
    has = table["sv_log_count"].notna()
    print(table.groupby([units["sample"], units["role"].where(real, "fake")])["sv_log_count"]
          .apply(lambda s: s.notna().mean()).round(3).to_string())
    print(f"{int(has.sum())} of {len(units)} cells have street view")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
