"""Per-station centre-cell prediction error (MAE, RMSE, r) vs training-fold mean.

Evaluates existing OOF predictions of ``mlp[state_ae_sv]`` (``state_ae_sv_e5``)
against the training-fold mean baseline on:
  1. Held-out main openings (2015-2021) with complete 3-year observations (n==3).
  2. Held-out 2022-2023 temporal extrapolation openings (1-2 post-opening years).

Outputs:
    outputs/representation/cell_eval/mechanism_diagnostics/station_error_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.representation.cells import TARGETS  # noqa: E402

OUTCOMES = list(TARGETS)


def main() -> int:
    cells = pd.read_parquet(ROOT / "data/active/cell_inputs/cells.parquet")
    oof_m = pd.read_parquet(ROOT / "outputs/representation/cell_model/state_ae_sv_e5/oof.parquet")
    oof_b = pd.read_parquet(ROOT / "outputs/representation/cell_eval/multimodal_sat/oof.parquet")

    m_real = oof_m.loc[oof_m["train_on"].eq("real"), ["seed", "outcome", "unit_id", "prediction"]]
    oc = "task" if "task" in oof_b.columns else "outcome"
    b_real = oof_b.loc[oof_b["baseline"].eq("train_mean") & oof_b["train_on"].eq("real"),
                       ["seed", oc, "unit_id", "prediction"]].rename(
        columns={oc: "outcome", "prediction": "pred_mean"}
    )
    merged = m_real.merge(b_real, on=["seed", "outcome", "unit_id"], how="inner")

    centres = cells.loc[(~cells["is_fake"]) & cells["role"].eq("centre")].copy()
    rows = []
    for sample_tag, sample_val, req_3yr in (
        ("main_3yr", "main", True),
        ("extrap_22_23", "extrapolation", False),
    ):
        sub_c = centres.loc[centres["sample"].eq(sample_val)]
        for o in OUTCOMES:
            y_col, n_col = f"y:{o}", f"n:{o}"
            ok_c = sub_c.loc[sub_c[y_col].notna() & (sub_c[n_col].eq(3) if req_3yr else sub_c[n_col].ge(1))]
            part = merged.loc[merged["outcome"].eq(o)].merge(
                ok_c[[y_col, n_col]], left_on="unit_id", right_index=True, how="inner"
            )
            mae_m, mae_b, rmse_m, rmse_b, corr_m = [], [], [], [], []
            for _seed, g in part.groupby("seed"):
                y = g[y_col].to_numpy(float)
                pm = g["prediction"].to_numpy(float)
                pb = g["pred_mean"].to_numpy(float)
                mae_m.append(float(np.mean(np.abs(y - pm))))
                mae_b.append(float(np.mean(np.abs(y - pb))))
                rmse_m.append(float(np.sqrt(np.mean((y - pm) ** 2))))
                rmse_b.append(float(np.sqrt(np.mean((y - pb) ** 2))))
                corr_m.append(float(np.corrcoef(y, pm)[0, 1]) if np.std(pm) > 1e-12 else np.nan)
            rows.append({
                "cohort": sample_tag,
                "outcome": o,
                "n_stations": int(len(ok_c)),
                "mae_train_mean": float(np.mean(mae_b)),
                "mae_model": float(np.mean(mae_m)),
                "mae_diff": float(np.mean(mae_m) - np.mean(mae_b)),
                "rmse_train_mean": float(np.mean(rmse_b)),
                "rmse_model": float(np.mean(rmse_m)),
                "pearson": float(np.mean(corr_m)),
            })
    out_dir = ROOT / "outputs/representation/cell_eval/mechanism_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "station_error_summary.csv", index=False)
    print(res.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
