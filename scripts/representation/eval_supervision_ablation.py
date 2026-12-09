"""Evaluate counterfactual supervision vs raw-change supervision on unseen-city retrieval.

Compares identical encoder architectures and inputs (S + AlphaEarth + StreetView -> z,
[z, T] -> y) trained strictly on:
  - ``z_causal``: matched counterfactual response labels (y:{o})
  - ``z_change``: raw post-opening 1-3 yr change labels (change:{o})

Evaluates four retrieval protocols (all strictly aligned to training ``folds.csv`` with
Euclidean kNN-10 matching ``urban_intervention.baselines.evaluate.retrieval_metrics``
and 2,000-resample paired city-clustered bootstrap 95% CIs):
  1. ``all``: all main cells evaluated on 6 matched causal outcomes.
  2. ``centre_only``: queries and neighbours restricted to station centre cells only.
  3. ``centre_non_transfer``: centre cells of non-transfer openings only (comparable T).
  4. ``mc_5outcomes``: match-trained embeddings evaluated on independent Matrix Completion
     (MC) 3-year mean labels across the 5 gate-passing MC outcomes.

Outputs:
    outputs/representation/cell_eval/supervision_ablation/retrieval_summary.csv
    outputs/representation/cell_eval/supervision_ablation/retrieval_bootstrap_ci.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.baselines.models import Prep  # noqa: E402
from urban_intervention.representation.cells import TARGETS, cell_targets  # noqa: E402

OUTCOMES = list(TARGETS)
MC_OUTCOMES = ["activity_log", "daily_log", "leisure_log", "business_log", "viirs_avg_asinh"]


def _boot_p(diffs: np.ndarray) -> float:
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0 or np.allclose(diffs, 0.0, atol=1e-12):
        return float("nan")
    return float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))


def _load_mc_targets(cells: pd.DataFrame) -> pd.DataFrame:
    """Build 1-3 yr post-opening mean Matrix Completion (MC) labels (real + placebo) for main cells."""
    prod_dir = ROOT / "outputs/causal/labels_production"
    city_files = sorted(prod_dir.glob("labels_*.parquet"))
    files = city_files if city_files else [ROOT / "data/active/causal/releases/production/labels.parquet"]
    parts = []
    cols = ["unit_id", "estimator", "event_type", "outcome", "transform", "anticipation", "period_unit", "kind", "event_time", "label"]
    for p in files:
        df = pd.read_parquet(p, columns=cols)
        sub = df.loc[
            df["estimator"].eq("mc")
            & df["event_type"].eq("opening")
            & df["outcome"].isin(MC_OUTCOMES)
            & df["anticipation"].eq(1)
            & df["period_unit"].eq("year")
            & df["kind"].eq("post")
            & df["event_time"].isin((1, 2, 3))
        ]
        if not sub.empty:
            sub = sub.loc[sub["transform"].eq(sub["outcome"].map(TARGETS))]
            parts.append(sub[["unit_id", "outcome", "label"]])
    if not parts:
        raise FileNotFoundError(f"No MC opening labels found under {prod_dir}")
    rows = pd.concat(parts, ignore_index=True)
    grp = rows.groupby(["unit_id", "outcome"])["label"]
    mean = grp.mean().unstack("outcome")
    count = grp.count().unstack("outcome").fillna(0)
    valid = count.ge(2)
    return mean.where(valid).reindex(index=cells.index, columns=MC_OUTCOMES).add_prefix("mc:")


def _retrieval_city_stats(
    emb_spec, units: pd.DataFrame, target_cols: list[str], fold_of: dict[int, dict[str, int]],
    cities: list[str], seeds=(0, 1, 2), k: int = 10, exclude_m: float = 2000.0, cell_m: float = 500.0,
) -> dict:
    """Exact Euclidean retrieval sufficient stats per (mode, arm, seed, outcome, city)."""
    y_all = units[target_cols].to_numpy(float)
    w_all = units["weight"].to_numpy(float)
    fake = units["is_fake"].to_numpy(bool)
    city = units["city_key"].to_numpy()
    rc = units[["row", "col"]].to_numpy(float) * cell_m
    city_to_idx = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    n_out = len(target_cols)

    stats = {}
    for seed in seeds:
        fold = units["city_key"].map(fold_of[seed]).to_numpy(float)
        for arm_name, arm_mask in (("real", ~fake), ("placebo", fake)):
            usable = arm_mask & np.isfinite(fold) & np.isfinite(y_all).any(axis=1) & (w_all > 0)
            for mode in ("cross_city", "same_city"):
                sw = np.zeros((n_out, n_c))
                sy = np.zeros((n_out, n_c))
                sp = np.zeros((n_out, n_c))
                syy = np.zeros((n_out, n_c))
                spp = np.zeros((n_out, n_c))
                syp = np.zeros((n_out, n_c))
                for f in np.unique(fold[usable]):
                    emb_frame = emb_spec(seed, int(f)) if callable(emb_spec) else emb_spec
                    x_raw = emb_frame.reindex(units.index).to_numpy(float)
                    has = np.isfinite(x_raw).any(axis=1)
                    tr = usable & has & (fold != f)
                    te = usable & has & (fold == f)
                    if tr.sum() < k or te.sum() < 2:
                        continue
                    prep = Prep().fit(x_raw[tr])
                    z_tr = prep.transform(x_raw[tr])
                    z_te = prep.transform(x_raw[te])
                    sd = np.nanstd(y_all[tr], axis=0)
                    sd = np.where(sd > 1e-12, sd, 1.0)
                    y_tr, y_te = y_all[tr] / sd, y_all[te] / sd
                    if mode == "cross_city":
                        d = (z_te**2).sum(1)[:, None] - 2 * z_te @ z_tr.T + (z_tr**2).sum(1)[None, :]
                        top = np.argpartition(d, k - 1, axis=1)[:, :k]
                        nbr = np.nanmean(y_tr[top], axis=1)
                        yq, wq, cq = y_te, w_all[te], city[te]
                    else:
                        te_idx = np.flatnonzero(te)
                        yq_list, nbr_list, wq_list, cq_list = [], [], [], []
                        for c_val in np.unique(city[te]):
                            members = te_idx[city[te_idx] == c_val]
                            if len(members) <= k:
                                continue
                            zc = z_te[np.searchsorted(te_idx, members)]
                            dc = (zc**2).sum(1)[:, None] - 2 * zc @ zc.T + (zc**2).sum(1)[None, :]
                            near = np.hypot(*(rc[members][:, None, :] - rc[members][None, :, :]).transpose(2, 0, 1))
                            dc[near <= exclude_m] = np.inf
                            ok_m = np.isfinite(dc).sum(1) >= k
                            if not ok_m.any():
                                continue
                            top = np.argpartition(dc[ok_m], k - 1, axis=1)[:, :k]
                            yc = y_all[members] / sd
                            yq_list.append(yc[ok_m])
                            nbr_list.append(np.nanmean(yc[top], axis=1))
                            wq_list.append(w_all[members][ok_m])
                            cq_list.append(city[members][ok_m])
                        if not yq_list:
                            continue
                        yq = np.vstack(yq_list)
                        nbr = np.vstack(nbr_list)
                        wq = np.concatenate(wq_list)
                        cq = np.concatenate(cq_list)
                    for j in range(n_out):
                        ok = np.isfinite(yq[:, j]) & np.isfinite(nbr[:, j]) & (wq > 0)
                        for c_val in np.unique(cq[ok]):
                            ci = city_to_idx.get(c_val)
                            if ci is None:
                                continue
                            m = ok & (cq == c_val)
                            w_m, y_m, p_m = wq[m], yq[m, j], nbr[m, j]
                            sw[j, ci] += w_m.sum()
                            sy[j, ci] += (w_m * y_m).sum()
                            sp[j, ci] += (w_m * p_m).sum()
                            syy[j, ci] += (w_m * y_m * y_m).sum()
                            spp[j, ci] += (w_m * p_m * p_m).sum()
                            syp[j, ci] += (w_m * y_m * p_m).sum()
                stats[(mode, arm_name, seed)] = (sw, sy, sp, syy, spp, syp)
    return stats


def _eval_from_counts(stats: dict, mode: str, arm: str, counts: np.ndarray, seeds=(0, 1, 2)):
    per_seed = []
    for seed in seeds:
        sw, sy, sp, syy, spp, syp = stats[(mode, arm, seed)]
        out_r = []
        for j in range(sw.shape[0]):
            w = counts @ sw[j]
            y = counts @ sy[j]
            p = counts @ sp[j]
            yy = counts @ syy[j]
            pp = counts @ spp[j]
            yp = counts @ syp[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                my, mp = y / w, p / w
                vy, vp = yy / w - my * my, pp / w - mp * mp
                cov = yp / w - my * mp
                r = np.where((w > 0) & (vy > 1e-18) & (vp > 1e-18), cov / np.sqrt(vy * vp), np.nan)
            out_r.append(r)
        per_seed.append(np.nanmean(out_r, axis=0))
    return np.nanmean(per_seed, axis=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--change-dir", default="outputs/representation/cell_model/change_ae_sv_e5")
    parser.add_argument("--causal-dir", default="outputs/representation/cell_model/state_ae_sv_e5")
    parser.add_argument("--out", default="outputs/representation/cell_eval/supervision_ablation")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = ROOT / "data/active/cell_inputs"
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    treat = pd.read_parquet(cells_dir / "treatment.parquet").reindex(cells.index)
    cells["is_transfer_station"] = treat["is_transfer_station"].fillna(0).to_numpy()
    mc_targets = _load_mc_targets(cells)
    cells = cells.join(mc_targets)

    folds_df = pd.read_csv(ROOT / "outputs/representation/cell_eval/multimodal_sat/folds.csv")
    fold_of = {int(s): dict(zip(g["city_key"], g["fold"], strict=True)) for s, g in folds_df.groupby("seed")}

    state = pd.read_parquet(cells_dir / "state.parquet").reindex(cells.index)
    ae_tbl = pd.read_parquet(cells_dir / "alphaearth.parquet").set_index("unit_id")
    ae_bands = [c for c in ae_tbl.columns if c.startswith("A") and c[1:].isdigit()]
    ae = ae_tbl[ae_bands].reindex(cells.index)

    def _loader(path: Path):
        tbl = pd.read_parquet(path)
        zcols = [c for c in tbl.columns if c.startswith("z")]
        by_sf = {(int(s), int(f)): g.set_index("unit_id")[zcols] for (s, f), g in tbl.groupby(["seed", "fold"])}
        return lambda s, f, m=by_sf: m[(s, f)]

    embs = {
        "alphaearth": ae,
        "state+alphaearth": pd.concat([state, ae], axis=1),
        "z_change[S+AE+SV]": _loader(ROOT / args.change_dir / "embeddings.parquet"),
        "z_causal[S+AE+SV]": _loader(ROOT / args.causal_dir / "embeddings.parquet"),
    }
    main_df = cells.loc[cells["sample"].eq("main")]
    protocols = [
        ("all", main_df, [f"y:{o}" for o in OUTCOMES]),
        ("centre_only", main_df.loc[main_df["role"].eq("centre")], [f"y:{o}" for o in OUTCOMES]),
        ("centre_non_transfer",
         main_df.loc[main_df["role"].eq("centre") & main_df["is_transfer_station"].eq(0)],
         [f"y:{o}" for o in OUTCOMES]),
        ("mc_5outcomes", main_df, [f"mc:{o}" for o in MC_OUTCOMES]),
    ]
    pairs = [
        ("z_causal[S+AE+SV]", "z_change[S+AE+SV]"),
        ("z_causal[S+AE+SV]", "state+alphaearth"),
        ("z_change[S+AE+SV]", "state+alphaearth"),
        ("z_causal[S+AE+SV]", "alphaearth"),
    ]

    summary_rows, ci_rows = [], []
    for proto_name, units_sub, tcols in protocols:
        cities = sorted(units_sub.loc[~units_sub["is_fake"], "city_key"].unique())
        n_c = len(cities)
        rng = np.random.default_rng(args.seed)
        draws = rng.integers(0, n_c, size=(args.resamples, n_c))
        counts = np.zeros((args.resamples, n_c), dtype=float)
        for b in range(args.resamples):
            counts[b] = np.bincount(draws[b], minlength=n_c)
        ones = np.ones((1, n_c), dtype=float)

        cache = {}
        for name, spec in embs.items():
            st = _retrieval_city_stats(spec, units_sub, tcols, fold_of, cities)
            cache[name] = {}
            for mode in ("cross_city", "same_city"):
                r_pt = float(_eval_from_counts(st, mode, "real", ones)[0])
                p_pt = float(_eval_from_counts(st, mode, "placebo", ones)[0])
                r_bt = _eval_from_counts(st, mode, "real", counts)
                p_bt = _eval_from_counts(st, mode, "placebo", counts)
                cache[name][mode] = {"r_pt": r_pt, "p_pt": p_pt, "r_bt": r_bt, "p_bt": p_bt}
                summary_rows.append({
                    "protocol": proto_name, "embedding": name, "mode": mode,
                    "n_units_real": int((~units_sub["is_fake"]).sum()),
                    "n_cities": n_c, "real": r_pt, "placebo": p_pt, "excess": r_pt - p_pt,
                })

        for a, b in pairs:
            for mode in ("cross_city", "same_city"):
                for arm in ("real", "placebo", "excess"):
                    if arm == "real":
                        pt = cache[a][mode]["r_pt"] - cache[b][mode]["r_pt"]
                        bt = cache[a][mode]["r_bt"] - cache[b][mode]["r_bt"]
                    elif arm == "placebo":
                        pt = cache[a][mode]["p_pt"] - cache[b][mode]["p_pt"]
                        bt = cache[a][mode]["p_bt"] - cache[b][mode]["p_bt"]
                    else:
                        pt = ((cache[a][mode]["r_pt"] - cache[a][mode]["p_pt"])
                              - (cache[b][mode]["r_pt"] - cache[b][mode]["p_pt"]))
                        bt = ((cache[a][mode]["r_bt"] - cache[a][mode]["p_bt"])
                              - (cache[b][mode]["r_bt"] - cache[b][mode]["p_bt"]))
                    ok = bt[np.isfinite(bt)]
                    ci_rows.append({
                        "protocol": proto_name, "pair": f"{a} - {b}", "mode": mode, "arm": arm,
                        "n_cities": n_c, "n_boot": args.resamples,
                        "diff": float(pt),
                        "ci_lo": float(np.quantile(ok, 0.025)) if len(ok) else np.nan,
                        "ci_hi": float(np.quantile(ok, 0.975)) if len(ok) else np.nan,
                        "p_boot": _boot_p(ok),
                    })

    sum_df = pd.DataFrame(summary_rows)
    ci_df = pd.DataFrame(ci_rows)
    sum_df.to_csv(out_dir / "retrieval_summary.csv", index=False)
    ci_df.to_csv(out_dir / "retrieval_bootstrap_ci.csv", index=False)
    print("=== SUPERVISION ABLATION SUMMARY (cross_city) ===")
    print(sum_df.loc[sum_df["mode"].eq("cross_city")].round(4).to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP CIs (z_causal - z_change, cross_city) ===")
    print(ci_df.loc[ci_df["mode"].eq("cross_city") & ci_df["pair"].str.startswith("z_causal[S+AE+SV] - z_change")].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
