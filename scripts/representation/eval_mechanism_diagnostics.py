"""Three mechanism diagnostics for counterfactual vs raw-change urban representations.

1. Experiment 1 (Fixed-neighbour target decomposition, real arm):
   Find k=10 cross-city nearest neighbours ONCE per encoder, then score that exact
   same neighbour set on three algebraically linked quantities:
     - delta_y: observed post-opening change (change:{o})
     - tau: matched causal response (y:{o})
     - control_trend: estimated counterfactual control growth (change:{o} - y:{o})

2. Experiment 2 (No-streetview robustness: state_ae_e5 vs change_ae_e5):
   Eliminates street-view coverage asymmetry between real and placebo grids by
   comparing identical S+AE encoders trained on tau vs delta_y across
   centre_non_transfer, centre_only, and all main cells (reporting real, placebo,
   and excess separately).

3. Experiment 3 (Intervention-conditioned shared-pool retrieval):
   For each held-out centre station, restrict training-city candidates to stations
   with the same transfer status, same new-line/extension status, and similar
   accessibility gain (|delta gain_log_dist_nearest_m| <= tol), then compare all
   representations on the exact same shared candidate pool (reporting query coverage).

All paired comparisons report 2,000-resample city-clustered bootstrap 95% CIs.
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
from urban_intervention.representation.cells import TARGETS  # noqa: E402

OUTCOMES = list(TARGETS)


def _boot_p(diffs: np.ndarray) -> float:
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0 or np.allclose(diffs, 0.0, atol=1e-12):
        return float("nan")
    return float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))


def _make_counts(n_c: int, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    counts = np.zeros((n_boot, n_c), dtype=float)
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=n_c)
    return np.ones((1, n_c), dtype=float), counts


def _eval_weighted_r(stats: dict, key_prefix: tuple, counts: np.ndarray, seeds=(0, 1, 2)) -> np.ndarray:
    per_seed = []
    for s in seeds:
        sw, sy, sp, syy, spp, syp = stats[(*key_prefix, s)]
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


def _accum_city_stats(
    yq: np.ndarray, nbr: np.ndarray, wq: np.ndarray, cq: np.ndarray,
    city_to_idx: dict[str, int], n_c: int,
) -> tuple[np.ndarray, ...]:
    n_out = yq.shape[1]
    sw = np.zeros((n_out, n_c))
    sy = np.zeros((n_out, n_c))
    sp = np.zeros((n_out, n_c))
    syy = np.zeros((n_out, n_c))
    spp = np.zeros((n_out, n_c))
    syp = np.zeros((n_out, n_c))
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
    return sw, sy, sp, syy, spp, syp


def run_exp1_decomposition(
    embs: dict, main_df: pd.DataFrame, fold_of: dict[int, dict[str, int]],
    out_dir: Path, n_boot: int, seed: int, k: int = 10,
) -> None:
    """Exp 1: Find cross-city kNN-10 ONCE on real arm; score delta_y, tau, and control_trend."""
    y_tau_cols = [f"y:{o}" for o in OUTCOMES]
    y_chg_cols = [f"change:{o}" for o in OUTCOMES]
    y_ctrl_cols = [f"ctrl:{o}" for o in OUTCOMES]
    df_all = main_df.copy()
    for o in OUTCOMES:
        df_all[f"ctrl:{o}"] = df_all[f"change:{o}"] - df_all[f"y:{o}"]

    subsets = [
        ("all", df_all.loc[~df_all["is_fake"]]),
        ("centre_only", df_all.loc[(~df_all["is_fake"]) & df_all["role"].eq("centre")]),
        ("centre_non_transfer",
         df_all.loc[(~df_all["is_fake"]) & df_all["role"].eq("centre") & df_all["is_transfer_station"].eq(0)]),
    ]
    targets_map = {"delta_y": y_chg_cols, "tau": y_tau_cols, "control_trend": y_ctrl_cols}
    pairs = [
        ("z_causal[S+AE+SV]", "z_change[S+AE+SV]"),
        ("z_causal[S+AE]", "z_change[S+AE]"),
        ("z_causal[S+AE+SV]", "state+alphaearth"),
    ]
    sum_rows, ci_rows = [], []

    for sub_name, units in subsets:
        cities = sorted(units["city_key"].unique())
        city_to_idx = {c: i for i, c in enumerate(cities)}
        n_c = len(cities)
        ones, counts = _make_counts(n_c, n_boot, seed)
        w_all = units["weight"].to_numpy(float)
        city = units["city_key"].to_numpy()
        ys_raw = {tname: units[cols].to_numpy(float) for tname, cols in targets_map.items()}
        # Require finite tau & change so all 3 evaluations use identical rows
        valid_row = np.isfinite(ys_raw["tau"]).any(axis=1) & np.isfinite(ys_raw["delta_y"]).any(axis=1) & (w_all > 0)

        cache = {}
        for name, spec in embs.items():
            stats = {}
            for s in (0, 1, 2):
                fold = units["city_key"].map(fold_of[s]).to_numpy(float)
                usable = valid_row & np.isfinite(fold)
                acc = {tname: [np.zeros((len(OUTCOMES), n_c)) for _ in range(6)] for tname in targets_map}
                for f in np.unique(fold[usable]):
                    emb_frame = spec(s, int(f)) if callable(spec) else spec
                    x_raw = emb_frame.reindex(units.index).to_numpy(float)
                    has = np.isfinite(x_raw).any(axis=1)
                    tr = usable & has & (fold != f)
                    te = usable & has & (fold == f)
                    if tr.sum() < k or te.sum() < 2:
                        continue
                    prep = Prep().fit(x_raw[tr])
                    z_tr, z_te = prep.transform(x_raw[tr]), prep.transform(x_raw[te])
                    d = (z_te**2).sum(1)[:, None] - 2 * z_te @ z_tr.T + (z_tr**2).sum(1)[None, :]
                    top = np.argpartition(d, k - 1, axis=1)[:, :k]  # FIXED neighbours!
                    wq, cq = w_all[te], city[te]
                    for tname, y_mat in ys_raw.items():
                        sd = np.nanstd(y_mat[tr], axis=0)
                        sd = np.where(sd > 1e-12, sd, 1.0)
                        y_tr_s, y_te_s = y_mat[tr] / sd, y_mat[te] / sd
                        with np.errstate(invalid="ignore"):
                            nbr = np.nanmean(y_tr_s[top], axis=1)
                        part = _accum_city_stats(y_te_s, nbr, wq, cq, city_to_idx, n_c)
                        for idx_a in range(6):
                            acc[tname][idx_a] += part[idx_a]
                for tname in targets_map:
                    stats[(tname, s)] = tuple(acc[tname])
            cache[name] = {}
            for tname in targets_map:
                pt = float(_eval_weighted_r(stats, (tname,), ones)[0])
                bt = _eval_weighted_r(stats, (tname,), counts)
                cache[name][tname] = (pt, bt)
                sum_rows.append({
                    "subset": sub_name, "embedding": name, "target": tname,
                    "n_units": int(valid_row.sum()), "n_cities": n_c, "r": pt,
                })

        for a, b in pairs:
            if a not in cache or b not in cache:
                continue
            for tname in targets_map:
                pt = cache[a][tname][0] - cache[b][tname][0]
                bt = cache[a][tname][1] - cache[b][tname][1]
                ok = bt[np.isfinite(bt)]
                ci_rows.append({
                    "subset": sub_name, "pair": f"{a} - {b}", "target": tname,
                    "n_cities": n_c, "n_boot": n_boot, "diff": float(pt),
                    "ci_lo": float(np.quantile(ok, 0.025)) if len(ok) else np.nan,
                    "ci_hi": float(np.quantile(ok, 0.975)) if len(ok) else np.nan,
                    "p_boot": _boot_p(ok),
                })

    s_df = pd.DataFrame(sum_rows)
    c_df = pd.DataFrame(ci_rows)
    s_df.to_csv(out_dir / "exp1_decomposition_summary.csv", index=False)
    c_df.to_csv(out_dir / "exp1_decomposition_ci.csv", index=False)
    print("\n=== EXP 1: FIXED-NEIGHBOUR DECOMPOSITION (REAL ARM, CROSS-CITY) ===")
    print(s_df.pivot_table(index=["subset", "embedding"], columns="target", values="r")[["delta_y", "tau", "control_trend"]].round(4).to_string())
    print("\n--- EXP 1 PAIRED CIs (z_causal - z_change) ---")
    print(c_df.loc[c_df["pair"].str.contains("z_change")].round(4).to_string(index=False))


def run_exp2_no_sv(
    embs: dict, main_df: pd.DataFrame, fold_of: dict[int, dict[str, int]],
    out_dir: Path, n_boot: int, seed: int, k: int = 10,
) -> None:
    """Exp 2: No-streetview robustness (state_ae_e5 vs change_ae_e5), real / placebo / excess."""
    tcols = [f"y:{o}" for o in OUTCOMES]
    subsets = [
        ("centre_non_transfer",
         main_df.loc[main_df["role"].eq("centre") & main_df["is_transfer_station"].eq(0)]),
        ("centre_only", main_df.loc[main_df["role"].eq("centre")]),
        ("all", main_df),
    ]
    eval_names = ["alphaearth", "state+alphaearth", "z_change[S+AE]", "z_causal[S+AE]"]
    pairs = [
        ("z_causal[S+AE]", "z_change[S+AE]"),
        ("z_causal[S+AE]", "state+alphaearth"),
        ("z_change[S+AE]", "state+alphaearth"),
    ]
    sum_rows, ci_rows = [], []

    for sub_name, units in subsets:
        cities = sorted(units.loc[~units["is_fake"], "city_key"].unique())
        city_to_idx = {c: i for i, c in enumerate(cities)}
        n_c = len(cities)
        ones, counts = _make_counts(n_c, n_boot, seed)
        y_all = units[tcols].to_numpy(float)
        w_all = units["weight"].to_numpy(float)
        fake = units["is_fake"].to_numpy(bool)
        city = units["city_key"].to_numpy()

        cache = {}
        for name in eval_names:
            spec = embs[name]
            stats = {}
            for s in (0, 1, 2):
                fold = units["city_key"].map(fold_of[s]).to_numpy(float)
                for arm_name, arm_mask in (("real", ~fake), ("placebo", fake)):
                    usable = arm_mask & np.isfinite(fold) & np.isfinite(y_all).any(axis=1) & (w_all > 0)
                    acc = [np.zeros((len(OUTCOMES), n_c)) for _ in range(6)]
                    for f in np.unique(fold[usable]):
                        emb_frame = spec(s, int(f)) if callable(spec) else spec
                        x_raw = emb_frame.reindex(units.index).to_numpy(float)
                        has = np.isfinite(x_raw).any(axis=1)
                        tr = usable & has & (fold != f)
                        te = usable & has & (fold == f)
                        if tr.sum() < k or te.sum() < 2:
                            continue
                        prep = Prep().fit(x_raw[tr])
                        z_tr, z_te = prep.transform(x_raw[tr]), prep.transform(x_raw[te])
                        sd = np.nanstd(y_all[tr], axis=0)
                        sd = np.where(sd > 1e-12, sd, 1.0)
                        y_tr_s, y_te_s = y_all[tr] / sd, y_all[te] / sd
                        d = (z_te**2).sum(1)[:, None] - 2 * z_te @ z_tr.T + (z_tr**2).sum(1)[None, :]
                        top = np.argpartition(d, k - 1, axis=1)[:, :k]
                        with np.errstate(invalid="ignore"):
                            nbr = np.nanmean(y_tr_s[top], axis=1)
                        part = _accum_city_stats(y_te_s, nbr, w_all[te], city[te], city_to_idx, n_c)
                        for idx_a in range(6):
                            acc[idx_a] += part[idx_a]
                    stats[(arm_name, s)] = tuple(acc)
            r_pt = float(_eval_weighted_r(stats, ("real",), ones)[0])
            p_pt = float(_eval_weighted_r(stats, ("placebo",), ones)[0])
            r_bt = _eval_weighted_r(stats, ("real",), counts)
            p_bt = _eval_weighted_r(stats, ("placebo",), counts)
            cache[name] = {"r_pt": r_pt, "p_pt": p_pt, "r_bt": r_bt, "p_bt": p_bt}
            sum_rows.append({
                "subset": sub_name, "embedding": name,
                "n_real": int((~fake).sum()), "n_placebo": int(fake.sum()),
                "real": r_pt, "placebo": p_pt, "excess": r_pt - p_pt,
            })

        for a, b in pairs:
            for arm in ("real", "placebo", "excess"):
                if arm == "real":
                    pt = cache[a]["r_pt"] - cache[b]["r_pt"]
                    bt = cache[a]["r_bt"] - cache[b]["r_bt"]
                elif arm == "placebo":
                    pt = cache[a]["p_pt"] - cache[b]["p_pt"]
                    bt = cache[a]["p_bt"] - cache[b]["p_bt"]
                else:
                    pt = (cache[a]["r_pt"] - cache[a]["p_pt"]) - (cache[b]["r_pt"] - cache[b]["p_pt"])
                    bt = (cache[a]["r_bt"] - cache[a]["p_bt"]) - (cache[b]["r_bt"] - cache[b]["p_bt"])
                ok = bt[np.isfinite(bt)]
                ci_rows.append({
                    "subset": sub_name, "pair": f"{a} - {b}", "arm": arm,
                    "n_cities": n_c, "n_boot": n_boot, "diff": float(pt),
                    "ci_lo": float(np.quantile(ok, 0.025)) if len(ok) else np.nan,
                    "ci_hi": float(np.quantile(ok, 0.975)) if len(ok) else np.nan,
                    "p_boot": _boot_p(ok),
                })

    s_df = pd.DataFrame(sum_rows)
    c_df = pd.DataFrame(ci_rows)
    s_df.to_csv(out_dir / "exp2_no_sv_summary.csv", index=False)
    c_df.to_csv(out_dir / "exp2_no_sv_ci.csv", index=False)
    print("\n=== EXP 2: NO-STREETVIEW ROBUSTNESS (CROSS-CITY) ===")
    print(s_df.round(4).to_string(index=False))
    print("\n--- EXP 2 PAIRED CIs (z_causal[S+AE] - z_change[S+AE]) ---")
    print(c_df.loc[c_df["pair"].eq("z_causal[S+AE] - z_change[S+AE]")].round(4).to_string(index=False))


def run_exp3_conditional_T(
    embs: dict, main_df: pd.DataFrame, fold_of: dict[int, dict[str, int]],
    out_dir: Path, n_boot: int, seed: int, k: int = 10, min_pool: int = 20,
) -> None:
    """Exp 3: Intervention-conditioned retrieval on shared candidate pools (centre cells)."""
    tcols = [f"y:{o}" for o in OUTCOMES]
    units = main_df.loc[main_df["role"].eq("centre")].copy()
    cities = sorted(units.loc[~units["is_fake"], "city_key"].unique())
    city_to_idx = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    ones, counts = _make_counts(n_c, n_boot, seed)
    y_all = units[tcols].to_numpy(float)
    w_all = units["weight"].to_numpy(float)
    fake = units["is_fake"].to_numpy(bool)
    city = units["city_key"].to_numpy()
    is_trf = units["is_transfer_station"].to_numpy(int)
    is_new = units["is_new_line"].to_numpy(int)
    gain_d = units["gain_log_dist_nearest_m"].to_numpy(float)

    eval_names = [
        "alphaearth", "state+alphaearth",
        "z_change[S+AE+SV]", "z_causal[S+AE+SV]",
        "z_change[S+AE]", "z_causal[S+AE]",
    ]
    pairs = [
        ("z_causal[S+AE+SV]", "z_change[S+AE+SV]"),
        ("z_causal[S+AE+SV]", "state+alphaearth"),
        ("z_causal[S+AE]", "z_change[S+AE]"),
        ("z_causal[S+AE]", "state+alphaearth"),
    ]
    sum_rows, ci_rows = [], []

    for tol in (0.5, 0.25):
        tag = f"tol_{tol:.2f}"
        cache = {}
        for name in eval_names:
            spec = embs[name]
            stats = {}
            cov_real, cov_tot = 0, 0
            for s in (0, 1, 2):
                fold = units["city_key"].map(fold_of[s]).to_numpy(float)
                for arm_name, arm_mask in (("real", ~fake), ("placebo", fake)):
                    usable = arm_mask & np.isfinite(fold) & np.isfinite(y_all).any(axis=1) & (w_all > 0) & np.isfinite(gain_d)
                    acc = [np.zeros((len(OUTCOMES), n_c)) for _ in range(6)]
                    for f in np.unique(fold[usable]):
                        emb_frame = spec(s, int(f)) if callable(spec) else spec
                        x_raw = emb_frame.reindex(units.index).to_numpy(float)
                        has = np.isfinite(x_raw).any(axis=1)
                        tr = usable & has & (fold != f)
                        te = usable & has & (fold == f)
                        if tr.sum() < min_pool or te.sum() < 2:
                            continue
                        prep = Prep().fit(x_raw[tr])
                        z_tr, z_te = prep.transform(x_raw[tr]), prep.transform(x_raw[te])
                        sd = np.nanstd(y_all[tr], axis=0)
                        sd = np.where(sd > 1e-12, sd, 1.0)
                        y_tr_s, y_te_s = y_all[tr] / sd, y_all[te] / sd
                        # Build exact shared T-compatible pool per query
                        tr_trf, te_trf = is_trf[tr], is_trf[te]
                        tr_new, te_new = is_new[tr], is_new[te]
                        tr_gd, te_gd = gain_d[tr], gain_d[te]
                        d_all = (z_te**2).sum(1)[:, None] - 2 * z_te @ z_tr.T + (z_tr**2).sum(1)[None, :]
                        compat = ((te_trf[:, None] == tr_trf[None, :])
                                  & (te_new[:, None] == tr_new[None, :])
                                  & (np.abs(te_gd[:, None] - tr_gd[None, :]) <= tol))
                        ok_q = compat.sum(axis=1) >= min_pool
                        if arm_name == "real" and s == 0:
                            cov_real += int(ok_q.sum())
                            cov_tot += int(len(ok_q))
                        if not ok_q.any():
                            continue
                        d_masked = np.where(compat[ok_q], d_all[ok_q], np.inf)
                        top = np.argpartition(d_masked, k - 1, axis=1)[:, :k]
                        with np.errstate(invalid="ignore"):
                            nbr = np.nanmean(y_tr_s[top], axis=1)
                        part = _accum_city_stats(y_te_s[ok_q], nbr, w_all[te][ok_q], city[te][ok_q], city_to_idx, n_c)
                        for idx_a in range(6):
                            acc[idx_a] += part[idx_a]
                    stats[(arm_name, s)] = tuple(acc)
            r_pt = float(_eval_weighted_r(stats, ("real",), ones)[0])
            p_pt = float(_eval_weighted_r(stats, ("placebo",), ones)[0])
            r_bt = _eval_weighted_r(stats, ("real",), counts)
            p_bt = _eval_weighted_r(stats, ("placebo",), counts)
            cache[name] = {"r_pt": r_pt, "p_pt": p_pt, "r_bt": r_bt, "p_bt": p_bt}
            sum_rows.append({
                "condition": tag, "embedding": name,
                "query_coverage": cov_real / max(cov_tot, 1),
                "n_queries_real": cov_real,
                "real": r_pt, "placebo": p_pt, "excess": r_pt - p_pt,
            })

        for a, b in pairs:
            for arm in ("real", "placebo", "excess"):
                if arm == "real":
                    pt = cache[a]["r_pt"] - cache[b]["r_pt"]
                    bt = cache[a]["r_bt"] - cache[b]["r_bt"]
                elif arm == "placebo":
                    pt = cache[a]["p_pt"] - cache[b]["p_pt"]
                    bt = cache[a]["p_bt"] - cache[b]["p_bt"]
                else:
                    pt = (cache[a]["r_pt"] - cache[a]["p_pt"]) - (cache[b]["r_pt"] - cache[b]["p_pt"])
                    bt = (cache[a]["r_bt"] - cache[a]["p_bt"]) - (cache[b]["r_bt"] - cache[b]["p_bt"])
                ok = bt[np.isfinite(bt)]
                ci_rows.append({
                    "condition": tag, "pair": f"{a} - {b}", "arm": arm,
                    "n_cities": n_c, "n_boot": n_boot, "diff": float(pt),
                    "ci_lo": float(np.quantile(ok, 0.025)) if len(ok) else np.nan,
                    "ci_hi": float(np.quantile(ok, 0.975)) if len(ok) else np.nan,
                    "p_boot": _boot_p(ok),
                })

    s_df = pd.DataFrame(sum_rows)
    c_df = pd.DataFrame(ci_rows)
    s_df.to_csv(out_dir / "exp3_conditional_T_summary.csv", index=False)
    c_df.to_csv(out_dir / "exp3_conditional_T_ci.csv", index=False)
    print("\n=== EXP 3: INTERVENTION-CONDITIONED SHARED-POOL RETRIEVAL (CENTRE CELLS) ===")
    print(s_df.round(4).to_string(index=False))
    print("\n--- EXP 3 PAIRED CIs (z_causal - z_change) ---")
    print(c_df.loc[c_df["pair"].str.contains("z_change")].round(4).to_string(index=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="outputs/representation/cell_eval/mechanism_diagnostics")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = ROOT / "data/active/cell_inputs"
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    treat = pd.read_parquet(cells_dir / "treatment.parquet").reindex(cells.index)
    for col in ("is_transfer_station", "is_new_line", "gain_log_dist_nearest_m"):
        cells[col] = treat[col].to_numpy()
    cells["is_transfer_station"] = cells["is_transfer_station"].fillna(0)
    cells["is_new_line"] = cells["is_new_line"].fillna(0)

    folds_df = pd.read_csv(ROOT / "outputs/representation/cell_eval/multimodal_sat/folds.csv")
    fold_of = {int(s): dict(zip(g["city_key"], g["fold"], strict=True)) for s, g in folds_df.groupby("seed")}

    state = pd.read_parquet(cells_dir / "state.parquet").reindex(cells.index)
    ae_tbl = pd.read_parquet(cells_dir / "alphaearth.parquet").set_index("unit_id")
    ae_bands = [c for c in ae_tbl.columns if c.startswith("A") and c[1:].isdigit()]
    ae = ae_tbl[ae_bands].reindex(cells.index)

    def _loader(rel_path: str):
        tbl = pd.read_parquet(ROOT / rel_path)
        zcols = [c for c in tbl.columns if c.startswith("z")]
        by_sf = {(int(s), int(f)): g.set_index("unit_id")[zcols] for (s, f), g in tbl.groupby(["seed", "fold"])}
        return lambda s, f, m=by_sf: m[(s, f)]

    embs = {
        "alphaearth": ae,
        "state+alphaearth": pd.concat([state, ae], axis=1),
        "z_change[S+AE+SV]": _loader("outputs/representation/cell_model/change_ae_sv_e5/embeddings.parquet"),
        "z_causal[S+AE+SV]": _loader("outputs/representation/cell_model/state_ae_sv_e5/embeddings.parquet"),
        "z_change[S+AE]": _loader("outputs/representation/cell_model/change_ae_e5/embeddings.parquet"),
        "z_causal[S+AE]": _loader("outputs/representation/cell_model/state_ae_e5/embeddings.parquet"),
    }
    main_df = cells.loc[cells["sample"].eq("main")]

    run_exp1_decomposition(embs, main_df, fold_of, out_dir, args.resamples, args.seed)
    run_exp2_no_sv(embs, main_df, fold_of, out_dir, args.resamples, args.seed)
    run_exp3_conditional_T(embs, main_df, fold_of, out_dir, args.resamples, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
