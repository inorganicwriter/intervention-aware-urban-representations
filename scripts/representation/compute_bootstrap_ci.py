"""Paired city-clustered bootstrap 95% CIs for point prediction, uplift, and retrieval.

Reproduces all paired bootstrap confidence intervals and two-sided bootstrap
p-values reported in the manuscript using the exact same metric definitions as
``urban_intervention.baselines.evaluate``.

Outputs:
    outputs/representation/cell_eval/station_spatial/city_bootstrap_ci.csv
    outputs/representation/cell_eval/multimodal_sat/retrieval_bootstrap_ci.csv

Usage::

    python scripts/representation/compute_bootstrap_ci.py --resamples 2000 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.baselines.evaluate import _city_gap, _top_uplift, _weighted_corr  # noqa: E402
from urban_intervention.baselines.models import Prep  # noqa: E402
from urban_intervention.representation.cells import TARGETS  # noqa: E402

OUTCOMES = list(TARGETS)


def _boot_p(diffs: np.ndarray) -> float:
    """Two-sided paired bootstrap p-value; NaN when both arms are identical."""
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0 or np.allclose(diffs, 0.0, atol=1e-12):
        return float("nan")
    return float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))


def _summarize_boot(point: float, diffs: np.ndarray) -> dict[str, float]:
    ok = diffs[np.isfinite(diffs)]
    if len(ok) == 0:
        return {"diff": point, "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan}
    return {
        "diff": float(point),
        "ci_lo": float(np.quantile(ok, 0.025)),
        "ci_hi": float(np.quantile(ok, 0.975)),
        "p_boot": _boot_p(ok),
    }


def _load_oof(path: Path, model_filter: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if model_filter is not None and "baseline" in df.columns:
        df = df.loc[df["baseline"].eq(model_filter)].copy()
    if "task" in df.columns and "outcome" not in df.columns:
        df = df.rename(columns={"task": "outcome"})
    return df[["seed", "train_on", "outcome", "unit_id", "prediction"]]


def _precompute_city_stats(
    oof: pd.DataFrame, cells: pd.DataFrame, sample: str, cities: list[str],
    q: float = 0.2, min_city: int = 10,
) -> dict:
    """Precompute per-(outcome, seed, train_on, city) arrays for fast exact city bootstrap."""
    sub_cells = cells.loc[cells["sample"].eq(sample)]
    city_to_idx = {c: i for i, c in enumerate(cities)}
    n_c = len(cities)
    seeds = sorted(oof["seed"].unique())
    arms = sorted(oof["train_on"].unique())

    # For pearson: per-city sums (sw, sy, sp, syy, spp, syp)
    # For uplift_centre: per-city (gap, weight) on centre cells
    # For uplift_free: per-city (real_gap, real_w, fake_gap, fake_w)
    stats = {}
    for arm in arms:
        arm_df = oof.loc[oof["train_on"].eq(arm)]
        for out in OUTCOMES:
            o_df = arm_df.loc[arm_df["outcome"].eq(out)]
            if o_df.empty:
                continue
            y_col, ch_col = f"y:{out}", f"change:{out}"
            meta = sub_cells[["city_key", "is_fake", "role", "weight", y_col, ch_col]].rename(
                columns={y_col: "target", ch_col: "change"}
            )
            merged = o_df.merge(meta, left_on="unit_id", right_index=True, how="inner")
            for seed in seeds:
                part = merged.loc[merged["seed"].eq(seed)]
                if part.empty:
                    continue
                # Pearson sufficient statistics per city
                own = part.loc[part["is_fake"].eq(arm == "placebo")].dropna(subset=["target", "prediction"])
                sw = np.zeros(n_c)
                sy = np.zeros(n_c)
                sp = np.zeros(n_c)
                syy = np.zeros(n_c)
                spp = np.zeros(n_c)
                syp = np.zeros(n_c)
                uc_val = np.full(n_c, np.nan)
                uc_w = np.zeros(n_c)
                for c, g in own.groupby("city_key"):
                    ci = city_to_idx.get(c)
                    if ci is None:
                        continue
                    w = g["weight"].to_numpy(float)
                    y = g["target"].to_numpy(float)
                    p = g["prediction"].to_numpy(float)
                    sw[ci] = w.sum()
                    sy[ci] = (w * y).sum()
                    sp[ci] = (w * p).sum()
                    syy[ci] = (w * y * y).sum()
                    spp[ci] = (w * p * p).sum()
                    syp[ci] = (w * y * p).sum()
                    ctr = g.loc[g["role"].eq("centre")]
                    if len(ctr) >= max(3, min_city // 2) and ctr["prediction"].std() > 1e-12:
                        k = max(1, round(q * len(ctr)))
                        top = ctr["prediction"].rank(method="first", ascending=False) <= k
                        uc_val[ci] = float(ctr.loc[top, "target"].mean() - ctr["target"].mean())
                        uc_w[ci] = float(len(ctr))

                # uplift_free: per-(city, role) gaps aggregated to per-city numerator/weight
                uf_r_num = np.zeros(n_c)
                uf_r_den = np.zeros(n_c)
                uf_f_num = np.zeros(n_c)
                uf_f_den = np.zeros(n_c)
                for is_fk, num_arr, den_arr in ((False, uf_r_num, uf_r_den), (True, uf_f_num, uf_f_den)):
                    sub_fk = part.loc[part["is_fake"].eq(is_fk)]
                    for (c, _role), g in sub_fk.groupby(["city_key", "role"]):
                        ci = city_to_idx.get(c)
                        if ci is None:
                            continue
                        g = g.dropna(subset=["change", "prediction"])
                        if len(g) < min_city or g["prediction"].std() <= 1e-12:
                            continue
                        k = max(1, round(q * len(g)))
                        top = g["prediction"].rank(method="first", ascending=False) <= k
                        gap = float(g.loc[top, "change"].mean() - g.loc[~top, "change"].mean())
                        num_arr[ci] += gap * len(g)
                        den_arr[ci] += float(len(g))

                stats[(arm, out, seed)] = {
                    "sw": sw, "sy": sy, "sp": sp, "syy": syy, "spp": spp, "syp": syp,
                    "uc_num": np.where(np.isfinite(uc_val), uc_val * uc_w, 0.0),
                    "uc_den": uc_w,
                    "uf_r_num": uf_r_num, "uf_r_den": uf_r_den,
                    "uf_f_num": uf_f_num, "uf_f_den": uf_f_den,
                }
    return stats


def _eval_metric_from_counts(stats: dict, arm: str, counts: np.ndarray) -> dict[str, float]:
    """Evaluate 6-outcome mean pearson, uplift_centre, uplift_free for city multiplicities ``counts``."""
    # counts shape: (B, n_cities) or (1, n_cities)
    pearsons, ucs, ufs = [], [], []
    seeds = sorted({k[2] for k in stats if k[0] == arm})
    if not seeds:
        B = counts.shape[0]
        return {m: np.full(B, np.nan) for m in ("pearson", "uplift_centre", "uplift_free")}
    for out in OUTCOMES:
        p_s, uc_s, uf_s = [], [], []
        for seed in seeds:
            st = stats.get((arm, out, seed))
            if st is None:
                continue
            sw = counts @ st["sw"]
            sy = counts @ st["sy"]
            sp = counts @ st["sp"]
            syy = counts @ st["syy"]
            spp = counts @ st["spp"]
            syp = counts @ st["syp"]
            with np.errstate(divide="ignore", invalid="ignore"):
                my = sy / sw
                mp = sp / sw
                vy = syy / sw - my * my
                vp = spp / sw - mp * mp
                cov = syp / sw - my * mp
                r = np.where((sw > 0) & (vy > 1e-18) & (vp > 1e-18), cov / np.sqrt(vy * vp), np.nan)
                uc_den = counts @ st["uc_den"]
                uc = np.where(uc_den > 0, (counts @ st["uc_num"]) / uc_den, np.nan)
                r_den = counts @ st["uf_r_den"]
                f_den = counts @ st["uf_f_den"]
                uf = np.where((r_den > 0) & (f_den > 0),
                              (counts @ st["uf_r_num"]) / r_den - (counts @ st["uf_f_num"]) / f_den, np.nan)
            p_s.append(r)
            uc_s.append(uc)
            uf_s.append(uf)
        if p_s:
            pearsons.append(np.nanmean(p_s, axis=0))
            ucs.append(np.nanmean(uc_s, axis=0))
            ufs.append(np.nanmean(uf_s, axis=0))
    return {
        "pearson": np.nanmean(pearsons, axis=0),
        "uplift_centre": np.nanmean(ucs, axis=0),
        "uplift_free": np.nanmean(ufs, axis=0),
    }


def compute_point_bootstrap(cells: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Compute paired city-clustered bootstrap 95% CIs for point prediction & uplifts."""
    models = {
        "lgb_sv": _load_oof(ROOT / "outputs/representation/cell_eval/streetview/oof.parquet",
                            "lightgbm[state+treatment+alphaearth+streetview]"),
        "mlp_ae": _load_oof(ROOT / "outputs/representation/cell_model/state_ae_e5/oof.parquet"),
        "mlp_sv": _load_oof(ROOT / "outputs/representation/cell_model/state_ae_sv_e5/oof.parquet"),
        "mlp_shuf": _load_oof(ROOT / "outputs/representation/cell_model/state_ae_sv_shuf_e5/oof.parquet"),
        "mlp_sat": _load_oof(ROOT / "outputs/representation/cell_model/state_ae_sv_sat_e5/oof.parquet"),
        "spatial_base": _load_oof(ROOT / "outputs/representation/station_spatial/spatial_base/oof.parquet"),
        "spatial_metric": _load_oof(ROOT / "outputs/representation/station_spatial/spatial_metric/oof.parquet"),
    }
    pairs = [
        ("mlp_sv", "lgb_sv", True),
        ("mlp_sv", "mlp_ae", True),
        ("mlp_sv", "mlp_shuf", True),
        ("mlp_sat", "mlp_sv", False),      # mlp_sat has no placebo arm -> raw real only
        ("mlp_sat", "lgb_sv", False),      # mlp_sat has no placebo arm -> raw real only
        ("spatial_base", "mlp_sv", True),
        ("spatial_base", "lgb_sv", True),
        ("spatial_metric", "spatial_base", True),
    ]
    rows = []
    for sample in ("main", "extrapolation"):
        cities = sorted(cells.loc[cells["sample"].eq(sample) & (~cells["is_fake"]), "city_key"].unique())
        n_c = len(cities)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_c, size=(n_boot, n_c))
        counts = np.zeros((n_boot, n_c), dtype=float)
        for b in range(n_boot):
            counts[b] = np.bincount(draws[b], minlength=n_c)
        ones = np.ones((1, n_c), dtype=float)

        cache = {}
        for name, oof in models.items():
            st = _precompute_city_stats(oof, cells, sample, cities)
            cache[name] = {
                "real_pt": _eval_metric_from_counts(st, "real", ones),
                "real_bt": _eval_metric_from_counts(st, "real", counts),
                "plac_pt": _eval_metric_from_counts(st, "placebo", ones),
                "plac_bt": _eval_metric_from_counts(st, "placebo", counts),
            }

        for a, b, has_both_placebo in pairs:
            arms_to_run = ("real", "placebo", "excess") if has_both_placebo else ("real",)
            for metric in ("pearson", "uplift_centre", "uplift_free"):
                for arm in arms_to_run:
                    if arm == "real":
                        pt = float(cache[a]["real_pt"][metric][0] - cache[b]["real_pt"][metric][0])
                        df_bt = cache[a]["real_bt"][metric] - cache[b]["real_bt"][metric]
                    elif arm == "placebo":
                        pt = float(cache[a]["plac_pt"][metric][0] - cache[b]["plac_pt"][metric][0])
                        df_bt = cache[a]["plac_bt"][metric] - cache[b]["plac_bt"][metric]
                    else:
                        pt = float((cache[a]["real_pt"][metric][0] - cache[a]["plac_pt"][metric][0])
                                   - (cache[b]["real_pt"][metric][0] - cache[b]["plac_pt"][metric][0]))
                        df_bt = ((cache[a]["real_bt"][metric] - cache[a]["plac_bt"][metric])
                                 - (cache[b]["real_bt"][metric] - cache[b]["plac_bt"][metric]))
                    res = _summarize_boot(pt, df_bt)
                    rows.append({
                        "sample": sample, "pair": f"{a} - {b}", "metric": metric, "arm": arm,
                        "n_cities": n_c, "n_boot": n_boot, **res,
                    })
    return pd.DataFrame(rows)


def _retrieval_city_stats(
    emb_spec, units: pd.DataFrame, target_cols: list[str], fold_of: dict[int, dict[str, int]],
    cities: list[str], seeds=(0, 1, 2), k: int = 10, exclude_m: float = 2000.0, cell_m: float = 500.0,
) -> dict:
    """Precompute per-(mode, arm, seed, outcome, city) weighted correlation sufficient stats."""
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
            usable = arm_mask & np.isfinite(fold)
            for mode in ("cross_city", "same_city"):
                sw = np.zeros((n_out, n_c))
                sy = np.zeros((n_out, n_c))
                sp = np.zeros((n_out, n_c))
                syy = np.zeros((n_out, n_c))
                spp = np.zeros((n_out, n_c))
                syp = np.zeros((n_out, n_c))
                for f in np.unique(fold[usable]):
                    tr = usable & (fold != f)
                    te = usable & (fold == f)
                    if tr.sum() < k or not te.any():
                        continue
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


def _eval_retrieval_from_counts(stats: dict, mode: str, arm: str, counts: np.ndarray, seeds=(0, 1, 2)):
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


def compute_retrieval_bootstrap(cells: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    cells_dir = ROOT / "data/active/cell_inputs"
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
        "z_mlp_ae": _loader(ROOT / "outputs/representation/cell_model/state_ae_e5/embeddings.parquet"),
        "z_mlp_sv": _loader(ROOT / "outputs/representation/cell_model/state_ae_sv_e5/embeddings.parquet"),
        "z_mlp_sat": _loader(ROOT / "outputs/representation/cell_model/state_ae_sv_sat_e5/embeddings.parquet"),
    }
    pairs = [
        ("z_mlp_sv", "alphaearth"),
        ("z_mlp_sv", "state+alphaearth"),
        ("z_mlp_sv", "z_mlp_ae"),
        ("z_mlp_sat", "z_mlp_sv"),
        ("z_mlp_sat", "state+alphaearth"),
    ]
    main = cells.loc[cells["sample"].eq("main")]
    target_cols = [f"y:{o}" for o in OUTCOMES]
    cities = sorted(main.loc[~main["is_fake"], "city_key"].unique())
    n_c = len(cities)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    counts = np.zeros((n_boot, n_c), dtype=float)
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=n_c)
    ones = np.ones((1, n_c), dtype=float)

    cache = {}
    for name, spec in embs.items():
        st = _retrieval_city_stats(spec, main, target_cols, fold_of, cities)
        cache[name] = {}
        for mode in ("cross_city", "same_city"):
            cache[name][mode] = {
                "real_pt": _eval_retrieval_from_counts(st, mode, "real", ones)[0],
                "real_bt": _eval_retrieval_from_counts(st, mode, "real", counts),
                "plac_pt": _eval_retrieval_from_counts(st, mode, "placebo", ones)[0],
                "plac_bt": _eval_retrieval_from_counts(st, mode, "placebo", counts),
            }

    rows = []
    for a, b in pairs:
        for mode in ("cross_city", "same_city"):
            for arm in ("real", "placebo", "excess"):
                if arm == "real":
                    pt = float(cache[a][mode]["real_pt"] - cache[b][mode]["real_pt"])
                    bt = cache[a][mode]["real_bt"] - cache[b][mode]["real_bt"]
                elif arm == "placebo":
                    pt = float(cache[a][mode]["plac_pt"] - cache[b][mode]["plac_pt"])
                    bt = cache[a][mode]["plac_bt"] - cache[b][mode]["plac_bt"]
                else:
                    pt = float((cache[a][mode]["real_pt"] - cache[a][mode]["plac_pt"])
                               - (cache[b][mode]["real_pt"] - cache[b][mode]["plac_pt"]))
                    bt = ((cache[a][mode]["real_bt"] - cache[a][mode]["plac_bt"])
                          - (cache[b][mode]["real_bt"] - cache[b][mode]["plac_bt"]))
                res = _summarize_boot(pt, bt)
                rows.append({
                    "subset": "all", "pair": f"{a} - {b}", "mode": mode, "arm": arm,
                    "n_cities": n_c, "n_boot": n_boot, **res,
                })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cells = pd.read_parquet(ROOT / "data/active/cell_inputs/cells.parquet")
    pt_df = compute_point_bootstrap(cells, args.resamples, args.seed)
    pt_out = ROOT / "outputs/representation/cell_eval/station_spatial/city_bootstrap_ci.csv"
    pt_df.to_csv(pt_out, index=False)
    print(f"wrote {pt_out} ({len(pt_df)} rows)")
    print(pt_df.loc[pt_df["metric"].isin(["pearson", "uplift_centre", "uplift_free"])
                    & pt_df["arm"].isin(["real", "excess"])].to_string(index=False))

    ret_df = compute_retrieval_bootstrap(cells, args.resamples, args.seed)
    ret_out = ROOT / "outputs/representation/cell_eval/multimodal_sat/retrieval_bootstrap_ci.csv"
    ret_df.to_csv(ret_out, index=False)
    print(f"\nwrote {ret_out} ({len(ret_df)} rows)")
    print(ret_df.loc[ret_df["arm"].isin(["real", "excess"])].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
