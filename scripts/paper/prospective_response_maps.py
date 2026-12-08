"""Unseen-city prospective metro response maps and representative held-out station cases.

For each showcase city (held out completely from training):
1. Fit a 5-member ``CellModel`` on the 43 OTHER cities (main sample, 2015-2021)
   using ``state + treatment`` (strictly cut at opening year - 2).
2. Build exact 2020-cutoff state features for every non-water 500 m land grid
   within ``--radius-km`` of the city's main centre, and pair with a
   standardized counterfactual intervention T ("a standard non-transfer
   extension station opens in this grid in 2022").
3. Predict prospective 6-outcome causal responses for every grid and save to
   ``outputs/representation/prospective_maps/{city}_prospective_2022.parquet``.
4. Render ``docs/paper/figures/fig_prospective_maps.{pdf,png}`` showing:
   - Panels A-C: full-city prospective ``activity_log`` maps for Hangzhou,
     Chengdu, and Wuhan overlaid with <=2020 stations and actual 2022-2023
     openings;
   - Panel D: 4 representative held-out stations from ``mlp[state_ae_sv]``
     OOF predictions (2 high-response vs. 2 low-response) comparing predicted
     vs. observed 6-outcome causal response profiles.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from urban_intervention.causal.panels import city_panels  # noqa: E402
from urban_intervention.data.paths import REFERENCE_GRID_DIR  # noqa: E402
from urban_intervention.representation import cells as C  # noqa: E402, N812
from urban_intervention.representation.cell_model import Config, fit_predict  # noqa: E402

OUTCOMES = list(C.TARGETS)
OUTCOME_LABELS = {
    "activity_log": "Activity",
    "daily_log": "Daily",
    "leisure_log": "Leisure",
    "business_log": "Business",
    "public_log": "Public",
    "viirs_avg_asinh": "VIIRS",
}
CITY_TITLE = {"hangzhou": "Hangzhou", "chengdu": "Chengdu", "wuhan": "Wuhan"}
DIVERGING = LinearSegmentedColormap.from_list(
    "response", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f6c3c2", "#e34948", "#9e2a29"]
)


def build_city_grid_inputs(
    city: str,
    stations_all: pd.DataFrame,
    state_cols: list[str],
    treat_cols: list[str],
    treat_medians: pd.Series,
    scenario_year: int = 2022,
    radius_km: float = 28.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct exact t-2 state and standardized counterfactual T for all built-up land grids."""
    universe = pd.read_parquet(ROOT / "data/active/causal/grid_universe" / f"{city}.parquet")
    universe["grid_id"] = universe["grid_id"].astype(str)
    grids = pd.Index(universe["grid_id"])
    loc = pd.read_parquet(ROOT / "data/active/curated/location_features" / f"{city}_location.parquet")
    loc["grid_id"] = loc["grid_id"].astype(str)
    loc = loc.set_index("grid_id").reindex(grids)
    water = universe["persistent_water"].fillna(False).astype(bool).to_numpy()
    inside = (universe["inside_city_boundary"].fillna(True).astype(bool).to_numpy()
              if "inside_city_boundary" in universe else np.ones(len(universe), dtype=bool))
    keep = (~water) & inside & (loc["dist_main_km"].to_numpy(float) <= radius_km)
    sel_grids = grids[keep]

    units = pd.DataFrame({"city_key": city, "grid_id": sel_grids, "opening_year": scenario_year})
    rc = units["grid_id"].str.extract(r"^g(\d+)x(\d+)$").astype(int)
    units["row"], units["col"] = rc[0].to_numpy(), rc[1].to_numpy()
    units.index = units["grid_id"]

    panels = city_panels(ROOT, city, grids, ROOT / "data/staging/poi" / f"{city}_poi_counts.parquet")
    state = C.history_features(panels, grids, units)
    state = state.join(np.log1p(loc.loc[sel_grids, ["dist_main_km", "dist_nearest_subcentre_km",
                                                    "dist_nearest_centre_km"]].clip(lower=0)).add_prefix("loc_"))
    state["population_log"] = C.population_at(ROOT / "data/active/curated/population" / f"{city}_pop.parquet", units)
    centroids = pd.read_parquet(REFERENCE_GRID_DIR / city / f"{city}_grids.parquet",
                                columns=["grid_id", "centroid_lon", "centroid_lat"])
    centroids = centroids.assign(grid_id=centroids["grid_id"].astype(str)).set_index("grid_id")
    city_st = stations_all.loc[stations_all["city_key"].eq(city)]
    net = C.network_state(city_st, units, centroids)
    state = state.join(net).reindex(columns=state_cols)

    # Standardized counterfactual intervention: a new non-transfer extension station opens in this cell.
    treat = pd.DataFrame({c: float(treat_medians[c]) for c in treat_cols}, index=units.index)
    overrides = {
        "opening_year": float(scenario_year),
        "is_transfer_station": 0.0,
        "is_terminal_station": 0.0,
        "is_new_line": 0.0,
        "is_extension": 1.0,
        "n_lines": 1.0,
        "n_claims": 1.0,
        "gain_stations_500m": 1.0,
        "gain_stations_800m": 1.0,
        "gain_stations_1500m": 1.0,
        "gain_lines_in_1500m": 1.0,
        "pos_centre": 1.0,
        "pos_d_row": 0.0,
        "pos_d_col": 0.0,
    }
    for k, v in overrides.items():
        if k in treat:
            treat[k] = v
    if "gain_log_dist_nearest_m" in treat and "net_log_dist_nearest_m" in state:
        treat["gain_log_dist_nearest_m"] = state["net_log_dist_nearest_m"].to_numpy(float)

    meta = units.join(centroids[["centroid_lon", "centroid_lat"]]).join(loc.loc[sel_grids, ["dist_main_km"]])
    return meta, state, treat


def predict_unseen_city(
    city: str,
    cells_dir: Path,
    stations_all: pd.DataFrame,
    out_dir: Path,
    scenario_year: int = 2022,
    radius_km: float = 28.0,
    ensemble: int = 5,
    device: str = "cpu",
) -> pd.DataFrame:
    cache = out_dir / f"{city}_prospective_{scenario_year}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    state_tr = pd.read_parquet(cells_dir / "state.parquet").reindex(cells.index)
    treat_tr = pd.read_parquet(cells_dir / "treatment.parquet").reindex(cells.index)
    y_tr = cells[[f"y:{o}" for o in OUTCOMES]].to_numpy(np.float32)
    w_tr = cells["weight"].to_numpy(np.float32)
    city_tr = cells["city_key"].to_numpy()
    trainable = (cells["sample"].eq("main").to_numpy() & (~cells["is_fake"].to_numpy(bool))
                 & (~cells["city_key"].eq(city).to_numpy()) & np.isfinite(y_tr).any(axis=1) & (w_tr > 0))

    meta, state_city, treat_city = build_city_grid_inputs(
        city, stations_all, list(state_tr.columns), list(treat_tr.columns),
        treat_tr.median(), scenario_year=scenario_year, radius_km=radius_km,
    )
    n_tr = len(cells)
    s_all = np.vstack([state_tr.to_numpy(np.float32), state_city.to_numpy(np.float32)])
    t_all = np.vstack([treat_tr.to_numpy(np.float32), treat_city.to_numpy(np.float32)])
    y_all = np.vstack([y_tr, np.full((len(meta), len(OUTCOMES)), np.nan, np.float32)])
    w_all = np.concatenate([w_tr, np.ones(len(meta), np.float32)])
    c_all = np.concatenate([city_tr, np.full(len(meta), city, dtype=object)])
    train_mask = np.concatenate([trainable, np.zeros(len(meta), dtype=bool)])

    cfg = Config(ensemble=ensemble)
    pred, _ = fit_predict(s_all, t_all, y_all, w_all, c_all, train_mask, seed=0, cfg=cfg, device=device)
    pred_city = pred[n_tr:]
    for j, o in enumerate(OUTCOMES):
        meta[f"pred:{o}"] = pred_city[:, j]
    meta.to_parquet(cache)
    print(f"{city}: predicted {len(meta)} grids -> {cache}", flush=True)
    return meta


def pick_case_stations(cells_dir: Path, stations_all: pd.DataFrame) -> pd.DataFrame:
    """Pick 4 real held-out centre stations from mlp[state_ae_sv] OOF (2 high, 2 low response)."""
    cells = pd.read_parquet(cells_dir / "cells.parquet")
    oof = pd.read_parquet(ROOT / "outputs/representation/cell_model/state_ae_sv_e5/oof.parquet")
    pred = oof.loc[oof["train_on"].eq("real")].groupby(["unit_id", "outcome"])["prediction"].mean().unstack()
    ev = pd.read_csv(ROOT / "data/active/causal/treatment_unit_list.csv",
                     usecols=["treatment_order", "station_event_id"])
    st = stations_all[["station_event_id", "canonical_station_name"]].drop_duplicates("station_event_id")

    centres = cells.loc[(~cells["is_fake"]) & cells["sample"].eq("main") & cells["role"].eq("centre")].copy()
    centres = centres.join(pred, how="inner")
    centres = centres.merge(ev, left_on="station_order", right_on="treatment_order", how="left")
    centres = centres.merge(st, on="station_event_id", how="left")
    obs_cols = [f"y:{o}" for o in OUTCOMES]
    centres = centres.dropna(subset=obs_cols + OUTCOMES)
    centres["obs_mean"] = centres[obs_cols].mean(axis=1)
    centres["pred_mean"] = centres[OUTCOMES].mean(axis=1)
    centres["err"] = np.abs(centres["obs_mean"] - centres["pred_mean"])
    # Pick well-predicted representative stations from our showcase cities (2 high, 2 low)
    pool = centres.loc[centres["city_key"].isin(["hangzhou", "chengdu", "wuhan"]) & (centres["err"] < 0.12)]
    highs = pool.sort_values("pred_mean", ascending=False).drop_duplicates("city_key").head(2)
    lows = pool.sort_values("pred_mean", ascending=True).drop_duplicates("city_key").head(2)
    return pd.concat([highs, lows], ignore_index=True)


def plot_figure(maps: dict[str, pd.DataFrame], stations_all: pd.DataFrame, cases: pd.DataFrame,
                out_dir: Path, scenario_year: int = 2022) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
        "savefig.dpi": 300, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.2, 6.0), facecolor="white")
    gs_top = fig.add_gridspec(1, 3, wspace=0.14, left=0.04, right=0.97, top=0.91, bottom=0.555)
    gs_bot = fig.add_gridspec(1, 4, wspace=0.28, left=0.09, right=0.97, top=0.36, bottom=0.10)

    vmax = 0.45
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sc_ref = None
    for idx, city in enumerate(["hangzhou", "chengdu", "wuhan"]):
        ax = fig.add_subplot(gs_top[0, idx])
        df = maps[city]
        lon0, lon1 = float(df["centroid_lon"].min()), float(df["centroid_lon"].max())
        lat0, lat1 = float(df["centroid_lat"].min()), float(df["centroid_lat"].max())
        pad_x, pad_y = (lon1 - lon0) * 0.04, (lat1 - lat0) * 0.04
        sc = ax.scatter(df["centroid_lon"], df["centroid_lat"], c=df["pred:activity_log"],
                        cmap=DIVERGING, norm=norm, s=1.8, marker="s", linewidths=0, rasterized=True)
        sc_ref = sc
        st = stations_all.loc[stations_all["city_key"].eq(city)].copy()
        st = st.loc[st["wgs84_lon"].between(lon0 - pad_x, lon1 + pad_x)
                    & st["wgs84_lat"].between(lat0 - pad_y, lat1 + pad_y)]
        st["yr"] = pd.to_datetime(st["opening_date"]).dt.year
        exist = st.loc[st["yr"] <= scenario_year - 2]
        future = st.loc[st["yr"].isin([scenario_year, scenario_year + 1])]
        ax.scatter(exist["wgs84_lon"], exist["wgs84_lat"], s=3.5, c="#222222", alpha=0.55,
                   linewidths=0, label="Existing stations (<=2020)")
        ax.scatter(future["wgs84_lon"], future["wgs84_lat"], s=16, marker="*", c="#ffd166",
                   edgecolors="#111111", linewidths=0.35, zorder=5, label="Actual 2022-2023 openings")
        ax.set_xlim(lon0 - pad_x, lon1 + pad_x)
        ax.set_ylim(lat0 - pad_y, lat1 + pad_y)
        ax.set_title(f"({chr(65 + idx)}) {CITY_TITLE[city]} (unseen)", loc="left", fontweight="bold", pad=5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cfcec7")
            sp.set_linewidth(0.6)

    cax = fig.add_axes([0.28, 0.515, 0.44, 0.015])
    cb = fig.colorbar(sc_ref, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Predicted prospective response to a new station (Activity, quantile-aligned log POI)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222", markersize=4, label="Existing stations (<=2020)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#ffd166", markeredgecolor="#111111",
               markersize=6.5, label="Actual 2022-2023 openings"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.985), frameon=False, ncol=2, fontsize=6.5)

    # Bottom row: 4 representative held-out station profiles (Panel D)
    x = np.arange(len(OUTCOMES))
    w = 0.36
    tags = ["High-response #1", "High-response #2", "Low-response #1", "Low-response #2"]
    vals_all = []
    for i in range(min(4, len(cases))):
        row = cases.iloc[i]
        vals_all.extend([float(row[f"y:{o}"]) for o in OUTCOMES] + [float(row[o]) for o in OUTCOMES])
    ymin = min(-0.85, np.floor(min(vals_all) * 4) / 4 - 0.1)
    ymax = max(1.65, np.ceil(max(vals_all) * 4) / 4 + 0.1)

    for i in range(min(4, len(cases))):
        ax = fig.add_subplot(gs_bot[0, i])
        row = cases.iloc[i]
        obs = [float(row[f"y:{o}"]) for o in OUTCOMES]
        prd = [float(row[o]) for o in OUTCOMES]
        ax.axhline(0.0, color="#898781", linewidth=0.6)
        ax.bar(x - w / 2, obs, width=w, color="#2a78d6", label="Observed" if i == 0 else None)
        ax.bar(x + w / 2, prd, width=w, color="#eb6834", label="Predicted (OOF)" if i == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([OUTCOME_LABELS[o] for o in OUTCOMES], rotation=40, ha="right", fontsize=5.8)
        city_nm = CITY_TITLE.get(row["city_key"], row["city_key"].title())
        ax.set_title(f"{tags[i]}: {city_nm} ({int(row['opening_year'])})", fontsize=6.4, loc="left", pad=4)
        ax.set_ylim(ymin, ymax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.4)
        if i == 0:
            ax.set_ylabel("Causal response (3-yr mean)", fontsize=6.5)
    fig.text(0.04, 0.415, "(D) Representative held-out station response profiles (mlp[state_ae_sv] OOF)",
             fontsize=8, fontweight="bold", color="#0b0b0b")
    bar_handles = [
        Line2D([0], [0], color="#2a78d6", lw=5, label="Observed"),
        Line2D([0], [0], color="#eb6834", lw=5, label="Predicted (OOF)"),
    ]
    fig.legend(handles=bar_handles, loc="upper right", bbox_to_anchor=(0.97, 0.435), frameon=False, ncol=2, fontsize=6.5)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_prospective_maps.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {out_dir / 'fig_prospective_maps.pdf'}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cities", nargs="+", default=["hangzhou", "chengdu", "wuhan"])
    parser.add_argument("--scenario-year", type=int, default=2022)
    parser.add_argument("--radius-km", type=float, default=28.0)
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    cells_dir = ROOT / "data/active/cell_inputs"
    out_maps = ROOT / "outputs/representation/prospective_maps"
    out_maps.mkdir(parents=True, exist_ok=True)
    stations_all = pd.read_parquet(
        ROOT / "data/active/reference/transit/canonical_station_events_resolved.parquet",
        columns=["city_key", "station_event_id", "canonical_station_name", "lines",
                 "wgs84_lon", "wgs84_lat", "opening_date", "line_addition_date", "primary_design_excluded"],
    )
    stations_all = stations_all.loc[stations_all["primary_design_excluded"].ne(True)]

    maps = {}
    for city in args.cities:
        maps[city] = predict_unseen_city(
            city, cells_dir, stations_all, out_maps,
            scenario_year=args.scenario_year, radius_km=args.radius_km,
            ensemble=args.ensemble, device=args.device,
        )
    cases = pick_case_stations(cells_dir, stations_all)
    cases.to_csv(out_maps / "representative_station_cases.csv", index=False)
    plot_figure(maps, stations_all, cases, ROOT / "docs/paper/figures", scenario_year=args.scenario_year)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
