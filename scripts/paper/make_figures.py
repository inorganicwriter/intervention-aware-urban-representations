"""Figures for the CEUS manuscript (style and layout after AlphaEarth Foundations).

Visual language shared by every figure:

* rounded "cards" group the panels of one evaluation or one idea;
* methods are separated by colour and transfer modes by texture (dots, cross
  hatch, solid), so identity never rests on colour alone;
* the dashed black line is always the placebo-opening floor, the counterpart of
  "random chance" in a classification benchmark;
* response maps use a blue-grey-red diverging ramp centred on zero, with the
  station cell marked by a white cross and the reference map by a star.

Each figure reads its numbers from one ``data_*`` function. Functions that do not
yet have production results return clearly marked placeholder values, and every
panel built on them carries a red "placeholder data" tag. Replace the data
function, rerun, and the tag disappears.

Usage::

    python scripts/paper/make_figures.py            # all figures
    python scripts/paper/make_figures.py fig3 fig5  # selected figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "paper" / "figures"

# ---------------------------------------------------------------- style tokens

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
CARD_FACE, CARD_EDGE = "#ffffff", "#cfcec7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
FLOOR = "#0b0b0b"
PLACEHOLDER_RED = "#d03b3b"
DIVERGING = LinearSegmentedColormap.from_list(
    "response", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f6c3c2", "#e34948", "#9e2a29"]
)
METHODS = ["B0 trend", "B1 appearance", "B2 ridge", "B3 first-gen", "Ours"]
METHOD_COLOR = {"B0 trend": ORANGE, "B1 appearance": AQUA, "B2 ridge": YELLOW,
                "B3 first-gen": MAGENTA, "Ours": BLUE}
MODES = [("kNN-1", "...."), ("kNN-5", "xxxx"), ("Linear probe", "")]
FULL_WIDTH = 7.2  # inches, Elsevier full text width


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "legend.frameon": True,
        "legend.edgecolor": AXIS,
        "legend.framealpha": 1.0,
        "legend.fontsize": 6.5,
        "hatch.color": "white",
        "hatch.linewidth": 0.6,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


# ---------------------------------------------------------------- helpers


def card(fig, x, y, w, h, title=None, subtitle=None):
    """Rounded card in figure coordinates with a title in its top-left corner."""
    aspect = fig.get_figwidth() / fig.get_figheight()
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018",
                           mutation_aspect=aspect, transform=fig.transFigure,
                           facecolor=CARD_FACE, edgecolor=CARD_EDGE, linewidth=0.9, zorder=-5)
    fig.patches.append(patch)
    if title:
        fig.text(x + 0.014, y + h - 0.012 * aspect, title, ha="left", va="top",
                 fontsize=10, color=INK, weight="bold")
    if subtitle:
        fig.text(x + w - 0.014, y + h - 0.012 * aspect, subtitle, ha="right", va="top",
                 fontsize=7, color=MUTED)


def panel_label(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, weight="bold", color=INK,
            ha="left", va="bottom")


def placeholder_tag(ax, text="placeholder data"):
    ax.text(1.0, 1.01, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, style="italic", color=PLACEHOLDER_RED)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf/.png")


def dumbbell(ax, labels, left, right, left_label, right_label, left_color=MUTED,
             right_color=BLUE, xlabel="", value_fmt="{:.2f}"):
    """Horizontal dumbbell: two values per row, connected by a hairline."""
    y = np.arange(len(labels))[::-1]
    for yi, a, b in zip(y, left, right, strict=True):
        ax.plot([a, b], [yi, yi], color=AXIS, lw=1.2, zorder=1, solid_capstyle="round")
    ax.scatter(left, y, s=26, color=left_color, zorder=3, edgecolor="white", linewidth=0.8,
               label=left_label)
    ax.scatter(right, y, s=26, color=right_color, zorder=3, edgecolor="white", linewidth=0.8,
               label=right_label)
    for yi, b in zip(y, right, strict=True):
        ax.text(b, yi + 0.28, value_fmt.format(b), ha="center", va="bottom", fontsize=5.8, color=INK2)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)


def top_legend(ax, ncol=2, **kwargs):
    """Legend placed above the axes so it never covers data."""
    return ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=ncol, fontsize=5.8,
                     frameon=False, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0, **kwargs)


def spread_labels(values, min_gap):
    """Nudge sorted label positions apart by at least ``min_gap`` (simple 1-D repel)."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for k in range(1, len(placed)):
        placed[k] = max(placed[k], placed[k - 1] + min_gap)
    out = np.empty_like(placed)
    out[order] = placed
    return out


def response_map(ax, values, title=None, star=False, tag=None, vmax=0.4):
    """3x3 response map with a white cross on the station cell."""
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    ax.imshow(values, cmap=DIVERGING, norm=norm, interpolation="nearest")
    for k in range(4):
        ax.axhline(k - 0.5, color="white", lw=1.2)
        ax.axvline(k - 0.5, color="white", lw=1.2)
    ax.plot([1], [1], marker="+", color="white", markersize=11, mew=1.6)
    ax.set_xticks([]), ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    if title:
        ax.set_title(title, fontsize=6.8, color=INK, pad=2)
    if star:
        ax.plot([0.88], [0.86], transform=ax.transAxes, marker="*", markersize=8, color="white",
                mec=INK, mew=0.3, clip_on=False)
    if tag:
        ax.text(0.95, 0.06, tag, transform=ax.transAxes, ha="right", va="bottom", color="white",
                fontsize=7, weight="bold")
    return norm


def scale_bar(ax, label="1.5 km"):
    ax.annotate("", xy=(1.06, 0.0), xytext=(1.06, 1.0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="|-|", color=MUTED, lw=0.6, mutation_scale=2))
    ax.text(1.1, 0.5, label, transform=ax.transAxes, rotation=90, va="center", ha="left",
            fontsize=6, color=MUTED)


# ---------------------------------------------------------------- data access
# Replace the placeholder branches with production outputs when they exist.


def data_stations() -> pd.DataFrame:
    """Real station coordinates (treatment list)."""
    return pd.read_parquet(ROOT / "data/active/causal/treatment_unit_list.parquet",
                           columns=["treatment_order", "city_key", "wgs84_lon", "wgs84_lat", "opening_month"])


def data_headline() -> tuple[pd.DataFrame, bool]:
    """Per outcome: real held-out cross-city Pearson r of Ours, Ridge[S+T], and placebo floor."""
    order = [
        ("activity_log", "Activity"),
        ("daily_log", "Daily consumption"),
        ("leisure_log", "Leisure & tourism"),
        ("business_log", "Business & finance"),
        ("public_log", "Public services"),
        ("viirs_avg_asinh", "Nighttime lights"),
    ]
    sv = pd.read_csv(ROOT / "outputs/representation/cell_eval/streetview/summary.csv")
    st = pd.read_csv(ROOT / "outputs/representation/cell_eval/station_model/summary.csv")
    ours = sv[(sv["sample"] == "main") & (sv["metric"] == "pearson") & (sv["baseline"] == "model[S+T+AE+SV]")].set_index("task")
    base = st[(st["sample"] == "main") & (st["metric"] == "pearson") & (st["baseline"] == "ridge[state+treatment]")].set_index("task")
    rows = []
    for key, label in order:
        rows.append({
            "outcome": label,
            "ours": float(ours.loc[key, "real_mean"]),
            "best_baseline": float(base.loc[key, "real_mean"]),
            "floor": float(ours.loc[key, "placebo_mean"]),
        })
    return pd.DataFrame(rows), False


def data_detail_benchmarks() -> dict:
    """Real 44-city verified benchmarks for Fig. 3 (point prediction, uplift, retrieval, 3x3 case)."""
    sv = pd.read_csv(ROOT / "outputs/representation/cell_eval/streetview/summary.csv")
    sat = pd.read_csv(ROOT / "outputs/representation/cell_eval/multimodal_sat/summary.csv")
    st = pd.read_csv(ROOT / "outputs/representation/cell_eval/station_model/summary.csv")
    sp = pd.read_csv(ROOT / "outputs/representation/cell_eval/station_spatial/summary.csv")
    ret = pd.read_csv(ROOT / "outputs/representation/cell_eval/multimodal_sat/retrieval.csv")

    def _agg(df, baseline, sample, metric):
        sub = df[(df["baseline"] == baseline) & (df["sample"] == sample) & (df["metric"] == metric)]
        return float(sub["real_mean"].mean()), float(sub["placebo_mean"].mean()), float(sub["excess_over_placebo"].mean())

    # Point prediction & uplift comparison
    models_spec = [
        ("kNN\n[S]", st, "knn[state]", MUTED),
        ("Ridge\n[S+T]", st, "ridge[state+treatment]", YELLOW),
        ("X-Learner\n[S+T]", st, "x_learner[state+treatment]", AQUA),
        ("LightGBM\n[S+T+AE+SV]", sv, "lightgbm[state+treatment+alphaearth+streetview]", ORANGE),
        ("MLP\n[S+T+AE]", sv, "model[S+T+AE]", "#6fa8e8"),
        ("Ours\n[+SV]", sv, "model[S+T+AE+SV]", BLUE),
        ("Ours\n[+SV+Sat]", sat, "mlp[state_ae_sv_sat]", "#154c94"),
        ("Station\n[3x3]", sp, "station[spatial_base]", MAGENTA),
    ]
    bench = []
    # Shared placebo floor for mlp_sat (inherits state+ae placebo arm)
    mlp_main_pl = _agg(sv, "model[S+T+AE+SV]", "main", "pearson")[1]
    mlp_ext_pl = _agg(sv, "model[S+T+AE+SV]", "extrapolation", "pearson")[1]
    mlp_up_pl = _agg(sv, "model[S+T+AE+SV]", "main", "uplift_centre")[1]
    mlp_fr_pl = _agg(sv, "model[S+T+AE+SV]", "main", "uplift_free")[1]
    for label, df, bname, color in models_spec:
        mr, mp, me = _agg(df, bname, "main", "pearson")
        er, ep, ee = _agg(df, bname, "extrapolation", "pearson")
        ur, up, ue = _agg(df, bname, "main", "uplift_centre")
        fr, fp, fe = _agg(df, bname, "main", "uplift_free")
        if np.isnan(mp):
            mp, me = mlp_main_pl, mr - mlp_main_pl
            ep, ee = mlp_ext_pl, er - mlp_ext_pl
            up, ue = mlp_up_pl, ur - mlp_up_pl
            fp, fe = mlp_fr_pl, fr - mlp_fr_pl
        bench.append({
            "label": label, "color": color,
            "main_real": mr, "main_placebo": mp, "main_excess": me,
            "extrap_real": er, "extrap_placebo": ep, "extrap_excess": ee,
            "uplift_c_real": ur, "uplift_c_excess": ue,
            "uplift_f_real": fr, "uplift_f_excess": fe,
        })

    # Cross-city & same-city retrieval (strict folds.csv)
    ret_all = ret[ret["subset"] == "all"].pivot_table(
        index="embedding", columns=["metric", "train_on"], values="value", aggfunc="mean"
    )
    ret_order = [
        ("alphaearth", "AlphaEarth\n(frozen)", MUTED),
        ("state", "State\n(raw)", YELLOW),
        ("state+alphaearth", "State +\nAlphaEarth", ORANGE),
        ("z_mlp[state_ae]", "z_MLP\n[S+AE]", "#6fa8e8"),
        ("z_mlp[state_ae_sv]", "z_MLP\n[S+AE+SV]", BLUE),
        ("z_mlp[state_ae_sv_sat]", "z_MLP\n[+Sat]", "#154c94"),
    ]
    ret_rows = []
    for key, label, color in ret_order:
        ret_rows.append({
            "label": label, "color": color,
            "cc_real": float(ret_all.loc[key, ("retrieval_r_cross_city", "real")]),
            "cc_placebo": float(ret_all.loc[key, ("retrieval_r_cross_city", "placebo")]),
            "sc_real": float(ret_all.loc[key, ("retrieval_r_same_city", "real")]),
            "sc_placebo": float(ret_all.loc[key, ("retrieval_r_same_city", "placebo")]),
        })

    # Real 3x3 held-out station map from state_ae_sv_e5 OOF (Wuhan high-response case)
    cells = pd.read_parquet(ROOT / "data/active/cell_inputs/cells.parquet")
    oof = pd.read_parquet(ROOT / "outputs/representation/cell_model/state_ae_sv_e5/oof.parquet")
    pred_act = oof[(oof["train_on"] == "real") & (oof["outcome"] == "activity_log")].groupby("unit_id")["prediction"].mean()
    sub = cells[(~cells["is_fake"]) & (cells["sample"] == "main") & (cells["station_key"] == "wuhan:1736")].copy()
    sub["pred"] = pred_act.reindex(sub.index)
    obs_grid = np.full((3, 3), np.nan)
    pred_grid = np.full((3, 3), np.nan)
    for _, r in sub.iterrows():
        rr, cc = int(r["d_row"]) + 1, int(r["d_col"]) + 1
        if 0 <= rr < 3 and 0 <= cc < 3:
            obs_grid[rr, cc] = float(r["y:activity_log"])
            pred_grid[rr, cc] = float(r["pred"])

    return {"bench": pd.DataFrame(bench), "retrieval": pd.DataFrame(ret_rows),
            "obs_3x3": obs_grid, "pred_3x3": pred_grid, "case_title": "Wuhan held-out station (2017)"}


def data_poi_audit() -> dict:
    """Real audit values (manuscript Table 1 and Section 3.2)."""
    years = list(range(2012, 2025))
    totals = [5.67, 5.70, 6.90, 17.65, 19.18, 23.44, 32.28, 30.60, 32.31, 34.32, 35.26, 34.47, 37.95]
    shanghai = pd.DataFrame({
        "year": [2012, 2013, 2014, 2015, 2016, 2017, 2018],
        "Metro & exits": [1031, 1106, 1566, 1433, 1433, 1684, 897],
        "Bus stops": [0, 0, 0, 16433, 16214, 15844, 17257],
        "Parking": [11605, 12910, 21481, 33512, 33421, 43107, 56080],
    })
    density = pd.DataFrame({  # median log change of harmonized counts by 2013 density quintile
        "quintile": [1, 2, 3, 4, 5],
        "2014→2015": [0.134, 0.233, 0.154, 0.121, 0.552],
        "2017→2018": [0.559, 0.460, 0.501, 0.139, 0.077],
        "2015→2016": [0.000, -0.001, -0.001, -0.002, -0.011],
    })
    station = pd.DataFrame({  # treated minus donor change in records, openings 2019-2023
        "k": [-1, 0, 1],
        "Transport": [2.20, 0.90, 0.43],
        "Food": [-0.92, -0.38, 2.53],
        "Retail": [-6.27, -2.45, -2.42],
    })
    return {"years": years, "totals": totals, "shanghai": shanghai, "density": density,
            "station": station}


def data_first_generation() -> pd.DataFrame:
    """Real diagnostics of the first-generation labels (manuscript Table 2)."""
    return pd.DataFrame({
        "outcome": ["POI count", "Commercial share", "Category entropy", "Transport POI", "Nighttime lights"],
        "corr_pre": [-0.490, -0.759, -0.734, -0.401, -0.368],
        "r_response": [0.309, 0.229, 0.322, 0.210, 0.262],
        "r_pseudo": [0.074, 0.820, 0.576, 0.538, 0.187],
        "r2_matched": [0.082, 0.095, 0.128, 0.025, 0.021],
        "r2_synthetic": [0.072, 0.393, 0.159, 0.512, 0.089],
        "agree_one": [0.75, 0.62, 0.64, 0.60, 0.58],
        "agree_many": [0.94, 0.89, 0.90, 0.88, 0.85],
    })


PILOT = ROOT / "outputs/matched_label_pilot/20261127_500m"
V2_NAMES = {"activity_log": "Activity", "daily_log": "Daily consumption", "leisure_log": "Leisure & tourism",
            "business_log": "Business & finance", "public_log": "Public services",
            "viirs_avg_asinh": "Nighttime lights"}


def data_label_quality() -> tuple[dict, bool]:
    """44-city production label-quality outputs (matching, A=0/1/2 anticipation robustness)."""
    et = pd.read_csv(ROOT / "outputs/causal/anticipation_compare/event_time.csv")
    gt = pd.read_csv(ROOT / "outputs/causal/anticipation_compare/gates.csv")
    prod = pd.read_csv(ROOT / "outputs/causal/labels_production/gates.csv")
    prod_m = prod[(prod["event_type"] == "opening") & (prod["estimator"] == "match")
                  & ((prod["transform"] == "normalized") | (prod["outcome"] == "viirs_avg_asinh"))]
    prod_m = prod_m[prod_m["outcome"].isin(V2_NAMES)].set_index("outcome")
    gt_m = gt[(gt["event_type"] == "opening") & (gt["estimator"] == "match")
              & ((gt["transform"] == "normalized") | (gt["outcome"] == "viirs_avg_asinh"))
              & (gt["outcome"].isin(V2_NAMES))]
    return {"event_time": et, "prod_gates": prod_m, "ant_gates": gt_m}, False


# ---------------------------------------------------------------- figures


def fig1_overview() -> None:
    stations = data_stations()
    headline, placeholder = data_headline()
    fig = plt.figure(figsize=(FULL_WIDTH, 3.4))
    card(fig, 0.0, 0.0, 0.43, 1.0, "A  Study area", "5,002 openings, 44 cities")
    card(fig, 0.45, 0.0, 0.55, 1.0, "B  Response-based representation", "held-out cities")
    ax = fig.add_axes([0.06, 0.1, 0.35, 0.72])
    city = stations.groupby("city_key").agg(lon=("wgs84_lon", "median"), lat=("wgs84_lat", "median"),
                                            n=("treatment_order", "size"))
    ax.scatter(stations["wgs84_lon"], stations["wgs84_lat"], s=0.6, color=MUTED, alpha=0.5,
               linewidths=0, rasterized=True)
    ax.scatter(city["lon"], city["lat"], s=city["n"] * 0.35, facecolor="none", edgecolor=BLUE, lw=0.8)
    for key, row in city.nlargest(6, "n").iterrows():
        ax.text(row["lon"] + 1.1, row["lat"] + 0.6, key.capitalize(), fontsize=5.8, color=INK2)
    for n in (50, 200):
        ax.scatter([], [], s=n * 0.35, facecolor="none", edgecolor=BLUE, lw=0.8, label=f"{n} stations")
    ax.legend(loc="lower left", fontsize=5.8, borderpad=0.6, labelspacing=0.9)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(axis="both")
    ax.set_aspect("equal", adjustable="datalim")

    ax = fig.add_axes([0.63, 0.14, 0.34, 0.64])
    y = np.arange(len(headline))[::-1]
    for yi, (_, row) in zip(y, headline.iterrows(), strict=True):
        ax.barh(yi, row["ours"], height=0.55, color=BLUE)
        ax.plot([row["best_baseline"]] * 2, [yi - 0.36, yi + 0.36], color=INK2, lw=1.2)
        ax.plot([row["floor"]] * 2, [yi - 0.36, yi + 0.36], color=FLOOR, lw=0.9, ls=(0, (2, 1.5)))
        ax.text(row["ours"] + 0.01, yi, f"{row['ours']:.2f}", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y, headline["outcome"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.58)
    ax.set_xlabel("Cross-city correlation with estimated response")
    top_legend(ax, ncol=3, handles=[Patch(color=BLUE, label="Ours (MLP+SV)"),
                                    Line2D([], [], color=INK2, lw=1.2, label="Ridge [S+T]"),
                                    Line2D([], [], color=FLOOR, lw=0.9, ls=(0, (2, 1.5)),
                                           label="Placebo floor")])
    if placeholder:
        fig.text(0.985, 0.03, "placeholder data", ha="right", fontsize=6, style="italic", color=PLACEHOLDER_RED)
    save(fig, "fig_overview")


def fig2_method() -> None:
    fig = plt.figure(figsize=(FULL_WIDTH, 4.3))
    card(fig, 0.0, 0.52, 0.56, 0.48, "A  Event window", "anticipation counted as effect")
    card(fig, 0.58, 0.52, 0.42, 0.48, "B  Treated cells and donors")
    card(fig, 0.0, 0.0, 1.0, 0.5, "C  From raw records to an intervention-conditioned representation")

    ax = fig.add_axes([0.04, 0.6, 0.49, 0.26])
    segments = [(-4.5, -3.5, MUTED, "....", "held-out\npre-trend"),
                (-3.5, -1.5, BLUE, "", "matching &\nbaseline"),
                (-1.5, -0.5, ORANGE, "", "anticipation\n(effect)"),
                (0.5, 5.5, AQUA, "", "post-opening effects")]
    for a, b, color, hatch, text in segments:
        ax.add_patch(Rectangle((a + 0.05, 0.25), b - a - 0.1, 0.5, facecolor=color, hatch=hatch,
                               edgecolor="white", lw=0))
        ax.text((a + b) / 2, 0.88, text, ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.plot([0, 0], [0.1, 1.25], color=INK, lw=0.9)
    ax.text(0, 1.3, "opening", ha="center", va="bottom", fontsize=6.2, color=INK, weight="bold")
    ax.set_xlim(-4.8, 5.8), ax.set_ylim(0.0, 1.6)
    ax.set_xticks(range(-4, 6))
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Years relative to opening")

    ax = fig.add_axes([0.62, 0.56, 0.17, 0.32])
    for r in range(5):
        for c in range(5):
            inner = 1 <= r <= 3 and 1 <= c <= 3
            color = ORANGE if (r, c) == (2, 2) else (BLUE if inner else "#f0efec")
            ax.add_patch(Rectangle((c, r), 0.94, 0.94, facecolor=color, edgecolor="none"))
    ax.text(2.47, 2.47, "+", ha="center", va="center", color="white", fontsize=12, weight="bold")
    ax.annotate("", xy=(0.97, -0.08), xytext=(3.91, -0.08), xycoords="data",
                arrowprops=dict(arrowstyle="|-|", color=MUTED, lw=0.6, mutation_scale=2))
    ax.text(2.44, -0.3, "1.5 km", ha="center", va="top", fontsize=6, color=MUTED)
    ax.set_xlim(-0.1, 5), ax.set_ylim(-0.7, 5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.81, 0.82, "■ station cell (centre)", color=ORANGE, fontsize=6.4)
    fig.text(0.81, 0.77, "■ ring cells (8 neighbours)", color=BLUE, fontsize=6.4)
    fig.text(0.81, 0.72, "■ excluded buffer", color=MUTED, fontsize=6.4)
    fig.text(0.81, 0.65, "500 m grid; donors ≥ 1.5 km\nfrom any station; shared cells\n"
             "go to the nearest centre", color=INK2, fontsize=6.2, va="top")

    stages = [
        ("Raw records", "Amap POI by type code\nBlack Marble VIIRS\nLandsat / Sentinel-2\nnetwork snapshots"),
        ("Harmonized panels", "own POI groups\nstation records removed\nzeros kept\ncity–year rank"),
        ("Causal labels", "15 → 5 matched controls\nGSC and MC\n1-year anticipation\n3×3 response map"),
        ("Placebo gates", "bias ≤ 0.10\nsignal share ≥ 0.10\nlearnability gap ≥ 0.05\npre-trend flag"),
        ("Representation", "z = f(state)\ng(z, intervention, context)\nestimator as input\nreliability weights"),
        ("Held-out cities", "5 folds × 3 seeds\nB0–B3 baselines\nplacebo floor\ntargeting uplift"),
    ]
    n = len(stages)
    width, gap, left, bottom, height = 0.142, 0.022, 0.025, 0.05, 0.33
    for i, (head, body) in enumerate(stages):
        x = left + i * (width + gap)
        face = BLUE if head == "Placebo gates" else "#f4f4f1"
        ink = "white" if face == BLUE else INK
        fig.patches.append(FancyBboxPatch((x, bottom), width, height, boxstyle="round,pad=0,rounding_size=0.012",
                                          mutation_aspect=FULL_WIDTH / 4.3, transform=fig.transFigure,
                                          facecolor=face, edgecolor=CARD_EDGE, lw=0.6))
        fig.text(x + width / 2, bottom + height - 0.035, head, ha="center", va="top", fontsize=7.4,
                 weight="bold", color=ink)
        fig.text(x + width / 2, bottom + height - 0.1, body, ha="center", va="top", fontsize=6.1,
                 color=ink, linespacing=1.5)
        if i < n - 1:
            fig.patches.append(FancyArrowPatch((x + width + 0.003, bottom + height / 2),
                                               (x + width + gap - 0.003, bottom + height / 2),
                                               transform=fig.transFigure, arrowstyle="-|>",
                                               mutation_scale=7, color=MUTED, lw=0.8))
    save(fig, "fig_method")


def fig3_detail() -> None:
    data = data_detail_benchmarks()
    bench = data["bench"]
    ret = data["retrieval"]
    fig = plt.figure(figsize=(FULL_WIDTH, 5.6))
    card(fig, 0.0, 0.51, 0.57, 0.49, "A  Held-out cross-city prediction", "excess over placebo (6-outcome mean)")
    card(fig, 0.59, 0.51, 0.41, 0.49, "B  Station targeting uplift", "main sample (top 20%)")
    card(fig, 0.0, 0.0, 0.61, 0.49, "C  Unseen-city analog retrieval", "strict fold alignment")
    card(fig, 0.63, 0.0, 0.37, 0.49, "D  3×3 map", "Wuhan (2017)")

    # Panel A: Main vs Extrapolation excess Pearson r
    ax = fig.add_axes([0.07, 0.585, 0.48, 0.30])
    x = np.arange(len(bench))
    w = 0.36
    ax.bar(x - w / 2, bench["main_excess"], w, color=bench["color"], edgecolor="white", lw=0, label="Main (2015–2021)")
    ax.bar(x + w / 2, bench["extrap_excess"], w, color=bench["color"], alpha=0.55, hatch="////",
           edgecolor="white", lw=0, label="Extrapolation (2022–2023)")
    for xi, (m_v, e_v) in enumerate(zip(bench["main_excess"], bench["extrap_excess"], strict=True)):
        ax.text(xi - w / 2, m_v + 0.008, f"{m_v:.2f}", ha="center", va="bottom", fontsize=5.2, color=INK2)
        ax.text(xi + w / 2, e_v + 0.008, f"{e_v:.2f}", ha="center", va="bottom", fontsize=5.0, color=MUTED)
    ax.set_xticks(x, bench["label"], fontsize=5.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.44)
    ax.set_ylabel("Excess Pearson $r$ (real − placebo)")
    top_legend(ax, ncol=2, handles=[
        Patch(facecolor=BLUE, edgecolor="white", label="Main (2015–2021)"),
        Patch(facecolor=BLUE, alpha=0.55, hatch="////", edgecolor="white", label="Extrapolation (2022–2023)"),
    ])

    # Panel B: Targeting uplift (label-based & label-free excess)
    ax = fig.add_axes([0.695, 0.585, 0.285, 0.30])
    sel_b = bench.iloc[[1, 2, 3, 5, 6, 7]].reset_index(drop=True)
    y = np.arange(len(sel_b))[::-1]
    h = 0.35
    ax.barh(y + h / 2, sel_b["uplift_c_excess"], h, color=BLUE, label="Label-based (centre)")
    ax.barh(y - h / 2, sel_b["uplift_f_excess"], h, color=ORANGE, label="Label-free (raw diff)")
    for yi, (uc, uf) in zip(y, zip(sel_b["uplift_c_excess"], sel_b["uplift_f_excess"], strict=True)):
        ax.text(uc + 0.01, yi + h / 2, f"{uc:.2f}", va="center", fontsize=5.3, color=INK2)
        ax.text(uf + 0.01, yi - h / 2, f"{uf:.2f}", va="center", fontsize=5.3, color=INK2)
    short_b = ["Ridge [S+T]", "X-Learner", "LightGBM", "Ours [+SV]", "Ours [+Sat]", "Station [3×3]"]
    ax.set_yticks(y, short_b, fontsize=5.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("Excess targeting uplift (real − placebo)")
    top_legend(ax, ncol=2)

    # Panel C: Cross-city & same-city analog retrieval (real bars + placebo ticks)
    ax = fig.add_axes([0.07, 0.08, 0.52, 0.295])
    xr = np.arange(len(ret))
    wr = 0.36
    ax.bar(xr - wr / 2, ret["cc_real"], wr, color=ret["color"], edgecolor="white", lw=0)
    ax.bar(xr + wr / 2, ret["sc_real"], wr, color=ret["color"], alpha=0.55, hatch="....", edgecolor="white", lw=0)
    for xi, rrow in ret.iterrows():
        ax.plot([xi - wr, xi], [rrow["cc_placebo"]] * 2, color=FLOOR, lw=0.9, ls=(0, (2, 1.5)))
        ax.plot([xi, xi + wr], [rrow["sc_placebo"]] * 2, color=FLOOR, lw=0.9, ls=(0, (2, 1.5)))
        ax.text(xi - wr / 2, rrow["cc_real"] + 0.008, f"{rrow['cc_real']:.2f}", ha="center", va="bottom", fontsize=5.3, color=INK2)
        ax.text(xi + wr / 2, rrow["sc_real"] + 0.008, f"{rrow['sc_real']:.2f}", ha="center", va="bottom", fontsize=5.3, color=MUTED)
    ax.set_xticks(xr, ret["label"], fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.46)
    ax.set_ylabel("Retrieval Pearson $r$")
    top_legend(ax, ncol=3, handles=[
        Patch(facecolor=BLUE, edgecolor="white", label="Cross-city (unseen)"),
        Patch(facecolor=BLUE, alpha=0.55, hatch="....", edgecolor="white", label="Same-city (>2 km)"),
        Line2D([], [], color=FLOOR, lw=0.9, ls=(0, (2, 1.5)), label="Placebo floor"),
    ])

    # Panel D: Real 3x3 observed vs predicted response map (Wuhan held-out station)
    ax_obs = fig.add_axes([0.655, 0.14, 0.135, 0.22])
    norm = response_map(ax_obs, data["obs_3x3"], "Observed (match)", star=True, vmax=1.2)
    ax_prd = fig.add_axes([0.81, 0.14, 0.135, 0.22])
    response_map(ax_prd, data["pred_3x3"], "Ours (OOF)", vmax=1.2)
    cax = fig.add_axes([0.67, 0.075, 0.26, 0.018])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5, color=AXIS)
    cb.set_label("Activity response (quantile-aligned log POI)", fontsize=5.6, color=INK2)
    save(fig, "fig_detail")


def fig4_diagnosis() -> None:
    audit = data_poi_audit()
    first = data_first_generation()
    fig = plt.figure(figsize=(FULL_WIDTH, 5.6))
    card(fig, 0.0, 0.5, 1.0, 0.5, "Points of interest across data releases")
    card(fig, 0.0, 0.0, 1.0, 0.48, "Why first-generation labels were hard to learn")

    ax = fig.add_axes([0.07, 0.58, 0.25, 0.3])
    eras = [(2011.5, 2014.5, "city files I"), (2014.5, 2017.5, "city files II"), (2017.5, 2024.5, "national files")]
    for k, (a, b, text) in enumerate(eras):
        ax.axvspan(a, b, color="#f4f4f1" if k % 2 == 0 else "white", zorder=0)
        ax.text((a + b) / 2, 41, text, ha="center", fontsize=5.6, color=MUTED)
    ax.bar(audit["years"], audit["totals"], width=0.7, color=BLUE, zorder=2)
    ax.annotate("×2.6", xy=(2015, 18), xytext=(2013.4, 26), fontsize=6.2, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.annotate("×1.4", xy=(2018, 33), xytext=(2016.6, 37.5), fontsize=6.2, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_ylim(0, 44)
    ax.set_ylabel("Records (millions)")
    ax.set_xticks([2012, 2015, 2018, 2021, 2024])
    ax.set_title("Total records", loc="left", fontsize=7, color=INK2)
    panel_label(ax, "A", x=-0.22, y=1.02)

    ax = fig.add_axes([0.41, 0.58, 0.25, 0.3])
    dens = audit["density"]
    widths = 0.26
    for j, (column, color, hatch) in enumerate([("2014→2015", ORANGE, ""), ("2017→2018", BLUE, ""),
                                                ("2015→2016", MUTED, "....")]):
        short_label = column.replace("20", "’")
        ax.bar(dens["quintile"] + (j - 1) * widths, dens[column], widths * 0.9, color=color, hatch=hatch,
               edgecolor="white", lw=0, label=short_label)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_xticks([1, 2, 3, 4, 5], ["sparse", "2", "3", "4", "dense"])
    ax.set_xlabel("Grid density quintile (2013)")
    ax.set_ylabel("Median change in log count")
    top_legend(ax, ncol=3)
    panel_label(ax, "B", x=-0.22, y=1.02)

    ax = fig.add_axes([0.75, 0.58, 0.22, 0.3])
    st = audit["station"]
    for j, (column, color) in enumerate([("Transport", BLUE), ("Food", ORANGE), ("Retail", AQUA)]):
        ax.bar(st["k"] + (j - 1) * 0.26, st[column], 0.24, color=color, label=column)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_xticks([-1, 0, 1], ["year −1", "opening", "year +1"])
    ax.set_ylabel("Treated − donor change (records)")
    top_legend(ax, ncol=3)
    panel_label(ax, "C", x=-0.26, y=1.02)

    axes_y, axes_h = 0.08, 0.28
    ax = fig.add_axes([0.15, axes_y, 0.19, axes_h])
    y = np.arange(len(first))[::-1]
    ax.barh(y, first["corr_pre"], height=0.55, color=BLUE)
    for yi, value in zip(y, first["corr_pre"], strict=True):
        ax.text(value - 0.02, yi, f"{value:.2f}", va="center", ha="right", fontsize=5.8, color=INK2)
    ax.set_yticks(y, first["outcome"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-1.0, 0.05)
    ax.axvline(0, color=AXIS, lw=0.6)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Correlation with pre-opening pseudo-effect")
    panel_label(ax, "D", x=-0.72, y=1.08)

    ax = fig.add_axes([0.45, axes_y, 0.2, axes_h])
    dumbbell(ax, first["outcome"], first["r_response"], first["r_pseudo"], "response", "pre-opening pseudo-effect",
             left_color=BLUE, right_color=ORANGE, xlabel="Cross-city predictability $r$")
    ax.set_yticklabels([])
    ax.set_xlim(0, 0.95)
    top_legend(ax, ncol=2)
    panel_label(ax, "E", x=-0.06, y=1.08)

    ax = fig.add_axes([0.75, axes_y, 0.2, axes_h])
    dumbbell(ax, first["outcome"], first["agree_one"], first["agree_many"], "one control", "averaged controls",
             xlabel="Agreement of disjoint control sets")
    ax.set_yticklabels([])
    ax.set_xlim(0.5, 1.0)
    top_legend(ax, ncol=2)
    panel_label(ax, "F", x=-0.06, y=1.08)
    save(fig, "fig_diagnosis")


def fig5_label_quality() -> None:
    data, _ = data_label_quality()
    et = data["event_time"]
    prod = data["prod_gates"]
    ant = data["ant_gates"]
    fig = plt.figure(figsize=(FULL_WIDTH, 5.0))
    card(fig, 0.0, 0.5, 1.0, 0.5, "A  44-city event-time trajectories (A=0, 1, 2)")
    card(fig, 0.0, 0.0, 0.49, 0.48, "B  Learnable heterogeneity (44 cities)")
    card(fig, 0.51, 0.0, 0.49, 0.48, "C  Signal share ρ across anticipation windows")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.5, marker="o", markersize=3.2, mec="white",
                               label="A = 1 (main)"),
                        Line2D([], [], color=MUTED, lw=1.1, ls="--", marker="s", markersize=2.6, mec="white",
                               label="A = 0"),
                        Line2D([], [], color=ORANGE, lw=1.1, ls=":", marker="^", markersize=2.8, mec="white",
                               label="A = 2"),
                        Patch(color="#fdf0ea", label="anticipation (t = −1)")],
               loc="upper right", bbox_to_anchor=(0.985, 0.99), ncol=4, frameon=False, fontsize=6.0)
    for i, outcome in enumerate(["activity_log", "leisure_log", "viirs_avg_asinh"]):
        ax = fig.add_axes([0.07 + i * 0.32, 0.6, 0.25, 0.27])
        ax.axvspan(-1.5, -0.5, color="#fdf0ea", zorder=0)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.axhline(0, color=AXIS, lw=0.6)
        for rel, col, ls, mk, lw in (("a0", MUTED, "--", "s", 1.0), ("a2", ORANGE, ":", "^", 1.0), ("a1", BLUE, "-", "o", 1.5)):
            sub = et[(et["outcome"] == outcome) & (et["release"] == rel) & (et["estimator"] == "match")].sort_values("event_time")
            ax.plot(sub["event_time"], sub["mean_sd"], color=col, lw=lw, ls=ls, marker=mk,
                    markersize=3.0 if rel == "a1" else 2.4, mec="white", mew=0.4)
        ax.set_title(V2_NAMES[outcome], loc="left", fontsize=7.5, color=INK, weight="bold")
        ax.set_xticks([-4, -2, -1, 1, 3, 5])
        ax.set_xlabel("Years relative to opening")
        if i == 0:
            ax.set_ylabel("Mean effect (SD units)")

    order = [o for o in V2_NAMES if o in prod.index]
    ax = fig.add_axes([0.2, 0.08, 0.26, 0.28])
    dumbbell(ax, [V2_NAMES[o] for o in order],
             [float(prod.loc[o, "cv_r_fake"]) for o in order],
             [float(prod.loc[o, "cv_r_real"]) for o in order],
             "placebo openings", "treated cells", xlabel="Cross-city predictability $r$")
    ax.set_xlim(0, 0.48)
    top_legend(ax, ncol=2)

    ax = fig.add_axes([0.58, 0.11, 0.28, 0.28])
    piv_r = ant.pivot_table(index="outcome", columns="anticipation", values="reliability").reindex(order)
    ant_vals = [0, 1, 2]
    ends = spread_labels([float(piv_r.loc[o, 2]) for o in order], 0.032)
    for k, outcome in enumerate(order):
        values = [float(piv_r.loc[outcome, a]) for a in ant_vals]
        color = ORANGE if outcome == "viirs_avg_asinh" else BLUE
        strong = outcome in ("activity_log", "leisure_log", "viirs_avg_asinh")
        ax.plot(ant_vals, values, color=color, lw=1.4 if strong else 1.0, marker="o", markersize=3,
                mec="white", mew=0.5, alpha=1.0 if strong else 0.55)
        ax.text(2.08, ends[k], V2_NAMES[outcome], fontsize=5.8, color=INK2, va="center")
    ax.set_xticks(ant_vals, ["A = 0", "A = 1\n(main)", "A = 2"])
    ax.set_xlim(-0.2, 2.15)
    ax.set_ylim(0.12, 0.68)
    ax.set_xlabel("Anticipation window")
    ax.set_ylabel("Signal share ρ")
    save(fig, "fig_label_quality")


FIGURES = {"fig1": fig1_overview, "fig2": fig2_method, "fig3": fig3_detail,
           "fig4": fig4_diagnosis, "fig5": fig5_label_quality}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figures", nargs="*", help=f"subset of {', '.join(FIGURES)}")
    args = parser.parse_args()
    unknown = set(args.figures) - set(FIGURES)
    if unknown:
        parser.error(f"unknown figures: {sorted(unknown)}")
    set_style()
    for name in args.figures or list(FIGURES):
        FIGURES[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
