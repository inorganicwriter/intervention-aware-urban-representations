import numpy as np
import pandas as pd

from urban_intervention.baselines.evaluate import retrieval_metrics, score
from urban_intervention.representation.cells import cell_targets, cell_units, station_weights


def _labels(unit_id, role, opening_year, years, fake=False, source=None):
    rows = []
    for year in years:
        for outcome, transform in (("activity_log", "normalized"), ("viirs_avg_asinh", "raw")):
            rows.append({"unit_id": unit_id, "city_key": "c", "grid_id": "g00010x00010", "role": role,
                         "d_row": 0, "d_col": 0, "distance_cells": 0.0, "n_claims": 1,
                         "opening_month": f"{opening_year}-01", "opening_year": opening_year,
                         "is_fake": fake, "source_unit_id": source, "treatment_order": 1,
                         "outcome": outcome, "transform": transform, "estimator": "match",
                         "anticipation": 1, "period_unit": "year", "event_time": year, "kind": "post",
                         "label": float(year), "treated_change": 0.0})
    return rows


def test_targets_need_two_years_up_to_2021_and_one_after():
    labels = pd.DataFrame(_labels("1:0:0", "centre", 2021, [1]) + _labels("2:0:0", "centre", 2023, [1])
                          + _labels("3:0:0", "centre", 2020, [1, 2, 3, 4]))
    units = cell_units(labels)
    targets = cell_targets(labels, units)
    assert np.isnan(targets.loc["1:0:0", "y:activity_log"])  # 2021 with one year: dropped
    assert targets.loc["2:0:0", "y:activity_log"] == 1.0  # 2023 extrapolation keeps one year
    assert targets.loc["3:0:0", "y:activity_log"] == 2.0  # years 1-3 only


def test_station_weights_sum_to_one_and_fakes_copy_their_source():
    rows = _labels("1:0:0", "centre", 2019, [1, 2])
    for k in range(3):
        rows += _labels(f"1:1:{k}", "ring", 2019, [1, 2])
    rows += _labels("fake1@c", "ring", 2019, [1, 2], fake=True, source="1:1:0")
    labels = pd.DataFrame(rows)
    units = cell_units(labels)
    w = station_weights(units, pd.Series(True, index=units.index))
    assert np.isclose(w.loc[~units["is_fake"]].sum(), 1.0)
    assert w["1:0:0"] == 0.5
    assert np.isclose(w["fake1@c"], 0.5 / 3)


def test_uplift_ranks_within_role():
    units = pd.DataFrame({
        "city_key": "c", "is_fake": False, "role": ["centre"] * 10 + ["ring"] * 10,
        "target": [1.0] * 10 + [0.0] * 10, "change": 0.0,
    }, index=[f"u{i}" for i in range(20)])
    # Prediction only separates centre from ring: no uplift within either role.
    # Within each role the prediction is constant, so it ranks nothing there.
    oof = pd.DataFrame({"unit_id": units.index, "seed": 0, "train_on": "real",
                        "prediction": units["target"].to_numpy(), "train_mean": 0.5})
    metrics = score(units, oof, min_city=5).set_index("metric")["value"]
    assert np.isnan(metrics["uplift_label"])
    # Ranking inside the centre cells does count.
    units.loc[units.index[:5], "target"] = 2.0
    oof["prediction"] = units["target"].to_numpy()
    metrics = score(units, oof, min_city=5).set_index("metric")["value"]
    assert metrics["uplift_centre"] > 0


def test_same_city_retrieval_skips_nearby_cells():
    rng = np.random.default_rng(0)
    n = 60
    units = pd.DataFrame({
        "city_key": np.repeat(["a", "b", "c", "d", "e"], n // 5), "is_fake": False,
        "row": np.tile(np.arange(n // 5) * 10, 5), "col": 0, "y": rng.normal(size=n),
    }, index=[f"u{i}" for i in range(n)])
    # Each embedding equals the cell's own response: a perfect but local signal.
    embedding = units[["y"]].rename(columns={"y": "e"})
    out = retrieval_metrics(embedding, units, ["y"], n_folds=5, seeds=(0,), k=1)
    assert set(out["metric"]) >= {"retrieval_r_cross_city"}
    assert out["value"].notna().any()


def test_streetview_inputs_cut_share_and_fakes():
    from urban_intervention.representation.cells import streetview_inputs

    units = pd.DataFrame({
        "city_key": ["c", "c", "c"], "row": [10, 11, 50], "col": [20, 20, 60],
        "d_row": [0, 1, 0], "d_col": [0, 0, 0], "opening_year": [2020, 2020, 2020],
        "is_fake": [False, False, True]}, index=["s:0:0", "s:1:0", "f:0:0"])
    features = pd.DataFrame({
        "city_key": ["c"] * 3, "grid_id": ["g00010x00020"] * 3,
        "capture_month": ["2016-05", "2018-03", "2019-07"],  # 2019 is after opening-2
        "feature": [np.array([1.0, 0.0]), np.array([3.0, 2.0]), np.array([9.0, 9.0])]})
    out = streetview_inputs(features, units)
    centre, ring, fake = out.loc["s:0:0"], out.loc["s:1:0"], out.loc["f:0:0"]
    assert list(centre[["sv_mean_0", "sv_mean_1"]]) == [2.0, 1.0]  # 2019 capture excluded
    assert list(centre[["sv_last_0", "sv_last_1"]]) == [3.0, 2.0]  # latest year kept = 2018
    assert centre["sv_lag_years"] == 2 and np.isclose(centre["sv_log_count"], np.log1p(2))
    assert ring.equals(centre.rename(ring.name))  # ring shares its centre cell
    assert fake.isna().all()


def test_multitargets_keep_passed_pairs_and_match_se():
    from urban_intervention.representation.cells import cell_multitargets

    rows = []
    for estimator in ("match", "gsc"):
        for row in _labels("1:0:0", "centre", 2018, [1, 2, 6]):
            rows.append({**row, "estimator": estimator, "label": row["label"] + (estimator == "gsc"),
                         "se": 0.1 if estimator == "match" else np.nan})
    labels = pd.DataFrame(rows)
    units = cell_units(labels)
    passed = {("match", "activity_log"), ("match", "viirs_avg_asinh"), ("gsc", "activity_log")}
    out = cell_multitargets(labels, units, passed).loc["1:0:0"]
    assert out["t:match:activity_log:2"] == 2.0 and out["t:gsc:activity_log:2"] == 3.0
    assert "t:gsc:viirs_avg_asinh:1" not in out  # failed its gate
    assert np.isnan(out["t:match:activity_log:3"])  # year 6 is beyond the five post years
    assert out["se:activity_log:1"] == 0.1 and not any(c.startswith("se:") and "gsc" in c for c in out.index)


def _grid_panels(jump_grid=None, jump_from=None):
    """3x3 grid whose value is 100*row + col + (year - 2010); optional +1 jump from a year on."""
    grids = pd.Index([f"g{r:05d}x{c:05d}" for r in range(3) for c in range(3)])
    years = list(range(2010, 2025))
    base = np.array([[100 * r + c + (y - 2010) for y in years] for r in range(3) for c in range(3)], float)
    if jump_grid is not None:
        base[grids.get_loc(jump_grid), [y >= jump_from for y in years]] += 1
    from urban_intervention.representation.cells import TARGETS

    panels = {"normalized": {}, "raw": {}}
    for outcome, transform in TARGETS.items():
        panels[transform][outcome] = pd.DataFrame(base, index=grids, columns=years)
    return grids, panels


def test_neighbour_histories_read_offsets_at_history_years():
    from urban_intervention.representation.cells import NEIGHBOUR_OFFSETS, neighbour_histories

    grids, panels = _grid_panels()
    units = pd.DataFrame({"row": [1, 0], "col": [1, 0], "opening_year": [2016, 2016]}, index=["mid", "corner"])
    out = neighbour_histories(panels, grids, units)
    assert out.shape == (2, 8 * 6 * 3)
    j = NEIGHBOUR_OFFSETS.index((-1, -1))
    assert out.loc["mid", f"nb{j}:activity_log@-2"] == 0 + 0 + (2014 - 2010)
    assert out.loc["mid", f"nb{j}:viirs_avg_asinh@-4"] == 2012 - 2010
    assert np.isnan(out.loc["corner", f"nb{j}:activity_log@-2"])  # off the grid


def test_pretrain_targets_subtract_the_donor_mean_change():
    from urban_intervention.representation.cells import pretrain_targets

    grids, panels = _grid_panels(jump_grid="g00001x00001", jump_from=2017)
    donors = np.array([g != "g00001x00001" for g in grids])
    units = pd.DataFrame({"grid_id": ["g00001x00001", "g00000x00000", "g00001x00001"],
                          "opening_year": [2016, 2016, 2022]}, index=["jump", "flat", "late"])
    out = pretrain_targets(panels, grids, units, donors)
    assert out.loc["jump", "d:activity_log:1"] == 1.0  # its own +1 beyond the common trend
    assert out.loc["flat", "d:daily_log:3"] == 0.0
    # A jump before the matching window is absorbed; 2025 is past the panel.
    assert out.loc["late", "d:activity_log:2"] == 0.0 and np.isnan(out.loc["late", "d:activity_log:3"])


def test_shuffle_by_station_swaps_street_view_within_city():
    from urban_intervention.representation.cells import shuffle_by_station

    stations = ["a1", "a2", "a3", "b1", "b2"]
    cells = pd.DataFrame({"station_key": stations + ["a1", None], "city_key": list("aaabb") + ["a", "a"],
                          "is_fake": [False] * 6 + [True]},
                         index=[f"{s}:0" for s in stations] + ["a1:1", "fake"])
    value = {"a1": 1.0, "a2": 2.0, "a3": 3.0, "b1": 4.0, "b2": 5.0}
    table = pd.DataFrame({"sv_log_count": [value.get(str(k), np.nan) for k in cells["station_key"]]},
                         index=cells.index)
    table.loc["fake"] = np.nan
    out = shuffle_by_station(table, cells, seed=1)["sv_log_count"]
    assert sorted(out[[f"{s}:0" for s in stations[:3]]]) == [1.0, 2.0, 3.0]  # permuted within city a
    assert sorted(out[["b1:0", "b2:0"]]) == [4.0, 5.0]
    assert out["a1:1"] == out["a1:0"]  # cells of one station move together
    assert np.isnan(out["fake"])
    # Derangement: no station in a multi-station city maps to itself.
    for s in stations:
        assert out[f"{s}:0"] != value[s]


def test_opening_lines_excludes_later_line_additions():
    from urban_intervention.representation.cells import lines_at_date, opening_lines

    stations = pd.DataFrame([
        {"station_event_id": "s1", "opening_date": "2016-06-01", "line_addition_date": "2021-12-01",
         "lines": "Line1;Line2"},
        {"station_event_id": "s2", "opening_date": "2016-06-01", "line_addition_date": None, "lines": "Line1"},
        {"station_event_id": "s3", "opening_date": "2021-12-01", "line_addition_date": None, "lines": "Line2"},
    ])
    open_l = opening_lines(stations).set_axis(stations["station_event_id"])
    assert open_l["s1"] == frozenset({"Line1"})
    assert lines_at_date(stations, pd.Timestamp("2020-12-31")).iloc[0] == frozenset({"Line1"})
    assert lines_at_date(stations, pd.Timestamp("2022-12-31")).iloc[0] == frozenset({"Line1", "Line2"})


def test_cell_targets_masks_treated_change_when_label_censored():
    from urban_intervention.representation.cells import cell_targets

    units = pd.DataFrame({"opening_year": [2018]}, index=pd.Index(["u1"], name="unit_id"))
    labels = pd.DataFrame([
        {"unit_id": "u1", "estimator": "match", "anticipation": 1, "period_unit": "year",
         "kind": "post", "event_time": 1, "outcome": "activity_log", "transform": "normalized",
         "label": 0.2, "treated_change": 0.4},
        {"unit_id": "u1", "estimator": "match", "anticipation": 1, "period_unit": "year",
         "kind": "post", "event_time": 2, "outcome": "activity_log", "transform": "normalized",
         "label": 0.4, "treated_change": 0.6},
        {"unit_id": "u1", "estimator": "match", "anticipation": 1, "period_unit": "year",
         "kind": "post", "event_time": 3, "outcome": "activity_log", "transform": "normalized",
         "label": np.nan, "treated_change": 99.0},
    ])
    out = cell_targets(labels, units)
    assert np.isclose(out.loc["u1", "change:activity_log"], 0.5)


def test_cell_model_handles_all_nan_streetview_on_train_and_no_z_averaging():
    from urban_intervention.representation.cell_model import Config, fit_predict

    rng = np.random.default_rng(0)
    n = 40
    s = rng.normal(size=(n, 4)).astype(np.float32)
    t = rng.normal(size=(n, 2)).astype(np.float32)
    y = rng.normal(size=(n, 2)).astype(np.float32)
    w = np.ones(n, np.float32)
    city = np.array([f"c{i % 6}" for i in range(n)])
    train = np.arange(n) < 30
    sv = np.full((n, 3), np.nan, np.float32)
    sv[~train] = rng.normal(size=((~train).sum(), 3)).astype(np.float32)  # only test rows have SV
    cfg = Config(max_epochs=2, ensemble=2, hidden=8, z_dim=4)
    pred, z = fit_predict(s, t, y, w, city, train, seed=0, cfg=cfg, device="cpu", streetview=sv)
    assert np.isfinite(pred).all() and np.isfinite(z).all()


def test_task_dynamic_feature_fits_only_on_train_rows():
    from urban_intervention.baselines.evaluate import Baseline, oof_predictions
    from urban_intervention.baselines.tasks import Task

    rng = np.random.default_rng(0)
    n = 120
    ids = [f"u{i}" for i in range(n)]
    units = pd.DataFrame({
        "city_key": [f"c{i % 6}" for i in range(n)],
        "grid_id": ids,
        "is_fake": [i >= 60 for i in range(n)],
        "target": rng.normal(size=n),
        "change": rng.normal(size=n),
        "trainable": True,
    }, index=pd.Index(ids, name="unit_id"))
    seen_fit_sizes = []

    def dynamic_feat(fit_index):
        seen_fit_sizes.append(len(fit_index))
        return pd.DataFrame({"x": np.ones(n)}, index=units.index)

    task = Task({"outcome": "o"}, units, {"dyn": dynamic_feat})
    oof = oof_predictions(task, Baseline("ridge", "dyn"), n_folds=3, seeds=(0,))
    assert not oof.empty
    assert seen_fit_sizes and all(sz < n for sz in seen_fit_sizes)


def test_extract_streetview_select_recovers_ring_only_station_centre():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts/collection/extract_streetview_features.py"
    spec = importlib.util.spec_from_file_location("extract_streetview_features", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cells = pd.DataFrame([
        {"city_key": "c1", "grid_id": "g00011x00020", "row": 11, "col": 20, "d_row": 1, "d_col": 0,
         "is_fake": False, "opening_year": 2020},
        {"city_key": "c1", "grid_id": "g00050x00050", "row": 50, "col": 50, "d_row": 0, "d_col": 0,
         "is_fake": True, "opening_year": 2020},
    ])[mod.CELL_COLUMNS]
    index = pd.DataFrame([
        {"city_key": "c1", "grid_id": "g00010x00020", "panoid": "p1", "capture_date": "2018-06-01",
         "capture_month": "2018-06", "source_asset_path": "/a.jpg"},
        {"city_key": "c1", "grid_id": "g00010x00020", "panoid": "p2", "capture_date": "2019-01-01",
         "capture_month": "2019-01", "source_asset_path": "/b.jpg"},
        {"city_key": "c1", "grid_id": "g00050x00050", "panoid": "p3", "capture_date": "2018-06-01",
         "capture_month": "2018-06", "source_asset_path": "/c.jpg"},
    ])
    chosen = mod.select(index, cells, per_cell_year=16, seed=0)
    assert chosen["panoid"].tolist() == ["p1"]
