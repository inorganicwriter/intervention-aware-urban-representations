from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from urban_intervention.causal import poi_rebuild
from urban_intervention.causal.estimators import (
    ControlSet,
    cohort_pool,
    matched_labels,
    select_controls,
    synthetic_cohort_effects,
    synthetic_effects,
)
from urban_intervention.causal.gates import gate_table
from urban_intervention.causal.panels import poi_outcome_tables, quantile_normalize
from urban_intervention.causal.placebo import pseudo_treated_units
from urban_intervention.causal.release import write_release
from urban_intervention.causal.spec import DEFAULT_SPEC
from urban_intervention.causal.timing import annual_window, censored, monthly_window
from urban_intervention.causal.units import donor_mask, existing_station_donors, treated_cells

# ---------------------------------------------------------------- spec


def test_spec_digest_is_stable_and_variants_are_enumerated():
    assert DEFAULT_SPEC.digest() == DEFAULT_SPEC.variant().digest()
    variants = DEFAULT_SPEC.robustness_variants()
    assert {"anticipation_0", "anticipation_2", "controls_1", "controls_10",
            "donor_distance_2000", "donor_distance_4000", "no_normalization"} <= set(variants)
    assert variants["anticipation_0"].digest() != DEFAULT_SPEC.digest()
    assert DEFAULT_SPEC.outcome("bus_log").first_valid_year == 2015


# ---------------------------------------------------------------- POI taxonomy and sources


def test_typecodes_are_classified_by_prefix_and_transport_subclass():
    codes = pd.Series(["50100", "050100|060100", "150500", "150501", "150702", "150904",
                       "150200", "170100", "190100", "990000", "", "abc", "080100", "160100"])
    classes = poi_rebuild.classify_typecodes(codes).tolist()
    assert classes == ["daily", "daily", "rail", "rail", "bus", "parking", "transport_other",
                       "office", "excluded", "excluded", "unclassified", "unclassified",
                       "leisure", "business"]


def test_source_discovery_prefers_extracted_and_reports_unextracted_rar(tmp_path):
    raw = tmp_path / "raw"
    (raw / "2012-2017-WGS84").mkdir(parents=True)
    with zipfile.ZipFile(raw / "2012-2017-WGS84" / "2016-84.zip", "w") as archive:
        archive.writestr("2016-84/北京市_wgs84.csv", "lon,lat,typecode\n116.4,39.9,050100\n")
    assert poi_rebuild.discover_sources(raw, 2016)[0].kind == "csv_zip"
    (raw / "2023").mkdir()
    (raw / "2023" / "餐饮服务2023.gdb.zip").write_bytes(b"")
    (raw / "2023" / "交通设施服务2023.gdb.rar").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="交通设施服务2023.gdb.rar"):
        poi_rebuild.discover_sources(raw, 2023)
    extracted = tmp_path / "extracted"
    (extracted / "2023" / "交通设施服务2023.gdb").mkdir(parents=True)
    sources = poi_rebuild.discover_sources(raw, 2023, extracted)
    assert {s.kind for s in sources} == {"gdb_dir", "gdb_zip"}
    assert {s.label for s in sources} == {"交通设施服务", "餐饮服务"}


def test_excluded_categories_neither_block_nor_get_read(tmp_path):
    raw = tmp_path / "raw"
    (raw / "2022").mkdir(parents=True)
    (raw / "2022" / "餐饮服务.gdb.zip").write_bytes(b"")
    (raw / "2022" / "室内设施.gdb.rar").write_bytes(b"")  # excluded (97): must not block
    (raw / "2022" / "地名地址信息.gdb.zip").write_bytes(b"")  # excluded (19): must not be read
    assert [s.label for s in poi_rebuild.discover_sources(raw, 2022)] == ["餐饮服务"]


def test_gcj02_round_trip_is_sub_metre_and_offset_is_hundreds_of_metres():
    lon, lat = np.array([120.30, 116.40, 113.26]), np.array([31.57, 39.90, 23.13])
    glon, glat = poi_rebuild.wgs84_to_gcj02(lon, lat)
    offset = np.hypot((glon - lon) * 111_320 * np.cos(np.radians(lat)), (glat - lat) * 110_540)
    assert ((offset > 200) & (offset < 800)).all()
    wlon, wlat = poi_rebuild.gcj02_to_wgs84(glon, glat)
    error = np.hypot((wlon - lon) * 111_320 * np.cos(np.radians(lat)), (wlat - lat) * 110_540)
    assert error.max() < 0.5


def test_names_map_to_type_codes_with_coarser_fallbacks():
    lookup = pd.DataFrame({"key": ["交通设施服务;公交车站;公交车站相关", "交通设施服务;停车场;公共停车场",
                                   "交通设施服务;停车场;路边停车场", "餐饮服务;中餐厅;中餐厅"],
                           "typecode": ["150700", "150903", "150904", "050100"]})
    frame = pd.DataFrame({
        "大类": ["交通设施服务", "交通设施服务|购物服务", "交通设施服务", "餐饮服务", "未知"],
        "中类": ["公交车站", "停车场|便民商店", "停车场", "快餐厅", "x"],
        "小类": ["公交车站相关", "路边停车场|便利店", "新停车场", "快餐", "y"],
    })
    codes = poi_rebuild.typecode_from_names(frame, lookup)
    assert codes.iloc[0] == "150700"  # exact
    assert codes.iloc[1] == "150904"  # exact after taking the first of multi-category values
    assert codes.iloc[2][:4] == "1509"  # unseen 小类: majority of 大类;中类
    assert codes.iloc[3] == "050100"  # unseen 中类: majority of 大类
    assert pd.isna(codes.iloc[4])


def test_category_names_come_from_name_fields_or_the_type_field():
    by_type = poi_rebuild.category_names(pd.DataFrame({"type": [
        "汽车销售;汽车销售;汽车销售|汽车维修;汽车维修;汽车维修", "公司企业;公司;公司", None]}))
    assert by_type.loc[0, ["大类", "中类", "小类"]].tolist() == ["汽车销售", "汽车销售", "汽车销售"]
    assert by_type["tops"].tolist() == ["汽车销售|汽车维修", "公司企业", ""]
    by_fields = poi_rebuild.category_names(pd.DataFrame(
        {"大类": ["交通设施服务|购物服务"], "中类": ["停车场|便利店"], "小类": ["路边停车场|便利店"]}))
    assert by_fields.loc[0, "大类"] == "交通设施服务" and by_fields.loc[0, "tops"] == "交通设施服务|购物服务"


def test_foreign_records_and_city_gaps():
    tops = pd.Series(["公司企业"] * 8 + ["交通设施服务", "汽车销售|公司企业", ""])
    foreign = poi_rebuild.foreign_records(tops, "公司企业")
    assert foreign.tolist() == [False] * 8 + [True, False, False]
    assert not poi_rebuild.foreign_records(pd.Series(["交通设施服务"] * 3), "公司企业").any()  # label mismatch
    # city A: 600 own records; city B: 100 own + 500 copied from other files
    points = pd.DataFrame({
        "typecode": ["170100"] * 700 + ["150700"] * 500,
        "foreign": [False] * 700 + [True] * 500,
        "city_name": ["甲市"] * 600 + ["乙市"] * 600,
    })
    gaps = poi_rebuild.source_gaps(points, "公司企业", {"a": ["甲", "甲市"], "b": ["乙", "乙市"]})
    assert [(g["city_key"], g["classes"]) for g in gaps] == [("b", ["office"])]


def test_gap_class_years_are_missing_not_zero():
    grids = pd.Index(["g1", "g2"])
    counts = pd.DataFrame({"grid_id": ["g1", "g1"], "year": [2022, 2023],
                           "office": [5, 1], "daily": [3, 3]})
    gaps = pd.DataFrame({"year": [2023], "poi_class": ["office"]})
    tables = poi_outcome_tables(counts, grids, years=(2022, 2023, 2024), gaps=gaps)
    assert tables["office_log"][2023].isna().all()
    assert tables["office_log"].loc["g2", 2022] == 0.0 and tables["office_log"].loc["g1", 2024] == 0.0
    assert tables["daily_log"][2023].notna().all()


@pytest.mark.parametrize("layout", ["root", "garbled_folder", "gdb_folder"])
def test_unpacked_tables_end_up_in_a_gdb_folder(tmp_path, layout):
    inner = {"root": tmp_path, "garbled_folder": tmp_path / "Σ╗ñ",
             "gdb_folder": tmp_path / "x.gdb"}[layout]
    inner.mkdir(exist_ok=True)
    (inner / "a00000001.gdbtable").write_bytes(b"")
    folder = poi_rebuild._gdb_folder(tmp_path, "test")
    assert folder.name.endswith(".gdb") and (folder / "a00000001.gdbtable").exists()


def test_city_csv_members_are_read_from_year_archive(tmp_path):
    path = tmp_path / "2015-84.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("2015-84/北京市_wgs84.csv",
                         "name,lon,lat,typecode\na,116.4,39.9,050100\nb,116.5,39.8,150500\n")
        archive.writestr("2015-84/其他市_wgs84.csv", "name,lon,lat,typecode\nc,1,1,050100\n")
    source = poi_rebuild.RawSource(2015, "csv_zip", path, path.name)
    found = dict(poi_rebuild.iter_city_csv(source, {"beijing": ["北京", "北京市"]}))
    assert list(found) == ["beijing"]
    assert found["beijing"]["typecode"].tolist() == ["050100", "150500"]


def test_points_are_assigned_to_grids_and_counted_by_class():
    geopandas = pytest.importorskip("geopandas")
    from shapely.geometry import box

    grids = geopandas.GeoDataFrame(
        {"city": ["c", "c"], "grid_id": ["g00000x00000", "g00000x00001"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326",
    )
    points = pd.DataFrame({"lon": [0.5, 0.6, 1.5, 5.0], "lat": [0.5, 0.5, 0.5, 5.0],
                           "typecode": ["050100", "150500", "150700", "050100"]})
    counts = poi_rebuild.assign_and_count(points, grids).set_index("grid_id")
    assert counts.loc["g00000x00000", "daily"] == 1 and counts.loc["g00000x00000", "rail"] == 1
    assert counts.loc["g00000x00001", "bus"] == 1 and counts["daily"].sum() == 1


# ---------------------------------------------------------------- panels and timing


def test_poi_tables_zero_fill_missing_grids_and_respect_first_valid_year():
    grids = pd.Index(["a", "b"])
    counts = pd.DataFrame({"grid_id": ["a", "a"], "year": [2014, 2016], "daily": [3, 4], "bus": [0, 2]})
    tables = poi_outcome_tables(counts, grids, years=(2014, 2015, 2016))
    assert tables["daily_log"].loc["b"].tolist() == [0.0, 0.0, 0.0]
    assert tables["daily_log"].loc["a", 2015] == 0.0
    assert np.isnan(tables["bus_log"].loc["a", 2014])
    assert tables["bus_log"].loc["a", 2016] == pytest.approx(np.log1p(2))
    assert tables["activity_log"].loc["a", 2016] == pytest.approx(np.log1p(4))


def test_quantile_normalization_keeps_ranks():
    wide = pd.DataFrame({2017: [0, 0, 1, 5], 2018: [1, 2, 3, 4]}, dtype=float)
    out = quantile_normalize(wide, 2018)
    assert (out[2017].rank() == wide[2017].rank()).all()
    assert out[2017].iloc[-1] == pytest.approx(np.quantile([1, 2, 3, 4], 3.5 / 4))


def test_annual_and_monthly_windows():
    window = annual_window(2020)
    assert window.match == (-3, -2) and window.placebo == (-4,)
    assert window.anticipation_periods == (-1,) and window.post == (1, 2, 3, 4, 5)
    assert window.kind(-4) == "placebo" and window.kind(-1) == "anticipation"
    assert window.estimable(2012) and annual_window(2015).estimable(2012)  # 2015: no placebo year
    assert not annual_window(2014).estimable(2012)
    monthly = monthly_window("2020-06")
    assert monthly.match[0] == -36 and monthly.match[-1] == -13 and monthly.placebo[0] == -48
    assert str(monthly.calendar(-36)) == "2017-06"


# ---------------------------------------------------------------- units


def test_ring_cells_go_to_nearest_station_and_skip_other_centres():
    treatment = pd.DataFrame({
        "treatment_order": [1, 2], "city_key": "c",
        "grid_id": ["g00010x00010", "g00010x00012"], "opening_month": ["2019-01", "2018-06"],
    })
    cells = treated_cells(treatment).set_index("grid_id")
    assert cells.loc["g00010x00010", "role"] == "centre"
    shared = cells.loc["g00010x00011"]  # equidistant: earliest opening wins
    assert shared["treatment_order"] == 2 and shared["n_claims"] == 2
    assert len(cells) == 2 + 8 + 8 - 3  # three cells claimed by both windows
    assert (cells.groupby("treatment_order")["role"].apply(lambda s: (s == "centre").sum()) == 1).all()


def test_later_nearby_station_sets_censor_year():
    treatment = pd.DataFrame({
        "treatment_order": [1, 2, 3], "city_key": "c",
        "grid_id": ["g00010x00010", "g00010x00012", "g00030x00030"],
        "opening_month": ["2016-03", "2019-06", "2018-01"],
    })
    cells = treated_cells(treatment).set_index("grid_id")
    assert np.isnan(cells.loc["g00010x00010", "post_treatment_censor_year"])  # two cells from station 2
    assert cells.loc["g00010x00011", "post_treatment_censor_year"] == 2019  # station 1 ring, station 2 ring
    assert cells.loc["g00009x00011", "treatment_order"] == 1
    assert cells.loc["g00009x00011", "post_treatment_censor_year"] == 2019
    assert np.isnan(cells.loc["g00010x00009", "post_treatment_censor_year"])  # outside station 2's footprint
    assert cells.loc[cells["treatment_order"].eq(2), "post_treatment_censor_year"].isna().all()  # earlier, not later
    assert cells.loc[cells["treatment_order"].eq(3), "post_treatment_censor_year"].isna().all()


def test_line_addition_keeps_its_own_cells_and_censors_the_opening():
    treatment = pd.DataFrame({
        "treatment_order": [1, 2], "event_type": ["opening", "line_addition"], "city_key": "c",
        "grid_id": ["g00010x00010", "g00010x00010"], "opening_month": ["2015-06", "2020-12"],
    })
    cells = treated_cells(treatment)
    assert (cells.groupby("event_type").size() == 9).all()
    opening = cells.loc[cells["event_type"].eq("opening")]
    assert opening["post_treatment_censor_year"].eq(2020).all()
    assert cells.loc[cells["event_type"].eq("line_addition"), "post_treatment_censor_year"].isna().all()


def test_existing_station_donors_are_served_and_quiet_in_the_window():
    universe = pd.DataFrame({
        "grid_id": [f"g{r:05d}x{c:05d}" for r in range(10) for c in range(10)],
    })
    universe["station_containing_grid"] = universe["grid_id"].isin(["g00002x00002", "g00007x00007"])
    universe["nearest_station_event_id"] = np.where(universe["grid_id"].eq("g00002x00002"), "old",
                                                    np.where(universe["grid_id"].eq("g00007x00007"), "busy", None))
    stations = pd.DataFrame({"station_event_id": ["old", "busy"], "first_year": [2005.0, 2005.0],
                             "addition_year": [np.nan, 2019.0]})
    mask = existing_station_donors(universe, stations, 2020, 2016, 2025)
    chosen = set(universe.loc[mask, "grid_id"])
    assert len(chosen) == 9 and "g00002x00002" in chosen  # old station's 3x3
    assert "g00007x00007" not in chosen  # its station gains a line inside the window


def test_censoring_starts_at_the_later_station_anticipation_year():
    window = annual_window(2016)  # A = 1
    assert not censored(window, 1, censor_year=2019)  # 2017
    assert censored(window, 2, censor_year=2019)  # 2018: later station's anticipation year
    assert not censored(annual_window(2016, anticipation=0), 2, censor_year=2019)
    assert censored(monthly_window("2016-06"), 24, censor_year=2019)  # 2018-06


def test_donor_mask_applies_distance_threshold():
    universe = pd.DataFrame({
        "primary_spatial_exclusion_reason": ["eligible_spatial_donor"] * 3 + ["contains_station"],
        "known_station_contamination": [False, False, True, False],
        "nearest_station_polygon_distance_m": [2500.0, 3200.0, 5000.0, 0.0],
    })
    assert donor_mask(universe).tolist() == [False, True, False, False]


def test_donor_mask_excludes_persistent_water():
    universe = pd.DataFrame({
        "primary_spatial_exclusion_reason": ["eligible_spatial_donor"] * 3,
        "known_station_contamination": [False] * 3,
        "nearest_station_polygon_distance_m": [5000.0] * 3,
        "persistent_water": [False, True, None],
    })
    assert donor_mask(universe).tolist() == [True, False, True]


# ---------------------------------------------------------------- estimators


class _Statics:
    def __init__(self, n):
        self.values = np.zeros((n, 1))

    def matrix(self, opening_month):
        return self.values


def test_pseudo_treated_units_carry_their_own_grid_id():
    class Statics:
        grids = pd.Index([f"g{i}" for i in range(40)])

        def matrix(self, opening_month):
            return np.arange(40, dtype=float)[:, None]

    treated = pd.DataFrame({"unit_id": ["1:0:0"], "grid_id": ["g39"], "grid_pos": [39],
                            "opening_month": ["2020-06"], "opening_year": [2020], "is_fake": False})
    fakes = pseudo_treated_units(Statics(), treated, np.arange(39), "c", np.random.default_rng(0))
    assert len(fakes) == 2
    assert (fakes["grid_id"] == "g" + fakes["grid_pos"].astype(str)).all()
    assert fakes["source_unit_id"].eq("1:0:0").all()


def _panel(n_donors=80, effect=0.5, seed=0):
    rng = np.random.default_rng(seed)
    years = list(range(2012, 2025))
    level = rng.normal(size=n_donors + 1)
    trend = rng.normal(scale=0.05, size=n_donors + 1)
    values = level[:, None] + trend[:, None] * np.arange(len(years)) + rng.normal(
        scale=0.03, size=(n_donors + 1, len(years)))
    values[-1, years.index(2019):] += effect  # anticipation from 2019 for a 2020 opening
    return pd.DataFrame(values, columns=years)


def test_matching_recovers_anticipation_and_post_effects_with_flat_placebo():
    table = _panel()
    units = pd.DataFrame({"unit_id": ["1:0:0"], "city_key": "c", "opening_month": "2020-06",
                          "opening_year": 2020, "grid_pos": [80], "is_fake": False})
    window = annual_window(2020)
    control_set = select_controls({"y": table}, ("y",), np.arange(80), units, _Statics(81), window)
    assert isinstance(control_set, ControlSet) and control_set.controls.shape[1] == 15
    labels = matched_labels(table, "y", control_set, window).set_index("event_time")
    assert abs(labels.loc[-4, "label"]) < 0.15
    assert labels.loc[-1, "label"] == pytest.approx(0.5, abs=0.2)
    assert labels.loc[3, "label"] == pytest.approx(0.5, abs=0.2)
    assert np.isnan(labels.loc[5, "label"])  # 2025 is beyond the data and censored
    assert np.isfinite(labels.loc[1, "se"])
    assert labels.loc[3, "treated_change"] == pytest.approx(
        table.loc[80, 2023] - table.loc[80, [2017, 2018]].mean())
    assert {"label_m1", "label_m3", "label_m5", "label_m10"} <= set(labels.columns)


def test_gsc_adapter_recovers_effect_and_scores_held_out_placebo():
    pytest.importorskip("torch")
    table = _panel(n_donors=40, effect=1.0, seed=3)
    effects, status = synthetic_effects("gsc", table, 40, np.arange(40), annual_window(2020))
    assert status == "ok"
    assert effects[2] == pytest.approx(1.0, abs=0.25)
    assert abs(effects[-4]) < 0.25


def _cohort_panel(n_donors=60, n_targets=4, effect=1.0, seed=5):
    rng = np.random.default_rng(seed)
    years = list(range(2012, 2025))
    n = n_donors + n_targets
    factor = np.cumsum(rng.normal(scale=0.1, size=len(years)))
    loading = rng.normal(size=n)
    values = (rng.normal(size=n)[:, None] + loading[:, None] * factor[None, :]
              + rng.normal(scale=0.03, size=(n, len(years))))
    values[n_donors:, years.index(2019):] += effect
    return pd.DataFrame(values, columns=years)


@pytest.mark.parametrize("estimator", ["gsc", "mc"])
def test_cohort_synthetic_recovers_effects_for_every_target(estimator):
    pytest.importorskip("torch")
    table = _cohort_panel()
    targets = np.arange(60, 64)
    results = synthetic_cohort_effects(estimator, table, targets, np.arange(60), annual_window(2020))
    assert len(results) == 4
    for effects, status in results:
        assert status.startswith("ok")
        assert effects[2] == pytest.approx(1.0, abs=0.25)
        assert abs(effects[-4]) < 0.25


def test_cohort_gsc_rank_is_averaged_and_capped_per_target():
    pytest.importorskip("torch")
    from dataclasses import replace
    rng = np.random.default_rng(1)
    years = list(range(2012, 2025))
    factors = np.cumsum(rng.normal(scale=0.4, size=(len(years), 3)), axis=0)
    values = (rng.normal(size=62)[:, None] + rng.normal(size=(62, 3)) @ factors.T
              + rng.normal(scale=0.02, size=(62, len(years))))
    values[60:, years.index(2019):] += 1.0
    table = pd.DataFrame(values, columns=years)
    table.loc[61, [2012, 2013, 2014, 2015]] = np.nan  # only 2017 and 2018 left before treatment
    spec = replace(DEFAULT_SPEC, synthetic=replace(DEFAULT_SPEC.synthetic, min_pre_periods=2))
    results = synthetic_cohort_effects("gsc", table, np.array([60, 61]), np.arange(60), annual_window(2020), spec)
    assert [status for _, status in results] == ["ok rank=2", "ok rank=1"]  # short target falls back


def test_cohort_gsc_matches_single_target_fit():
    pytest.importorskip("torch")
    table = _cohort_panel(n_targets=1)
    window = annual_window(2020)
    (cohort, _), = synthetic_cohort_effects("gsc", table, np.array([60]), np.arange(60), window)
    single, _ = synthetic_effects("gsc", table, 60, np.arange(60), window)
    for r in single:
        assert cohort[r] == pytest.approx(single[r], abs=0.05)


def test_cohort_pool_never_contains_cohort_targets():
    units = pd.DataFrame({"grid_pos": [5, 7]})
    pools = np.array([[1, 2, 7, 3], [2, 5, 1, 4]])
    control_set = ControlSet(units, pools[:, :2], np.zeros((2, 2)), np.zeros((2, 2)), pools)
    pool = cohort_pool(control_set, 10)
    assert set(pool).isdisjoint({5, 7})
    assert list(pool[:2]) == [2, 1]  # nominated twice, 2 ranked higher on average
    assert len(cohort_pool(control_set, 2)) == 2


# ---------------------------------------------------------------- gates and release


def _gate_labels(signal: float, fake_bias: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fake in (False, True):
        for i in range(300):
            truth = 0.0 if fake else signal * (i % 10) / 10
            rows.append({"estimator": "match", "outcome": "daily_log", "transform": "normalized",
                         "anticipation": 1, "period_unit": "year", "kind": "post",
                         "is_fake": fake, "unit_id": f"{fake}{i}", "city_key": f"c{i % 8}",
                         "label": truth + fake_bias * fake + rng.normal(scale=0.2)})
    return pd.DataFrame(rows)


def test_gates_pass_signal_and_fail_bias():
    labels = _gate_labels(signal=2.0)
    features = pd.DataFrame({"x": [(i % 10) / 10 for i in range(300)] * 2},
                            index=[f"{f}{i}" for f in (False, True) for i in range(300)])
    good = gate_table(labels, features).iloc[0]
    assert good["status"] == "pass" and good["learnability_gap"] > 0.5
    biased = gate_table(_gate_labels(signal=2.0, fake_bias=0.5), features).iloc[0]
    assert biased["status"] == "fail"


def test_gates_mark_constant_labels_as_degenerate():
    labels = _gate_labels(signal=0.0)
    labels["label"] = 0.0
    assert gate_table(labels, None).iloc[0]["status"] == "degenerate"


def test_release_is_immutable(tmp_path):
    labels = _gate_labels(signal=1.0).assign(
        treatment_order=1, grid_id="g00000x00000", role="centre", d_row=0, d_col=0,
        distance_cells=0.0, n_claims=1, opening_month="2020-06", family="poi",
        event_time=1, se=0.1)
    gates = gate_table(labels, None)
    write_release(tmp_path / "rel", labels, gates)
    stored = pd.read_parquet(tmp_path / "rel" / "labels.parquet")
    assert not stored.empty and "gate_status" in stored
    with pytest.raises(FileExistsError):
        write_release(tmp_path / "rel", labels, gates)


def test_csv_reader_handles_byte_streams():
    data = io.BytesIO(b"lon,lat,typecode,extra\n1,2,50100,x\n,3,050100,y\n")
    frame = poi_rebuild._read_csv(data)
    assert len(frame) == 1 and frame["typecode"].iloc[0] == "50100"


def test_spec_has_no_ndbi_outcome():
    assert not [o for o in DEFAULT_SPEC.outcomes if o.family == "ndbi"]


def test_gsc_skips_poi_cohorts_without_an_untreated_year_from_the_new_source():
    from urban_intervention.causal.pipeline import synthetic_estimators

    poi = next(o for o in DEFAULT_SPEC.outcomes if o.family == "poi")
    viirs = next(o for o in DEFAULT_SPEC.outcomes if o.family == "viirs")
    both = ("match", "gsc", "mc")
    assert synthetic_estimators(both, poi, 2019, 1) == ["mc"]  # last untreated year 2017
    assert synthetic_estimators(both, poi, 2020, 1) == ["gsc", "mc"]  # 2018 is untreated
    assert synthetic_estimators(both, viirs, 2018, 1) == ["gsc", "mc"]


def test_run_city_includes_real_line_addition_units_in_features(tmp_path, monkeypatch):
    from urban_intervention.causal import pipeline

    years = list(range(2012, 2025))
    grids = [f"g00000x{i:05d}" for i in range(40)]
    universe = pd.DataFrame({
        "grid_id": grids,
        "nearest_station_polygon_distance_m": [0.0, 0.0] + [0.0] * 10 + [5000.0] * 28,
        "primary_spatial_exclusion_reason": ["treated"] * 12 + ["eligible_spatial_donor"] * 28,
        "known_station_contamination": [False] * 40,
        "station_containing_grid": [True, True] + [True] * 10 + [False] * 28,
        "nearest_station_event_id": ["s_open", "s_add"] + [f"s_old_{i}" for i in range(10)] + [""] * 28,
        "water_persistent": [False] * 40,
    })
    (tmp_path / "data/active/causal/grid_universe").mkdir(parents=True)
    universe.to_parquet(tmp_path / "data/active/causal/grid_universe/c1.parquet")

    stations = pd.DataFrame({
        "station_event_id": ["s_open", "s_add"] + [f"s_old_{i}" for i in range(10)],
        "first_year": [2020.0, 2010.0] + [2010.0] * 10,
        "addition_year": [np.nan, 2020.0] + [np.nan] * 10,
    })

    class _DummyStatics:
        def __init__(self, *args, **kwargs):
            self.grids = grids
            self._mat = np.ones((len(grids), 2), dtype=float)

        def matrix(self, month: str):
            return self._mat

    raw_tables = {
        o: pd.DataFrame(np.ones((len(grids), len(years)), dtype=float), index=grids, columns=years)
        for o in pipeline.MATCH_OUTCOMES
    }
    monkeypatch.setattr(pipeline, "StaticFeatures", _DummyStatics)
    monkeypatch.setattr(pipeline, "city_panels", lambda *a, **k: {"raw": raw_tables, "normalized": raw_tables})
    monkeypatch.setattr(pipeline, "_station_years", lambda *a, **k: stations)
    monkeypatch.setattr(pipeline, "_label_outcomes", lambda spec: [spec.outcome("viirs_avg_asinh")])

    cells = pd.DataFrame([
        {"unit_id": "1:0:0", "treatment_order": 1, "event_type": "opening", "city_key": "c1",
         "grid_id": grids[0], "role": "centre", "d_row": 0, "d_col": 0, "distance_cells": 0.0,
         "n_claims": 1, "opening_month": "2020-06", "opening_year": 2020, "post_treatment_censor_year": np.nan},
        {"unit_id": "2:0:0", "treatment_order": 2, "event_type": "line_addition", "city_key": "c1",
         "grid_id": grids[1], "role": "centre", "d_row": 0, "d_col": 0, "distance_cells": 0.0,
         "n_claims": 1, "opening_month": "2020-06", "opening_year": 2020, "post_treatment_censor_year": np.nan},
    ])
    from dataclasses import replace

    labels, features = pipeline.run_city(
        tmp_path, "c1", cells, tmp_path / "unused.parquet",
        spec=DEFAULT_SPEC.variant(placebo=replace(DEFAULT_SPEC.placebo, per_city=3)),
        estimators=("match",),
    )
    assert "1:0:0" in features.index
    assert "2:0:0" in features.index
    assert set(labels.loc[~labels["is_fake"], "unit_id"]) <= set(features.index)
