"""Per-cell table for the representation model: units, targets, weights, inputs.

One row per labelled cell (real station centre/ring cells and pseudo-treated
cells) of a causal label run. Every input is cut at the end of opening year - 2,
one year before the anticipation year that the labels already treat as
affected.

* ``targets``: mean matching label over post-opening years 1-3 for the six
  primary outcomes (normalized POI groups, raw VIIRS). Openings up to 2021
  need at least two valid years (``sample="main"``); 2022-2023 openings keep
  what they have and form the time-extrapolation check.
* ``weight``: each station counts once. Its centre cell gets 0.5 and its valid
  ring cells share 0.5, so stations with many ring cells do not dominate and
  ring cells do not drown out centres. A pseudo-treated cell takes the weight
  its source cell would have.
* ``state`` (S, encoded into z): POI/VIIRS levels at opening-4..-2, their
  3x3-neighbourhood mean at -2, location, population at -2 and the transit
  network at the end of opening-2.
* ``treatment`` (T): opening year, station type, number of lines, and the
  accessibility gain of this station's own opening (same-day stations of the
  same line), which excludes later lines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {  # outcome -> transform used as label
    "activity_log": "normalized", "daily_log": "normalized", "leisure_log": "normalized",
    "business_log": "normalized", "public_log": "normalized", "viirs_avg_asinh": "raw",
}
POST_YEARS = (1, 2, 3)
MAIN_LAST_YEAR = 2021
HISTORY = (-4, -3, -2)
CUT = -2  # last input year relative to the opening year

UNIT_COLUMNS = ["unit_id", "city_key", "grid_id", "role", "d_row", "d_col", "distance_cells",
                "n_claims", "opening_month", "opening_year", "is_fake", "source_unit_id",
                "treatment_order"]


def cell_units(labels: pd.DataFrame) -> pd.DataFrame:
    """Unit metadata, one row per unit, with grid row/col and the station key."""
    units = labels.drop_duplicates("unit_id")[[c for c in UNIT_COLUMNS if c in labels]].copy()
    units["is_fake"] = units["is_fake"].fillna(False).astype(bool)
    units["grid_id"] = units["grid_id"].astype(str)
    rc = units["grid_id"].str.extract(r"^g(\d+)x(\d+)$").astype(int)
    units["row"], units["col"] = rc[0].to_numpy(), rc[1].to_numpy()
    # Real cells: their own station. Pseudo-treated cells: the station of the
    # real cell they were drawn for (``source_unit_id`` is "order:d_row:d_col").
    source = units["source_unit_id"].where(units["is_fake"], units["unit_id"]).astype(str)
    units["station_order"] = source.str.split(":").str[0].astype(int)
    units["station_key"] = units["city_key"] + ":" + units["station_order"].astype(str)
    return units.set_index("unit_id")


def cell_targets(labels: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Wide targets (one column per outcome), raw-change means and valid-year counts."""
    keep = (labels["estimator"].eq("match") & labels["anticipation"].eq(1)
            & labels["period_unit"].eq("year") & labels["kind"].eq("post")
            & labels["event_time"].isin(POST_YEARS))
    rows = labels.loc[keep]
    rows = rows.loc[rows["transform"].eq(rows["outcome"].map(TARGETS))]
    grouped = rows.groupby(["unit_id", "outcome"])
    mean = grouped["label"].mean().unstack()
    count = grouped["label"].count().unstack()
    change = (rows["treated_change"].where(rows["label"].notna())
              .groupby([rows["unit_id"], rows["outcome"]]).mean().unstack()
              if "treated_change" in rows else None)
    opening = units["opening_year"].reindex(mean.index)
    need = np.where(opening <= MAIN_LAST_YEAR, 2, 1)
    valid = count.ge(need[:, None])
    out = mean.where(valid).reindex(columns=list(TARGETS)).add_prefix("y:")
    out = out.join(count.reindex(columns=list(TARGETS)).fillna(0).astype(int).add_prefix("n:"))
    if change is not None:
        out = out.join(change.where(valid).reindex(columns=list(TARGETS)).add_prefix("change:"))
    return out


def station_weights(units: pd.DataFrame, has_target: pd.Series) -> pd.Series:
    """0.5 for the centre, 0.5 shared by the station's valid ring cells."""
    real = units.loc[~units["is_fake"] & has_target.reindex(units.index, fill_value=False)]
    n_ring = real.loc[real["role"].eq("ring")].groupby("station_key").size()
    has_centre = real.loc[real["role"].eq("centre")].groupby("station_key").size().gt(0)
    ring_share = np.where(units["station_key"].map(has_centre).eq(True), 0.5, 1.0)
    centre_share = np.where(units["station_key"].map(n_ring).fillna(0).gt(0), 0.5, 1.0)
    ring_n = units["station_key"].map(n_ring).fillna(1).clip(lower=1)
    weight = np.where(units["role"].eq("centre"), centre_share, ring_share / ring_n)
    return pd.Series(weight, index=units.index, name="weight").where(
        has_target.reindex(units.index, fill_value=False), 0.0)


def neighbourhood_mean(table: pd.DataFrame, grids: pd.Index, rows: np.ndarray, cols: np.ndarray,
                       year: np.ndarray) -> np.ndarray:
    """Mean over the 3x3 cells around (row, col) of ``table`` at ``year`` (NaN-aware)."""
    position = pd.Series(np.arange(len(grids)), index=grids)
    values = table.to_numpy(float)
    year_col = pd.Series(np.arange(table.shape[1]), index=table.columns)
    total = np.zeros(len(rows))
    count = np.zeros(len(rows))
    yc = year_col.reindex(year).to_numpy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            ids = [f"g{r + dr:05d}x{c + dc:05d}" for r, c in zip(rows, cols, strict=True)]
            pos = position.reindex(ids).to_numpy()
            ok = np.isfinite(pos) & np.isfinite(yc)
            v = np.full(len(rows), np.nan)
            v[ok] = values[pos[ok].astype(int), yc[ok].astype(int)]
            good = np.isfinite(v)
            total[good] += v[good]
            count[good] += 1
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def history_features(panels: dict[str, dict[str, pd.DataFrame]], grids: pd.Index,
                     units: pd.DataFrame) -> pd.DataFrame:
    """Own levels at opening-4..-2 and 3x3 mean at -2 of each target outcome."""
    position = pd.Series(np.arange(len(grids)), index=grids)
    pos = position.reindex(units["grid_id"]).to_numpy()
    ok = np.isfinite(pos)
    out = {}
    for outcome, transform in TARGETS.items():
        table = panels[transform][outcome]
        values = table.to_numpy(float)
        year_col = pd.Series(np.arange(table.shape[1]), index=table.columns)
        for rel in HISTORY:
            yc = year_col.reindex(units["opening_year"].to_numpy() + rel).to_numpy()
            v = np.full(len(units), np.nan)
            sel = ok & np.isfinite(yc)
            v[sel] = values[pos[sel].astype(int), yc[sel].astype(int)]
            out[f"{outcome}@{rel}"] = v
        out[f"{outcome}@{CUT}:nbr"] = neighbourhood_mean(
            table, grids, units["row"].to_numpy(), units["col"].to_numpy(),
            units["opening_year"].to_numpy() + CUT)
    return pd.DataFrame(out, index=units.index)


RADII_M = (500, 800, 1500)
EARTH_M = 6_371_000.0


def _xyz(lon_lat: np.ndarray) -> np.ndarray:
    lon, lat = np.radians(np.asarray(lon_lat, float)).T
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def _line_set(lines) -> frozenset:
    if not isinstance(lines, str):
        return frozenset()
    return frozenset(s.strip() for s in lines.replace("；", ";").split(";") if s.strip())


def _line_open_dates(stations: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Earliest opening_date per line, preferring stations without later line additions."""
    dates = pd.to_datetime(stations["opening_date"])
    no_add = stations["line_addition_date"].isna() if "line_addition_date" in stations else pd.Series(True, index=stations.index)
    first_no_add: dict[str, pd.Timestamp] = {}
    first_any: dict[str, pd.Timestamp] = {}
    for line_val, dt, clean in zip(stations["lines"], dates, no_add, strict=True):
        if pd.isna(dt):
            continue
        for line in _line_set(line_val):
            if line not in first_any or dt < first_any[line]:
                first_any[line] = dt
            if clean and (line not in first_no_add or dt < first_no_add[line]):
                first_no_add[line] = dt
    return {line: first_no_add.get(line, dt) for line, dt in first_any.items()}


def lines_at_date(stations: pd.DataFrame, cutoff: pd.Timestamp,
                  line_open_dates: dict[str, pd.Timestamp] | None = None) -> pd.Series:
    """Line set served by each station on or before ``cutoff`` without leaking later additions."""
    if stations.empty:
        return pd.Series(dtype=object, index=stations.index)
    lod = line_open_dates if line_open_dates is not None else _line_open_dates(stations)
    open_dt = pd.to_datetime(stations["opening_date"])
    add_dt = (pd.to_datetime(stations["line_addition_date"], errors="coerce")
              if "line_addition_date" in stations else pd.Series(pd.NaT, index=stations.index))
    same_day: dict[pd.Timestamp, set[str]] = {}
    for dt, line_val, adt in zip(open_dt, stations["lines"], add_dt, strict=True):
        if pd.notna(dt) and pd.isna(adt):
            same_day.setdefault(dt, set()).update(_line_set(line_val))
    result = []
    for line_val, odt, adt in zip(stations["lines"], open_dt, add_dt, strict=True):
        full = _line_set(line_val)
        if not full or pd.isna(adt) or adt <= cutoff:
            result.append(full)
            continue
        # Station gained a line after cutoff: exclude lines that opened after cutoff.
        kept = frozenset(l for l in full if lod.get(l, odt) <= cutoff)
        if len(kept) == len(full) and len(full) > 1:
            # An older line was extended here later; prefer lines opening on the station's opening day.
            day_match = frozenset(l for l in full if l in same_day.get(odt, ()))
            if 0 < len(day_match) < len(full):
                kept = day_match
            else:
                ordered = sorted(full, key=lambda l: (lod.get(l, odt), l))
                kept = frozenset(ordered[:-1])
        if not kept:
            earliest = min(full, key=lambda l: (lod.get(l, odt), l))
            kept = frozenset([earliest])
        result.append(kept)
    return pd.Series(result, index=stations.index, dtype=object)


def opening_lines(stations: pd.DataFrame) -> pd.Series:
    """Line set served by each station on its own first-opening date."""
    if stations.empty:
        return pd.Series(dtype=object, index=stations.index)
    lod = _line_open_dates(stations)
    open_dt = pd.to_datetime(stations["opening_date"])
    parts = []
    for dt, idx in stations.groupby(open_dt, dropna=False).groups.items():
        if pd.isna(dt):
            parts.append(stations.loc[idx, "lines"].map(_line_set))
        else:
            parts.append(lines_at_date(stations.loc[idx], dt, lod))
    return pd.concat(parts).reindex(stations.index)


def network_counts(stations: pd.DataFrame, points: np.ndarray,
                   line_sets: np.ndarray | None = None) -> pd.DataFrame:
    """Stations within 500/800/1500 m, lines within 1500 m and log distance to the nearest."""
    from scipy.spatial import cKDTree

    n = len(points)
    out = {f"stations_{r}m": np.zeros(n) for r in RADII_M}
    out["lines_in_1500m"] = np.zeros(n)
    out["log_dist_nearest_m"] = np.full(n, np.log1p(50_000.0))
    if stations.empty:
        return pd.DataFrame(out)
    station_xyz = _xyz(stations[["wgs84_lon", "wgs84_lat"]].to_numpy())
    point_xyz = _xyz(points)
    tree = cKDTree(station_xyz)
    chord, _ = tree.query(point_xyz, k=1)
    out["log_dist_nearest_m"] = np.log1p(np.minimum(2 * EARTH_M * np.arcsin(np.clip(chord / 2, 0, 1)), 50_000.0))
    if line_sets is None:
        line_sets = stations["lines"].map(_line_set).to_numpy()
    for i, js in enumerate(tree.query_ball_point(point_xyz, r=2 * np.sin(max(RADII_M) / (2 * EARTH_M)))):
        if not js:
            continue
        js = np.asarray(js)
        d = 2 * EARTH_M * np.arcsin(np.clip(np.linalg.norm(station_xyz[js] - point_xyz[i], axis=1) / 2, 0, 1))
        for r in RADII_M:
            out[f"stations_{r}m"][i] = (d <= r).sum()
        out["lines_in_1500m"][i] = len(frozenset().union(*line_sets[js]))
    return pd.DataFrame(out)


def network_state(stations: pd.DataFrame, units: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    """``net_*`` network counts at each unit's grid at the end of its opening year - 2."""
    stations = stations.assign(opening_date=pd.to_datetime(stations["opening_date"]))
    lod = _line_open_dates(stations)
    points = centroids.reindex(units["grid_id"].to_numpy())[["centroid_lon", "centroid_lat"]].to_numpy(float)
    parts = []
    for year, idx in units.groupby("opening_year").groups.items():
        cutoff = pd.Timestamp(f"{int(year) + CUT}-12-31")
        sel = units.index.get_indexer(idx)
        sub = stations.loc[stations["opening_date"] <= cutoff]
        sub_lines = lines_at_date(sub, cutoff, lod).to_numpy()
        counts = network_counts(sub, points[sel], line_sets=sub_lines)
        parts.append(counts.set_axis(idx))
    return pd.concat(parts).reindex(units.index).add_prefix("net_")


def transit_inputs(stations: pd.DataFrame, units: pd.DataFrame, centroids: pd.DataFrame,
                   events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Network state at the end of opening-2 (S) and the own-line accessibility gain (T).

    ``stations``: one city's canonical stations (``station_event_id``, ``lines``,
    ``wgs84_lon/lat``, ``opening_date``). ``centroids``: grid_id -> lon/lat.
    ``events``: treatment_order -> ``station_event_id``, ``opening_date``.
    The gain compares the network just before the opening day with that
    network plus the stations of the same line opening that day, so lines
    opened later never enter. Pseudo-treated cells take the gain their source
    cell would get (same offset from the source station).
    """
    stations = stations.assign(opening_date=pd.to_datetime(stations["opening_date"]))
    points = centroids.reindex(units["grid_id"].to_numpy())[["centroid_lon", "centroid_lat"]].to_numpy(float)
    state = network_state(stations, units, centroids)
    # Gain is evaluated on the real station's own cell (source cell for fakes).
    lod = _line_open_dates(stations)
    open_l = opening_lines(stations)
    lines = open_l.set_axis(stations["station_event_id"])
    source_rc = units[["station_order", "d_row", "d_col"]]
    gains = pd.DataFrame(0.0, index=units.index,
                         columns=[f"gain_{c}" for c in network_counts(stations.iloc[0:0], points[:0])])
    events = events.set_index("treatment_order")
    centre_grid = events["grid_id"].astype(str)
    for order, idx in units.groupby("station_order").groups.items():
        if order not in events.index:
            gains.loc[idx] = np.nan
            continue
        event = events.loc[order]
        day = pd.Timestamp(event["opening_date"])
        own = lines.get(event["station_event_id"], frozenset())
        before = stations.loc[stations["opening_date"] < day]
        same_day = stations.loc[stations["opening_date"].eq(day)]
        same_day_lines = lines_at_date(same_day, day, lod)
        new = same_day.loc[same_day_lines.map(lambda s, own=own: bool(s & own) or not own)]
        if event["station_event_id"] not in set(new["station_event_id"]):
            new = pd.concat([new, stations.loc[stations["station_event_id"].eq(event["station_event_id"])]])
        r0, c0 = (int(v) for v in centre_grid[order][1:].split("x"))
        cells = [f"g{r0 + int(dr):05d}x{c0 + int(dc):05d}" for dr, dc in
                 zip(source_rc.loc[idx, "d_row"], source_rc.loc[idx, "d_col"], strict=True)]
        pts = centroids.reindex(cells)[["centroid_lon", "centroid_lat"]].to_numpy(float)
        pre_lines = lines_at_date(before, day - pd.Timedelta(days=1), lod).to_numpy()
        post_stations = pd.concat([before, new])
        post_lines = lines_at_date(post_stations, day, lod).to_numpy()
        pre = network_counts(before, pts, line_sets=pre_lines)
        post = network_counts(post_stations, pts, line_sets=post_lines)
        diff = post - pre
        diff["log_dist_nearest_m"] = pre["log_dist_nearest_m"] - post["log_dist_nearest_m"]
        gains.loc[idx] = diff.add_prefix("gain_").to_numpy()
    return state, gains


def grid_values(path: Path, grid_ids: pd.Series, columns: list[str]) -> pd.DataFrame:
    table = pd.read_parquet(path)
    table["grid_id"] = table["grid_id"].astype(str)
    return table.set_index("grid_id")[columns].reindex(grid_ids.to_numpy()).set_axis(grid_ids.index)


def population_at(path: Path, units: pd.DataFrame) -> pd.Series:
    pop = pd.read_parquet(path, columns=["grid_id", "year", "pop_count"])
    pop["grid_id"] = pop["grid_id"].astype(str)
    pop = pop.set_index(["grid_id", "year"])["pop_count"]
    key = pd.MultiIndex.from_arrays([units["grid_id"], units["opening_year"] + CUT])
    return pd.Series(np.log1p(pop.reindex(key).to_numpy(float)), index=units.index, name="population_log")


def streetview_inputs(features: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Street-view inputs of each unit from its station's centre cell, cut at opening-2.

    ``features``: one row per panorama (``city_key, grid_id, capture_month,
    feature``). Street view exists only at station centre cells, so every
    real cell of a station shares the centre cell's panoramas; pseudo-treated
    cells have none and stay NaN. Columns: ``sv_mean_*`` (mean feature),
    ``sv_last_*`` (mean of the latest capture year), ``sv_log_count`` and
    ``sv_lag_years`` (opening year minus the latest capture year).
    """
    f = features.assign(capture_year=pd.to_datetime(features["capture_month"]).dt.year)
    matrix = np.stack(f["feature"].to_numpy()).astype(np.float32)
    dim = matrix.shape[1]
    centre = units.loc[~units["is_fake"].astype(bool)]
    centre_grid = [f"g{r - dr:05d}x{c - dc:05d}" for r, c, dr, dc in
                   zip(centre["row"], centre["col"], centre["d_row"], centre["d_col"], strict=True)]
    keys = pd.DataFrame({"city_key": centre["city_key"].to_numpy(), "grid_id": centre_grid,
                         "last": (centre["opening_year"] + CUT).to_numpy()}, index=centre.index)
    rows = f.groupby(["city_key", "grid_id"]).indices
    out = np.full((len(units), 2 * dim + 2), np.nan, np.float32)
    position = pd.Series(np.arange(len(units)), index=units.index)
    years = f["capture_year"].to_numpy()
    cache: dict[tuple, np.ndarray] = {}
    for unit, (city, grid, last) in zip(keys.index, keys.itertuples(index=False), strict=True):
        key = (city, grid, int(last))
        if key not in cache:
            idx = rows.get((city, grid))
            vec = np.full(2 * dim + 2, np.nan, np.float32)
            if idx is not None:
                idx = idx[years[idx] <= last]
                if len(idx):
                    latest = years[idx].max()
                    vec[:dim] = matrix[idx].mean(0)
                    vec[dim:2 * dim] = matrix[idx[years[idx] == latest]].mean(0)
                    vec[-2] = np.log1p(len(idx))
                    vec[-1] = last - CUT - latest
            cache[key] = vec
        out[position[unit]] = cache[key]
    columns = ([f"sv_mean_{i}" for i in range(dim)] + [f"sv_last_{i}" for i in range(dim)]
               + ["sv_log_count", "sv_lag_years"])
    return pd.DataFrame(out, index=units.index, columns=columns)


def shuffle_by_station(table: pd.DataFrame, cells: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Give every station the street view of another station in the same city (derangement)."""
    rng = np.random.default_rng(seed)
    real = cells.loc[~cells["is_fake"]]
    has = table["sv_log_count"].reindex(real.index).notna()
    first = real.loc[has].groupby("station_key").head(1)
    donor = {}
    for _, group in first.groupby("city_key"):
        keys = group["station_key"].to_numpy()
        idx = group.index.to_numpy()
        if len(keys) < 2:
            continue
        perm = rng.permutation(len(keys))
        # Cyclic shift of a random permutation guarantees zero fixed points.
        shifted = np.roll(perm, 1)
        donor.update(zip(keys[perm], idx[shifted], strict=True))
    source = real["station_key"].map(donor).dropna()
    out = table.copy()
    out.loc[source.index] = table.loc[source.to_numpy()].to_numpy()
    return out


# --- multi-task targets, neighbour tokens and pretraining targets -----------------

ALL_POST_YEARS = (1, 2, 3, 4, 5)
ESTIMATORS = ("match", "gsc", "mc")
BASELINE_YEARS = (-3, -2)  # matching window (anticipation 1): the labels' baseline
NEIGHBOUR_OFFSETS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def target_columns(passed: set[tuple[str, str]]) -> list[str]:
    """``t:{estimator}:{outcome}:{k}`` for every gate-passing estimator/outcome."""
    return [f"t:{e}:{o}:{k}" for e in ESTIMATORS for o in TARGETS for k in ALL_POST_YEARS if (e, o) in passed]


def cell_multitargets(labels: pd.DataFrame, units: pd.DataFrame, passed: set[tuple[str, str]]) -> pd.DataFrame:
    """Post-year labels per estimator, outcome and year 1-5, plus the matching SE.

    Only estimator/outcome pairs in ``passed`` (gate status pass) are kept;
    GSC and matrix completion carry no SE.
    """
    keep = (labels["anticipation"].eq(1) & labels["period_unit"].eq("year") & labels["kind"].eq("post")
            & labels["event_time"].isin(ALL_POST_YEARS))
    rows = labels.loc[keep]
    rows = rows.loc[rows["transform"].eq(rows["outcome"].map(TARGETS))]
    rows = rows.loc[[(e, o) in passed for e, o in zip(rows["estimator"], rows["outcome"], strict=True)]]
    key = "t:" + rows["estimator"] + ":" + rows["outcome"] + ":" + rows["event_time"].astype(int).astype(str)
    wide = rows.assign(key=key).pivot_table(index="unit_id", columns="key", values="label", aggfunc="mean")
    wide = wide.reindex(index=units.index, columns=target_columns(passed))
    match = rows.loc[rows["estimator"].eq("match")]
    se_key = "se:" + match["outcome"] + ":" + match["event_time"].astype(int).astype(str)
    se = match.assign(key=se_key).pivot_table(index="unit_id", columns="key", values="se", aggfunc="mean")
    se_cols = [f"se:{o}:{k}" for o in TARGETS for k in ALL_POST_YEARS if ("match", o) in passed]
    return wide.join(se.reindex(index=units.index, columns=se_cols))


def neighbour_histories(panels: dict[str, dict[str, pd.DataFrame]], grids: pd.Index,
                        units: pd.DataFrame) -> pd.DataFrame:
    """Levels at opening-4..-2 of the eight neighbours: ``nb{j}:{outcome}@{rel}``."""
    position = pd.Series(np.arange(len(grids)), index=grids)
    out = {}
    rows, cols = units["row"].to_numpy(), units["col"].to_numpy()
    for j, (dr, dc) in enumerate(NEIGHBOUR_OFFSETS):
        ids = [f"g{r + dr:05d}x{c + dc:05d}" for r, c in zip(rows, cols, strict=True)]
        pos = position.reindex(ids).to_numpy()
        ok = np.isfinite(pos)
        for outcome, transform in TARGETS.items():
            table = panels[transform][outcome]
            values = table.to_numpy(float)
            year_col = pd.Series(np.arange(table.shape[1]), index=table.columns)
            for rel in HISTORY:
                yc = year_col.reindex(units["opening_year"].to_numpy() + rel).to_numpy()
                v = np.full(len(units), np.nan)
                sel = ok & np.isfinite(yc)
                v[sel] = values[pos[sel].astype(int), yc[sel].astype(int)]
                out[f"nb{j}:{outcome}@{rel}"] = v
    return pd.DataFrame(out, index=units.index, dtype=np.float32)


def pretrain_targets(panels: dict[str, dict[str, pd.DataFrame]], grids: pd.Index, units: pd.DataFrame,
                     donors: np.ndarray) -> pd.DataFrame:
    """Untreated dynamics in the labels' units: ``d:{outcome}:{k}``.

    For a cell with pseudo opening year ``o``: its change from the matching
    window (o-3, o-2) to o+k, minus the mean of the same change over all of the
    city's spatial donors (``donors``: boolean mask over ``grids``), which is
    what the matched controls subtract from a treated cell.
    """
    position = pd.Series(np.arange(len(grids)), index=grids)
    pos = position.reindex(units["grid_id"]).to_numpy()
    ok = np.isfinite(pos)
    years = units["opening_year"].to_numpy()
    out = {}
    for outcome, transform in TARGETS.items():
        table = panels[transform][outcome]
        values = table.to_numpy(float)
        col = {y: i for i, y in enumerate(table.columns)}
        for k in ALL_POST_YEARS:
            v = np.full(len(units), np.nan)
            for year in np.unique(years):
                base = [col.get(int(year) + b) for b in BASELINE_YEARS]
                post = col.get(int(year) + k)
                if post is None or any(b is None for b in base):
                    continue
                change = values[:, post] - np.nanmean(values[:, base], axis=1)
                city_mean = np.nanmean(change[donors])
                sel = ok & (years == year)
                v[sel] = change[pos[sel].astype(int)] - city_mean
            out[f"d:{outcome}:{k}"] = v
    return pd.DataFrame(out, index=units.index, dtype=np.float32)
