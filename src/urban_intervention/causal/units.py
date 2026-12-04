"""Treated centre and ring cells, the donor pool, and static covariates.

Each station event contributes its own 500 m grid (``centre``) and, when
enabled, the eight surrounding grids (``ring``). A cell claimed by several
stations belongs to the nearest centre, ties going to the earliest opening and
then the lowest treatment order; a cell that is any station's centre never
serves as a ring cell. ``n_claims`` keeps the number of station windows that
cover the cell as an intervention-intensity input. Cells from one station
share a shock, so inference and cross-validation group by station and city.

``post_treatment_censor_year`` is the year of the first later event (a new
station or a line added to an existing one) whose centre-and-ring footprint
covers the cell. From that year minus the anticipation length the cell also
carries the later event's effect, so those periods are not labelled (see
``timing.censored``).

``event_type`` separates first openings (``opening``) from lines added to an
existing transfer station (``line_addition``). Cells are owned within each
type, so a line addition keeps its own centre and ring; censoring looks across
both types. Line additions are compared with other existing-station cells
(``existing_station_donors``), never with grids far from the network.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec


def grid_rc(grid_ids: pd.Series) -> pd.DataFrame:
    rc = grid_ids.astype(str).str.extract(r"^g(\d+)x(\d+)$")
    if rc.isna().any().any():
        raise ValueError("grid_id must look like g{row:05d}x{col:05d}")
    return rc.astype(int).rename(columns={0: "row", 1: "col"})


def grid_id(row: int, col: int) -> str:
    return f"g{int(row):05d}x{int(col):05d}"


def treated_cells(treatment: pd.DataFrame, spec: DesignSpec = DEFAULT_SPEC) -> pd.DataFrame:
    """One row per treated cell with its owning station and ring offset."""
    events = treatment.copy()
    if "event_type" not in events:
        events["event_type"] = "opening"
    events["treatment_order"] = events["treatment_order"].astype(int)
    events["city_key"] = events["city_key"].astype(str)
    events["opening_month"] = events["opening_month"].astype(str).str[:7]
    events = events.join(grid_rc(events["grid_id"]))
    offsets = [(0, 0), *(spec.units.ring_offsets if spec.units.include_ring else ())]
    claims = []
    for event in events.itertuples(index=False):
        for d_row, d_col in offsets:
            claims.append(
                (event.city_key, event.row + d_row, event.col + d_col, event.treatment_order,
                 d_row, d_col, event.opening_month, event.event_type)
            )
    frame = pd.DataFrame(
        claims, columns=["city_key", "row", "col", "treatment_order", "d_row", "d_col", "opening_month",
                         "event_type"]
    )
    frame["role"] = np.where((frame["d_row"] == 0) & (frame["d_col"] == 0), "centre", "ring")
    frame["distance_cells"] = np.hypot(frame["d_row"], frame["d_col"])
    key = ["city_key", "row", "col"]
    frame["n_claims"] = frame.groupby([*key, "event_type"])["treatment_order"].transform("nunique")
    claims_all = frame[[*key, "opening_month"]].assign(claim_year=frame["opening_month"].str[:4].astype(int))
    owner_key = [*key, "event_type"]
    centres = set(map(tuple, frame.loc[frame["role"].eq("centre"), owner_key].to_numpy()))
    if spec.units.exclude_other_centres_from_ring:
        is_other_centre = [
            (c, r, k, t) in centres and role == "ring"
            for c, r, k, t, role in zip(frame["city_key"], frame["row"], frame["col"], frame["event_type"],
                                        frame["role"], strict=False)
        ]
        frame = frame.loc[~np.asarray(is_other_centre, dtype=bool)]
    frame = frame.sort_values(
        [*owner_key, "distance_cells", "opening_month", "treatment_order"], kind="stable"
    ).drop_duplicates(owner_key, keep="first")
    frame["grid_id"] = [grid_id(r, c) for r, c in zip(frame["row"], frame["col"], strict=False)]
    frame["opening_year"] = frame["opening_month"].str[:4].astype(int)
    own = frame[[*key, "opening_year"]].drop_duplicates()
    later = claims_all.merge(own, on=key)
    later = later.loc[later["claim_year"] > later["opening_year"]].groupby([*key, "opening_year"])["claim_year"].min()
    frame["post_treatment_censor_year"] = pd.to_numeric(
        frame.set_index([*key, "opening_year"]).index.map(later), errors="coerce").astype(float)
    if "post_treatment_censor_year" in events:
        listed = pd.to_numeric(
            frame["treatment_order"].map(events.set_index("treatment_order")["post_treatment_censor_year"]),
            errors="coerce").astype(float)
        frame["post_treatment_censor_year"] = np.fmin(frame["post_treatment_censor_year"], listed)
    frame["unit_id"] = (
        frame["treatment_order"].astype(str) + ":" + frame["d_row"].astype(str) + ":" + frame["d_col"].astype(str)
    )
    columns = ["unit_id", "treatment_order", "event_type", "city_key", "grid_id", "role", "d_row", "d_col",
               "distance_cells", "n_claims", "opening_month", "opening_year", "post_treatment_censor_year"]
    return frame[columns].sort_values(["treatment_order", "d_row", "d_col"]).reset_index(drop=True)


def existing_station_donors(universe: pd.DataFrame, stations: pd.DataFrame, opening_year: int,
                            first_pre_year: int, last_post_year: int,
                            spec: DesignSpec = DEFAULT_SPEC) -> np.ndarray:
    """Cells already served by a station and untouched by any event in the window.

    ``stations`` has ``station_event_id``, ``first_year`` and ``addition_year``
    (NaN without a line addition). A cell qualifies when a covering station
    opened before ``first_pre_year`` (so every pre-period is already treated)
    and no covering station opens or gains a line from ``first_pre_year`` to
    ``last_post_year``. Station cells come from ``station_containing_grid``.
    """
    del opening_year
    rc = grid_rc(universe["grid_id"])
    contains = universe["station_containing_grid"].fillna(False).astype(bool).to_numpy()
    hosts = pd.DataFrame({"row": rc["row"].to_numpy()[contains], "col": rc["col"].to_numpy()[contains],
                          "station_event_id": universe["nearest_station_event_id"].to_numpy()[contains]})
    hosts = hosts.merge(stations, on="station_event_id", how="inner")
    offsets = [(0, 0), *(spec.units.ring_offsets if spec.units.include_ring else ())]
    cover = pd.concat([hosts.assign(row=hosts["row"] + dr, col=hosts["col"] + dc) for dr, dc in offsets])
    events = pd.concat([cover[["row", "col", "first_year"]].rename(columns={"first_year": "year"}),
                        cover[["row", "col", "addition_year"]].rename(columns={"addition_year": "year"})])
    events = events.dropna()
    busy = events.loc[events["year"].between(first_pre_year, last_post_year), ["row", "col"]]
    served = cover.loc[cover["first_year"] < first_pre_year, ["row", "col"]]
    position = pd.Series(np.arange(len(rc)), index=pd.MultiIndex.from_frame(rc))
    mask = np.zeros(len(rc), dtype=bool)
    mask[position.reindex(pd.MultiIndex.from_frame(served)).dropna().astype(int).to_numpy()] = True
    mask[position.reindex(pd.MultiIndex.from_frame(busy)).dropna().astype(int).to_numpy()] = False
    return mask


def donor_mask(universe: pd.DataFrame, spec: DesignSpec = DEFAULT_SPEC) -> np.ndarray:
    """Never-treated land grids beyond the donor exclusion distance from any station.

    Persistent water (sea, lakes, wide rivers; ``persistent_water`` in the
    universe) cannot receive a station, so it is never a control.
    """
    distance = pd.to_numeric(universe["nearest_station_polygon_distance_m"], errors="coerce")
    water = universe.get("persistent_water", pd.Series(False, index=universe.index))
    return (
        universe["primary_spatial_exclusion_reason"].eq("eligible_spatial_donor")
        & ~universe["known_station_contamination"].fillna(False).astype(bool)
        & ~water.fillna(False).astype(bool)
        & distance.ge(spec.units.donor_min_station_distance_m)
    ).to_numpy()


class StaticFeatures:
    """Location plus opening-month transit snapshot covariates aligned to city grids.

    Standardized with donor-grid statistics of the same snapshot, so treated
    grids and candidates are compared on the pre-opening network.
    """

    TRANSIT = ("dist_nearest_station_m", "stations_500m", "stations_800m", "stations_1500m",
               "lines_in_1500m", "network_closeness")
    LOCATION = ("dist_main_km", "dist_nearest_subcentre_km", "dist_nearest_centre_km")

    def __init__(self, root: Path, city: str, grids: pd.Index, donor: np.ndarray,
                 spec: DesignSpec = DEFAULT_SPEC):
        self.root, self.city, self.grids, self.donor = Path(root), city, grids, donor
        wanted = set(spec.matching.static_covariates)
        self.transit_columns = [c for c in self.TRANSIT if c in wanted]
        location_columns = [c for c in self.LOCATION if c in wanted]
        location = pd.read_parquet(
            self.root / "data/active/curated/location_features" / f"{city}_location.parquet"
        )
        location["grid_id"] = location["grid_id"].astype(str)
        self.location = location.set_index("grid_id")[location_columns].reindex(grids).to_numpy(float)
        self._cache: dict[str, np.ndarray | None] = {}

    def matrix(self, opening_month: str) -> np.ndarray | None:
        month = str(opening_month)[:7]
        if month not in self._cache:
            path = self.root / "data/active/causal/transit_snapshots" / self.city / f"{month}.parquet"
            if not path.exists():
                self._cache[month] = None
            else:
                snap = pd.read_parquet(path)
                snap["grid_id"] = snap["grid_id"].astype(str)
                transit = snap.set_index("grid_id")[self.transit_columns].reindex(self.grids)
                values = np.log1p(np.clip(np.column_stack([transit.to_numpy(float), self.location]), 0, None))
                donors = values[self.donor]
                mean = np.nanmean(donors, axis=0)
                std = np.nanstd(donors, axis=0)
                std = np.where(std > 1e-9, std, 1.0)
                self._cache[month] = np.nan_to_num((values - mean) / std, nan=0.0)
        return self._cache[month]
