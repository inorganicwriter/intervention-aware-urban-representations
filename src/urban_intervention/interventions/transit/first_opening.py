"""First-opening dates for transfer stations and the later line additions.

The merged station table sometimes dates a transfer station by the line that
reached it last (e.g. Xujiahui 2013 for Line 11, though Line 1 served it from
1995). A station is treated when it first opens, so ``opening_date`` becomes
the first-opening date and the replaced later date is kept as
``line_addition_date``, a separate intervention at an existing station.

Two pieces of evidence give an earlier date:

- the earliest date in the raw Wikidata records for the station;
- the station's own line neighbours: on one of its lines, at least two
  neighbouring stations that serve only that line opened more than a year
  before the recorded date. The station is then taken to have opened with that
  segment (the later of those neighbours' dates).

Only transfer stations (two or more lines) are corrected, and only when the
evidence is more than ``min_gap_days`` earlier. For a single-line station the
raw Wikidata date is often the line's first-section date, and an earlier
neighbour usually means a genuine infill station, so those dates stay.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from urban_intervention.text import normalize_station_name

MIN_GAP_DAYS = 365


def _split_lines(value: object) -> list[str]:
    return [p.strip() for p in str(value or "").replace("+", ";").split(";") if p.strip()]


def raw_wikidata_dates(root: Path, cities) -> pd.Series:
    """Earliest raw Wikidata opening date per (city_key, name key)."""
    parts = []
    for city in cities:
        path = Path(root) / city / f"{city}_metro_stations_wikidata.csv"
        if path.exists():
            frame = pd.read_csv(path, usecols=["station_name", "opening_date"])
            parts.append(frame.assign(city_key=city))
    if not parts:
        return pd.Series(dtype="datetime64[ns]")
    frame = pd.concat(parts, ignore_index=True)
    frame["key"] = frame["station_name"].map(normalize_station_name)
    frame["date"] = pd.to_datetime(frame["opening_date"], errors="coerce")
    return frame.dropna(subset=["date"]).groupby(["city_key", "key"])["date"].min()


def neighbour_dates(adjacency: pd.DataFrame, dates: pd.Series, min_gap_days: int = MIN_GAP_DAYS):
    """Per (city_key, key, line): dates of the station's single-line neighbours on that line."""
    adj = adjacency.assign(
        key=adjacency["station_name"].map(normalize_station_name),
        adj_key=adjacency["adj_station_name"].map(normalize_station_name),
    )
    n_lines = adj.groupby(["city_key", "key"])["line_label"].nunique()
    adj = adj.loc[[n_lines.get((c, k), 0) == 1 for c, k in zip(adj["city_key"], adj["adj_key"], strict=True)]]
    adj = adj.assign(adj_date=[dates.get((c, k)) for c, k in zip(adj["city_key"], adj["adj_key"], strict=True)])
    adj = adj.dropna(subset=["adj_date"])
    adj["adj_date"] = pd.to_datetime(adj["adj_date"])
    return adj.groupby(["city_key", "key", "line_label"])["adj_date"].agg(["size", "max", "min"])


def correct_first_openings(
    resolved: pd.DataFrame,
    raw_dates: pd.Series,
    adjacency: pd.DataFrame,
    min_gap_days: int = MIN_GAP_DAYS,
) -> pd.DataFrame:
    """Return the table with first-opening dates and line-addition columns."""
    out = resolved.copy()
    out["opening_date"] = pd.to_datetime(out["opening_date"])
    key = out["canonical_station_name"].map(normalize_station_name)
    dates = pd.Series(out["opening_date"].to_numpy(), index=pd.MultiIndex.from_arrays([out["city_key"], key]))
    dates = dates[~dates.index.duplicated()]
    neighbours = neighbour_dates(adjacency, dates, min_gap_days)
    by_station = {k: g.droplevel([0, 1]) for k, g in neighbours.groupby(level=[0, 1])}
    gap = pd.Timedelta(days=min_gap_days)

    first, reason = [], []
    for city, name_key, recorded, lines in zip(out["city_key"], key, out["opening_date"], out["lines"], strict=True):
        candidates = {"recorded": recorded}
        if len(_split_lines(lines)) < 2:
            first.append(recorded)
            reason.append("")
            continue
        raw = raw_dates.get((city, name_key))
        if raw is not None and pd.notna(raw):
            candidates["wikidata_earliest"] = raw
        station_lines = by_station.get((city, name_key))
        if station_lines is not None:
            for line, row in station_lines.iterrows():
                if row["size"] >= 2 and recorded - row["max"] > gap:
                    candidates.setdefault("line_neighbours", row["max"])
                    candidates["line_neighbours"] = min(candidates["line_neighbours"], row["max"])
        best = min(candidates, key=candidates.get)
        if recorded - candidates[best] > gap:
            first.append(candidates[best])
            reason.append(best)
        else:
            first.append(recorded)
            reason.append("")
    out["first_opening_date"] = pd.to_datetime(first)
    out["opening_date_correction"] = reason
    moved = out["first_opening_date"] < out["opening_date"]
    out["line_addition_date"] = out["opening_date"].where(moved)
    out["opening_date"] = out["first_opening_date"]
    out["opening_year"] = out["opening_date"].dt.year
    if "opening_month" in out:
        out["opening_month"] = out["opening_date"].dt.month.astype(float)
    if "opening_day" in out:
        out["opening_day"] = out["opening_date"].dt.day.astype(float)
    if "baseline_pre2010" in out:
        out["baseline_pre2010"] = out["opening_year"] < 2010
    out["opening_date"] = out["opening_date"].dt.strftime("%Y-%m-%d")
    out["line_addition_date"] = out["line_addition_date"].dt.strftime("%Y-%m-%d")
    return out.drop(columns="first_opening_date")
