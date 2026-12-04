"""Harmonized grid x period outcome panels.

Every city panel covers the full grid universe. POI grids without records are
zero counts (the raw sources list only grids that have POIs); a year before an
outcome's ``first_valid_year`` is missing for that outcome only. POI is
mapped by mid-rank onto the city's reference-year distribution, which
removes source-coverage jumps while keeping each grid's within-city position.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec

YEARS = tuple(range(2012, 2025))


def quantile_normalize(wide: pd.DataFrame, reference_period) -> pd.DataFrame:
    """Map each period's distribution onto the reference period's by mid-rank."""
    if reference_period not in wide.columns:
        return wide.copy()
    reference = np.sort(wide[reference_period].dropna().to_numpy(dtype=float))
    if len(reference) == 0:
        return wide.copy()
    out = wide.astype(float).copy()
    for period in wide.columns:
        column = wide[period]
        valid = column.notna()
        if not valid.any():
            continue
        ranks = column[valid].rank(method="average").to_numpy(dtype=float)
        out.loc[valid, period] = np.quantile(reference, (ranks - 0.5) / valid.sum())
    return out


def poi_outcome_tables(
    counts: pd.DataFrame, grids: pd.Index, spec: DesignSpec = DEFAULT_SPEC, years=YEARS,
    gaps: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Raw (un-normalized) POI outcome tables from rebuilt class counts.

    ``gaps`` (``year, poi_class``; ``poi_gaps.csv`` for this city) marks
    class-years the source lacks: missing for every grid, and for every
    outcome built from that class, instead of zero.
    """
    def wide(column: str) -> pd.DataFrame:
        if column not in counts:
            table = pd.DataFrame(0.0, index=grids, columns=list(years))
        else:
            table = counts.pivot_table(index="grid_id", columns="year", values=column, aggfunc="sum")
            table = table.reindex(index=grids, columns=list(years)).fillna(0.0)
        if gaps is not None and len(gaps):
            missing = [y for y in gaps.loc[gaps["poi_class"].eq(column), "year"] if y in table.columns]
            table.loc[:, missing] = np.nan
        return table

    groups = {name: wide(name) for name in spec.poi_group_prefixes}
    tables = {
        "activity_log": np.log1p(sum(groups.values())),
        **{f"{name}_log": np.log1p(table) for name, table in groups.items() if name != "auto"},
        "bus_log": np.log1p(wide("bus")),
        "parking_log": np.log1p(wide("parking")),
        "office_log": np.log1p(wide("office")),
        "rail_log": np.log1p(wide("rail")),
    }
    for name, table in tables.items():
        try:
            first = spec.outcome(name).first_valid_year
        except KeyError:
            continue
        table.loc[:, [y for y in table.columns if y < first]] = np.nan
    return tables


def normalize_tables(tables: dict[str, pd.DataFrame], spec: DesignSpec = DEFAULT_SPEC):
    out = {}
    for name, table in tables.items():
        try:
            rule = spec.outcome(name).normalization
        except KeyError:
            rule = "none"
        out[name] = (
            quantile_normalize(table, spec.reference_year) if rule == "city_year_quantile" else table
        )
    return out


def viirs_annual_table(path: Path, grids: pd.Index, years=YEARS) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=["grid_id", "year", "avg_rad"])
    frame["grid_id"] = frame["grid_id"].astype(str)
    frame["value"] = np.arcsinh(pd.to_numeric(frame["avg_rad"], errors="coerce"))
    return frame.pivot_table(index="grid_id", columns="year", values="value").reindex(
        index=grids, columns=list(years)
    )


def viirs_monthly_table(root: Path, city: str, grids: pd.Index, first="2012-01", last="2024-12"):
    """Monthly asinh radiance from the canonical partitioned cache (server)."""
    from urban_intervention.causal.gpu.panel_builder import read_monthly_viirs

    months = pd.date_range(first, last, freq="MS")
    frame = read_monthly_viirs(Path(root), city, months, set(grids))
    if frame.empty:
        raise FileNotFoundError(f"No monthly VIIRS partitions for {city} under {root}")
    frame["period"] = pd.to_datetime(frame["period"]).dt.to_period("M")
    return frame.pivot_table(index="grid_id", columns="period", values="viirs_avg_asinh").reindex(
        index=grids, columns=months.to_period("M")
    )


def city_panels(
    root: Path,
    city: str,
    grids: pd.Index,
    poi_counts_path: Path,
    spec: DesignSpec = DEFAULT_SPEC,
) -> dict[str, dict[str, pd.DataFrame]]:
    """``{"raw": tables, "normalized": tables}`` of annual outcome tables."""
    root = Path(root)
    counts = pd.read_parquet(poi_counts_path)
    counts["grid_id"] = counts["grid_id"].astype(str)
    gaps_path = Path(poi_counts_path).parent / "poi_gaps.csv"
    gaps = None
    if gaps_path.exists():
        gaps = pd.read_csv(gaps_path)
        gaps = gaps.loc[gaps["city_key"].eq(city)]
    raw = poi_outcome_tables(counts, grids, spec, gaps=gaps)
    raw["viirs_avg_asinh"] = viirs_annual_table(
        root / "data/active/curated/viirs_annual_aggregated" / f"{city}_viirs_annual.parquet", grids
    )
    return {"raw": raw, "normalized": normalize_tables(raw, spec)}
