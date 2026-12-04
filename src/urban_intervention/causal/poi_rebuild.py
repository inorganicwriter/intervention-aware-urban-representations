"""Rebuild grid-year POI counts from raw Amap records by type code.

The earlier POI panel kept only the Amap top-level category name. This
rebuild classifies every record by its six-digit type code instead, which

* is stable across the 2012-2017 city CSVs and the 2018+ national FileGDBs,
* separates metro/light-rail stations and their exits (type 1505/1506, which
  appear because the station itself is built) from bus stops (1507) and
  parking (1509) inside the transport class, and
* maps records onto our own groups (``spec.POI_GROUP_PREFIXES``).

Raw sources: zipped FileGDBs are unpacked one at a time to a temporary folder
(GDAL's ``/vsizip/`` makes whole-layer reads take tens of minutes); ``.rar``
archives must be extracted beforehand into ``extracted_root``
(``scripts/causal/extract_poi_rars.sh``). Categories made only of excluded
classes are never read. Every release is brought to WGS84 (see
``GEOMETRY_DATUM``); the 2020 release has no type-code field, so its codes come
from category names via a lookup built from the 2019 and 2021 releases (the
same lookup fills blank codes in other releases, e.g. 2021).

Supplier defects are handled, not hidden. A category file sometimes carries a
city's records of *other* categories in place of its own (2023 公司企业:
Chongqing and Chengdu hold transport, education and government records copied
from those files). Records whose top-level category does not match their file
are dropped (they are counted from their own file), and a city whose share of
such records in a file is large gets a *gap*: the classes that file feeds are
missing (NaN) for that city-year in ``poi_gaps.csv``, never zero.

Output is a resumable per-year count table and a per-city panel; grids without
records are written as zero counts by the panel builder, never dropped.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec

CSV_YEARS = range(2012, 2018)
GDB_YEARS = range(2018, 2025)
CSV_COLUMNS = ["lon", "lat", "typecode"]


# ---------------------------------------------------------------- taxonomy


def normalize_typecodes(values: pd.Series) -> pd.Series:
    """First code of multi-code records, as a zero-padded six-digit string.

    CSV readers turn ``050100`` into ``50100``; multi-category records join
    codes with ``|`` or ``;``.
    """
    text = values.astype(str).str.strip().str.split(r"[|;]", regex=True).str[0]
    text = text.str.replace(r"\.0$", "", regex=True)
    valid = text.str.fullmatch(r"\d{1,6}")
    return text.where(valid, "").str.zfill(6).where(valid, "")


def poi_class_table(spec: DesignSpec = DEFAULT_SPEC) -> dict[str, str]:
    """Two- and four-digit prefix -> class name lookup."""
    table: dict[str, str] = {}
    for name, prefixes in spec.poi_group_prefixes.items():
        table.update({p: name for p in prefixes})
    for name, prefixes in spec.other_class_prefixes.items():
        table.update({p: name for p in prefixes})
    table.update({p: "excluded" for p in spec.excluded_prefixes})
    for name, prefixes in spec.transport_subgroups.items():
        table.update({p: name for p in prefixes})
    return table


def classify_typecodes(values: pd.Series, spec: DesignSpec = DEFAULT_SPEC) -> pd.Series:
    """Class per record: group names, transport sub-groups, ``transport_other``,
    ``excluded`` or ``unclassified``."""
    codes = normalize_typecodes(values)
    table = poi_class_table(spec)
    four = codes.str[:4].map(table)
    two = codes.str[:2].map(table)
    transport = codes.str[:2].eq("15")
    result = np.where(
        transport, four.fillna("transport_other"), two.fillna("unclassified")
    )
    return pd.Series(result, index=values.index, name="poi_class").where(codes.ne(""), "unclassified")


def count_classes(spec: DesignSpec = DEFAULT_SPEC) -> tuple[str, ...]:
    names = [*spec.poi_group_prefixes, *spec.other_class_prefixes, *spec.transport_subgroups]
    return (*names, "transport_other", "excluded", "unclassified")


# ---------------------------------------------------------------- sources


@dataclass(frozen=True)
class RawSource:
    year: int
    kind: str  # csv_dir, csv_zip, gdb_dir, gdb_zip
    path: Path
    label: str  # category for GDBs, archive for CSVs


def discover_sources(raw_root: Path, year: int, extracted_root: Path | None = None) -> list[RawSource]:
    """Raw inputs for one year; raises when only unextracted ``.rar`` exists."""
    raw_root = Path(raw_root)
    if year in CSV_YEARS:
        directory = raw_root / "2012-2017-WGS84" / f"{year}-84"
        if directory.is_dir() and any(directory.glob("*_wgs84.csv")):
            return [RawSource(year, "csv_dir", directory, directory.name)]
        archive = raw_root / "2012-2017-WGS84" / f"{year}-84.zip"
        if archive.exists():
            return [RawSource(year, "csv_zip", archive, archive.name)]
        raise FileNotFoundError(f"No 2012-2017 CSV source for {year} under {raw_root}")
    search = [raw_root / str(year)]
    if extracted_root is not None:
        search.insert(0, Path(extracted_root) / str(year))
    sources: dict[str, RawSource] = {}
    pending_rar: list[Path] = []
    for directory in search:
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            name = path.name
            label = _gdb_category(name, year)
            if label in sources or _excluded_category(label):
                continue
            if path.is_dir() and name.endswith(".gdb"):
                sources[label] = RawSource(year, "gdb_dir", path, label)
            elif name.endswith(".gdb.zip"):
                sources[label] = RawSource(year, "gdb_zip", path, label)
            elif name.endswith(".gdb.rar"):
                pending_rar.append(path)
    if year == 2020 and not sources:
        pending_rar.extend(raw_root.glob("2020*.gdb.rar"))
    missing = [p for p in pending_rar if _gdb_category(p.name, year) not in sources]
    if missing:
        names = ", ".join(p.name for p in missing)
        raise FileNotFoundError(
            f"{year}: extract these .rar archives into {extracted_root or '<extracted_root>'}/"
            f"{year}/ first: {names}"
        )
    if not sources:
        raise FileNotFoundError(f"No FileGDB source for {year} under {raw_root}")
    return list(sources.values())


# National category files whose records all fall under EXCLUDED_PREFIXES
# (18 road furniture, 19 place names, 20 public facilities, 22 events,
# 97 indoor, 99 access facilities): not read, and their .rar never blocks a year.
EXCLUDED_GDB_CATEGORIES = ("道路附属设施", "地名地址信息", "公共设施", "事件活动", "室内设施", "通行设施")


def _excluded_category(label: str) -> bool:
    return any(label.startswith(name) for name in EXCLUDED_GDB_CATEGORIES)


def _gdb_category(name: str, year: int) -> str:
    stem = name.split(".gdb")[0]
    for token in ("全国", str(year)):
        stem = stem.replace(token, "")
    return stem.strip()


def iter_city_csv(source: RawSource, city_names: dict[str, list[str]]) -> Iterator[tuple[str, pd.DataFrame]]:
    """(city_key, records) for each project city in a 2012-2017 CSV source."""
    def wanted(filename: str) -> str | None:
        base = Path(filename).name
        for city_key, variants in city_names.items():
            if any(base == f"{v}_wgs84.csv" for v in variants):
                return city_key
        return None

    if source.kind == "csv_dir":
        for path in sorted(source.path.glob("*_wgs84.csv")):
            city_key = wanted(path.name)
            if city_key:
                yield city_key, _read_csv(path)
    else:
        with zipfile.ZipFile(source.path) as archive:
            for info in archive.infolist():
                city_key = wanted(info.filename)
                if city_key:
                    with archive.open(info) as handle:
                        yield city_key, _read_csv(handle)


def iter_all_csv(source: RawSource) -> Iterator[tuple[str, pd.DataFrame]]:
    """(file name, records) for every city file in a 2012-2017 CSV source.

    Records are assigned to grids by location, as for the national 2018+ files,
    so a grid gets the POIs of a neighbouring city's file too (e.g. Kunshan,
    listed under Suzhou, inside the Shanghai grid).
    """
    if source.kind == "csv_dir":
        for path in sorted(source.path.glob("*_wgs84.csv")):
            yield path.name, _read_csv(path)
    else:
        with zipfile.ZipFile(source.path) as archive:
            for info in archive.infolist():
                if info.filename.endswith("_wgs84.csv"):
                    with archive.open(info) as handle:
                        yield Path(info.filename).name, _read_csv(handle)


def _read_csv(handle) -> pd.DataFrame:
    frame = pd.read_csv(handle, encoding="utf-8", usecols=CSV_COLUMNS, dtype={"typecode": str},
                        low_memory=False)
    frame["lon"] = pd.to_numeric(frame["lon"], errors="coerce")
    frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
    return frame.dropna(subset=["lon", "lat"])


# ---------------------------------------------------------------- coordinates
#
# Amap records come in GCJ-02 (the Chinese obfuscated datum, offset 300-600 m
# from WGS84 in our cities) or WGS84 depending on the release. The grid is
# WGS84, so every record is brought to WGS84 explicitly: explicit WGS84 fields
# win; otherwise the geometry is used with the datum recorded per year in
# GEOMETRY_DATUM (verified by matching stable POI ids against a release that
# carries both datums, see docs).

WGS84_FIELD_PAIRS = (("longitude_wgs84", "latitude_wgs84"), ("wgs84x", "wgs84y"), ("wgs84_x", "wgs84_y"),
                     ("wgs84_lng", "wgs84_lat"), ("wgs_x", "wgs_y"))
# Verified on 2026-11-29 in central Wuxi: geometries of 2018-2024 lie 0-1 m from the
# WGS84 position of the same POI id in 2021 and 485 m from its GCJ-02 position
# (2022: 10 m from its own WGS84 fields, which are used instead). The 2012-2017
# CSVs are WGS84 too: 90-100 % of name+typecode matches between consecutive
# years agree within 30 m and none is displaced by the GCJ-02 vector.
GEOMETRY_DATUM: dict[int, str] = {year: "wgs84" for year in range(2018, 2025)}

_A, _EE = 6378245.0, 0.00669342162296594323


def _gcj_offset(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GCJ-02 minus WGS84 at a WGS84 point (the standard published transform)."""
    x, y = lon - 105.0, lat - 35.0
    pi = np.pi
    dlat = (-100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * np.sqrt(np.abs(x))
            + (20.0 * np.sin(6.0 * x * pi) + 20.0 * np.sin(2.0 * x * pi)) * 2.0 / 3.0
            + (20.0 * np.sin(y * pi) + 40.0 * np.sin(y / 3.0 * pi)) * 2.0 / 3.0
            + (160.0 * np.sin(y / 12.0 * pi) + 320.0 * np.sin(y * pi / 30.0)) * 2.0 / 3.0)
    dlon = (300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * np.sqrt(np.abs(x))
            + (20.0 * np.sin(6.0 * x * pi) + 20.0 * np.sin(2.0 * x * pi)) * 2.0 / 3.0
            + (20.0 * np.sin(x * pi) + 40.0 * np.sin(x / 3.0 * pi)) * 2.0 / 3.0
            + (150.0 * np.sin(x / 12.0 * pi) + 300.0 * np.sin(x / 30.0 * pi)) * 2.0 / 3.0)
    radlat = lat / 180.0 * pi
    magic = 1 - _EE * np.sin(radlat) ** 2
    sqrtmagic = np.sqrt(magic)
    dlat = dlat * 180.0 / ((_A * (1 - _EE)) / (magic * sqrtmagic) * pi)
    dlon = dlon * 180.0 / (_A / sqrtmagic * np.cos(radlat) * pi)
    return dlon, dlat


def wgs84_to_gcj02(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    dlon, dlat = _gcj_offset(lon, lat)
    return lon + dlon, lat + dlat


def gcj02_to_wgs84(lon, lat, iterations: int = 4):
    """Inverse by fixed-point iteration (sub-metre after a few steps)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    wlon, wlat = lon.copy(), lat.copy()
    for _ in range(iterations):
        glon, glat = wgs84_to_gcj02(wlon, wlat)
        wlon, wlat = wlon + (lon - glon), wlat + (lat - glat)
    return wlon, wlat


def _gdb_folder(root: Path, origin) -> Path:
    """The folder holding the unpacked tables, renamed to end in ``.gdb`` if needed.

    GDAL opens a FileGDB only from a ``*.gdb`` folder; some zips store the
    tables at their root or under a folder whose GBK name was not decoded.
    """
    tables = sorted(Path(root).rglob("*.gdbtable"))
    if not tables:
        raise FileNotFoundError(f"No FileGDB tables in {origin}")
    folder = tables[0].parent
    if folder.name.endswith(".gdb"):
        return folder
    if folder == Path(root):
        target = Path(root) / "data.gdb"
        target.mkdir()
        for item in list(Path(root).iterdir()):
            if item != target:
                item.rename(target / item.name)
        return target
    target = folder.with_name("data.gdb")
    folder.rename(target)
    return target


class _Materialized:
    """A readable FileGDB folder for a source; zips are unpacked to a temporary folder.

    GDAL's ``/vsizip/`` random access makes whole-layer reads of zipped
    FileGDBs take tens of minutes, so each zip is unpacked, read and deleted.
    """

    def __init__(self, source: RawSource, scratch: Path | None):
        self.source, self.scratch, self.temp = source, scratch, None

    def __enter__(self) -> str:
        if self.source.kind != "gdb_zip":
            return str(self.source.path)
        import tempfile

        base = Path(self.scratch) if self.scratch else None
        if base is not None:
            base.mkdir(parents=True, exist_ok=True)
        self.temp = Path(tempfile.mkdtemp(prefix="poi_gdb_", dir=base))
        with zipfile.ZipFile(self.source.path) as archive:
            archive.extractall(self.temp)
        return str(_gdb_folder(self.temp, self.source.path))

    def __exit__(self, *exc):
        if self.temp is not None:
            import shutil

            shutil.rmtree(self.temp, ignore_errors=True)
        return False


NAME_FIELDS = ("大类", "中类", "小类")


def _first(values: pd.Series) -> pd.Series:
    """First entry of a multi-category value ('a|b' -> 'a'), stripped."""
    return values.astype(str).str.split("|").str[0].str.strip()


def _name_key(frame: pd.DataFrame) -> pd.Series:
    return _first(frame["大类"]) + ";" + _first(frame["中类"]) + ";" + _first(frame["小类"])


def category_names(frame: pd.DataFrame) -> pd.DataFrame:
    """``大类, 中类, 小类`` (first category) and ``tops`` (every 大类 of a record).

    Uses the name fields when present, else the ``type`` field
    (``大类;中类;小类|大类;中类;小类``). Records without names get empty values.
    """
    if set(NAME_FIELDS) <= set(frame.columns):
        names = pd.DataFrame({f: _first(frame[f].fillna("")) for f in NAME_FIELDS}, index=frame.index)
        tops = frame["大类"].fillna("").astype(str)
    elif "type" in frame.columns:
        text = frame["type"].fillna("").astype(str)
        parts = _first(text).str.split(";", expand=True).reindex(columns=range(3)).fillna("")
        names = pd.DataFrame(dict(zip(NAME_FIELDS, (parts[i].str.strip() for i in range(3)))),
                             index=frame.index)
        tops = text.str.split("|").apply(lambda chains: "|".join(c.split(";")[0] for c in chains))
    else:
        empty = pd.Series("", index=frame.index)
        return pd.DataFrame({**{f: empty for f in NAME_FIELDS}, "tops": empty})
    names["tops"] = tops.str.split("|").apply(lambda xs: "|".join(x.strip() for x in xs))
    return names


def foreign_records(tops: pd.Series, category: str, max_share: float = 0.5) -> pd.Series:
    """Records whose 大类 list does not contain their file's category.

    Records without names are never foreign. If more than ``max_share`` of a
    file would be foreign the label itself does not name a category and
    nothing is flagged.
    """
    named = tops.ne("")
    foreign = named & ~tops.apply(lambda t: category in t.split("|"))
    if named.any() and foreign.sum() > max_share * named.sum():
        return pd.Series(False, index=tops.index)
    return foreign


def typecode_from_names(frame: pd.DataFrame, lookup: pd.DataFrame) -> pd.Series:
    """Type codes for records that carry only category names (the 2020 release).

    ``lookup`` maps ``大类;中类;小类`` to a code (``build_typecode_lookup``);
    unmatched records fall back to the majority code of their ``大类;中类``,
    then of their ``大类``.
    """
    key = _name_key(frame)
    exact = lookup.set_index("key")["typecode"]
    mid = lookup.assign(k=lookup["key"].str.rsplit(";", n=1).str[0]).groupby("k")["typecode"].agg(
        lambda s: s.value_counts().index[0])
    top = lookup.assign(k=lookup["key"].str.split(";").str[0]).groupby("k")["typecode"].agg(
        lambda s: s.value_counts().index[0])
    code = key.map(exact)
    code = code.fillna(key.str.rsplit(";", n=1).str[0].map(mid))
    code = code.fillna(key.str.split(";").str[0].map(top))
    return code


def build_typecode_lookup(sources: list[RawSource], scratch: Path | None = None) -> pd.DataFrame:
    """``key (大类;中类;小类) -> typecode`` by majority over releases carrying both.

    ``ambiguous_4digit`` flags keys whose codes disagree at the 4-digit level,
    the finest level our classes use.
    """
    import pyogrio

    parts = []
    for source in sources:
        with _Materialized(source, scratch) as path:
            for layer, geometry_type in pyogrio.list_layers(path):
                fields = list(pyogrio.read_info(path, layer=layer)["fields"])
                code_field = _typecode_field(fields)
                if code_field is None or not set(NAME_FIELDS) <= set(fields):
                    continue
                frame = pyogrio.read_dataframe(path, layer=layer, read_geometry=False,
                                               columns=[code_field, *NAME_FIELDS])
                parts.append(pd.DataFrame({
                    "key": _name_key(frame),
                    "typecode": normalize_typecodes(frame[code_field]).str.split("|").str[0],
                }))
    pairs = pd.concat(parts, ignore_index=True).dropna()
    pairs = pairs.loc[pairs["typecode"].ne("")]
    counts = pairs.groupby(["key", "typecode"]).size().rename("n").reset_index()
    counts = counts.sort_values(["key", "n"], ascending=[True, False])
    total = counts.groupby("key")["n"].transform("sum")
    prefixes = counts.assign(p4=counts["typecode"].str[:4]).groupby("key")["p4"].nunique()
    best = counts.drop_duplicates("key").assign(share=lambda d: d["n"] / total.loc[d.index])
    best["ambiguous_4digit"] = best["key"].map(prefixes).gt(1)
    return best.reset_index(drop=True)


def _typecode_field(fields) -> str | None:
    """The type-code field, whatever its case ('typecode', 'typeCode')."""
    return next((f for f in fields if f.lower() == "typecode"), None)


def read_gdb_points(source: RawSource, scratch: Path | None = None,
                    lookup: pd.DataFrame | None = None) -> pd.DataFrame:
    """Type code and WGS84 coordinates of every point layer of a FileGDB.

    Returns ``typecode, lon, lat, coord_source, foreign, city_name``. National
    multi-layer databases (2020) contribute every point layer; layers without
    a type-code field, and blank codes elsewhere, get codes from their category
    names via ``lookup``. ``foreign`` marks records of another category than
    their file (``foreign_records``); ``city_name`` is the record's own city
    field when the release has one.
    """
    import pyogrio

    frames = []
    with _Materialized(source, scratch) as path:
        layers = [(layer, gtype) for layer, gtype in pyogrio.list_layers(path)
                  if "point" in str(gtype).lower() and not _excluded_category(str(layer))]
        for layer, geometry_type in layers:
            fields = list(pyogrio.read_info(path, layer=layer)["fields"])
            code_field = _typecode_field(fields)
            name_fields = (list(NAME_FIELDS) if set(NAME_FIELDS) <= set(fields)
                           else ["type"] if "type" in fields else [])
            by_name = code_field is None and set(NAME_FIELDS) <= set(fields)
            if code_field is None and not by_name:
                continue
            if by_name and lookup is None:
                raise ValueError(f"{source.year} [{layer}] has no type code; a name lookup is required")
            pair = next((p for p in WGS84_FIELD_PAIRS if set(p) <= set(fields)), None)
            city_field = next((f for f in fields if f.lower() == "cityname"), None)
            columns = [c for c in (code_field, *name_fields, city_field) if c]
            frame = pyogrio.read_dataframe(path, layer=layer, columns=[*columns, *(pair or ())])
            names = category_names(frame)
            if by_name:
                frame["typecode"] = typecode_from_names(names, lookup)
            else:
                frame["typecode"] = frame[code_field].astype(str)
                blank = normalize_typecodes(frame["typecode"]).eq("") & names["大类"].ne("")
                if lookup is not None and blank.any():
                    frame.loc[blank, "typecode"] = typecode_from_names(names.loc[blank], lookup)
            category = str(layer) if len(layers) > 1 else source.label
            foreign = foreign_records(names["tops"], category).to_numpy()
            city_name = (frame[city_field].astype(str).to_numpy() if city_field
                         else np.full(len(frame), None, dtype=object))
            lon = frame.geometry.x.to_numpy(float)
            lat = frame.geometry.y.to_numpy(float)
            datum = GEOMETRY_DATUM.get(source.year)
            source_label = np.full(len(frame), f"geometry_{datum}", dtype=object)
            if datum == "gcj02":
                lon, lat = gcj02_to_wgs84(lon, lat)
            if pair is not None:
                field_lon = pd.to_numeric(frame[pair[0]], errors="coerce").to_numpy(float)
                field_lat = pd.to_numeric(frame[pair[1]], errors="coerce").to_numpy(float)
                ok = np.isfinite(field_lon) & np.isfinite(field_lat) & (field_lon != 0)
                lon, lat = np.where(ok, field_lon, lon), np.where(ok, field_lat, lat)
                source_label = np.where(ok, f"field_{pair[0]}", source_label)
                if datum is None:  # no verified geometry datum: never fall back to it
                    lon, lat = np.where(ok, lon, np.nan), np.where(ok, lat, np.nan)
            elif datum is None:
                raise ValueError(
                    f"{source.year} {source.label} [{layer}]: no WGS84 fields and no verified "
                    "geometry datum in GEOMETRY_DATUM"
                )
            frames.append(pd.DataFrame({"typecode": frame["typecode"].astype(str), "lon": lon,
                                        "lat": lat, "coord_source": source_label,
                                        "foreign": foreign, "city_name": city_name}))
    if not frames:
        return pd.DataFrame(columns=["typecode", "lon", "lat", "coord_source", "foreign", "city_name"])
    return pd.concat(frames, ignore_index=True).dropna(subset=["lon", "lat"])


# ---------------------------------------------------------------- aggregation


def assign_and_count(points: pd.DataFrame, grids, spec: DesignSpec = DEFAULT_SPEC) -> pd.DataFrame:
    """Grid-level class counts; ``grids`` is a GeoDataFrame with city, grid_id."""
    import geopandas as gpd

    if points.empty:
        return pd.DataFrame(columns=["city_key", "grid_id", *count_classes(spec)])
    # National files cover all of China: keep points inside any city's extent first.
    keep = np.zeros(len(points), dtype=bool)
    lon, lat = points["lon"].to_numpy(float), points["lat"].to_numpy(float)
    for _, city_grids in grids.groupby("city"):
        minx, miny, maxx, maxy = city_grids.total_bounds
        keep |= (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
    points = points.loc[keep]
    if points.empty:
        return pd.DataFrame(columns=["city_key", "grid_id", *count_classes(spec)])
    classes = classify_typecodes(points["typecode"], spec)
    geo = gpd.GeoDataFrame(
        {"poi_class": classes.to_numpy()},
        geometry=gpd.points_from_xy(points["lon"], points["lat"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(geo, grids[["city", "grid_id", "geometry"]], how="inner", predicate="within")
    counts = (
        joined.groupby(["city", "grid_id", "poi_class"]).size().unstack("poi_class", fill_value=0)
    )
    counts = counts.reindex(columns=list(count_classes(spec)), fill_value=0).reset_index()
    return counts.rename(columns={"city": "city_key"})


LOOKUP_YEARS = (2019, 2021)  # releases around 2020 that carry both type codes and names


def typecode_lookup(raw_root: Path, extracted_root: Path | None, out_dir: Path,
                    scratch: Path | None = None) -> pd.DataFrame:
    """Cached ``typecode_lookup.csv`` in ``out_dir``, built from LOOKUP_YEARS on first use."""
    path = Path(out_dir) / "typecode_lookup.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"typecode": str})
    sources = [s for year in LOOKUP_YEARS for s in discover_sources(raw_root, year, extracted_root)]
    lookup = build_typecode_lookup(sources, scratch)
    lookup.to_csv(path, index=False, encoding="utf-8")
    return lookup


def rebuild_year(
    raw_root: Path,
    year: int,
    cities: list[str],
    out_dir: Path,
    extracted_root: Path | None = None,
    spec: DesignSpec = DEFAULT_SPEC,
    grid_loader=None,
    city_names: dict[str, list[str]] | None = None,
) -> Path:
    """Write ``poi_counts_{year}.parquet``; an existing file is kept (resumable)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"poi_counts_{year}.parquet"
    if target.exists():
        return target
    if grid_loader is None:
        from urban_intervention.pipelines.poi.aggregate import load_city_grids as grid_loader
    if city_names is None:
        from urban_intervention.pipelines.poi.sources import city_name_variants

        city_names = {c: city_name_variants(c) for c in cities}
    sources = discover_sources(raw_root, year, extracted_root)
    parts, provenance = [], []
    if year in CSV_YEARS:
        grids = grid_loader(cities)
        for source in sources:
            for name, records in iter_all_csv(source):
                part = assign_and_count(records, grids, spec)
                if len(part):
                    parts.append(part)
                    provenance.append({"file": name, "source": str(source.path), "rows": len(records)})
    else:
        grids = grid_loader(cities)
        scratch = Path(extracted_root or out_dir) / "_tmp"
        lookup = typecode_lookup(raw_root, extracted_root, out_dir, scratch)
        for source in sources:
            points = read_gdb_points(source, scratch, lookup)
            gaps = source_gaps(points, source.label, city_names, spec)
            foreign = points["foreign"].to_numpy(bool)
            parts.append(assign_and_count(points.loc[~foreign], grids, spec))
            provenance.append({
                "category": source.label, "source": str(source.path), "rows": len(points),
                "foreign_dropped": int(foreign.sum()), "gaps": gaps,
                "coord_source": points["coord_source"].value_counts().to_dict(),
                "unclassified_typecode_share": float(normalize_typecodes(points["typecode"]).eq("").mean())
                if len(points) else None,
            })
    columns = ["city_key", "grid_id", *count_classes(spec)]
    counts = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    counts = counts.groupby(["city_key", "grid_id"], as_index=False)[list(count_classes(spec))].sum()
    counts.insert(2, "year", year)
    temporary = target.with_suffix(".parquet.tmp")
    counts.to_parquet(temporary, index=False)
    temporary.replace(target)
    (out_dir / f"poi_counts_{year}.provenance.json").write_text(
        json.dumps({"year": year, "spec": spec.digest(), "sources": provenance}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


GAP_FOREIGN_SHARE = 0.2  # a city's foreign share in a file above which its classes are missing
GAP_MIN_ROWS = 500
GAP_CLASS_SHARE = 0.2  # classes making up at least this share of a file's own records


def source_gaps(points: pd.DataFrame, category: str, city_names: dict[str, list[str]],
                spec: DesignSpec = DEFAULT_SPEC) -> list[dict]:
    """Cities whose records in one category file are largely foreign.

    Returns ``[{city_key, classes, foreign_share, rows}]``; ``classes`` are the
    classes the file feeds (from its own, non-foreign records).
    """
    if points.empty or points["city_name"].isna().all():
        return []
    own = points.loc[~points["foreign"].astype(bool), "typecode"]
    shares = classify_typecodes(own, spec).value_counts(normalize=True)
    classes = [c for c, s in shares.items() if s >= GAP_CLASS_SHARE and c not in ("unclassified", "excluded")]
    by_city = points.groupby("city_name")["foreign"].agg(["mean", "size"])
    gaps = []
    for city_key, variants in city_names.items():
        rows = by_city.loc[by_city.index.isin(variants)]
        size = int(rows["size"].sum())
        if size < GAP_MIN_ROWS:
            continue
        share = float((rows["mean"] * rows["size"]).sum() / size)
        if share >= GAP_FOREIGN_SHARE and classes:
            gaps.append({"city_key": city_key, "classes": classes, "foreign_share": round(share, 4),
                         "rows": size})
    return gaps


def collect_gaps(out_dir: Path, years: list[int]) -> pd.DataFrame:
    """``city_key, year, poi_class, category, foreign_share`` from the provenance files."""
    rows = []
    for year in years:
        path = Path(out_dir) / f"poi_counts_{year}.provenance.json"
        if not path.exists():
            continue
        for source in json.loads(path.read_text(encoding="utf-8"))["sources"]:
            for gap in source.get("gaps", []):
                rows.extend({"city_key": gap["city_key"], "year": year, "poi_class": c,
                             "category": source["category"], "foreign_share": gap["foreign_share"]}
                            for c in gap["classes"])
    return pd.DataFrame(rows, columns=["city_key", "year", "poi_class", "category", "foreign_share"])


def assemble_city_panels(out_dir: Path, years: list[int]) -> dict[str, Path]:
    """Combine per-year counts into ``{city}_poi_counts.parquet`` panels and
    write ``poi_gaps.csv`` (city-year classes that are missing, not zero)."""
    out_dir = Path(out_dir)
    collect_gaps(out_dir, years).to_csv(out_dir / "poi_gaps.csv", index=False, encoding="utf-8")
    frames = [pd.read_parquet(out_dir / f"poi_counts_{year}.parquet") for year in years]
    combined = pd.concat(frames, ignore_index=True)
    written = {}
    for city_key, frame in combined.groupby("city_key"):
        path = out_dir / f"{city_key}_poi_counts.parquet"
        frame.sort_values(["grid_id", "year"]).to_parquet(path, index=False)
        written[city_key] = path
    return written
