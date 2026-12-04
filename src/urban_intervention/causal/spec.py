"""Frozen design specification for the causal response labels.

Every numeric or categorical choice of the rebuild lives here so that the main
specification is fixed before results are seen, robustness variants are
enumerated rather than searched, and every release records the exact spec hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

# Our own POI groups, defined on Amap two-digit type-code prefixes (the
# top-level class). Prefixes absent from every group are counted but never
# used as outcomes.
POI_GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
    "daily": ("05", "06", "07"),  # food, shopping, life services
    "leisure": ("08", "10", "11"),  # sports & leisure, lodging, scenic spots
    "business": ("12", "16"),  # business & residential, finance & insurance
    "public": ("09", "13", "14"),  # healthcare, government, science/education/culture
    "auto": ("01", "02", "03", "04"),  # automotive services, sales, repair, motorcycle
}
# Transport (prefix 15) is split by four-digit sub-class instead.
TRANSPORT_SUBGROUPS: dict[str, tuple[str, ...]] = {
    "rail": ("1505", "1506"),  # metro and light-rail stations and exits (mechanical)
    "bus": ("1507",),  # bus stops; absent from the 2012-2014 source
    "parking": ("1509",),
}
# Separate classes outside the activity total.
OTHER_CLASS_PREFIXES: dict[str, tuple[str, ...]] = {
    "office": ("17",),  # companies; missing from the 2015 source
}
# Recorded but never outcomes: road facilities, place names, public
# facilities, events, indoor facilities, transit access.
EXCLUDED_PREFIXES: tuple[str, ...] = ("18", "19", "20", "22", "97", "99")


@dataclass(frozen=True)
class OutcomeSpec:
    name: str
    family: str  # "poi" or "viirs"
    role: str  # "primary", "candidate" (must pass gates first), "robustness" (alternative
    # measurement of a primary outcome, estimated the same way) or "diagnostic"
    first_valid_year: int = 2012  # earliest year the measure exists consistently
    transform: str = "log1p_count"
    normalization: str = "city_year_quantile"  # or "none"
    note: str = ""


OUTCOMES: tuple[OutcomeSpec, ...] = (
    OutcomeSpec("activity_log", "poi", "primary", note="sum of the five POI groups"),
    OutcomeSpec("daily_log", "poi", "primary"),
    OutcomeSpec("leisure_log", "poi", "primary"),
    OutcomeSpec("business_log", "poi", "primary"),
    OutcomeSpec("public_log", "poi", "primary"),
    OutcomeSpec("bus_log", "poi", "candidate", first_valid_year=2015,
                note="bus stops exist in the source only from 2015"),
    OutcomeSpec("parking_log", "poi", "candidate",
                note="real response and source coverage are confounded; gate first"),
    OutcomeSpec("office_log", "poi", "candidate", first_valid_year=2016,
                note="company POIs are missing from the 2015 source"),
    OutcomeSpec("rail_log", "poi", "diagnostic",
                note="station records themselves; checks timing, never supervision"),
    OutcomeSpec("viirs_avg_asinh", "viirs", "primary", transform="asinh", normalization="none"),
)


@dataclass(frozen=True)
class TimingSpec:
    """Event windows; annual and monthly calendars share the anticipation length."""

    anticipation_years: int = 1  # matches the 12-month buffer of the transit snapshots
    robustness_anticipation_years: tuple[int, ...] = (0, 2)
    match_years: int = 2  # matching/baseline periods just before the anticipation window
    placebo_years: int = 1  # held-out pre-trend year(s) before the matching window
    post_years: tuple[int, ...] = (1, 2, 3, 4, 5)
    monthly_post_horizons: tuple[int, ...] = (1, 3, 6, 12, 18, 24, 36)
    data_first_year: int = 2012
    data_last_year: int = 2024


@dataclass(frozen=True)
class UnitSpec:
    """Centre and ring treated cells and the donor pool."""

    include_ring: bool = True
    ring_offsets: tuple[tuple[int, int], ...] = (
        (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
    )
    ownership: str = "nearest_then_earliest"  # rule for cells claimed by several stations
    exclude_other_centres_from_ring: bool = True
    donor_min_station_distance_m: float = 3000.0  # 1.5-3 km grids show displacement after openings
    robustness_donor_min_station_distance_m: tuple[float, ...] = (2000.0, 4000.0)


@dataclass(frozen=True)
class MatchingSpec:
    candidates: int = 15  # stage 1: nearest on outcome history (all families jointly)
    controls: int = 5  # stage 2: closest on static covariates among the candidates
    robustness_controls: tuple[int, ...] = (1, 3, 10)
    minimum_finite_control_share: float = 0.5
    static_covariates: tuple[str, ...] = (
        "dist_nearest_station_m",
        "stations_500m",
        "stations_800m",
        "stations_1500m",
        "lines_in_1500m",
        "network_closeness",
        "dist_main_km",
        "dist_nearest_subcentre_km",
        "dist_nearest_centre_km",
    )


@dataclass(frozen=True)
class SyntheticSpec:
    """GSC and matrix completion share one donor panel per opening cohort.

    Each unit nominates its ``donor_pool`` history-nearest donors; the cohort
    panel keeps the ``cohort_pool_max`` most-nominated ones (never a cohort
    target). Tuning (GSC rank, MC penalty) and, for GSC, the control-factor fit
    are done once per cohort and outcome; each target then gets its own
    loadings (GSC) or its own fixed-penalty fit (MC).
    """

    estimators: tuple[str, ...] = ("gsc", "mc")
    donor_pool: int = 300
    cohort_pool_max: int = 1500
    tuning_attempts: int = 5  # representative targets tried for rank / penalty selection
    gsc_rank_samples: int = 5  # CV fits averaged for the GSC rank
    gsc_ranks: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    min_pre_periods: int = 4
    # POI moved from city CSV files to the national GDB in this year. GSC fits a
    # loading per target, so a POI target needs an untreated year from this year on.
    poi_source_change_year: int = 2018


@dataclass(frozen=True)
class PlaceboSpec:
    per_city: int = 150
    neighborhood: int = 30  # draw among the donors closest on static covariates
    seed: int = 20261127


@dataclass(frozen=True)
class GateSpec:
    """Thresholds deciding which outcome x estimator combinations enter training."""

    max_fake_mean_sd: float = 0.10  # |pseudo-treated mean| / sd(real labels)
    max_pretrend_gap_sd: float = 0.10  # (real - pseudo) held-out placebo / sd(real)
    min_reliability: float = 0.10  # 1 - var(pseudo) / var(real)
    min_learnability_gap: float = 0.05  # cv_r(real) - cv_r(pseudo), leave-city ridge
    cv_folds: int = 5


@dataclass(frozen=True)
class DesignSpec:
    version: str = "metro-opening-labels"
    grid_size_m: int = 500
    reference_year: int = 2018  # quantile-normalization target distribution
    # Line additions to existing stations show no detectable response in the
    # 5-city pilot; their labels are released and reported but never trained on.
    training_event_types: tuple[str, ...] = ("opening",)
    poi_group_prefixes: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(POI_GROUP_PREFIXES)
    )
    transport_subgroups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(TRANSPORT_SUBGROUPS)
    )
    other_class_prefixes: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(OTHER_CLASS_PREFIXES)
    )
    excluded_prefixes: tuple[str, ...] = EXCLUDED_PREFIXES
    outcomes: tuple[OutcomeSpec, ...] = OUTCOMES
    timing: TimingSpec = field(default_factory=TimingSpec)
    units: UnitSpec = field(default_factory=UnitSpec)
    matching: MatchingSpec = field(default_factory=MatchingSpec)
    synthetic: SyntheticSpec = field(default_factory=SyntheticSpec)
    placebo: PlaceboSpec = field(default_factory=PlaceboSpec)
    gates: GateSpec = field(default_factory=GateSpec)

    def outcome(self, name: str) -> OutcomeSpec:
        for outcome in self.outcomes:
            if outcome.name == name:
                return outcome
        raise KeyError(f"Unknown outcome: {name}")

    def outcomes_for(self, family: str, roles: tuple[str, ...] = ("primary", "candidate")):
        return tuple(o for o in self.outcomes if o.family == family and o.role in roles)

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def variant(self, **changes) -> DesignSpec:
        """A robustness variant; nested specs are replaced by keyword, e.g.
        ``spec.variant(timing=replace(spec.timing, anticipation_years=0))``."""
        return replace(self, **changes)

    def robustness_variants(self) -> dict[str, DesignSpec]:
        """Every pre-declared robustness specification, keyed by a stable name."""
        variants: dict[str, DesignSpec] = {}
        for years in self.timing.robustness_anticipation_years:
            variants[f"anticipation_{years}"] = self.variant(
                timing=replace(self.timing, anticipation_years=years)
            )
        for m in self.matching.robustness_controls:
            variants[f"controls_{m}"] = self.variant(matching=replace(self.matching, controls=m))
        for distance in self.units.robustness_donor_min_station_distance_m:
            variants[f"donor_distance_{int(distance)}"] = self.variant(
                units=replace(self.units, donor_min_station_distance_m=distance)
            )
        variants["no_normalization"] = self.variant(
            outcomes=tuple(
                replace(o, normalization="none") if o.family == "poi" else o for o in self.outcomes
            )
        )
        return variants


DEFAULT_SPEC = DesignSpec()
