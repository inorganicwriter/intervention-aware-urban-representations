"""Event windows relative to the opening date.

With anticipation length ``A`` and ``K`` matching periods, the periods just
before the anticipation window are used for matching and as the baseline, the
period(s) before them are a held-out pre-trend placebo, anticipation periods
``-A..-1`` are counted as effects ("policy first"), and post periods follow the
opening period (period 0, a partial period, is not labelled). Annual and
monthly windows share one interface so estimators are calendar-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec


@dataclass(frozen=True)
class EventWindow:
    unit: str  # "year" or "month"
    opening: object  # int year or pandas monthly Period
    anticipation: int  # in window units
    match: tuple[int, ...]
    placebo: tuple[int, ...]
    anticipation_periods: tuple[int, ...]
    post: tuple[int, ...]

    def calendar(self, relative: int):
        return self.opening + relative

    @property
    def labelled(self) -> tuple[int, ...]:
        return (*self.placebo, *self.anticipation_periods, *self.post)

    @property
    def all_relative(self) -> tuple[int, ...]:
        return (*self.placebo, *self.match, *self.anticipation_periods, *self.post)

    def kind(self, relative: int) -> str:
        if relative in self.placebo:
            return "placebo"
        if relative in self.match:
            return "match"
        return "anticipation" if relative < 0 else "post"

    def year_of(self, relative: int) -> int:
        value = self.calendar(relative)
        return int(value.year) if self.unit == "month" else int(value)

    def estimable(self, first_year: int) -> bool:
        """All matching periods exist for the outcome."""
        return min(self.year_of(r) for r in self.match) >= first_year


def _window(unit, opening, a, k, p, post) -> EventWindow:
    return EventWindow(
        unit=unit,
        opening=opening,
        anticipation=a,
        match=tuple(range(-(a + k), -a)),
        placebo=tuple(range(-(a + k + p), -(a + k))),
        anticipation_periods=tuple(range(-a, 0)),
        post=tuple(post),
    )


def annual_window(opening_year: int, spec: DesignSpec = DEFAULT_SPEC, anticipation: int | None = None):
    t = spec.timing
    a = t.anticipation_years if anticipation is None else anticipation
    return _window("year", int(opening_year), a, t.match_years, t.placebo_years, t.post_years)


def monthly_window(opening_month, spec: DesignSpec = DEFAULT_SPEC, anticipation_years: int | None = None):
    t = spec.timing
    a = 12 * (t.anticipation_years if anticipation_years is None else anticipation_years)
    opening = pd.Period(str(opening_month)[:7], freq="M")
    return _window("month", opening, a, 12 * t.match_years, 12 * t.placebo_years,
                   t.monthly_post_horizons)


def censored(window: EventWindow, relative: int, spec: DesignSpec = DEFAULT_SPEC,
             censor_year: float | None = None) -> bool:
    """Outside the data years, or reached by a later nearby station.

    ``censor_year`` is the later station's opening year; its effect starts
    ``anticipation`` years earlier, the same convention as this window's own.
    """
    year = window.year_of(relative)
    if year < spec.timing.data_first_year or year > spec.timing.data_last_year:
        return True
    if censor_year is None or pd.isna(censor_year):
        return False
    lead = window.anticipation // 12 if window.unit == "month" else window.anticipation
    return year >= float(censor_year) - lead
