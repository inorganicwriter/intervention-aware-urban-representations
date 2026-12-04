"""Pseudo-treated units: never-treated donors given fake openings.

Each pseudo-treated unit inherits the opening date (and ring offset) of a random
real treated cell and is drawn among the donors closest to that cell on the
static location and pre-opening transit covariates. Selection uses no outcome
history, so it cannot interact mechanically with outcome matching. Their labels
contain no treatment: the mean tests for estimator bias, the variance is the
estimator noise floor, and their predictability is the floor that real-label
predictability must exceed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec


def pseudo_treated_units(
    statics,
    treated: pd.DataFrame,
    donor_positions: np.ndarray,
    city: str,
    rng: np.random.Generator,
    spec: DesignSpec = DEFAULT_SPEC,
) -> pd.DataFrame:
    n_fake = min(spec.placebo.per_city, len(donor_positions) // 4, 2 * len(treated))
    if n_fake <= 0 or treated.empty:
        empty = treated.iloc[0:0].copy()
        if "is_fake" not in empty:
            empty["is_fake"] = False
        return empty
    used: set[int] = set()
    rows = []
    k = spec.placebo.neighborhood
    for index in range(n_fake):
        source = treated.iloc[int(rng.integers(len(treated)))]
        static = statics.matrix(str(source["opening_month"]))
        if static is None:
            continue
        distance = ((static[donor_positions] - static[int(source["grid_pos"])]) ** 2).sum(axis=1)
        nearest = donor_positions[np.argsort(distance)[: k + len(used)]]
        options = [p for p in nearest if p not in used][:k]
        if not options:
            continue
        grid = int(rng.choice(options))
        used.add(grid)
        record = source.to_dict()
        record.update(
            grid_pos=grid,
            grid_id=str(statics.grids[grid]),  # the donor's own grid, not the source's
            is_fake=True,
            unit_id=f"fake{index + 1}@{city}",
            treatment_order=-(index + 1),
            source_unit_id=str(source["unit_id"]),
        )
        rows.append(record)
    return pd.DataFrame(rows)
