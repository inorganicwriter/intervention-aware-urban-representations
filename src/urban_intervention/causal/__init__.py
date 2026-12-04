"""Causal response labels for metro station openings.

The label layer on the fixed 500 m grid: POI rebuilt from raw Amap records by
type code (``poi_rebuild``), harmonized outcome panels (``panels``), station
cell plus ring treated cells (``units``), an explicit anticipation window
(``timing``), two-stage multi-control matching alongside cohort GSC and matrix
completion (``estimators``; GPU implementations in ``gpu``), pseudo-treated
placebo units (``placebo``), admission gates (``gates``) and the label release
(``release``). ``spec.DesignSpec`` is the single frozen description of every
choice; ``docs/research/causal_design.md`` mirrors it.
"""

from .spec import DEFAULT_SPEC, DesignSpec

__all__ = ["DEFAULT_SPEC", "DesignSpec"]
