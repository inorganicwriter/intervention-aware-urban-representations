"""Label estimators: two-stage multi-control matching, GSC and matrix completion.

Controls are selected once per treated (or pseudo-treated) cell and shared by
all outcomes, using the annual matching window:

1. stage 1 - nearest same-city donors on the matching-window levels of every
   matching outcome jointly (standardized Euclidean); the ``candidates`` nearest
   are kept, plus a larger ``donor_pool`` for the synthetic estimators;
2. stage 2 - candidates are ordered by distance on the static location and
   pre-opening transit covariates; the first ``M`` are the controls.

A matched label is the treated change minus the mean control change relative
to the matching-window baseline. Its standard error is the control-side
sampling error ``sd(control changes) / sqrt(M)``. GSC and matrix completion
re-use the existing estimators on a cohort panel (all units sharing one
opening year and one donor set) in which the anticipation and post periods are
treated and the held-out placebo period is unobserved for each target, so its
prediction error is a genuine placebo. GSC factors depend only on the donors,
so the rank and the control-factor fit are shared by the cohort and each target
only estimates its loadings (Xu 2017). The rank minimizes the donor
cross-validation error averaged over several samples (different targets and
fold draws), so one random split does not decide it; a target with too few
pre-periods for that rank uses the largest rank it identifies. MC selects its
penalty once per cohort and refits each target at that penalty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .spec import DEFAULT_SPEC, DesignSpec
from .timing import EventWindow, censored


def table_values(table: pd.DataFrame, positions: np.ndarray, periods: list) -> np.ndarray:
    """(len(positions), len(periods)) values; missing periods are NaN."""
    out = np.full((len(positions), len(periods)), np.nan)
    columns = {c: i for i, c in enumerate(table.columns)}
    data = table.to_numpy(dtype=float)
    for j, period in enumerate(periods):
        index = columns.get(period)
        if index is not None:
            out[:, j] = data[positions, index]
    return out


def nearest(treated_x: np.ndarray, donor_x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and distances of the k nearest donors (standardized Euclidean)."""
    scale = donor_x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    t, d = treated_x / scale, donor_x / scale
    distance = np.clip((t**2).sum(1)[:, None] - 2 * t @ d.T + (d**2).sum(1)[None, :], 0, None)
    k = min(k, d.shape[0])
    part = np.argpartition(distance, k - 1, axis=1)[:, :k]
    part_distance = np.take_along_axis(distance, part, axis=1)
    order = part_distance.argsort(axis=1)
    return np.take_along_axis(part, order, axis=1), np.sqrt(np.take_along_axis(part_distance, order, axis=1))


@dataclass
class ControlSet:
    """Per unit: ``controls`` (candidates ordered by static distance) and ``pool``."""

    units: pd.DataFrame
    controls: np.ndarray  # (n, candidates) grid positions
    static_distance: np.ndarray  # (n, candidates)
    history_distance: np.ndarray  # (n, candidates)
    pool: np.ndarray  # (n, donor_pool) grid positions for synthetic estimators


def select_controls(
    match_tables: dict[str, pd.DataFrame],
    match_outcomes: tuple[str, ...],
    donor_positions: np.ndarray,
    units: pd.DataFrame,
    statics,
    window: EventWindow,
    spec: DesignSpec = DEFAULT_SPEC,
    exclude_self: bool = False,
) -> ControlSet | None:
    """Two-stage control selection for units sharing one opening (one window)."""
    match_periods = [window.calendar(r) for r in window.match]
    donor_x = np.hstack([table_values(match_tables[o], donor_positions, match_periods)
                         for o in match_outcomes])
    donor_ok = np.isfinite(donor_x).all(axis=1)
    unit_pos = units["grid_pos"].to_numpy(dtype=int)
    unit_x = np.hstack([table_values(match_tables[o], unit_pos, match_periods) for o in match_outcomes])
    unit_ok = np.isfinite(unit_x).all(axis=1)
    candidates = spec.matching.candidates
    pool_size = max(candidates, spec.synthetic.donor_pool)
    extra = 1 if exclude_self else 0
    if donor_ok.sum() < candidates + extra or not unit_ok.any():
        return None
    pool_positions = donor_positions[donor_ok]
    units = units.loc[unit_ok].reset_index(drop=True)
    unit_pos = unit_pos[unit_ok]
    index, history = nearest(unit_x[unit_ok], donor_x[donor_ok], pool_size + extra)
    positions = pool_positions[index]
    chosen, static_d, history_d, pools = [], [], [], []
    for row in range(len(units)):
        keep = positions[row] != unit_pos[row] if exclude_self else np.ones(positions.shape[1], bool)
        ordered, ordered_history = positions[row][keep], history[row][keep]
        cand, cand_history = ordered[:candidates], ordered_history[:candidates]
        static = statics.matrix(str(units.loc[row, "opening_month"]))
        if static is None:
            distance = np.zeros(len(cand))
        else:
            distance = np.sqrt(((static[cand] - static[unit_pos[row]]) ** 2).sum(axis=1))
        order = np.argsort(distance, kind="stable")
        chosen.append(cand[order])
        static_d.append(distance[order])
        history_d.append(cand_history[order])
        # A small pool (e.g. existing-station donors) returns fewer columns; drop the
        # spare column even when the unit itself was not among them, so rows align.
        pools.append(ordered[:min(pool_size, positions.shape[1] - extra)])
    return ControlSet(units, np.vstack(chosen), np.vstack(static_d), np.vstack(history_d), np.vstack(pools))


def _gap(treated, controls, base_t, base_c, min_share):
    """Treated change minus mean control change; controls shaped (n, k, periods)."""
    change = controls - base_c[..., None]
    finite = np.isfinite(change)
    count = finite.sum(axis=1)
    mean = np.where(finite, change, 0.0).sum(axis=1) / np.maximum(count, 1)
    mean = np.where(count >= max(1, int(np.ceil(min_share * controls.shape[1]))), mean, np.nan)
    sd = np.sqrt(np.where(finite, (change - mean[:, None, :]) ** 2, 0.0).sum(axis=1)
                 / np.maximum(count - 1, 1))
    se = np.where(count >= 2, sd / np.sqrt(np.maximum(count, 1)), np.nan)
    return (treated - base_t[:, None]) - mean, se


def matched_labels(
    table: pd.DataFrame,
    outcome: str,
    control_set: ControlSet,
    window: EventWindow,
    spec: DesignSpec = DEFAULT_SPEC,
    excluded_relative: set[int] | None = None,
) -> pd.DataFrame:
    """Long label rows for one outcome table (annual or monthly) and one window."""
    units = control_set.units
    rel = list(window.all_relative)
    periods = [window.calendar(r) for r in rel]
    unit_pos = units["grid_pos"].to_numpy(dtype=int)
    y_unit = table_values(table, unit_pos, periods)
    flat = control_set.controls.reshape(-1)
    y_ctrl = table_values(table, flat, periods).reshape(len(units), control_set.controls.shape[1], len(rel))
    match_index = [rel.index(r) for r in window.match]
    base_unit = np.nanmean(y_unit[:, match_index], axis=1) if match_index else np.zeros(len(units))
    base_ctrl = np.nanmean(y_ctrl[:, :, match_index], axis=2)
    share = spec.matching.minimum_finite_control_share
    choices = sorted({spec.matching.controls, *spec.matching.robustness_controls})
    results = {m: _gap(y_unit, y_ctrl[:, :m], base_unit, base_ctrl[:, :m], share) for m in choices}
    main = spec.matching.controls
    half_a = list(range(0, main, 2))
    half_b = list(range(1, main, 2))
    split_a, _ = _gap(y_unit, y_ctrl[:, half_a], base_unit, base_ctrl[:, half_a], share)
    split_b, _ = _gap(y_unit, y_ctrl[:, half_b], base_unit, base_ctrl[:, half_b], share)
    rows = []
    censor = units.get("post_treatment_censor_year", pd.Series(np.nan, index=units.index))
    for j, r in enumerate(rel):
        if r in window.match or (excluded_relative and r in excluded_relative):
            continue
        frame = units[[c for c in units.columns if c != "grid_pos"]].copy()
        frame["outcome"] = outcome
        frame["estimator"] = "match"
        frame["anticipation"] = window.anticipation
        frame["period_unit"] = window.unit
        frame["event_time"] = r
        frame["kind"] = window.kind(r)
        frame["label"] = results[main][0][:, j]
        # Own change from the matching-window baseline, no controls: the raw
        # input of label-free evaluation and of panel-level causal learners.
        frame["treated_change"] = y_unit[:, j] - base_unit
        frame["se"] = results[main][1][:, j]
        for m in choices:
            frame[f"label_m{m}"] = results[m][0][:, j]
        frame["label_half_a"] = split_a[:, j]
        frame["label_half_b"] = split_b[:, j]
        frame["static_distance_main"] = control_set.static_distance[:, :main].mean(axis=1)
        frame["history_distance_main"] = control_set.history_distance[:, :main].mean(axis=1)
        dropped = np.array([censored(window, r, spec, c) for c in censor])
        frame.loc[dropped, [c for c in frame.columns if c.startswith("label")] + ["se", "treated_change"]] = np.nan
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def synthetic_effects(
    estimator: str,
    table: pd.DataFrame,
    target_position: int,
    pool: np.ndarray,
    window: EventWindow,
    spec: DesignSpec = DEFAULT_SPEC,
    runtime=None,
) -> tuple[dict[int, float], str]:
    """GSC or MC effects at labelled relative periods for one target.

    Returns ``({relative: effect}, status)``; on failure the dict is empty and
    status carries the estimator's error message.
    """
    from urban_intervention.causal.gpu.contracts import PanelData
    from urban_intervention.causal.gpu.gsc import GSCConfig, fit_gsc
    from urban_intervention.causal.gpu.matrix_completion import (
        MatrixCompletionConfig,
        fit_matrix_completion,
    )

    periods = [p for p in table.columns if spec.timing.data_first_year <= _year(p) <= spec.timing.data_last_year]
    positions = np.concatenate([[target_position], pool])
    y = table_values(table, positions, periods).T  # periods x units
    keep = np.isfinite(y).sum(axis=0) >= 2
    keep[0] = True
    y = y[:, keep]
    observed = np.isfinite(y)
    first_treated = window.calendar(min((*window.anticipation_periods, 0)))
    treated = np.zeros_like(observed)
    start = next((i for i, p in enumerate(periods) if p >= first_treated), None)
    if start is None:
        return {}, "no treated periods in data range"
    treated[start:, 0] = True
    for r in window.placebo:
        period = window.calendar(r)
        if period in periods:
            observed[periods.index(period), 0] = False
    y_filled = np.where(observed, y, 0.0)
    try:
        panel = PanelData(y=y_filled, observed=observed, treated=treated, time_ids=periods)
        if estimator == "gsc":
            result = fit_gsc(panel, config=GSCConfig(ranks=spec.synthetic.gsc_ranks,
                                                    min_pre_periods=spec.synthetic.min_pre_periods),
                             runtime=runtime)
        elif estimator == "mc":
            result = fit_matrix_completion(
                panel, config=MatrixCompletionConfig(min_pre_periods=spec.synthetic.min_pre_periods),
                runtime=runtime)
        else:
            raise ValueError(f"Unknown synthetic estimator: {estimator}")
    except (ValueError, RuntimeError, FloatingPointError) as error:
        return {}, f"failed: {error}"
    counterfactual = np.asarray(result.counterfactual, dtype=float)
    effects = {}
    for r in window.labelled:
        period = window.calendar(r)
        if period in periods and np.isfinite(y[periods.index(period), 0]):
            effects[r] = float(y[periods.index(period), 0] - counterfactual[periods.index(period)])
    return effects, "ok"


def _year(period) -> int:
    return int(period.year) if hasattr(period, "year") else int(period)


def cohort_pool(control_set: ControlSet, max_size: int) -> np.ndarray:
    """Donors most often nominated by the cohort's units, excluding every cohort target.

    Ties are broken by the mean nomination rank, then by grid position.
    """
    pools = control_set.pool
    nominated = pd.DataFrame({
        "pos": pools.reshape(-1),
        "rank": np.tile(np.arange(pools.shape[1]), pools.shape[0]),
    })
    stats = nominated.groupby("pos")["rank"].agg(["size", "mean"])
    targets = control_set.units["grid_pos"].astype(int).unique()
    stats = stats.drop(index=targets, errors="ignore")
    stats = stats.sort_values(["size", "mean"], ascending=[False, True], kind="stable")
    return stats.index.to_numpy(dtype=int)[:max_size]


def _synthetic_periods(table: pd.DataFrame, spec: DesignSpec) -> list:
    return [p for p in table.columns
            if spec.timing.data_first_year <= _year(p) <= spec.timing.data_last_year]


def _target_masks(y_target: np.ndarray, periods: list, window: EventWindow):
    """(observed, treated) columns for one target, or None without treated periods."""
    first_treated = window.calendar(min((*window.anticipation_periods, 0)))
    start = next((i for i, p in enumerate(periods) if p >= first_treated), None)
    if start is None:
        return None
    observed = np.isfinite(y_target)
    treated = np.zeros(len(periods), dtype=bool)
    treated[start:] = True
    for r in window.placebo:
        period = window.calendar(r)
        if period in periods:
            observed[periods.index(period)] = False
    return observed, treated


def _effects_at_labelled(y_target, counterfactual, periods, window) -> dict[int, float]:
    effects = {}
    for r in window.labelled:
        period = window.calendar(r)
        if period in periods and np.isfinite(y_target[periods.index(period)]):
            effects[r] = float(y_target[periods.index(period)] - counterfactual[periods.index(period)])
    return effects


def synthetic_cohort_effects(
    estimator: str,
    table: pd.DataFrame,
    target_positions: np.ndarray,
    pool: np.ndarray,
    window: EventWindow,
    spec: DesignSpec = DEFAULT_SPEC,
    runtime=None,
) -> list[tuple[dict[int, float], str]]:
    """GSC or MC effects for every target of one cohort on a shared donor panel.

    Returns one ``({relative: effect}, status)`` per target, in input order;
    ``status`` is ``"ok rank=r"`` / ``"ok lambda=x"`` or ``"failed: ..."``.
    """
    from dataclasses import replace

    from urban_intervention.causal.gpu.contracts import PanelData
    from urban_intervention.causal.gpu.gsc import (
        GSCConfig,
        _select_one_standard_error,
        _target_counterfactual,
        fit_gsc,
    )
    from urban_intervention.causal.gpu.linalg import as_panel_tensors, fit_interactive_fixed_effects
    from urban_intervention.causal.gpu.matrix_completion import (
        MatrixCompletionConfig,
        fit_matrix_completion,
    )
    from urban_intervention.causal.gpu.runtime import RuntimeConfig, TorchRuntime

    targets = np.asarray(target_positions, dtype=int)
    periods = _synthetic_periods(table, spec)
    y_controls = table_values(table, np.asarray(pool, dtype=int), periods).T  # periods x donors
    y_controls = y_controls[:, np.isfinite(y_controls).sum(axis=0) >= 2]
    y_targets = table_values(table, targets, periods).T  # periods x targets
    masks = [_target_masks(y_targets[:, i], periods, window) for i in range(len(targets))]
    if all(m is None for m in masks):
        return [({}, "failed: no treated periods in data range")] * len(targets)
    if y_controls.shape[1] < 2:
        return [({}, "failed: too few donors with observed outcomes")] * len(targets)
    scale = float(np.nanstd(y_controls, ddof=1))
    if not np.isfinite(scale) or scale <= 0:
        return [({}, "failed: donor panel has no outcome variance")] * len(targets)
    errors = (ValueError, RuntimeError, FloatingPointError)
    results: list = [None if m is not None else ({}, "failed: no treated periods in data range")
                     for m in masks]

    def panel_for(i: int) -> PanelData:
        observed_t, treated_t = masks[i]
        y = np.column_stack([y_targets[:, i], y_controls]) / scale
        observed = np.column_stack([observed_t, np.isfinite(y_controls)])
        treated = np.zeros_like(observed)
        treated[:, 0] = treated_t
        return PanelData(y=np.where(observed, y, 0.0), observed=observed, treated=treated,
                         time_ids=periods)

    # Representative targets for tuning: most observed untreated periods first.
    candidates = [i for i, m in enumerate(masks) if m is not None]
    candidates.sort(key=lambda i: -int((masks[i][0] & ~masks[i][1]).sum()))
    candidates = candidates[: spec.synthetic.tuning_attempts]
    last_error = "no representative target"

    if estimator == "gsc":
        config = GSCConfig(ranks=spec.synthetic.gsc_ranks, min_pre_periods=spec.synthetic.min_pre_periods)
        runtime = runtime or TorchRuntime(RuntimeConfig(seed=config.seed))
        scores: dict[int, list[float]] = {}
        spreads: dict[int, list[float]] = {}
        used = 0
        for k in range(spec.synthetic.gsc_rank_samples if candidates else 0):
            try:
                fit = fit_gsc(panel_for(candidates[k % len(candidates)]),
                              config=replace(config, seed=config.seed + k), runtime=runtime)
            except errors as error:
                last_error = str(error)
                continue
            used += 1
            for r, value in fit.cv_mean_mspe.items():
                scores.setdefault(r, []).append(value)
                spreads.setdefault(r, []).append(fit.cv_se_mspe[r])
        # CV scores only donor cells, so a rank that a short-history target could not
        # evaluate is still comparable; each rank averages the samples that scored it.
        if not used:
            return [r or ({}, f"failed: rank selection: {last_error}") for r in results]
        rank = _select_one_standard_error({r: float(np.mean(v)) for r, v in scores.items()},
                                          {r: float(np.mean(v)) for r, v in spreads.items()}, config.cv_rule)
        finite = np.isfinite(y_controls)
        control_fits: dict = {}

        def control_fit_at(r: int):
            if r not in control_fits:
                control_fits[r] = fit_interactive_fixed_effects(
                    runtime.tensor(np.where(finite, y_controls / scale, 0.0)),
                    runtime.tensor(finite, dtype=runtime.torch.bool),
                    rank=r, force="two-way", max_iter=config.max_iter, tol=config.tol,
                )
            return control_fits[r]

        if not control_fit_at(rank).converged:
            return [r or ({}, "failed: control factor fit did not converge") for r in results]
        for i in range(len(targets)):
            if results[i] is not None:
                continue
            try:
                y, observed, treated = as_panel_tensors(panel_for(i), runtime)
                pre = int((observed[:, 0] & ~treated[:, 0]).sum())
                if pre < config.min_pre_periods:
                    raise ValueError("target lacks enough observed pre-treatment periods")
                target_rank = min(rank, pre - 1)
                control_fit = control_fit_at(target_rank)
                if not control_fit.converged:
                    raise RuntimeError("control factor fit did not converge")
                counterfactual = _target_counterfactual(y, observed, treated, 0, control_fit, target_rank)
                counterfactual = counterfactual.detach().cpu().numpy() * scale
                results[i] = (_effects_at_labelled(y_targets[:, i], counterfactual, periods, window),
                              f"ok rank={target_rank}")
            except errors as error:
                results[i] = ({}, f"failed: {error}")
        return results

    if estimator == "mc":
        config = MatrixCompletionConfig(min_pre_periods=spec.synthetic.min_pre_periods)
        runtime = runtime or TorchRuntime(RuntimeConfig(seed=config.seed))
        penalty = None
        for i in candidates:
            try:
                fit = fit_matrix_completion(panel_for(i), config=config, runtime=runtime)
                penalty = fit.selected_lambda
                counterfactual = np.asarray(fit.counterfactual, dtype=float) * scale
                results[i] = (_effects_at_labelled(y_targets[:, i], counterfactual, periods, window),
                              f"ok lambda={penalty:.6g}")
                break
            except errors as error:
                last_error = str(error)
        if penalty is None:
            return [r or ({}, f"failed: penalty selection: {last_error}") for r in results]
        fixed = replace(config, fixed_lambda=penalty)
        for i in range(len(targets)):
            if results[i] is not None:
                continue
            try:
                fit = fit_matrix_completion(panel_for(i), config=fixed, runtime=runtime)
                counterfactual = np.asarray(fit.counterfactual, dtype=float) * scale
                results[i] = (_effects_at_labelled(y_targets[:, i], counterfactual, periods, window),
                              f"ok lambda={penalty:.6g}")
            except errors as error:
                results[i] = ({}, f"failed: {error}")
        return results

    raise ValueError(f"Unknown synthetic estimator: {estimator}")
