"""Separate as-of T4 actions from the evidence that can settle their outcomes."""
from dataclasses import replace

import numpy as np

from . import account, t4_samples
from .t4_intraday_data import NORMAL_DELAY, STEP, STRESS_DELAY


def trace(plan, scores=None, *, fixed=None):
    """Choose the single start using only the policy's as-of inputs."""
    schedule = plan.schedule
    if not len(schedule):
        raise ValueError("T4 plan has no decision minutes")
    deadline = len(schedule) - 1
    if fixed is not None:
        if not 0 <= fixed <= deadline or int(fixed) != fixed:
            raise ValueError("T4 fixed start is outside the plan")
        return dict(start=int(fixed), reason="fixed_start", fallback_at=None)
    if scores is None:
        return dict(start=int(schedule[0]), reason="historical_schedule", fallback_at=None)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(schedule),):
        raise ValueError("T4 scores must align with the decision minutes")
    for i, score in enumerate(scores[:-1]):
        if not np.isfinite(score):
            return dict(start=int(schedule[i]), reason="missing_features_fallback", fallback_at=i)
        if score >= 0:
            return dict(start=i, reason="model_trigger", fallback_at=None)
    return dict(start=deadline, reason="deadline_attempt", fallback_at=None)


def _indices(plan, indices):
    raw = np.asarray(indices)
    if raw.ndim != 1:
        raise ValueError("T4 candidate indices must be one-dimensional")
    if len(raw) and (raw.dtype.kind not in "iu" or raw.min() < 0 or raw.max() >= len(plan.schedule)):
        raise IndexError("T4 candidate outside the plan")
    return raw.astype(np.intp, copy=False)


def _windows(plan, indices, stress):
    offset = (plan.first_at - plan._minutes.opened) // STEP
    offset += STRESS_DELAY if stress else NORMAL_DELAY
    return indices[:, None] + offset + np.arange(plan._window)


def _prefix_outcomes(plan, indices, windows, length, stress):
    if length == plan._window and plan.maturity is not None:
        return plan.outcomes(indices, stress=stress)
    # This projection values only the verified prefix. With missing terminal or
    # sell reference, a positive bookkeeping mark can recover fill evidence,
    # and those substitute values never enter the reported economics.
    reference = plan.reference if plan.reference is not None else account.ONE
    terminal = plan.terminal if plan.terminal is not None else reference
    end_slot = int(windows[0, length - 1])
    proof = t4_samples._admitted(plan._minutes.rows[end_slot])
    prefix = replace(plan, _window=length, reference=reference, terminal=terminal,
                     maturity=proof, _cache={})
    return prefix.outcomes(indices, stress=stress)


def _observed_in_prefix(plan, windows, lengths):
    inside = np.arange(plan._window) < lengths[:, None]
    if plan._profile_data is not None:
        return ((plan._profile_data.volume[windows] > 0) & inside).any(axis=1)
    return np.asarray([
        any(plan._minutes.rows[slot]["status"] == "observed" for slot in window[:length])
        for window, length in zip(windows, lengths, strict=True)
    ])


def _measure(plan, indices, stress):
    """Return numeric outcomes plus the verified contiguous prefix lengths."""
    results = np.full((len(indices), 4), np.nan)
    results[:, 2] = 0
    windows = _windows(plan, indices, stress)
    complete = plan._valid[windows]
    lengths = np.cumprod(complete, axis=1).sum(axis=1)
    if not len(indices) or _censored(plan):
        return results, lengths

    results[:, 1] = 0
    if plan.reference is None and plan.side == "buy":
        possible = _observed_in_prefix(plan, windows, lengths)
        results[:, 2] = (lengths == plan._window) & ~possible
        return results, lengths

    half_lot_fraction = 0.0000005 / float(plan.quantity)
    rounding_tolerance = min(plan._window * np.finfo(float).eps, half_lot_fraction)
    for length in np.unique(lengths):
        if not length:
            continue
        rows = np.flatnonzero(lengths == length)
        wealth, filled, remainder = _prefix_outcomes(
            plan, indices[rows], windows[rows], int(length), stress
        ).T
        full = np.isfinite(filled) & (np.abs(filled - 1) <= rounding_tolerance)
        proved = np.isfinite(filled) & ((length == plan._window) | full)
        results[rows, 1] = np.where(full, 1, filled)
        results[rows, 2] = proved
        if plan.reference is not None and plan.terminal is not None and proved.any():
            marked = (float(account.BPS * (plan.terminal / plan.reference - 1))
                      if plan.side == "buy" else 0.0)
            scored = rows[proved]
            results[scored, 0] = marked - wealth[proved]
            results[scored, 3] = np.where(full[proved], 0, remainder[proved])
    return results, lengths


def _censored(plan):
    return plan.maturity is None and plan.reference is not None and plan.terminal is not None


def paths(plan, indices, *, stress=False):
    """Return cost, verified fill fraction, final-fill evidence, and residual cost."""
    indices = _indices(plan, indices)
    return _measure(plan, indices, stress)[0]


def _reason(plan, start, stress, length, fill, proved, cost):
    if _censored(plan):
        return "outcome_immature_at_cutoff", "outcome_immature_at_cutoff"
    if proved:
        if length < plan._window:
            fill_reason = "filled_before_data_gap"
        elif fill == 0:
            window = _windows(plan, np.asarray([start]), stress)[0]
            if any(plan._minutes.rows[slot]["status"] == "halt" for slot in window):
                fill_reason = "certified_halt_no_fill"
            elif all(plan._minutes.rows[slot]["status"] == "zero" for slot in window):
                fill_reason = "certified_zero_no_fill"
            else:
                fill_reason = "known_zero_fill"
        else:
            fill_reason = "known_fill"
    elif plan.reference is None and plan.side == "buy":
        fill_reason = "sizing_reference_unavailable"
    else:
        fill_reason = "execution_data_gap"

    if np.isfinite(cost):
        cost_reason = "scored"
    elif plan.reference is None:
        cost_reason = "decision_reference_unavailable"
    elif plan.terminal is None:
        cost_reason = "terminal_mark_unavailable"
    else:
        cost_reason = "execution_data_gap"
    return fill_reason, cost_reason


def _number(value):
    return float(value) if np.isfinite(value) else None


def settle(plan, start, stress=False):
    """Describe the settlement of a chosen start with its own evidence status."""
    indices = _indices(plan, [start])
    outcomes, lengths = _measure(plan, indices, stress)
    cost, fill, proof, opportunity = outcomes[0]
    proved = bool(proof)
    fill_reason, cost_reason = _reason(plan, start, stress, int(lengths[0]), fill, proved, cost)
    return dict(
        cost_bps=_number(cost),
        known_fill_fraction=_number(fill),
        fill_complete_evidence=proved,
        unfilled_opportunity_bps=_number(opportunity),
        reason=fill_reason if cost_reason == "scored" else cost_reason,
        fill_reason=fill_reason,
        cost_reason=cost_reason,
    )

