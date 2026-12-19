"""Point-in-time T4 minute sequences and Round 2 labels on the original plan clock."""
from collections import defaultdict

import numpy as np

from . import t4_intraday
from .minutes import STEP
from .t4_intraday_data import HISTORICAL_FEATURES, WINDOWS

SEQUENCE_LENGTH = max(WINDOWS)
SEQUENCE_CHANNELS = ("side_signed_close_open_return", "high_low_range", "log_volume")
_CLOCK = HISTORICAL_FEATURES.index("minutes_since_open")


def seq_for_plan(plan, minute_offsets=None):
    """Oldest to newest published bars; an unavailable window stays entirely NaN.

    Offsets are relative to the first candidate. The default preserves every
    decision, including the deadline, for economic replay and coverage.
    """
    if minute_offsets is None:
        offsets = np.arange(len(plan.schedule))
    else:
        offsets = np.asarray(minute_offsets)
        if offsets.ndim != 1 or (offsets.size and offsets.dtype.kind not in "ui"):
            raise ValueError("T4 sequence offsets must be a vector of integer minute offsets")
        if np.any(offsets < 0) or np.any(offsets >= len(plan.schedule)):
            raise IndexError("T4 sequence candidate outside plan")
        offsets = offsets.astype(np.intp, copy=False)
    result = np.full((len(offsets), SEQUENCE_LENGTH, len(SEQUENCE_CHANNELS)), np.nan, dtype=np.float32)
    minutes = plan._minutes
    profile = plan._profile_data
    if profile is None:
        raise ValueError("T4 minute sequence requires the prepared intraday price profile")
    clocks = (plan.first_at - minutes.opened) // STEP + offsets
    ends = np.asarray(minutes.latest_known)[clocks] + 1
    rows = np.flatnonzero(ends >= SEQUENCE_LENGTH)
    slots = ends[rows, None] + np.arange(-SEQUENCE_LENGTH, 0)
    # This clock includes the publication of every carried mark and certified
    # no-trade bar. A newer published bar cannot make a delayed interior bar visible.
    published = (profile.price_known[slots] <= clocks[rows, None]).all(axis=1)
    rows, slots = rows[published], slots[published]
    opening, high, low, close = profile.ohlc[slots].transpose(2, 0, 1)
    sign = {"buy": 1, "sell": -1}[plan.side]
    result[rows, :, 0] = sign * (close / opening - 1)
    result[rows, :, 1] = high / low - 1
    result[rows, :, 2] = np.log1p(profile.volume[slots])
    return result


def fit_day(plans, r1_model, step, *, return_indices=False):
    """Join common finite X, S and mature R2 y by side, original plan and clock.

    r1_model is the side-indexed realtime R1 model pair from earlier sessions.
    The caller owns the fold boundary. Returns X, S, y and asset arrays (plus
    original plan indices and relative candidate offsets when requested).
    """
    if type(step) is not int or step < 1:
        raise ValueError("T4 candidate sampling step must be a positive integer")
    if not plans:
        return {}
    day = plans[0].day
    if any(plan.day != day for plan in plans):
        raise ValueError("T4 candidate rows must come from exactly one session")
    if r1_model is None:
        return {}  # R2 has no label before a frozen earlier teacher is available.
    eligible = {i for i, p in enumerate(plans) if p.maturity is not None
                and p.maturity.date().isoformat() == day}
    scores = t4_intraday._predict(r1_model, plans, "realtime", eligible=eligible)
    if scores.keys() != eligible:
        raise ValueError("T4 earlier teacher is missing a side required for this session")
    chunks = defaultdict(list)
    for i, plan in enumerate(plans):
        if i not in eligible:
            continue
        rows = t4_intraday._samples(day, [plan], {0: scores[i]}, step=step)
        if plan.side not in rows:
            continue
        x, _, y = rows[plan.side]
        valid = np.isfinite(y)
        if not valid.any():
            continue
        x, y = x[valid], y[valid]
        # The original label builder retains the exact integer exchange minute
        # in X, including calendar staggering and holes in either target.
        first_clock = (plan.first_at - plan._minutes.opened) // STEP
        offsets = x[:, _CLOCK].astype(np.int32) - first_clock
        sequence = seq_for_plan(plan, offsets)
        valid = np.isfinite(sequence).all(axis=(1, 2))
        if valid.any():
            n = int(valid.sum())
            fields = (x[valid], sequence[valid], y[valid], np.repeat(plan.asset, n))
            if return_indices:
                fields += (np.full(n, i, dtype=np.int32), offsets[valid])
            chunks[plan.side].append(fields)
    return {side: tuple(np.concatenate(parts) for parts in zip(*rows))
            for side, rows in chunks.items()}