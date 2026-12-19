"""Frozen pre-open T6 thresholds and separately timed daily opening diagnostics."""
from bisect import bisect_left, insort
import math


LOOKBACK = 120
MIN_PAIRS = 60
STALE_SESSIONS = 5


def signed_gap(previous, current):
    if (previous is None or current is None or previous["close"] is None
            or current["open"] is None or current["split_ratio"] is None):
        return None
    value = current["split_ratio"] * current["open"] / previous["close"] - 1.
    if not math.isfinite(value):
        raise ValueError("T6 opening price pair has a nonfinite return")
    return value


def _quantile(ordered, fraction):
    index = fraction * (len(ordered) - 1)
    left = int(index)
    lo, hi = ordered[left], ordered[math.ceil(index)]
    return lo + (hi - lo) * (index - left)


def summarize(ordered, recent_pairs):
    count = len(ordered)
    if count < MIN_PAIRS:
        return count, None, None, "insufficient_verified_pairs"
    if all(value is None for value in recent_pairs):
        return count, None, None, "no_verified_pair_in_last_five_sessions"
    return count, _quantile(ordered, .95), _quantile(ordered, .90), None


def _revision_sweep(versions, opens):
    """Publish only revisions strictly before the open, including late prior-day revisions."""
    events = iter(sorted((bar["published_at"], pos, bar)
                         for pos, rows in enumerate(versions) for bar in rows))
    upcoming = next(events, None)
    visible = [None] * len(versions)
    for i, opened_at in enumerate(opens):
        changed = set()
        while upcoming is not None and upcoming[0] < opened_at:
            _, j, bar = upcoming
            if j >= i:
                raise ValueError("Daily history contains a current or future session before the open")
            visible[j] = bar
            changed.update((j, j + 1))
            upcoming = next(events, None)
        yield i, visible, changed


def thresholds(versions, opens):
    """Yield the threshold and the frozen, adjacent prior bar for every calendar session."""
    pairs = [None] * len(versions)
    ordered = []
    for i, visible, changed in _revision_sweep(versions, opens):
        lower = max(1, i - LOOKBACK)
        expired = i - LOOKBACK - 1
        if expired >= 1 and pairs[expired] is not None:
            del ordered[bisect_left(ordered, pairs[expired])]
        # The newest pair enters the window even when there was no new publication.
        changed.add(i - 1)
        for j in changed:
            if not lower <= j < i:
                continue
            old = pairs[j]
            if old is not None:
                del ordered[bisect_left(ordered, old)]
            new = signed_gap(visible[j - 1], visible[j])
            pairs[j] = new
            if new is not None:
                insort(ordered, new)
        recent = pairs[max(1, i - STALE_SESSIONS):i]
        yield summarize(ordered, recent), visible[i - 1] if i else None


def diagnose(asset, day, opened_at, closed_at, threshold, previous, observations):
    """A daily vintage provides event evidence only, with no executable opening timestamp."""
    count, q95, q90, reason = threshold
    opening = next((bar for bar in observations if bar["open"] is not None and bar["split_ratio"] is not None),
                   None)
    gap = signed_gap(previous, opening)
    prior_close = previous["close"] if previous is not None else None
    release = prior_close * (1. + max(0., q90)) if q90 is not None and prior_close is not None else None
    return {
        "asset": asset, "session": day, "threshold_as_of": opened_at, "regular_close_at": closed_at,
        "history_pairs": count, "q95": q95, "q90": q90, "history_missing_reason": reason,
        "prior_close": prior_close, "prior_close_available_at": previous["published_at"] if previous else None,
        "observed_gap": gap, "daily_vintage_available_at": opening["published_at"] if opening else None,
        "daily_abnormal": gap > max(0., q95) if gap is not None and q95 is not None else None,
        "absolute_5pct": gap >= .05 or math.isclose(gap, .05, rel_tol=0., abs_tol=1e-14) if gap is not None else None,
        "release_in_prior_units": release,
        "postclose_release_in_as_traded_units": release / opening["split_ratio"]
        if release is not None and opening is not None else None,
        "timely_open_confirmed": False,
    }
