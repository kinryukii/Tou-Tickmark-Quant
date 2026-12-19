"""Paired sector-weight attribution on frozen T7 development decisions."""
from datetime import date
from itertools import groupby
from math import fsum, isclose, isfinite
from random import Random

from tools.t7_market_quantile_stats import _draw


def _scale(left, right):
    common = min(left, right)
    return (common / left if left else 1., common / right if right else 1.)


def _project(row):
    equity_a, equity_b = row["strength_equity"], row["equal_equity"]
    if not all(isfinite(w) and 0 <= w <= 1 + 1e-12 for w in (equity_a, equity_b)):
        raise ValueError("Invalid sector portfolio exposure")
    a, b = row["strength_return"], row["equal_return"]
    if not row["joint"] or a is None or b is None:
        return None
    if not all(isfinite(value) for value in (a, b)) or any(
            w == 0 and abs(value) > 1e-12 for w, value in ((equity_a, a), (equity_b, b))):
        raise ValueError("Invalid sector portfolio return under zero-interest cash")
    sa, sb = _scale(equity_a, equity_b)
    return equity_a, equity_b, a, b, min(equity_a, equity_b), sa * a, sb * b


def _totals(paired):
    return tuple(fsum(col) for col in zip(*paired, strict=True))


def _deltas(totals, n, full_scale):
    equity_a, equity_b, ret_a, ret_b, _, daily_a, daily_b = totals
    sa, sb = _scale(equity_a, equity_b)
    return dict(matched=(sa * ret_a - sb * ret_b) / n, raw=(ret_a - ret_b) / n,
                daily_matched=(daily_a - daily_b) / n,
                full_scale=(full_scale[0] * ret_a - full_scale[1] * ret_b) / n)


def _detail(name, scale, totals, paired):
    n = len(paired)
    if name == "daily_matched":
        equity_a = equity_b = totals[4] / n
        a, b = totals[5] / n, totals[6] / n
        diffs = [row[5] - row[6] for row in paired]
    else:
        sa, sb = scale
        equity_a, equity_b = sa * totals[0] / n, sb * totals[1] / n
        a, b = sa * totals[2] / n, sb * totals[3] / n
        diffs = [sa * row[2] - sb * row[3] for row in paired]
    wins = sum(x > 1e-12 for x in diffs)
    losses = sum(x < -1e-12 for x in diffs)
    if name in ("matched", "daily_matched") and not isclose(equity_a, equity_b, abs_tol=1e-12):
        raise ValueError("Sector exposures do not match")
    return dict(days=n, strength_scale=scale[0], equal_scale=scale[1], strength_equity=equity_a,
                equal_equity=equity_b, strength_return=a, equal_return=b, mean_difference=a - b,
                sum_difference=fsum(diffs), wins=wins, ties=n - wins - losses, losses=losses)


def _period(segments, full_scale):
    rows = [row for segment in segments for row in segment]
    projected = [[_project(row) for row in segment] for segment in segments]
    paired = [entry for segment in projected for entry in segment if entry is not None]
    n = len(paired)
    result = dict(clocks=len(rows), joint_days=sum(bool(row["joint"]) for row in rows), paired_days=n)
    names = ("matched", "raw", "daily_matched", "full_scale")
    if n == 0:
        return dict(result, **{name: {} for name in names})
    totals = _totals(paired)
    scales = (_scale(totals[0], totals[1]), (1., 1.), (None, None), full_scale)
    rng = Random(20261205)
    draws = {name: [] for name in names}
    for _ in range(1500):
        sample = [entry for segment in projected for entry in _draw(segment, rng) if entry is not None]
        if sample:
            for name, value in _deltas(_totals(sample), len(sample), full_scale).items():
                draws[name].append(value)
    for name, scale in zip(names, scales):
        values = sorted(draws[name])
        detail = _detail(name, scale, totals, paired)
        detail["difference_ci95"] = ([values[int(p * (len(values) - 1))] for p in (.025, .975)]
                                     if values else None)
        detail["bootstrap_draws"] = len(values)
        result[name] = detail
    return result


def summarize(rows, start, end):
    """Compare strength minus equal-sector returns, retaining date gaps and joint support."""
    start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
    days = [date.fromisoformat(row["decision_at"][:10]) for row in rows]
    values = [date.fromisoformat(row["valuation_date"]) for row in rows]
    if (start_date > end_date or any(b <= a for a, b in zip(days, days[1:]))
            or any(v < d for v, d in zip(values, days))):
        raise ValueError("Invalid decision window or valuation clock")
    paired = [p for row in rows if (p := _project(row)) is not None]
    if not paired:
        raise ValueError("No paired sector portfolio returns")
    totals = _totals(paired)
    full_scale = _scale(totals[0], totals[1])
    before = [row for row, d in zip(rows, days) if d < start_date]
    middle = [row for row, d in zip(rows, days) if start_date <= d <= end_date]
    after = [row for row, d in zip(rows, days) if d > end_date]
    clean_before = [list(group) for valid, group in groupby(
        before, key=lambda row: date.fromisoformat(row["valuation_date"]) < start_date) if valid]
    segments = dict(full=[rows], window=[middle], remainder=[before, after],
                    outside_no_overlap=[*clean_before, after])
    periods = {name: _period(parts, full_scale) for name, parts in segments.items()}
    total = periods["full"]["full_scale"]["sum_difference"]
    contributions = [periods[name]["full_scale"].get("sum_difference", 0.) for name in ("window", "remainder")]
    if not isclose(fsum(contributions), total, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError("Contributions under common fixed scales do not reconcile")
    for period in periods.values():
        fixed = period["full_scale"]
        if fixed:
            fixed["share_of_total_difference"] = fixed["sum_difference"] / total if total else None
    return dict(periods=periods, window_start=start, window_end=end,
                bootstrap="1500 circular five-decision blocks, seed 20261205; noncontiguous original "
                          "segments sampled separately, missing decisions retained before pairing. "
                          "Period exposure match reestimated in each draw. Full-scale attribution "
                          "intervals conditional on fixed full-period coefficients.")
