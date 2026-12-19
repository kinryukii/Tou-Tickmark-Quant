"""Exposure-matched timing attribution by decision period on a frozen development clock."""
from datetime import date
from math import fsum, isclose
from random import Random

from tools.t7_market_timing import Pair, metrics


def _draw(segment, rng):
    """Keep a segment's original calendar length and its missing decisions."""
    n = len(segment)
    sample = []
    for _ in range((n + 4) // 5):
        start = rng.randrange(n)
        sample.extend(segment[(start + offset) % n] for offset in range(5))
    return sample[:n]


def _comparisons(rows, full_budget):
    scored = [row for row in rows if row.scored]
    return {
        "matched": metrics(scored, "matched", prior=None),
        "flat": metrics(scored, "flat", prior=None),
        "full_budget": metrics(scored, "matched", prior=None, frozen=full_budget),
    }


def _period(segments, full_budget):
    rows = [row for segment in segments for row in segment]
    result = _comparisons(rows, full_budget)
    draws = {name: [] for name in result}
    if any(result.values()):
        rng = Random(20261205)
        for _ in range(1500):
            sample = [row for segment in segments for row in _draw(segment, rng)]
            for name, comparison in _comparisons(sample, full_budget).items():
                if comparison:
                    draws[name].append(comparison["mean_difference"])
    for name, comparison in result.items():
        if comparison:
            values = sorted(draws[name])
            comparison["bootstrap_draws"] = len(values)
            comparison["difference_ci95"] = (
                [values[int(p * (len(values) - 1))] for p in (0.025, 0.975)]
                if values else None)
            comparison["sum_difference"] = comparison["days"] * comparison["mean_difference"]
            if name != "full_budget" and not isclose(comparison["initial_equity"],
                                                      comparison["reference_equity"], abs_tol=1e-11):
                raise ValueError("Period exposure match failed")
    return dict(result, clocks=len(rows), joint_days=sum(row.joint for row in rows),
                paired_days=sum(row.scored for row in rows))


def summarize(rows: list[Pair], start: str, end: str, valuation_dates: dict | None = None) -> dict:
    """Calculate each period's own exposure match and its additive full-budget attribution."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    days = [date.fromisoformat(row.clock[:10]) for row in rows]
    if last < first or any(b <= a for a, b in zip(days, days[1:])):
        raise ValueError("Expected ordered decision days and an inclusive interval")
    before = [row for day, row in zip(days, rows) if day < first]
    during = [row for day, row in zip(days, rows) if first <= day <= last]
    after = [row for day, row in zip(days, rows) if day > last]
    whole = metrics([row for row in rows if row.scored], "matched", prior=None)
    if not whole:
        raise ValueError("No funded paired decisions for timing attribution")
    budget = whole["fixed_weight"]
    periods = {name: _period(segments, budget) for name, segments in (
        ("full", [rows]), ("window", [during]), ("remainder", [before, after]))}
    if valuation_dates is not None:
        if any(date.fromisoformat(valuation_dates[row.clock]) < day for row, day in zip(rows, days)):
            raise ValueError("Valuation precedes its decision")
        clean_before = [row for row in before if date.fromisoformat(valuation_dates[row.clock]) < first]
        periods["outside_no_overlap"] = _period([clean_before, after], budget)
    total = periods["full"]["full_budget"]["sum_difference"]
    parts = [periods[name]["full_budget"].get("sum_difference", 0) for name in ("window", "remainder")]
    if not isclose(total, fsum(parts), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Period contributions do not sum to the whole")
    for entry in periods.values():
        fixed = entry["full_budget"]
        if fixed:
            fixed["share_of_total_difference"] = fixed["sum_difference"] / total if total else None
    return dict(periods=periods, window_start=start, window_end=end,
                bootstrap="1500 circular moving-block draws, block length 5 original decision clocks, "
                          "seed 20261205; two-sided percentile intervals. Remainder segments sampled separately. "
                          "Matched and flat coefficients re-estimated per draw. Full-budget interval conditional "
                          "on the observed common fixed coefficient.")
