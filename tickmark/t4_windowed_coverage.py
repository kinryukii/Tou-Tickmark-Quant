"""Rank admitted T4 windows and aggregate the realized coverage counts."""

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import groupby


COUNTS = (
    "all_plans",
    "trade_plans",
    "eligible_5m_price_plans",
    "eligible_5m_volume_plans",
    "mature_pair_plans",
    "mature_pair_rows",
)
COVERAGE_PLANS = (
    "mature_pair_plans",
    "eligible_5m_price_plans",
    "eligible_5m_volume_plans",
)


def _declared_daily_counts(manifest, days):
    """Count assets with a declared file for each day, without reading bars."""
    if tuple(sorted(set(days))) != days:
        raise ValueError("T4 coverage needs unique trading days in ascending order")
    if not days or not (
        manifest["first_decision"] <= days[0] <= days[-1]
        <= manifest["last_decision"] < manifest["exclusive_cutoff"]
    ):
        raise ValueError("T4 coverage window lies outside the admitted manifest")
    declared = [set() for _ in days]
    for part in manifest["t4"]["minute_parts"]:
        first = bisect_left(days, part["first"])
        stop = bisect_right(days, part["last"], lo=first)
        for index in range(first, stop):
            declared[index].add(part["asset"])
    return tuple(map(len, declared))


def _manifest_summary(period, days, counts):
    return {
        "period": period,
        "first": days[0],
        "last": days[-1],
        "sessions": len(days),
        "declared_asset_sessions": sum(counts),
        "mean_declared_assets": sum(counts) / len(days),
    }


def rank_manifest_months(manifest, days):
    """Rank months by the number of distinct assets with files declared per day."""
    days = tuple(days)
    ranked = []
    counts = _declared_daily_counts(manifest, days)
    for month, observations in groupby(zip(days, counts), key=lambda row: row[0][:7]):
        month_days, month_counts = zip(*observations)
        ranked.append(_manifest_summary(month, month_days, month_counts))
    return sorted(ranked, key=lambda row: (-row["mean_declared_assets"], row["first"]))


def rank_representative_window(manifest, days, sessions=50):
    """Pick the densest contiguous window by the same declared-file proxy."""
    days = tuple(days)
    if type(sessions) is not int or not 1 <= sessions <= len(days):
        raise ValueError("T4 representative window needs a valid session count")
    counts = _declared_daily_counts(manifest, days)
    start = max(range(len(days) - sessions + 1),
                key=lambda index: sum(counts[index:index + sessions]))
    stop = start + sessions
    return _manifest_summary("representative", days[start:stop], counts[start:stop])


def _count_summary():
    return dict.fromkeys(COUNTS, 0) | {"missing": Counter()}


def _period_summary(period, first):
    return _count_summary() | {
        "period": period, "first": first, "last": first, "sessions": 0, "strata": {},
    }


def _add_counts(total, row):
    for field in COUNTS:
        total[field] += row.get(field, 0)
    total["missing"].update(row.get("missing", {}))


def _add_day(summary, row):
    _add_counts(summary, row)
    summary["first"] = min(summary["first"], row["day"])
    summary["last"] = max(summary["last"], row["day"])
    summary["sessions"] += 1
    for name, counts in row.get("strata", {}).items():
        if name not in summary["strata"]:
            summary["strata"][name] = _count_summary()
        _add_counts(summary["strata"][name], counts)


def _finalize(summary):
    for counts in (summary, *summary["strata"].values()):
        plans = counts["trade_plans"]
        counts["coverage"] = {
            field: counts[field] / plans if plans else None for field in COVERAGE_PLANS
        }


def _coverage_key(summary):
    rates = summary["coverage"]
    return tuple(-(rates[field] if rates[field] is not None else -1)
                 for field in COVERAGE_PLANS) + (summary["first"],)


def summarize_daily_coverage(daily):
    """Aggregate daily observed trade-plan counts and rank months by maturity.

    Eligible price, eligible volume and mature-pair plan counts use the trade
    cohort. Mature-pair rows can additionally include training-only plans.
    """
    totals = _period_summary("all", "")
    months = {}
    for row in daily:
        day = row["day"]
        if not totals["sessions"]:
            totals["first"] = day
        month = day[:7]
        if month not in months:
            months[month] = _period_summary(month, day)
        _add_day(totals, row)
        _add_day(months[month], row)
    for summary in (totals, *months.values()):
        _finalize(summary)
    return {"totals": totals, "months": sorted(months.values(), key=_coverage_key)}
