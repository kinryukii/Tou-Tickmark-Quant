"""Paired five-session development replay for the T3 52-week-high feature."""

from collections import Counter, defaultdict
from statistics import mean

from .t3_dual_label_evaluation import Candidate, _comparison, _finite, _gross, _select
from .t3_nomination import TRADE_RANK
from .t3_rff_evaluation import REPLICATES, ROUND_TRIP_BPS, _block_confidence


HIGH_RETURN = "high_minus_return"
HIGH_ORIGINAL = "high_minus_original"
RETURN_ORIGINAL = "return_minus_original"
HIGH_COMMON_ORIGINAL = "high_minus_common_original"
COMMON_ORIGINAL_ORIGINAL = "common_original_minus_original"
PRIMARY = (HIGH_RETURN, HIGH_ORIGINAL)
CONTRASTS = (*PRIMARY, RETURN_ORIGINAL, HIGH_COMMON_ORIGINAL, COMMON_ORIGINAL_ORIGINAL)
COUNTS = (
    "top150_rows", "original_score_rows", "common_score_rows", "fixed_slots",
    "joint_score_slots", "fallback_slots", "missing_selected_outcome_slots",
)


def _industry(rows):
    original_pool = [row for row in rows if _finite(row.baseline)]
    common_pool = [row for row in original_pool if _finite(row.ordinary) and _finite(row.risk)]
    if not original_pool:
        return None
    original = _select(original_pool, [row.baseline for row in original_pool])
    supported = len(common_pool) >= 2
    if supported:
        return_pick = _select(common_pool, [row.ordinary for row in common_pool])
        high_pick = _select(common_pool, [row.risk for row in common_pool])
        common_original = _select(common_pool, [row.baseline for row in common_pool])
    else:
        return_pick = high_pick = common_original = original
    return {
        "original": original.asset, "return": return_pick.asset, "high": high_pick.asset,
        "common_original": common_original.asset, "joint_score_support": supported,
        "original_score_rows": len(original_pool), "common_score_rows": len(common_pool),
        "return_gross": _gross(return_pick, original), "high_gross": _gross(high_pick, original),
        "common_original_gross": _gross(common_original, original),
        "high_common_gross": _gross(high_pick, common_original),
    }


def _switches(sleeves, left, right):
    return sum(row[left] != row[right] for row in sleeves)


def _average_gross(sleeves, key):
    if not sleeves or any(row[key] is None for row in sleeves):
        return None
    return mean(row[key] for row in sleeves)


def evaluate_day(groups):
    """Keep the original industry sleeves and choose from shared scores before using returns."""
    decisions, assets = {}, set()
    count = 0
    for industry, candidates in sorted(groups.items()):
        rows = []
        for candidate in candidates:
            row = Candidate(*candidate)
            if row.asset in assets or row.industry != industry:
                raise ValueError("Duplicate security or inconsistent T3 industry")
            assets.add(row.asset)
            if 1 <= row.rank <= TRADE_RANK:
                rows.append(row)
        count += len(rows)
        sleeve = _industry(rows)
        if sleeve is not None:
            decisions[industry] = sleeve

    sleeves = list(decisions.values())
    slots = len(sleeves)
    joint = sum(row["joint_score_support"] for row in sleeves)
    missing = sum(row["return_gross"] is None or row["high_gross"] is None for row in sleeves)
    complete = slots > 0 and missing == 0
    high_gross = _average_gross(sleeves, "high_gross") if complete else None
    return_gross = _average_gross(sleeves, "return_gross") if complete else None
    common_gross = _average_gross(sleeves, "common_original_gross")
    high_common = _average_gross(sleeves, "high_common_gross")
    high_switches = _switches(sleeves, "high", "original")
    return_switches = _switches(sleeves, "return", "original")
    common_switches = _switches(sleeves, "common_original", "original")
    return {
        "top150_rows": count,
        "original_score_rows": sum(row["original_score_rows"] for row in sleeves),
        "common_score_rows": sum(row["common_score_rows"] for row in sleeves),
        "fixed_slots": slots, "joint_score_slots": joint, "fallback_slots": slots - joint,
        "missing_selected_outcome_slots": missing, "complete_paired_date": complete,
        "comparisons": {
            HIGH_RETURN: _comparison(high_gross - return_gross if complete else None,
                                     high_switches - return_switches,
                                     _switches(sleeves, "high", "return"), slots),
            HIGH_ORIGINAL: _comparison(high_gross, high_switches, high_switches, slots),
            RETURN_ORIGINAL: _comparison(return_gross, return_switches, return_switches, slots),
            HIGH_COMMON_ORIGINAL: _comparison(high_common, high_switches - common_switches,
                                              _switches(sleeves, "high", "common_original"), slots),
            COMMON_ORIGINAL_ORIGINAL: _comparison(common_gross, common_switches, common_switches, slots),
        },
        "sleeves": decisions,
    }


def _averages(records, name):
    pairs = [row["comparisons"][name] for row in records]
    observed = [item for item in pairs if item["gross_bps"] is not None]
    switch_rates = [item["switch_rate"] for item in pairs if item["switch_rate"] is not None]
    return {
        "paired_dates": len(observed),
        "gross_bps": mean(row["gross_bps"] for row in observed) if observed else None,
        "switch_rate": mean(switch_rates) if switch_rates else None,
        **{field: {cost: mean(row[field][cost] for row in observed) if observed else None
                   for cost in ROUND_TRIP_BPS} for field in ("cost_delta_bps", "net_bps")},
    }


def _period(records):
    return {
        "decision_dates": len(records),
        "paired_dates": sum(row["complete_paired_date"] for row in records),
        "dates_with_joint_score_slots": sum(row["joint_score_slots"] > 0 for row in records),
        "comparisons": {name: _averages(records, name) for name in CONTRASTS},
    }


def summarize(dates, *, bootstrap_reps=REPLICATES, minimum_useful_bps=0.0, decision_calendar=None):
    """Aggregate date-equal results and keep missing outcomes on their original clocks."""
    if not isinstance(bootstrap_reps, int) or bootstrap_reps < 1 or not _finite(minimum_useful_bps):
        raise ValueError("Invalid T3 evaluation specification")
    date_keys = sorted(dates)
    calendar = date_keys if decision_calendar is None else sorted(set(decision_calendar))
    positions = {day: i for i, day in enumerate(calendar)}
    if any(day not in positions for day in date_keys):
        raise ValueError("T3 decision date is absent from the supplied market calendar")
    years, phases = defaultdict(list), defaultdict(list)
    active_dates = (day for day in date_keys if dates[day]["fixed_slots"] > 0)
    start = next(active_dates, None)
    records = [dates[day] for day in date_keys]
    path = []
    if start is not None:
        for day in calendar[positions[start]:positions[date_keys[-1]] + 1]:
            row = dates.get(day)
            path.append([row["comparisons"][name]["net_bps"]["high"] if row else None for name in PRIMARY])
    for day, row in zip(date_keys, records, strict=True):
        years[day[:4]].append(row)
        phases[str(positions[day] % 5)].append(row)
    bands = _block_confidence(path, PRIMARY, bootstrap_reps)
    lower = {name: bands.get("20", {}).get(name, {}).get("lower_95pct_one_sided_familywise_bps") for name in PRIMARY}
    counts = Counter({key: sum(row[key] for row in records) for key in COUNTS})
    joint = [row for row in records if row["joint_score_slots"] > 0]
    return {
        **_period(records), "coverage": dict(counts),
        "dates_with_missing_selected_outcomes": sum(row["missing_selected_outcome_slots"] > 0 for row in records),
        "high_cost_block_sensitivity": bands,
        "high_cost_familywise_lower_bps_20d": lower,
        "minimum_useful_bps": minimum_useful_bps,
        "historical_proxy_pass": all(value is not None and value > minimum_useful_bps for value in lower.values()),
        "joint_score_period": _period(joint),
        "by_year": {year: _period(rows) for year, rows in sorted(years.items())},
        "nonoverlapping_phases": {str(i): _period(phases[str(i)]) for i in range(5)},
    }
