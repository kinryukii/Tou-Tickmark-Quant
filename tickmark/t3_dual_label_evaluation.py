"""Same-date T3 evaluation of two fixed-weight, label-matched overlays."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean
from typing import NamedTuple

from .evaluation import _ranks
from .t3_nomination import TRADE_RANK
from .t3_rff_evaluation import REPLICATES, ROUND_TRIP_BPS, _block_confidence, _delta


RISK_ORDINARY = "risk_minus_ordinary"
RISK_BASELINE = "risk_minus_baseline"
ORDINARY_BASELINE = "ordinary_minus_baseline"
COMPARISONS = (RISK_ORDINARY, RISK_BASELINE, ORDINARY_BASELINE)
PRIMARY = (RISK_ORDINARY, RISK_BASELINE)
WEIGHT = 1 / 3
BLOCK_LENGTH = 20
PROTOCOL = {
    "target": "original five-session T3 own total return; same-industry relative fallback",
    "top_rank": TRADE_RANK,
    "selection": "one unchanged equal-weight sleeve per baseline-scoreable industry",
    "support": "both overlays fall back to baseline on any mismatch in finite score support",
    "ties": "average tied peer ranks; ascending permanent security ID for equal ranking scores",
    "overlay_weight": WEIGHT,
    "cost": "each overlay pays for its own replacement of the baseline pick",
    "round_trip_bps": ROUND_TRIP_BPS,
    "complete_date": "at least one jointly supported sleeve and both overlay paths observed on all fixed sleeves",
    "primary": PRIMARY,
    "primary_cost": "high",
    "interval": "95% familywise central interval from synchronized 20-decision-day blocks",
    "evidence": "historical_bar_proxy",
}


class Candidate(NamedTuple):
    asset: str
    rank: int
    industry: str | None
    baseline: float | None
    ordinary: float | None
    risk: float | None
    own: float | None
    relative: float | None


def _finite(value):
    return value is not None and isfinite(value)


def _select(group, score):
    return min(zip(group, score, strict=True), key=lambda part: (-part[1], part[0].asset))[0]


def _sleeve(group):
    valid = [[row for row in group if _finite(row[field])] for field in (3, 4, 5)]
    incumbent, ordinary, risk = valid
    if not incumbent:
        return None
    baseline = _select(incumbent, [row.baseline for row in incumbent])
    if incumbent != ordinary or incumbent != risk:
        return baseline, baseline, baseline, False

    baseline_rank, ordinary_rank, risk_rank = (_ranks([row[field] for row in incumbent]) for field in (3, 4, 5))
    # Average ranks are integers or half-integers. The common percentile denominator
    # and 1/3 weight cancel during argmax, preserving exact ties.
    ordinary_pick = _select(incumbent, [2 * e + o for e, o in zip(baseline_rank, ordinary_rank, strict=True)])
    risk_pick = _select(incumbent, [2 * e + r for e, r in zip(baseline_rank, risk_rank, strict=True)])
    return baseline, ordinary_pick, risk_pick, True


def _gross(candidate, reference):
    a = {"asset": candidate.asset, "own": candidate.own, "relative": candidate.relative}
    b = {"asset": reference.asset, "own": reference.own, "relative": reference.relative}
    own = _delta(a, b, "own")
    return own if own is not None else _delta(a, b, "relative")


def _comparison(gross, cost_switches, pick_switches, slots):
    rate = pick_switches / slots if slots else None
    charges = {scenario: bps * cost_switches / slots if slots else None
               for scenario, bps in ROUND_TRIP_BPS.items()}
    return {
        "gross_bps": gross, "switch_rate": rate,
        "cost_delta_bps": charges,
        "net_bps": {scenario: gross - cost if gross is not None else None
                    for scenario, cost in charges.items()},
    }


def _day(decision, fold, groups):
    decisions = {}
    for industry, rows in sorted(groups.items()):
        picks = _sleeve(rows)
        if picks is None:
            continue
        baseline, ordinary, risk, shared = picks
        decisions[industry] = {
            "baseline_asset": baseline.asset, "ordinary_asset": ordinary.asset, "risk_asset": risk.asset,
            "joint_score_support": shared,
            "ordinary_minus_baseline_gross_bps": _gross(ordinary, baseline),
            "risk_minus_baseline_gross_bps": _gross(risk, baseline),
        }

    slots = len(decisions)
    shared = sum(row["joint_score_support"] for row in decisions.values())
    eligible = shared > 0
    matched = eligible and all(
        row["ordinary_minus_baseline_gross_bps"] is not None and row["risk_minus_baseline_gross_bps"] is not None
        for row in decisions.values()
    )
    gross_o = mean(row["ordinary_minus_baseline_gross_bps"] for row in decisions.values()) if matched else None
    gross_r = mean(row["risk_minus_baseline_gross_bps"] for row in decisions.values()) if matched else None
    count_o = sum(row["ordinary_asset"] != row["baseline_asset"] for row in decisions.values())
    count_r = sum(row["risk_asset"] != row["baseline_asset"] for row in decisions.values())
    count_ro = sum(row["risk_asset"] != row["ordinary_asset"] for row in decisions.values())

    return {
        "decision_at": decision, "fold": fold, "fixed_slots": slots, "joint_score_slots": shared,
        "complete_paired_date": matched,
        "comparisons": {
            RISK_ORDINARY: _comparison(gross_r - gross_o if matched else None, count_r - count_o, count_ro, slots),
            RISK_BASELINE: _comparison(gross_r, count_r, count_r, slots),
            ORDINARY_BASELINE: _comparison(gross_o, count_o, count_o, slots),
        },
        "sleeves": decisions,
    }


def _average(path, name):
    if not path:
        return _comparison(None, 0, 0, 0)
    rows = [day["comparisons"][name] for day in path]
    return {
        "gross_bps": mean(row["gross_bps"] for row in rows),
        "switch_rate": mean(row["switch_rate"] for row in rows),
        **{field: {scenario: mean(row[field][scenario] for row in rows) for scenario in ROUND_TRIP_BPS}
           for field in ("cost_delta_bps", "net_bps")},
    }


def evaluate(days, *, bootstrap_reps=REPLICATES):
    """Evaluate three deterministic top-150 portfolios on the same development dates."""
    if not isinstance(bootstrap_reps, int) or bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be a positive integer")
    daily, coverage = [], Counter()
    previous = ""
    for decision, fold, candidates in days:
        day = decision[:10]
        if day <= previous:
            raise ValueError("T3 evaluation needs complete, strictly ordered decision dates")
        previous = day
        groups, seen = defaultdict(list), set()
        for raw in candidates:
            row = Candidate(*raw)
            if row.asset in seen:
                raise ValueError("Duplicate T3 security on one decision date")
            seen.add(row.asset)
            coverage["candidate_rows"] += 1
            if 1 <= row.rank <= TRADE_RANK:
                coverage["top150_rows"] += 1
                if row.industry and row.industry != "unavailable":
                    groups[row.industry].append(row)
                    coverage["top150_baseline_score_rows"] += int(_finite(row.baseline))
                    coverage["top150_common_score_rows"] += int(all(_finite(value) for value in row[3:6]))
                else:
                    coverage["top150_missing_industry_rows"] += 1
        record = _day(decision, fold, groups)
        daily.append(record)
        coverage["fixed_slots"] += record["fixed_slots"]
        coverage["joint_score_slots"] += record["joint_score_slots"]
        coverage["fallback_slots"] += record["fixed_slots"] - record["joint_score_slots"]
        coverage["dates_with_fixed_slots"] += int(record["fixed_slots"] > 0)
        coverage["dates_with_joint_score_sleeve"] += int(record["joint_score_slots"] > 0)
        coverage["joint_score_dates_missing_paired_outcomes"] += int(
            record["joint_score_slots"] > 0 and not record["complete_paired_date"]
        )

    complete = [row for row in daily if row["complete_paired_date"]]
    coverage["decision_dates"] = len(daily)
    coverage["paired_dates"] = len(complete)
    metric_path = [[row["comparisons"][name]["net_bps"]["high"] for name in PRIMARY] for row in daily]
    intervals = _block_confidence(metric_path, PRIMARY, bootstrap_reps).get(str(BLOCK_LENGTH), {}) if daily else {}
    lows = [intervals.get(name, {}).get("central_95pct_familywise_bps") for name in PRIMARY]
    by_fold = defaultdict(list)
    for row in complete:
        by_fold[row["fold"]].append(row)

    return {
        "protocol": {**PROTOCOL, "bootstrap_replicates": bootstrap_reps},
        "coverage": {**coverage, "paired_date_fraction": len(complete) / len(daily) if daily else None},
        "comparisons": {name: _average(complete, name) for name in COMPARISONS},
        "primary_high_cost_intervals_20d": intervals,
        "retain_as_candidate": all(band is not None and band[0] > 0 for band in lows),
        "by_fold": {
            str(fold): {"paired_dates": len(rows), "comparisons": {name: _average(rows, name) for name in COMPARISONS}}
            for fold, rows in sorted(by_fold.items())
        },
        "minimum_use_funds_usd": None,
    }, daily

