"""Compare independent five-session T3 targets on paired gross stock return marks."""

import math
from collections import Counter
from itertools import groupby

from .account import COST_SCENARIOS
from .t3_rank_evaluation import ordering


TOP, HOLD = METHODS = ("triple_top", "triple_hold_two")


def compare(rows, dates):
    """Use chronological day and industry panels and the shared exchange-session schedule.

    A review without a scored stock in an industry leaves that target sleeve in cash.
    Each path remembers its own chosen target. Future outcomes enter only the paired marks.
    """
    schedule = tuple(dates)
    if schedule != tuple(sorted(set(schedule))):
        raise ValueError("T3 holding dates must be unique and chronological")
    reviews = schedule[::5]
    review_dates = set(reviews)
    candidates = (row for row in rows if row["day"] in review_dates)
    panels = groupby(candidates, key=lambda row: row["day"])
    panel = next(panels, None)
    prior = {name: {} for name in METHODS}
    transitions = {name: Counter() for name in METHODS}
    coverage = Counter()
    choice_counts = Counter()
    gross_bps = Counter()

    for day in reviews:
        current = {name: {} for name in METHODS}
        if panel is not None and panel[0] < day:
            raise ValueError("T3 holding rows must be chronological")
        if panel is not None and panel[0] == day:
            review_has_mark = False
            seen_industries = set()
            for industry, group in groupby(panel[1], key=lambda row: row["industry"]):
                if industry in seen_industries:
                    raise ValueError("T3 holding rows must be grouped by industry within a date")
                seen_industries.add(industry)
                eligible = list(group)
                if not industry:
                    coverage["unclassified_review_rows"] += len(eligible)
                    continue
                ranked = ordering([row for row in eligible if row["triple"] is not None], "triple")
                if len({row["asset"] for row in eligible}) != len(eligible):
                    raise ValueError("Duplicate T3 holding asset in one industry review")
                if any(not math.isfinite(row["triple"]) for row in ranked):
                    raise ValueError("T3 holding scores must be finite")
                coverage["candidate_industry_reviews"] += 1
                coverage["candidate_review_rows"] += len(eligible)
                coverage["missing_triple_review_rows"] += len(eligible) - len(ranked)
                coverage["partial_score_industry_reviews"] += int(0 < len(ranked) < len(eligible))
                choice_counts[min(3, len(ranked))] += 1
                if not ranked:
                    continue

                leader = ranked[0]
                incumbent = prior[HOLD].get(industry)
                retained = next((row for row in ranked[:2] if row["asset"] == incumbent), leader)
                picks = {TOP: leader, HOLD: retained}
                coverage["different_targets"] += int(retained["asset"] != leader["asset"])
                sides = {}
                for name, pick in picks.items():
                    asset = pick["asset"]
                    old = prior[name].get(industry)
                    entry = old is None
                    switch = old is not None and asset != old
                    transitions[name]["entries"] += int(entry)
                    transitions[name]["switches"] += int(switch)
                    sides[name] = int(entry) + 2 * int(switch)
                    current[name][industry] = asset

                if any(pick.get("own_return") is None for pick in picks.values()):
                    coverage["missing_paired_outcomes"] += 1
                    continue
                outcomes = {name: float(pick["own_return"]) for name, pick in picks.items()}
                if any(not math.isfinite(value) for value in outcomes.values()):
                    raise ValueError("Observed T3 holding marks must be finite")
                coverage["paired_marks"] += 1
                coverage["paired_different_targets"] += int(retained["asset"] != leader["asset"])
                review_has_mark = True
                for name, outcome in outcomes.items():
                    gross_bps[name] += 10000 * outcome
                    transitions[name]["paired_mark_friction_sides"] += sides[name]
            coverage["review_dates_with_paired_marks"] += int(review_has_mark)
            panel = next(panels, None)

        for name in METHODS:
            transitions[name]["exits"] += len(prior[name].keys() - current[name].keys())
        prior = current

    if panel is not None:
        raise ValueError("T3 holding rows must be chronological")

    mark_count = coverage["paired_marks"]
    friction = {scenario: float(cost["slippage_bps"]) + float(cost["fee_bps"])
                for scenario, cost in COST_SCENARIOS.items()}
    methods = {}
    for name, counts in transitions.items():
        mark_sides = counts["paired_mark_friction_sides"]
        methods[name] = {
            "entries": counts["entries"], "exits": counts["exits"], "switches": counts["switches"],
            "all_review_friction_sides": counts["entries"] + counts["exits"] + 2 * counts["switches"],
            "paired_mark_friction_sides": mark_sides,
            "gross_own_return_bps": gross_bps[name] / mark_count if mark_count else None,
            "own_return_after_fixed_friction_bps": {
                scenario: (gross_bps[name] - one_way * mark_sides) / mark_count if mark_count else None
                for scenario, one_way in friction.items()
            },
        }

    gross_delta = gross_bps[HOLD] - gross_bps[TOP]
    side_delta = transitions[HOLD]["paired_mark_friction_sides"] - transitions[TOP]["paired_mark_friction_sides"]
    return {
        "timing": "every_fifth_scheduled_exchange_decision_with_next_open_to_fifth_close_gross_marks",
        "weighting": "one_equal_weight_per_paired_industry_review",
        "missing_score_policy": "rank_scored_candidates_and_target_cash_if_none",
        "coverage": {
            "scheduled_reviews": len(reviews),
            **{key: coverage[key] for key in (
                "candidate_industry_reviews", "candidate_review_rows", "unclassified_review_rows",
                "missing_triple_review_rows", "partial_score_industry_reviews", "different_targets",
                "paired_marks", "missing_paired_outcomes", "paired_different_targets",
                "review_dates_with_paired_marks"
            )},
            "industry_reviews_by_ranked_candidates": {
                "zero": choice_counts[0], "one": choice_counts[1], "two": choice_counts[2],
                "three_or_more": choice_counts[3],
            },
        },
        "fixed_friction_proxy": {
            "one_way_bps": friction,
            "sides_by_transition": {"entry": 1, "exit": 1, "switch": 2, "same_target": 0},
            "mark_deductions": "entry_or_switch_cost_at_paired_reviews",
        },
        "methods": methods,
        "hold_two_minus_top": {
            "gross_own_return_bps": gross_delta / mark_count if mark_count else None,
            "own_return_after_fixed_friction_bps": {
                scenario: (gross_delta - rate * side_delta) / mark_count if mark_count else None
                for scenario, rate in friction.items()
            },
        },
    }

