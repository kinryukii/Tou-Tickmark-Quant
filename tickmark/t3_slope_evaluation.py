"""Evaluate the frozen T02 slope comparisons on paired development decisions."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .evaluation import rank_ic
from . import t3_rank_evaluation as rank
from . import t3_sector_five_evaluation as paired


ENDPOINTS = (
    "rank_ic", "pair_error", "top_relative_bp", "bottom_relative_bp", "top_minus_bottom_relative_bp",
)
HISTORY_GROUPS = (
    "t02_short_mixed_long", "t02_long_mixed_short", "both_long", "both_short", "history_unknown", "same_top",
)


def _mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def _metrics(series):
    result = {}
    for key in ENDPOINTS:
        observed = [values[key] for values in series if values[key] is not None]
        result[key] = {"dates": len(observed), "date_equal_mean": _mean(observed)}
    return result


def _pair_errors(pool, arms):
    """Equal outcome ties are uninformative, score ties cost one-half."""
    observed = [row for row in pool if row["relative"] is not None]
    actual = np.asarray([row["relative"] for row in observed])
    first, second = np.triu_indices(len(observed), 1)
    change = actual[first] - actual[second]
    informative = change != 0
    if not informative.any():
        return dict.fromkeys(arms)
    first, second = first[informative], second[informative]
    actual_sign = np.sign(change[informative])
    errors = {}
    for method in arms:
        score = np.asarray([row[method] for row in observed])
        signed_order = (score[first] - score[second]) * actual_sign
        errors[method] = float(np.mean(signed_order < 0) + 0.5 * np.mean(signed_order == 0))
    return errors


def _day(pool, arms):
    if not pool:
        return {}
    orders = {arm: rank.ordering(pool, arm) for arm in arms}
    errors = _pair_errors(pool, arms)
    observed = [row for row in pool if row["relative"] is not None]
    output = {}
    for arm, order in orders.items():
        head, tail = order[0], order[-1]
        top, bottom = map(paired._bp, (head["relative"], tail["relative"]))
        metrics = {
            "rank_ic": rank_ic([(row[arm], row["relative"]) for row in observed]),
            "pair_error": errors[arm],
            "top_relative_bp": top,
            "bottom_relative_bp": bottom,
            "top_minus_bottom_relative_bp": (
                top - bottom if len(pool) >= 2 and top is not None and bottom is not None else None
            ),
        }
        output[arm] = {"head": head, "tail": tail, "metrics": metrics}
    return output


def _selection(point, arm):
    def describe(row):
        return {"asset": row["asset"], "sample_id": row["sample_id"], "prediction": row[arm],
                "relative": row["relative"], "own": row["own"], "t02_history": row["history"]}
    return {"top": describe(point["head"]), "bottom": describe(point["tail"])}


def _delta(a, b):
    return None if a is None or b is None else a - b


def _history_group(frozen):
    if not frozen:
        return None
    mixed, t02 = (frozen[method]["head"] for method in ("mixed", "T02"))
    a, b = mixed["history"], t02["history"]
    if mixed["asset"] == t02["asset"]:
        return "same_top"
    if a is None or b is None:
        return "history_unknown"
    if a >= 30 and b >= 30:
        return "both_long"
    if a < 30 and b < 30:
        return "both_short"
    return "t02_short_mixed_long" if b < 30 else "t02_long_mixed_short"


def _contrast(points, new, old, history):
    a, b = (points[name] for name in (old, new))
    heads = (a["head"], b["head"])
    left, right = (row["asset"] for row in heads)
    differences = {key: _delta(b["metrics"][key], a["metrics"][key]) for key in ENDPOINTS}
    return {"pair": [left, right], "changed": left != right, "legs": paired._legs(*heads),
            "metrics": differences, "original_history_group": history}


def _top_summary(points, full_days):
    scored = [p["metrics"]["top_relative_bp"] for p in points if p["metrics"]["top_relative_bp"] is not None]
    switched = [p for p in points if p["changed"]]
    scores_switched = [p["metrics"]["top_relative_bp"] for p in switched if p["metrics"]["top_relative_bp"] is not None]
    legs = [p["legs"] for p in points if p["legs"] is not None]
    changed_legs = [p["legs"] for p in switched if p["legs"] is not None]

    def own_summary(observed):
        return {
            "dates": len(observed),
            "mean_gross_bp": _mean([paired._gross(values) for values in observed]),
            "mean_legs_bp": {name: _mean([values[i] for values in observed])
                             for i, name in enumerate(paired.FIELDS)},
        }

    return {
        "candidate_dates": len(points), "paired_relative_dates": len(scored), "changed_dates": len(switched),
        "changed_scored_dates": len(scores_switched), "mean_relative_bp": _mean(scored),
        "changed_mean_relative_bp": _mean(scores_switched),
        "contribution_bp_per_all_comparison_dates": sum(scored) / full_days if scored and full_days else None,
        "own_return": own_summary(legs), "changed_own_return": own_summary(changed_legs),
    }


def _describe(path, calendar):
    points = list(path.values())
    full_days = sum(p["metrics"]["top_relative_bp"] is not None for p in points)
    groups = defaultdict(list)
    for point in points:
        groups[point["original_history_group"]].append(point)
    # The two orientations of one stock pair enter the same concentration check.
    stability_path = {
        day: {"gross": point["metrics"]["top_relative_bp"], "changed": point["changed"],
              "pair": sorted(point["pair"])}
        for day, point in path.items()
    }
    return {
        "top": _top_summary(points, full_days),
        "date_equal_differences": _metrics([p["metrics"] for p in points]),
        "original_history_groups": {group: _top_summary(groups[group], full_days) for group in HISTORY_GROUPS},
        "sensitivity_top_relative_bp": paired._sensitivity(stability_path, calendar),
    }


def _evaluate_scope(paths, calendar, bootstrap_days):
    intervals = {}
    for key in ENDPOINTS:
        reports = defaultdict(dict)
        names = list(paths)
        for start in range(0, len(names), 3):
            subset = names[start:start + 3]
            matrix = [[paths[name].get(day, {}).get("metrics", {}).get(key) for name in subset]
                      for day in bootstrap_days]
            for length, block in rank._bands(matrix, subset, comparison_count=len(names)).items():
                reports[length].update(block)
        intervals[key] = dict(reports)
    return {name: _describe(path, calendar) for name, path in paths.items()}, intervals


def evaluate(groups, arms, comparisons, calendar):
    """Return development-only metrics and one locked-decision evidence record per date."""
    groups, calendar = list(groups), list(calendar)
    arms, comparisons = tuple(arms), tuple(comparisons)
    names = [f"{new}_vs_{old}" for new, old in comparisons]
    calendar_days = set(calendar)
    group_days = [day for day, _ in groups]
    if group_days != sorted(set(group_days)) or not set(group_days) <= calendar_days:
        raise ValueError("T3 developmental decisions must use increasing unique dates from the trading calendar")
    if not {"mixed", "T02"} <= set(arms) or any(set(pair) - set(arms) for pair in comparisons):
        raise ValueError("T3 slope evaluation requires the frozen mixed and T02 arms and known comparison names")
    coverage = Counter()
    scope_coverage = defaultdict(Counter)
    arm_daily, common_daily = defaultdict(list), defaultdict(list)
    paired_paths = {name: {} for name in names}
    common_paths = {name: {} for name in names}
    traces = []

    def pool_summary(scope, pool, daily):
        info = scope_coverage[scope]
        info["score_available_stock_days"] += len(pool)
        info["score_available_dates"] += int(bool(pool))
        info["at_least_two_scores_dates"] += int(len(pool) >= 2)
        info["relative_label_stock_days"] += sum(row["relative"] is not None for row in pool)
        info["own_label_stock_days"] += sum(row["own"] is not None for row in pool)
        if daily:
            relative_ready = all(p["head"]["relative"] is not None for p in daily.values())
            own_ready = all(p["head"]["own"] is not None for p in daily.values())
            info["all_locked_tops_relative_label_dates"] += int(relative_ready)
            info["all_locked_tops_own_label_dates"] += int(own_ready)
            info["missing_locked_top_relative_label_dates"] += int(not relative_ready)
            info["missing_locked_top_own_label_dates"] += int(not own_ready)

    for day, rows in groups:
        if not rows or len({r["asset"] for r in rows}) != len(rows) or len({r["fold"] for r in rows}) != 1:
            raise ValueError(f"Invalid frozen technology decision cross-section for {day}")
        coverage.update({"eligible_stock_days": len(rows), "eligible_dates": 1,
                         "eligible_relative_label_stock_days": sum(r["relative"] is not None for r in rows),
                         "eligible_own_label_stock_days": sum(r["own"] is not None for r in rows)})
        available = {arm: [r for r in rows if r[arm] is not None] for arm in arms}
        available_ids = {arm: {r["asset"] for r in pool} for arm, pool in available.items()}
        common = [r for r in rows if all(r[arm] is not None for arm in arms)]
        daily_common = _day(common, arms)
        pool_summary("all_arms_common", common, daily_common)
        original = _day([r for r in available["T02"] if r["mixed"] is not None], ("mixed", "T02"))
        history = _history_group(original)
        pair_trace, available_trace = {}, {}

        for arm, pool in available.items():
            score = _day(pool, (arm,))
            pool_summary(arm, pool, score)
            if score:
                arm_daily[arm].append(score[arm]["metrics"])
                available_trace[arm] = _selection(score[arm], arm)
            if daily_common:
                # All-method report aligns the evaluation dates for every endpoint.
                common_daily[arm].append({
                    key: daily_common[arm]["metrics"][key]
                    if all(p["metrics"][key] is not None for p in daily_common.values()) else None
                    for key in ENDPOINTS
                })

        for name, (new, old) in zip(names, comparisons, strict=True):
            pair_pool = [r for r in available[new] if r["asset"] in available_ids[old]]
            daily = _day(pair_pool, (new, old))
            pool_summary(name, pair_pool, daily)
            if daily:
                contrast = _contrast(daily, new, old, history)
                paired_paths[name][day] = contrast
                pair_trace[name] = {"pool": len(pair_pool),
                                    "choices": {arm: _selection(daily[arm], arm) for arm in (old, new)},
                                    **contrast}
            if daily_common:
                contrast = _contrast(daily_common, new, old, history)
                contrast["metrics"] = {
                    key: value if all(p["metrics"][key] is not None for p in daily_common.values()) else None
                    for key, value in contrast["metrics"].items()
                }
                if any(p["head"]["own"] is None for p in daily_common.values()):
                    contrast["legs"] = None
                common_paths[name][day] = contrast

        traces.append({"day": day, "fold": rows[0]["fold"], "eligible_stock_days": len(rows),
                       "common_stock_days": len(common), "original_history_group": history,
                       "original_frozen_top": {arm: _selection(point, arm)["top"]
                                               for arm, point in original.items()},
                       "available": available_trace,
                       "common": {arm: _selection(point, arm) for arm, point in daily_common.items()},
                       "paired": pair_trace})

    bootstrap_days = [day for day in calendar if group_days and group_days[0] <= day <= group_days[-1]]
    summaries, intervals = _evaluate_scope(paired_paths, calendar, bootstrap_days)
    common_summaries, common_intervals = _evaluate_scope(common_paths, calendar, bootstrap_days)
    return {
        "coverage": dict(coverage), "coverage_by_score_support": dict(scope_coverage),
        "available_by_arm": {arm: _metrics(arm_daily[arm]) for arm in arms},
        "all_arms_common_by_arm": {arm: _metrics(common_daily[arm]) for arm in arms},
        "comparisons": summaries, "all_arms_common_comparisons": common_summaries,
        "paired_intervals": intervals, "all_arms_common_intervals": common_intervals,
        "units": {"metric_returns": "basis points", "evidence_returns": "return fractions",
                  "ranking_error": "fraction of informative pairs",
                  "difference": "challenger minus reference on the same date",
                  "bootstrap": "999 synchronous moving date blocks, familywise 95% within each endpoint",
                  "primary_block_sessions": 20},
    }, traces
