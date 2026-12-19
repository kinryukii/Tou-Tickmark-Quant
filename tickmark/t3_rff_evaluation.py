"""Paired development diagnostics for T3 Ridge and random Fourier features."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean

import numpy as np

from .account import COST_SCENARIOS
from .evaluation import rank_ic
from .t3_rank_evaluation import ordering


METHODS = ("L", "R", "E", "H", "ER", "EL", "HR")
PORTFOLIO_PAIRS = (("ER", "E"), ("ER", "EL"), ("HR", "H"))
BLOCK_DAYS = (20, 5, 40)
REPLICATES = 2000
ROUND_TRIP_BPS = {
    scenario: 2 * (float(cost["slippage_bps"]) + float(cost["fee_bps"]))
    for scenario, cost in COST_SCENARIOS.items()
}
EVALUATION_PROTOCOL = {
    "evidence": "historical_bar_proxy",
    "selection": "equal industry sleeves with one security per eligible industry",
    "ties": "ascending permanent security identity",
    "incompatible_candidate_scores": "use the original industry selection and record the fallback",
    "selection_uses_labels": False,
    "cost_rule": "incremental cost scenario, one sale and one purchase for each changed pick",
    "cost_scenarios_per_leg_bps": COST_SCENARIOS,
    "primary_contrasts": [f"{a}-{b}" for a, b in PORTFOLIO_PAIRS],
    "primary_portfolio_endpoint": "date-equal mean incremental net five-session return in bps",
    "primary_comparison_count": len(PORTFOLIO_PAIRS) * len(ROUND_TRIP_BPS),
    "primary_block_days": BLOCK_DAYS[0],
    "sensitivity_block_days": list(BLOCK_DAYS[1:]),
    "bootstrap_replicates": REPLICATES,
    "bootstrap_seed": 173,
    "family_one_sided_confidence": 0.95,
    "nonoverlapping_phases": 5,
    "prediction_pair_block_metrics": ["R-L Spearman", "R-L head/tail spread", "L-R MAE"],
    "rank_endpoint": "same-industry Spearman, equally weighted industries within date and dates within period",
    "retention_rule": "retain original fusion pending account evidence and a registered adoption threshold",
}


def _mean(values):
    return mean(values) if values else None


def _finite(value):
    return value is not None and isfinite(value)


def _predictive_day(industries, coverage):
    """Use the same observed rows for all methods and choose extremes before applying labels."""
    metrics = defaultdict(list)
    all_observed = []
    for peers in industries.values():
        scored = [row for row in peers if all(_finite(row[name]) for name in METHODS)]
        observed = [row for row in scored if _finite(row["y"])]
        all_observed.extend(observed)
        coverage["eligible_industry_dates"] += 1
        coverage["common_scoreable_rows"] += len(scored)
        coverage["common_scoreable_and_labeled_rows"] += len(observed)
        if len(observed) >= 2:
            paired = {name: rank_ic([(row[name], row["y"]) for row in observed]) for name in METHODS}
            if all(value is not None for value in paired.values()):
                coverage["common_valid_rank_industry_dates"] += 1
                for name, value in paired.items():
                    metrics[name, "spearman"].append(value)
        if len(scored) >= 2:
            pairs = {}
            for name in METHODS:
                lineup = ordering(scored, name)
                pairs[name] = lineup[0], lineup[-1]
            if all(_finite(row["y"]) for pair in pairs.values() for row in pair):
                coverage["common_valid_head_tail_industry_dates"] += 1
                for name, (head, tail) in pairs.items():
                    metrics[name, "head_tail_bps"].append(10_000 * (head["y"] - tail["y"]))
    if all_observed:
        for name in METHODS:
            metrics[name, "mae_bps"] = [10_000 * abs(row[name] - row["y"]) for row in all_observed]
    return {key: mean(values) for key, values in metrics.items()}


def _delta(candidate, original, field):
    if candidate["asset"] == original["asset"]:
        return 0.0
    if not (_finite(candidate.get(field)) and _finite(original.get(field))):
        return None
    return 10_000 * (candidate[field] - original[field])


def _decision(rows, variant, reference, day, industry, fold):
    original_pool = [row for row in rows if _finite(row[reference])]
    if not original_pool:
        return None
    variant_pool = [row for row in rows if _finite(row[variant])]
    compatible = original_pool == variant_pool
    original = ordering(original_pool, reference)[0]
    candidate = ordering(original_pool, variant)[0] if compatible else original
    switched = original["asset"] != candidate["asset"]
    absolute, relative = (_delta(candidate, original, field) for field in ("long_y", "y"))
    gross = absolute if absolute is not None else relative
    costs = {scenario: cost if switched else 0.0 for scenario, cost in ROUND_TRIP_BPS.items()}
    return {
        "date": day, "fold": fold, "industry": industry, "industry_slots": 1,
        "comparison": f"{variant}-{reference}",
        "reference_method": reference, "candidate_method": variant,
        "reference_asset": original["asset"], "candidate_asset": candidate["asset"],
        "reference_sample_id": original["sample_id"], "candidate_sample_id": candidate["sample_id"],
        "reference_label_missing_reason": original.get("label_missing_reason"),
        "candidate_label_missing_reason": candidate.get("label_missing_reason"),
        "reference_has_label": _finite(original["y"]), "candidate_has_label": _finite(candidate["y"]),
        "reference_fallback": not compatible, "switch": switched,
        "planned_sale_and_purchase_legs": 2 * int(switched),
        "actual_filled_shares": None, "actual_turnover_usd": None,
        "gross_own_return_delta_bps": absolute, "gross_relative_return_delta_bps": relative,
        "gross_delta_bps": gross,
        "gross_basis": ("same_asset_cancellation" if not switched else
                        "own_total_return" if absolute is not None else
                        "same_industry_relative_return" if relative is not None else None),
        "additional_round_trip_cost_scenario_bps_per_sleeve": costs,
        "net_delta_scenario_bps_per_sleeve": {
            scenario: gross - cost if gross is not None else None for scenario, cost in costs.items()
        },
    }


def _selection_day(decisions):
    total = len(decisions)
    paired = [row for row in decisions if row["gross_delta_bps"] is not None]
    all_paired = bool(total) and len(paired) == total
    return {
        "industry_sleeves": total, "paired_sleeves": len(paired),
        "switches": sum(row["switch"] for row in decisions),
        "scored_switches": sum(row["switch"] for row in paired),
        "planned_turnover_sleeve_legs": sum(row["planned_sale_and_purchase_legs"] for row in decisions),
        "fallback_industries": sum(row["reference_fallback"] for row in decisions),
        "gross_delta_bps": mean(row["gross_delta_bps"] for row in paired) if all_paired else None,
        "scenario": {
            scenario: {
                "additional_cost_bps": _mean([
                    row["additional_round_trip_cost_scenario_bps_per_sleeve"][scenario] for row in decisions]),
                "net_delta_bps": mean(row["net_delta_scenario_bps_per_sleeve"][scenario] for row in paired)
                if all_paired else None,
            }
            for scenario in ROUND_TRIP_BPS
        },
    }


def _selection_period(daily, dates):
    outputs = {}
    for comparison, days in daily.items():
        entries = [days[day] for day in dates if days[day]["industry_sleeves"]]
        paired = [row for row in entries if row["gross_delta_bps"] is not None]
        outputs[comparison] = {
            "decision_dates": len(dates), "eligible_dates": len(entries), "complete_paired_dates": len(paired),
            "switch_dates": sum(bool(row["switches"]) for row in entries),
            "switches": sum(row["switches"] for row in entries),
            "paired_switches": sum(row["scored_switches"] for row in entries),
            "fallback_industries": sum(row["fallback_industries"] for row in entries),
            "planned_turnover_sleeve_legs": sum(row["planned_turnover_sleeve_legs"] for row in entries),
            "gross_delta_bps_date_equal": _mean([row["gross_delta_bps"] for row in paired]),
            "scenario": {
                scenario: {
                    "net_delta_bps_date_equal": _mean([row["scenario"][scenario]["net_delta_bps"] for row in paired]),
                    "additional_cost_bps_date_equal": _mean([
                        row["scenario"][scenario]["additional_cost_bps"] for row in entries]),
                }
                for scenario in ROUND_TRIP_BPS
            },
        }
    return outputs


def _block_confidence(path, names, reps, *, suffixes=None):
    """Resample synchronized date blocks and preserve unobserved paired outcomes."""
    values = np.asarray(path, dtype=np.float64)
    reports = {}
    n = len(path)
    suffixes = suffixes or dict.fromkeys(names, "_bps")
    alpha = (1 - EVALUATION_PROTOCOL["family_one_sided_confidence"]) / len(names)
    for length in BLOCK_DAYS:
        if n < 2 * length:
            continue
        rng = np.random.default_rng(EVALUATION_PROTOCOL["bootstrap_seed"])
        samples = np.empty((reps, len(names)), dtype=np.float64)
        block_count = (n + length - 1) // length
        for start in range(0, reps, 64):
            size = min(64, reps - start)
            blocks = rng.integers(0, n - length + 1, size=(size, block_count))
            indices = (blocks[..., None] + np.arange(length)).reshape(size, -1)[:, :n]
            draws = values[indices]
            counts = np.count_nonzero(np.isfinite(draws), axis=1)
            samples[start:start + size] = np.divide(
                np.nansum(draws, axis=1), counts, out=np.full(counts.shape, np.nan), where=counts > 0)
        intervals = {}
        for name, col, original in zip(names, samples.T, values.T, strict=True):
            valid = col[np.isfinite(col)]
            paired_dates = int(np.count_nonzero(np.isfinite(original)))
            supported = len(valid) >= 0.95 * reps and paired_dates >= 2 * length
            intervals[name] = {
                "valid_draws": len(valid), "paired_dates": paired_dates,
                "lower_95pct_one_sided_familywise" + suffixes[name]: float(np.quantile(valid, alpha)) if supported else None,
                "central_95pct_familywise" + suffixes[name]: (
                    [float(q) for q in np.quantile(valid, (alpha / 2, 1 - alpha / 2))] if supported else None),
            }
        reports[str(length)] = intervals
    return reports


def _paired_prediction_intervals(daily, dates, reps):
    metrics = {"R_minus_L_spearman": ("spearman", "R", "L", ""),
               "R_minus_L_head_tail": ("head_tail_bps", "R", "L", "_bps"),
               "L_minus_R_mae": ("mae_bps", "L", "R", "_bps")}
    path = []
    for day in dates:
        values = daily[day]
        path.append([values[a, metric] - values[b, metric]
                     if (a, metric) in values and (b, metric) in values else None
                     for metric, a, b, _ in metrics.values()])
    return _block_confidence(path, list(metrics), reps,
                             suffixes={name: value[-1] for name, value in metrics.items()})


def _prediction_period(daily, dates):
    output = {}
    for name in METHODS:
        output[name] = {}
        for metric in ("spearman", "head_tail_bps", "mae_bps"):
            key = name, metric
            values = [daily[day][key] for day in dates if key in daily[day]]
            output[name][metric] = {"date_equal": _mean(values), "decision_dates": len(values)}
    return output


def evaluate(rows, *, bootstrap_reps=REPLICATES):
    """Return a development-only summary and the deterministic industry choices."""
    if not isinstance(bootstrap_reps, int) or bootstrap_reps < 1:
        raise ValueError("bootstrap_reps must be a positive integer")
    by_day = defaultdict(list)
    sample_ids = set()
    for row in rows:
        if row["sample_id"] in sample_ids:
            raise ValueError("Duplicate sample in T3 Ridge evaluation")
        sample_ids.add(row["sample_id"])
        by_day[row["decision_at"][:10]].append({**row, **row["scores"]})
    dates = sorted(by_day)
    prediction_daily, decisions, coverage = {}, [], Counter()
    portfolio_daily = {f"{a}-{b}": {} for a, b in PORTFOLIO_PAIRS}
    dates_by_fold = defaultdict(list)
    for day in dates:
        group = by_day[day]
        folds = {row["fold"] for row in group}
        if len(folds) != 1 or len({row["asset"] for row in group}) != len(group):
            raise ValueError("T3 evaluation requires one fold and one row per security per date")
        fold = next(iter(folds))
        dates_by_fold[fold].append(day)
        industries = defaultdict(list)
        for row in group:
            coverage["candidate_rows"] += 1
            coverage["label_available_rows"] += int(_finite(row["y"]))
            for method in METHODS:
                coverage[f"scoreable_{method}"] += int(_finite(row[method]))
            industry = row["benchmark"]
            if industry and industry != "unavailable":
                industries[industry].append(row)
            else:
                coverage["missing_industry_rows"] += 1
        prediction_daily[day] = _predictive_day(industries, coverage)
        daily_picks = defaultdict(list)
        for industry, peers in sorted(industries.items()):
            for variant, reference in PORTFOLIO_PAIRS:
                decision = _decision(peers, variant, reference, day, industry, fold)
                if decision is not None:
                    daily_picks[decision["comparison"]].append(decision)
                    decisions.append(decision)
        for comparison, daily in portfolio_daily.items():
            daily[day] = _selection_day(daily_picks[comparison])

    def period(subset):
        return {
            "dates": len(subset),
            "prediction": _prediction_period(prediction_daily, subset),
            "selection": _selection_period(portfolio_daily, subset),
        }

    confidence_pairs = [(c, s) for c in portfolio_daily for s in ROUND_TRIP_BPS]
    confidence_path = [[portfolio_daily[c][day]["scenario"][s]["net_delta_bps"] for c, s in confidence_pairs]
                       for day in dates]
    summary = {
        "protocol": {**EVALUATION_PROTOCOL, "bootstrap_replicates": bootstrap_reps},
        "paired_prediction_block_intervals": _paired_prediction_intervals(
            prediction_daily, dates, bootstrap_reps),
        "coverage": dict(coverage),
        **period(dates),
        "by_fold": {str(fold): {"start": subset[0], "end": subset[-1], **period(subset)}
                    for fold, subset in sorted(dates_by_fold.items())},
        "nonoverlapping_five_session_phases": {str(phase): period(dates[phase::5]) for phase in range(5)},
        "daily_selection": portfolio_daily,
        "paired_net_block_intervals": _block_confidence(
            confidence_path, [f"{c}/{s}" for c, s in confidence_pairs], bootstrap_reps),
        "quantity_execution_tax_evidence": "unavailable_for_historical_allocation_proxy",
        "suggested_minimum_funds_usd": None,
        "strategy_adoption": "keep_existing_fusion",
    }
    return summary, decisions

