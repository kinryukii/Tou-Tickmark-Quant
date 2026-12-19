"""Conditional-loss gates for the original T3 XLY top-two selection."""
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from statistics import mean

import numpy as np
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import data, methods, t3_direction_features
from .t3_direction_evaluation import _Gross
from .t3_rank_evaluation import _bands, ordering
from .t6_fit import _Score


DESIGN = "historical-t3-xly-conditional-loss-gates-v1"
INDUSTRY = "XLY"
TREE = "enhanced_shallow_gbr"
STRENGTH = "relative_20"
QUANTILE = "quantile_gate"
MEAN = "ridge_gate"
SELECTIONS = (TREE, STRENGTH, QUANTILE, MEAN)
CONTRASTS = ((QUANTILE, TREE), (QUANTILE, STRENGTH), (MEAN, TREE), (MEAN, STRENGTH), (TREE, STRENGTH))
SCOPES = ("all", "signal_1_4_positive", "signal_5_plus_positive", "other")
Q = .9
FEATURES = t3_direction_features.ENHANCED_FEATURES
PARAMS = {
    "quantile_regressor": {"quantile": Q, "alpha": .0001, "solver": "highs"},
    "ridge": {**methods.PARAMS["ridge"], "solver": "cholesky"},
    "target": "negative of five-session own return, on strictly negative realized own returns",
    "features": list(FEATURES),
    "preprocessing": "StandardScaler fitted on each fold's common enhanced losing rows",
    "forecast_floor": 0.,
    "historical_threshold": "Linear empirical Q90 of all mature eligible XLY losses, including missing features.",
    "gate": "Replace original tree rank one with rank two when its risk is strictly above this fold's "
            "historical Q90 and rank two has strictly lower predicted risk.",
    "signal_groups": "Freeze on the original tree head within the common ex-ante cohort. "
                     "Use positive signed realized relative change as of decision and event ages 1–4 or 5+.",
    "date_block_sessions": [5, 20, 40],
}


def _number(value):
    if value is None:
        return None
    value = float(value)
    if not isfinite(value):
        raise ValueError("Non-finite XLY tail experiment value")
    return value


def _cutoff(cutoff):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("XLY tail cutoff crosses the development boundary")
    return methods._utc(cutoff, cutoff=True)


def _industry(row):
    return row.get("industry", row.get("benchmark"))


def _vector(row, decision):
    values = row.get("enhanced_features")
    available = row.get("enhanced_features_available_at") or row.get("features_available_at")
    if values is None or available is None or methods._utc(available) > decision:
        return None
    values = tuple(_number(x) for x in values)
    if len(values) != len(FEATURES) or None in values:
        raise ValueError("XLY tail fit requires the original complete enhanced feature columns")
    return values


@dataclass
class TailFit:
    start: object
    end: object
    audit: dict
    scaler: StandardScaler | None = None
    quantile: QuantileRegressor | None = None
    ridge: Ridge | None = None

    def predict(self, rows):
        """Project both loss estimators on the same ex-ante feature rows."""
        if self.scaler is None:
            return {}
        ids, matrix = [], []
        for row in rows:
            if _industry(row) != INDUSTRY:
                continue
            decision = methods._utc(row["decision_at"])
            if not self.start <= decision < self.end:
                raise ValueError("XLY loss forecast decision falls outside the fitted scope")
            values = _vector(row, decision)
            if values is not None:
                ids.append(row["sample_id"])
                matrix.append(values)
        if not ids:
            return {}
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate XLY loss forecast sample")
        x = self.scaler.transform(np.asarray(matrix, dtype=np.float64))
        with threadpool_limits(limits=1):
            q, m = self.quantile.predict(x), self.ridge.predict(x)
        threshold = self.audit["historical_q90"]
        return {key: {"q90": max(0., _number(a)), "ridge": max(0., _number(b)), "historical_q90": threshold}
                for key, a, b in zip(ids, q, m, strict=True)}


def fit_fold(rows, validation_start, *, cutoff=data.HARD_STOP, train_rank=200):
    """Fit on a single dated XLY prefix and use all losses for the empirical threshold."""
    start, end = methods._utc(validation_start), _cutoff(cutoff)
    if start > end:
        raise ValueError("XLY tail training start is after cutoff")
    losses, y, x = [], [], []
    loss_days, fit_days = set(), set()
    latest_loss = latest_fit = None
    for row in rows:
        if _industry(row) != INDUSTRY or not 1 <= row["rank"] <= train_rank:
            continue
        decision = methods._utc(row["decision_at"])
        maturity = row.get("own_label_available_at")
        if decision >= start or not maturity:
            continue
        maturity = methods._utc(maturity)
        if maturity >= start:
            continue
        if maturity <= decision:
            raise ValueError("XLY own label cannot mature at or before its decision")
        own = _number(row.get("own_return"))
        if own is None or own >= 0.:
            continue
        losses.append(-own)
        loss_days.add(decision.date())
        latest_loss = maturity if latest_loss is None else max(latest_loss, maturity)
        values = _vector(row, decision)
        if values is None:
            continue
        x.append(values)
        y.append(-own)
        fit_days.add(decision.date())
        latest_fit = maturity if latest_fit is None else max(latest_fit, maturity)
    threshold = float(np.quantile(losses, Q, method="linear")) if losses else None
    audit = {
        "validation_start": start.isoformat(), "training_rank_inclusive": train_rank,
        "mature_loss_rows": len(losses), "mature_loss_dates": len(loss_days),
        "feature_complete_loss_rows": len(y), "feature_complete_loss_dates": len(fit_days),
        "historical_q90": threshold, "history_mature_through": latest_loss.isoformat() if latest_loss else None,
        "fit_mature_through": latest_fit.isoformat() if latest_fit else None,
    }
    out = TailFit(start, end, audit)
    if not x:
        return out
    out.scaler = StandardScaler()
    with threadpool_limits(limits=1):
        z = out.scaler.fit_transform(np.asarray(x, dtype=np.float64))
        out.quantile = QuantileRegressor(**PARAMS["quantile_regressor"]).fit(z, y)
        out.ridge = Ridge(**PARAMS["ridge"]).fit(z, y)
    return out


def _selection_group(row):
    signal = row.get("signal_event") or {}
    age = signal.get("signal_age_sessions")
    realized = _number(signal.get("signal_directional_realized_relative_change"))
    if age is not None and age >= 1 and realized is not None and realized > 0.:
        return ("signal_1_4_positive" if age <= 4 else "signal_5_plus_positive"), age, realized
    return "other", age, realized


def _fold_numbers(row):
    estimates = row.get("tail_predictions") or {}
    risks = tuple(_number(estimates.get(f)) for f in ("q90", "ridge", "historical_q90"))
    if any(v is not None and v < 0. for v in risks):
        raise ValueError("XLY loss magnitudes are nonnegative")
    return risks


def _outcome(row, field, available, decision, cutoff):
    maturity = row.get(available)
    if not maturity:
        return None
    maturity = methods._utc(maturity)
    if maturity <= decision or maturity >= cutoff:
        raise ValueError("XLY outcome maturity is outside the decision-to-cutoff interval")
    return _number(row.get(field))


def _choose(head, runner_up, field, threshold):
    first, second = head[field], runner_up[field]
    return runner_up if first > threshold and second < first else head


def _tail_amount(own, threshold):
    return None if own is None else max(-own - threshold, 0.)


def _marked(row, decision, cutoff, threshold):
    original = row["row"]
    own = _outcome(original, "own_return", "own_label_available_at", decision, cutoff)
    return {"asset": row["asset"], "sample_id": original["sample_id"], "own_return": own,
            "relative_return": _outcome(original, "y", "label_available_at", decision, cutoff),
            "tail_excess": _tail_amount(own, threshold),
            "loss_q90": row["q90"], "loss_mean": row["ridge"],
            "tree_score": row[TREE], "strength20": row[STRENGTH]}


def _average(values):
    return mean(values) if values else None


def _forecast_score(scorer):
    card = scorer.report()
    return {**card, "coverage": 1. - card["exceedance_rate"] if card["rows"] else None}


def _selection_summary(days, reference_dates, *, bands):
    observed = {name: [day["choices"][name] for day in days if day["choices"][name]["own_return"] is not None]
                for name in SELECTIONS}
    own_shared = [day for day in days if all(day["choices"][name]["own_return"] is not None for name in SELECTIONS)]
    relative_shared = [day for day in days if all(day["choices"][name]["relative_return"] is not None for name in SELECTIONS)]
    totals, paired = {}, {}
    for name, picks in observed.items():
        own = [row["own_return"] for row in picks]
        over = [row["tail_excess"] for row in picks if row["tail_excess"] > 0.]
        totals[name] = {
            "own_observed_days": len(picks), "winning_days": sum(v > 0. for v in own),
            "losing_days": sum(v < 0. for v in own), "flat_days": sum(v == 0. for v in own),
            "mean_own_return_bps_common": _average([10000 * day["choices"][name]["own_return"] for day in own_shared]),
            "mean_relative_return_bps_common": _average([10000 * day["choices"][name]["relative_return"] for day in relative_shared]),
            "tail_breach_days": len(over), "tail_breach_rate": len(over) / len(picks) if picks else None,
            "tail_excess_sum_bps": 10000 * sum(over),
            "tail_excess_mean_bps": 10000 * sum(over) / len(picks) if picks else None,
        }
    coindexed = {}
    for alt, ref in CONTRASTS:
        label = alt + "_vs_" + ref
        gross, extra, effects, relative_effects, tail_avoided = _Gross(), Counter(), {}, {}, {}
        for day in days:
            before, after = (day["choices"][name] for name in (ref, alt))
            gross.add(before, after)
            r0, r1 = before["relative_return"], after["relative_return"]
            if r0 is not None and r1 is not None:
                relative_effects[day["date"]] = 10000 * (r1 - r0)
            a, b = before["own_return"], after["own_return"]
            if a is None or b is None:
                continue
            effects[day["date"]] = 10000 * (b - a)
            tail_avoided[day["date"]] = 10000 * (before["tail_excess"] - after["tail_excess"])
            if before["asset"] != after["asset"]:
                extra["helpful_changes"] += int(b > a)
                extra["harmful_changes"] += int(b < a)
                extra["new_losing_selection_days"] += int(a >= 0. > b)
                extra["new_losing_selection_sum_bps"] += -10000 * b if a >= 0. > b else 0.
                extra["larger_existing_loss_days"] += int(b < a < 0.)
                extra["larger_existing_loss_sum_bps"] += 10000 * (a - b) if b < a < 0. else 0.
        paired[label] = {"gross_own_returns": gross.report(), "changed_deals": dict(extra),
                         "relative_observed_pairs": len(relative_effects),
                         "mean_relative_delta_bps": _average(list(relative_effects.values())),
                         "mean_tail_excess_avoided_bps": _average(list(tail_avoided.values()))}
        coindexed[label] = (effects, relative_effects, tail_avoided)
    intervals = {}
    if bands and days:
        names = tuple(coindexed)
        for i, metric in enumerate(("own_delta_bps", "relative_delta_bps", "tail_excess_avoided_bps")):
            path = [[coindexed[name][i].get(day, float("nan")) for name in names] for day in reference_dates]
            intervals[metric] = _bands(path, names)
    return {"eligible_days": len(days), "common_own_outcome_days": len(own_shared),
            "common_relative_outcome_days": len(relative_shared), "selections": totals,
            "paired": paired, "paired_date_block_intervals": intervals}


def evaluate(rows, *, cutoff=data.HARD_STOP, trade_rank=150, calendar=None, bands=True):
    """Return paired reports and daily selections on a common point-in-time XLY support."""
    end = _cutoff(cutoff)
    coverage, ledger, grid = Counter(), [], []
    scores = {m: _Score(Q) for m in ("conditional_q90", "ridge_conditional_mean", "historical_q90")}
    mean_error = mean_absolute_error = 0.
    last = None
    for clock, group in groupby(rows, key=lambda r: r["decision_at"]):
        decision = methods._utc(clock)
        if decision >= end or (last is not None and decision <= last):
            raise ValueError("XLY evaluation dates must be ordered before cutoff")
        last = decision
        date = decision.date().isoformat()
        grid.append(date)
        seen, old_support, support = set(), [], []
        for row in group:
            if _industry(row) != INDUSTRY or not 1 <= row["rank"] <= trade_rank:
                continue
            asset = row["asset"]
            if asset in seen:
                raise ValueError("Duplicate XLY candidate at decision")
            seen.add(asset)
            coverage["roster_rows"] += 1
            rank = row.get("rank_predictions", {})
            tree, strength = (_number(rank.get(name)) for name in (TREE, STRENGTH))
            q, ridge, threshold = _fold_numbers(row)
            candidate = {"row": row, "asset": asset, TREE: tree, STRENGTH: strength,
                         "q90": q, "ridge": ridge, "threshold": threshold}
            if tree is not None and strength is not None:
                old_support.append(candidate)
                if None not in (q, ridge, threshold):
                    support.append(candidate)
            if None in (q, ridge, threshold):
                continue
            own = _outcome(row, "own_return", "own_label_available_at", decision, end)
            if own is not None and own < 0.:
                loss = -own
                for tracker, forecast in zip(scores.values(), (q, ridge, threshold), strict=True):
                    tracker.observe(loss, forecast)
                mean_error += ridge - loss
                mean_absolute_error += abs(ridge - loss)
        coverage["old_tree_strength_candidate_rows"] += len(old_support)
        coverage["common_candidate_rows"] += len(support)
        if len(old_support) >= 2:
            coverage["old_tree_strength_choice_days"] += 1
            scope, _, _ = _selection_group(ordering(old_support, TREE)[0]["row"])
            coverage["old_tree_strength_" + scope + "_days"] += 1
        if len(support) < 2:
            continue
        head, second = ordering(support, TREE)[:2]
        threshold = head["threshold"]
        if any(candidate["threshold"] != threshold for candidate in support):
            raise ValueError("Candidates at one decision use different fold loss thresholds")
        strength = ordering(support, STRENGTH)[0]
        q_pick = _choose(head, second, "q90", threshold)
        r_pick = _choose(head, second, "ridge", threshold)
        scope, age, realized = _selection_group(head["row"])
        ledger.append({"date": date, "decision_at": clock, "signal_group": scope, "signal_age_sessions": age,
                       "signal_signed_realized_relative_change": realized, "historical_q90": threshold,
                       "candidate_count": len(support), "original_top_two": [head["asset"], second["asset"]],
                       "original_runner_up": _marked(second, decision, end, threshold),
                       "quantile_replaced": q_pick is second, "ridge_replaced": r_pick is second,
                       "choices": {name: _marked(pick, decision, end, threshold)
                                   for name, pick in zip(SELECTIONS, (head, strength, q_pick, r_pick), strict=True)}})
    dates = list(calendar) if calendar is not None else grid
    if dates != sorted(set(dates)) or not set(grid) <= set(dates) or any(data._day(day) >= cutoff for day in dates):
        raise ValueError("Invalid XLY evaluation session grid")
    loss_rows = scores["ridge_conditional_mean"].n
    conditional = {name: _forecast_score(scorer) for name, scorer in scores.items()}
    conditional["ridge_conditional_mean"].update(
        mae=mean_absolute_error / loss_rows if loss_rows else None,
        bias=mean_error / loss_rows if loss_rows else None,
    )
    return {
        "design": DESIGN, "industry": INDUSTRY, "trade_rank_inclusive": trade_rank, "coverage": dict(coverage),
        "conditional_loss_forecast_diagnostics": conditional,
        "by_signal_group": {scope: _selection_summary(
            ledger if scope == "all" else [day for day in ledger if day["signal_group"] == scope], dates, bands=bands
        ) for scope in SCOPES},
    }, ledger
