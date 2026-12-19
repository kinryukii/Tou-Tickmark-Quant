"""Fixed XLI shallow-tree comparison and paired stock-choice evaluation."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import nan

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor

from . import methods
from .t3_direction_evaluation import _number
from .t3_rank_evaluation import _bands, ordering

INDUSTRY = "XLI"
FEATURE_FIELD = "peer_context_features"
EXTRA, LEAF20, ORIGINAL = "extra_trees", "leaf20_gbdt", "peer_context_shallow_gbr"
REFERENCES = (ORIGINAL, LEAF20, "relative_20", "relative_10", "frozen_three")
SCORES = (EXTRA, *REFERENCES)
PAIR_NAMES = (*REFERENCES, "leaf20_vs_original")
PARAMS = {
    EXTRA: {"n_estimators": 48, "max_depth": 2, "min_samples_leaf": 20, "max_features": 1.0,
            "random_state": methods.PARAMS["shallow_gbr"]["random_state"], "n_jobs": 1},
    LEAF20: {**methods.PARAMS["shallow_gbr"], "min_samples_leaf": 20},
    "large_loss_threshold": -.03,
}
ENDPOINTS = ("gross", "positive_return", "loss_reduction")


def _industry(row):
    return row.get("industry", row.get("benchmark"))


@dataclass
class FittedTrees:
    extra_trees: ExtraTreesRegressor
    leaf20_gbdt: GradientBoostingRegressor

    def predict(self, matrix):
        return {EXTRA: self.extra_trees.predict(matrix), LEAF20: self.leaf20_gbdt.predict(matrix)}


def fit(rows, *, validation_start=None):
    """Fit both estimators using the identical supplied XLI rows in their supplied order."""
    hard_stop = methods._utc(methods.HARD_CUTOFF, cutoff=True)
    start = hard_stop if validation_start is None else methods._utc(validation_start, cutoff=True)
    if start > hard_stop:
        raise ValueError("Industrial training cutoff crosses the development boundary")
    features, outcomes = [], []
    for row in rows:
        if _industry(row) != INDUSTRY:
            raise ValueError("Industrial tree training requires XLI rows")
        known = row.get("label_available_at")
        decision = methods._utc(row["decision_at"])
        if known is None or not decision <= methods._utc(known) < start:
            raise ValueError("Industrial training requires labels mature before validation")
        released = row.get("features_available_at")
        if released is not None and methods._utc(released) > decision:
            raise ValueError("Industrial tree features are unavailable at decision time")
        values, outcome = row.get(FEATURE_FIELD), _number(row.get("y"))
        if values is None or outcome is None:
            raise ValueError("Industrial training rows require the peer-context vector and relative outcome")
        features.append(values)
        outcomes.append(outcome)
    if len(features) < 2:
        return None
    matrix = np.asarray(features, dtype=float)
    target = np.asarray(outcomes, dtype=float)
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid industrial peer-context feature matrix")
    return FittedTrees(
        ExtraTreesRegressor(**PARAMS[EXTRA]).fit(matrix, target),
        GradientBoostingRegressor(**PARAMS[LEAF20]).fit(matrix, target),
    )


def _phase(row):
    signal = row.get("signal_event") or {}
    age = signal.get("signal_age_sessions")
    if age == 0:
        return "fresh"
    progress = _number(signal.get("signal_directional_realized_relative_change"))
    if age is None or age < 1 or progress is None:
        return "signal_unavailable"
    if progress <= 0:
        return "unpaid_or_reversed"
    return "paid_1_4" if age <= 4 else "paid_5_plus"


def _mean(value, n):
    return value / n if n else None


def _large_loss(values, label, loss):
    values[label + "_count"] += 1
    values[label + "_sum"] += loss


def _loss_report(values, label):
    n = values[label + "_count"]
    return {"dates": n, "mean_loss_bps": _mean(10000 * values[label + "_sum"], n)}


class _Pair:
    def __init__(self):
        self.stats = Counter()

    def add(self, baseline, challenger):
        stats = self.stats
        before, after = baseline["own_return"], challenger["own_return"]
        changed = baseline["asset"] != challenger["asset"]
        stats["dates"] += 1
        stats["changed_dates"] += int(changed)
        gained = max(after, 0.) - max(before, 0.)
        avoided = max(-before, 0.) - max(-after, 0.)
        delta = gained + avoided
        stats["gross_sum"] += delta
        stats["positive_sum"] += gained
        stats["loss_reduction_sum"] += avoided
        stats["changed_gross_sum"] += delta if changed else 0.
        stats["improved_dates"] += int(delta > 0)
        stats["worsened_dates"] += int(delta < 0)

        baseline_loss = before <= PARAMS["large_loss_threshold"]
        challenger_loss = after <= PARAMS["large_loss_threshold"]
        if baseline_loss:
            _large_loss(stats, "reference", -before)
        if challenger_loss:
            _large_loss(stats, "challenger", -after)
        if baseline_loss and not challenger_loss:
            _large_loss(stats, "avoided", -before)
        if challenger_loss and not baseline_loss:
            _large_loss(stats, "introduced", -after)
        return tuple(10000 * value for value in (delta, gained, avoided))

    def report(self):
        stats = self.stats
        return {
            "dates": stats["dates"], "changed_picks": stats["changed_dates"],
            "same_picks": stats["dates"] - stats["changed_dates"],
            "improved_dates": stats["improved_dates"], "worsened_dates": stats["worsened_dates"],
            "mean_gross_delta_bps": _mean(10000 * stats["gross_sum"], stats["dates"]),
            "mean_positive_return_delta_bps": _mean(10000 * stats["positive_sum"], stats["dates"]),
            "mean_loss_reduction_bps": _mean(10000 * stats["loss_reduction_sum"], stats["dates"]),
            "mean_gross_delta_on_changed_picks_bps": _mean(10000 * stats["changed_gross_sum"],
                                                           stats["changed_dates"]),
            "large_losses": {label: _loss_report(stats, label)
                             for label in ("reference", "challenger", "avoided", "introduced")},
        }


def _selected_report(values):
    n = values["dates"]
    return {"dates": n, "mean_own_return_bps": _mean(10000 * values["own"], n),
            "mean_positive_return_bps": _mean(10000 * values["positive"], n),
            "mean_loss_bps": _mean(10000 * values["loss"], n),
            "relative_label_dates": values["relative_dates"],
            "mean_relative_return_bps": _mean(10000 * values["relative"], values["relative_dates"]),
            "large_losses": _loss_report(values, "large")}


def evaluate(rows, *, cutoff=methods.HARD_CUTOFF, intervals=True):
    """Select all methods' heads on the same visible XLI roster before checking outcomes.

    Rows arrive in decision order with a `rank_predictions` mapping. The paired endpoint
    admits a date only if every chosen stock has an own-return outcome. Singleton dates
    have a valid shared selection and contribute a zero difference when labelled.
    """
    limit = methods._utc(cutoff, cutoff=True)
    if limit > methods._utc(methods.HARD_CUTOFF, cutoff=True):
        raise ValueError("Industrial evaluation cutoff crosses the development boundary")
    coverage = Counter()
    selections = {method: Counter() for method in SCORES}
    pairs = {name: _Pair() for name in PAIR_NAMES}
    phases = defaultdict(Counter)
    by_phase = defaultdict(lambda: {name: _Pair() for name in PAIR_NAMES})
    paths = {endpoint: [] for endpoint in ENDPOINTS}
    first = previous = None
    for clock, section in groupby(rows, key=lambda row: row["decision_at"]):
        decision = methods._utc(clock)
        if decision >= limit or (previous is not None and decision <= previous):
            raise ValueError("Industrial rows must follow chronological development decisions")
        first, previous = first or decision, decision
        coverage["decision_dates"] += 1
        pool, assets = [], set()
        for row in section:
            if _industry(row) != INDUSTRY:
                raise ValueError("Industrial tree evaluation requires XLI rows")
            asset = row["asset"]
            if asset in assets:
                raise ValueError("Duplicate industrial asset in a decision")
            assets.add(asset)
            coverage["candidate_rows"] += 1
            forecasts = row.get("rank_predictions", {})
            scores = {method: _number(forecasts.get(method)) for method in SCORES}
            for method, score in scores.items():
                coverage["candidate_with_" + method] += int(score is not None)
            if all(score is not None for score in scores.values()):
                pool.append({"asset": asset, "row": row, **scores})
        coverage["common_score_rows"] += len(pool)
        marks = {endpoint: [nan] * len(PAIR_NAMES) for endpoint in ENDPOINTS}
        if pool:
            coverage["common_score_dates"] += 1
            coverage["singleton_common_score_dates"] += int(len(pool) == 1)
            heads = {}
            for method in SCORES:
                ordered = ordering(pool, method)
                heads[method] = ordered[0]
                selections[method]["top_tie_dates"] += int(len(pool) > 1 and ordered[0][method] == ordered[1][method])
            phase = _phase(heads[ORIGINAL]["row"])
            phases[phase]["selected_dates"] += 1
            for head in heads.values():
                row = head["row"]
                outcome = _number(row.get("own_return"))
                maturity = row.get("own_label_available_at")
                if outcome is not None and maturity and methods._utc(maturity) >= limit:
                    raise ValueError("Industrial outcome matured outside development")
                head["own_return"] = outcome
            if all(head["own_return"] is not None for head in heads.values()):
                coverage["common_labelled_pick_dates"] += 1
                phases[phase]["labelled_dates"] += 1
                for method, head in heads.items():
                    row, value = head["row"], head["own_return"]
                    stats = selections[method]
                    stats["dates"] += 1
                    stats["own"] += value
                    stats["positive"] += max(value, 0.)
                    stats["loss"] += max(-value, 0.)
                    if value <= PARAMS["large_loss_threshold"]:
                        _large_loss(stats, "large", -value)
                    relative = _number(row.get("y"))
                    if relative is not None:
                        maturity = row.get("label_available_at")
                        if maturity and methods._utc(maturity) >= limit:
                            raise ValueError("Industrial relative outcome matured outside development")
                        stats["relative"] += relative
                        stats["relative_dates"] += 1
                for i, name in enumerate(PAIR_NAMES):
                    reference, challenger = ((ORIGINAL, LEAF20) if name == "leaf20_vs_original" else (name, EXTRA))
                    values = pairs[name].add(heads[reference], heads[challenger])
                    by_phase[phase][name].add(heads[reference], heads[challenger])
                    for endpoint, value in zip(ENDPOINTS, values, strict=True):
                        marks[endpoint][i] = value
            else:
                coverage["missing_pick_outcome_dates"] += 1
        if intervals:
            for endpoint in ENDPOINTS:
                paths[endpoint].append(marks[endpoint])

    return {
        "industry": INDUSTRY, "term": [first.date().isoformat(), previous.date().isoformat()] if first else [],
        "coverage": dict(coverage), "phase_coverage": {name: dict(values) for name, values in sorted(phases.items())},
        "large_loss_threshold": PARAMS["large_loss_threshold"],
        "selections": {name: {**_selected_report(values), "top_tie_dates": values["top_tie_dates"]}
                       for name, values in selections.items()},
        "comparisons": {name: pair.report() for name, pair in pairs.items() if name in REFERENCES},
        "leaf20_vs_original": pairs["leaf20_vs_original"].report(),
        "comparisons_by_original_pick_phase": {
            phase: {name: pair.report() for name, pair in scoped.items()} for phase, scoped in sorted(by_phase.items())
        },
        "date_block_intervals_bps": {endpoint: _bands(path, PAIR_NAMES) for endpoint, path in paths.items()}
        if intervals else {},
        "payoff_basis": "standalone equal-notional gross five-session stock choices",
    }
