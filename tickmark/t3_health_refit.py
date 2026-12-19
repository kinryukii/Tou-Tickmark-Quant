"""T3 healthcare probabilities with an additive, bounded shrinkage weight."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import t3_direction_evaluation as scoring
from . import t3_direction_models as direction
from . import t3_gam
from .methods import HARD_CUTOFF, _utc
from .t3_rank_evaluation import _bands


SECTOR = "XLV"
ESTIMATE = "health_probabilities"
PARAMS = {
    "classes": direction.CLASSES,
    "flat_abs_return": direction.PARAMS["flat_abs_return"],
    "fixed_mix_weight": 0.5,
    "spline": t3_gam.PARAMS["spline"],
    "feature_penalty": 0.01,
    "intercept_penalty": 0.0005,
    "training_weights": "equal_decision_date_then_equal_stock",
    "objective": "Brier on prior mature frozen OOF convex probabilities, plus L2",
    "rounds": {
        "1": t3_gam.FEATURES,
        "2": (*t3_gam.FEATURES, "signal_known", "log1p_signal_age", "up_signal",
              "down_signal", "own_return_since_signal", "relative_return_since_signal",
              "own_realized_known", "relative_realized_known"),
    },
    "optimizer": {"maxiter": 150, "ftol": 1e-12, "gtol": 1e-8},
    "evidence_blocks": (5, 20, 40),
    "review_rule": "historical frequency unless round 2 Brier gain has all positive simultaneous lower bounds",
}


_clock = lru_cache(maxsize=8192)(_utc)


def _probabilities(value):
    if isinstance(value, dict):
        value = value.get("probabilities")
    return scoring._probabilities(value)


def _input(row, round_number):
    base = row.get("gam_features")
    published = row.get("gam_features_available_at")
    if base is None:
        base = t3_gam.extract(row.get("base_features"))
        published = row.get("features_available_at")
    if base is None:
        return None
    if published and _clock(published) > _clock(row["decision_at"]):
        raise ValueError("XLV shrinkage received a base feature from after decision")
    if round_number == 1:
        return tuple(base)
    signal = row.get("signal_event") or {}
    start = signal.get("signal_at")
    age = signal.get("signal_age_sessions")
    side = signal.get("signal_direction")
    known = start is not None and age is not None and side in (-1, 1)
    if known and (_clock(start) > _clock(row["decision_at"]) or age < 0):
        raise ValueError("XLV shrinkage received a signal from after decision")
    own = signal.get("signal_realized_change") if known else None
    relative = signal.get("signal_realized_relative_change") if known else None
    return (*base, int(known), np.log1p(age) if known else 0., int(known and side == 1),
            int(known and side == -1), own if own is not None else 0.,
            relative if relative is not None else 0., int(own is not None), int(relative is not None))


def _mature(row, start):
    decision = _clock(row["decision_at"])
    if decision >= start or row.get("own_return") is None:
        return False
    end, label = row.get("end_at"), row.get("own_label_available_at")
    if end is None or label is None or not decision < _clock(end) <= _clock(label):
        raise ValueError("XLV outcome has invalid five-day endpoint or publication clock")
    return _clock(label) < start


@dataclass(frozen=True)
class Shrinkage:
    historical: tuple | None
    transform: t3_gam._Transform | None
    coefficients: np.ndarray | None

    def weight(self, features):
        basis = self.transform.apply(features)
        return expit(self.coefficients[0] + basis @ self.coefficients[1:])


def _fit_weight(basis, actual, anchor, original, weights):
    design = np.column_stack((np.ones(len(basis)), basis))
    diff = original - anchor
    slope = np.sum(diff ** 2, axis=1)
    initial = np.sum((anchor - actual) * diff, axis=1)
    penalty = np.full(design.shape[1], PARAMS["feature_penalty"])
    penalty[0] = PARAMS["intercept_penalty"]

    def objective(parameters):
        weight = expit(design @ parameters)
        residual = anchor + weight[:, None] * diff - actual
        loss = weights @ np.sum(residual ** 2, axis=1) + 0.5 * np.sum(penalty * parameters ** 2)
        derivative = 2 * (initial + slope * weight) * weight * (1 - weight)
        return loss, design.T @ (weights * derivative) + penalty * parameters

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options=PARAMS["optimizer"])
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"XLV bounded GAM fit failed: {result.message}")
    return result.x


def fit(rows_by_sector, prior_oof, start, minimum, cutoff, round_number):
    if round_number not in (1, 2):
        raise ValueError("XLV shrinkage supports two registered rounds")
    limit = _utc(cutoff, cutoff=True)
    origin = _utc(start, cutoff=True)
    if origin > limit or limit > _utc(HARD_CUTOFF, cutoff=True) or minimum < 1:
        raise ValueError("XLV shrinkage fold exceeds admitted development boundaries")
    eligible = [r for r in rows_by_sector.get(SECTOR, ()) if _mature(r, origin)]
    counts = np.bincount(direction.classify([r["own_return"] for r in eligible]), minlength=3)
    smooth = counts + direction.PARAMS["historical_additive_count"]
    historical = tuple(map(float, smooth / smooth.sum())) if len(eligible) else None

    features, actual, anchor, original, dates, matured = [], [], [], [], [], []
    for row in prior_oof.get(SECTOR, ()):
        if not _mature(row, origin):
            continue
        value = _input(row, round_number)
        previous = _probabilities(row.get("old_logistic"))
        prior = _probabilities(row.get("old_historical"))
        if value is None or previous is None or prior is None:
            continue
        features.append(value)
        anchor.append(prior)
        original.append(previous)
        actual.append(row["own_return"])
        dates.append(row["decision_at"][:10])
        matured.append(_clock(row["own_label_available_at"]))
    selected = Counter(dates)
    audit = {
        "status": "historical_frequency" if historical is not None else "no_mature_history",
        "mature_frozen_oof_rows": len(features),
        "mature_frozen_oof_dates": len(selected),
        "mature_frozen_oof_through": max(matured).isoformat() if matured else None,
        "mature_sector_own_rows": len(eligible),
        "mature_sector_own_classes": dict(zip(direction.CLASSES, map(int, counts), strict=True)),
    }
    if len(selected) < minimum:
        return Shrinkage(historical, None, None), audit
    weights = np.array([1 / (len(selected) * selected[day]) for day in dates])
    with threadpool_limits(limits=1):
        transform, basis = t3_gam._transformed(np.asarray(features, dtype=float), additive=True)
        coefficients = _fit_weight(basis, np.eye(3)[direction.classify(actual)], np.asarray(anchor),
                                   np.asarray(original), weights)
    audit["status"] = "fitted"
    return Shrinkage(historical, transform, coefficients), audit


def predict(models, validation, round_number):
    if models is None:
        return {}
    predictions, candidates, matrix = {}, [], []
    for row in validation:
        if row["industry"] != SECTOR:
            continue
        anchor = _probabilities(row.get("old_historical"))
        if anchor is None:
            anchor = models.historical
        if anchor is None:
            continue
        key = row["sample_id"]
        predictions[key] = {ESTIMATE: list(anchor), "health_weight": 0.,
                            "health_status": "historical_frequency"}
        if models.transform is None:
            continue
        original = _probabilities(row.get("old_logistic"))
        value = _input(row, round_number)
        if original is None or value is None:
            continue
        candidates.append((key, np.asarray(anchor), np.asarray(original)))
        matrix.append(value)
    if matrix:
        for (key, anchor, original), weight in zip(candidates, models.weight(np.asarray(matrix)), strict=True):
            probabilities = scoring._probabilities((1 - weight) * anchor + weight * original)
            predictions[key] = {ESTIMATE: list(probabilities), "health_weight": float(weight),
                                "health_status": "fitted"}
    return predictions


def _row_scores(row):
    historical = _probabilities(row.get("old_historical"))
    logistic = _probabilities(row.get("old_logistic"))
    old_gam = _probabilities(row.get("old_gam"))
    new = row.get("new_scores", {})
    scores = {"historical": historical, "original_logistic": logistic, "original_gam": old_gam}
    fixed = PARAMS["fixed_mix_weight"]
    scores["fixed_50_50"] = (
        tuple((1 - fixed) * a + fixed * b for a, b in zip(historical, logistic, strict=True))
        if historical is not None and logistic is not None else None
    )
    for number in (1, 2):
        scores[f"round{number}"] = _probabilities(new.get(number, {}).get(ESTIMATE))
    return {method: value for method, value in scores.items() if value is not None}


def _panel(cohort, names):
    accumulators = {name: scoring._Direction() for name in names}
    daily = defaultdict(lambda: defaultdict(list))
    n = 0
    for day, outcome, scores in cohort:
        if not all(name in scores for name in names):
            continue
        n += 1
        actual = scoring._class(outcome)
        for name in names:
            accumulators[name].add(outcome, {"probabilities": scores[name]}, scores.get("historical"))
            daily[name][day].append(scoring._brier(scores[name], actual))
    brier = {name: {day: mean(values) for day, values in daily[name].items()} for name in names}
    reports = {}
    for name, acc in accumulators.items():
        calibration = acc.report()["calibration"]
        reports[name] = {**calibration, "brier_date_equal": mean(brier[name].values()) if n else None}
    return {"rows": n, "dates": len(brier[names[0]]), "scores": reports}, brier


def evaluate(rows, calendar, cutoff):
    if isinstance(rows, dict):
        rows = rows.get(SECTOR, ())
    limit = _utc(cutoff, cutoff=True)
    names = ("historical", "fixed_50_50", "original_logistic", "original_gam", "round1", "round2")
    coverage, fallback = Counter(), Counter()
    cohort = []
    for row in rows:
        if row["industry"] != SECTOR or _clock(row["decision_at"]) >= limit:
            continue
        coverage["candidate_stock_days"] += 1
        for number in (1, 2):
            state = row.get("new_scores", {}).get(number, {}).get("health_status", "unavailable")
            fallback[f"round{number}_{state}"] += 1
        if not _mature(row, limit):
            continue
        coverage["mature_label_stock_days"] += 1
        values = _row_scores(row)
        coverage.update(values.keys())
        cohort.append((row["decision_at"][:10], row["own_return"], values))

    all_common, _ = _panel(cohort, names)
    pairs, daily_delta = {}, {}
    for method in names[-2:]:
        for comparator in names[:-2] + (("round1",) if method == "round2" else ()):
            label = f"{method}_vs_{comparator}"
            both, history = _panel(cohort, (method, comparator))
            daily = daily_delta[label] = {
                day: value - history[method][day] for day, value in history[comparator].items()
            }
            pairs[label] = {**both, "brier_improvement_date_equal": mean(daily.values()) if daily else None}
    path = [[series.get(day, float("nan")) for series in daily_delta.values()] for day in calendar]
    intervals = _bands(path, tuple(daily_delta))
    primary = "round2_vs_historical"
    primary_bounds = [intervals.get(str(length), {}).get(primary) for length in PARAMS["evidence_blocks"]]
    evidence = "gain_over_historical" if all(bounds and bounds[0] > 0 for bounds in primary_bounds) else (
        "historical_frequency" if coverage["historical"] else "historical_frequency_unavailable"
    )
    return {"classes": direction.CLASSES, "coverage": dict(coverage), "prediction_states": dict(fallback),
            "all_methods_common": all_common, "paired": pairs, "paired_date_block_ci95_family": intervals,
            "primary_comparison": primary, "development_evidence_state": evidence}

