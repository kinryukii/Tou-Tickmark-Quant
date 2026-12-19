"""Fit and evaluate one scalar weight using frozen development forecasts."""

from datetime import date
from time import perf_counter
from typing import NamedTuple

import numpy as np

from .t2_rank1 import BLOCKS, _interval


WINDOW = 63
INNER_START = 126
OUTER_START = 378
PRIMARY_BLOCK = 20
BASIS_POINTS = 10_000
MODELS = ("legacy", "split", "half", "learned")
COMPARISONS = {
    "split_vs_legacy": (0, 1),
    "half_vs_legacy": (0, 2),
    "learned_vs_legacy": (0, 3),
    "learned_vs_half": (2, 3),
}
ROUNDS = [
    {"round": 1, "change": "exact MAE minimizer with equal row weights"},
    {"round": 2, "change": "equal date weights"},
    {"round": 3, "change": "shrink toward the legacy weight", "multipliers": [0.75, 0.5, 0.25]},
    {"round": 4, "change": "exponentially weight all history",
     "half_lives_in_sessions": [2520, 1260, 504]},
    {"round": 5, "change": "combine eight contiguous leave-block-out fits",
     "quantiles": [0.25, 0.5]},
]


class _Spec(NamedTuple):
    equal_date: bool = False
    multiplier: float = 1.0
    half_life: int = 0
    quantile: float = -1.0


class _Training:
    def __init__(self, residual, disagreement, sessions):
        _, inverse, self.date_counts = np.unique(
            sessions, return_inverse=True, return_counts=True
        )
        self.date_count = len(self.date_counts)
        varying = disagreement != 0
        with np.errstate(over="ignore"):
            breakpoints = np.clip(residual[varying] / disagreement[varying], 0, 1)
        order = np.argsort(breakpoints, kind="stable")
        self.breakpoints = breakpoints[order]
        self.magnitude = np.abs(disagreement[varying][order])
        self.session_index = inverse[varying][order]
        self.weights = {}

    def _minimize(self, weights, keep=slice(None)):
        cumulative = np.cumsum(weights[keep])
        if not len(cumulative) or cumulative[-1] == 0:
            return 0.0
        index = np.searchsorted(cumulative, cumulative[-1] / 2, side="left")
        return float(self.breakpoints[keep][index])

    def fit(self, spec):
        if spec in self.weights:
            return self.weights[spec]

        weights = self.magnitude.copy()
        if spec.equal_date:
            weights /= self.date_counts[self.session_index]
        if spec.half_life:
            ages = self.date_count - 1 - self.session_index
            weights *= np.exp2(-ages / spec.half_life)
        if spec.quantile >= 0 and self.date_count > 1:
            boundaries = np.linspace(0, self.date_count, 9, dtype=int)
            leave_out = [
                self._minimize(weights, (self.session_index < left) | (self.session_index >= right))
                for left, right in zip(boundaries[:-1], boundaries[1:])
                if 0 < right - left < self.date_count
            ]
            weight = float(np.quantile(leave_out, spec.quantile, method="lower"))
        else:
            weight = self._minimize(weights)

        result = weight * spec.multiplier
        self.weights[spec] = result
        return result


class _Validation:
    def __init__(self, training, residual, disagreement, sessions):
        self.training = training
        self.residual = residual
        self.disagreement = disagreement
        _, inverse, counts = np.unique(sessions, return_inverse=True, return_counts=True)
        self.row_weights = 1 / (counts[inverse] * len(counts))
        self.scores = {}

    def score(self, spec):
        if spec not in self.scores:
            weight = self.training.fit(spec)
            errors = np.abs(self.residual - weight * self.disagreement)
            self.scores[spec] = float(np.dot(errors, self.row_weights))
        return self.scores[spec]


def _select(validation):
    if not validation:
        raise ValueError("No completed inner validation windows with mature labels")

    incumbent = _Spec()
    trace = []
    for stage in ROUNDS:
        started = perf_counter()
        number = stage["round"]
        if number == 1:
            alternatives = []
        elif number == 2:
            alternatives = [incumbent._replace(equal_date=True)]
        elif number == 3:
            alternatives = [
                incumbent._replace(multiplier=value) for value in stage["multipliers"]
            ]
        elif number == 4:
            alternatives = [
                incumbent._replace(half_life=value) for value in stage["half_lives_in_sessions"]
            ]
        else:
            alternatives = [
                incumbent._replace(quantile=value) for value in stage["quantiles"]
            ]

        candidates = [incumbent, *alternatives]
        scores = [
            float(np.mean([window.score(spec) for window in validation]) * BASIS_POINTS)
            for spec in candidates
        ]
        best = int(np.argmin(scores))
        if scores[best] >= scores[0] - 1e-10:
            best = 0
        incumbent = candidates[best]
        trace.append({
            **stage,
            "candidates": [
                {"spec": dict(spec._asdict()), "inner_mae_bp": score}
                for spec, score in zip(candidates, scores)
            ],
            "winner": dict(incumbent._asdict()),
            "elapsed_seconds": perf_counter() - started,
        })
    return incumbent, trace


def _estimate(errors):
    return {model: float(value) for model, value in zip(MODELS, errors.mean(axis=0))}


def _differences(mae):
    return {
        name: mae[MODELS[left]] - mae[MODELS[right]]
        for name, (left, right) in COMPARISONS.items()
    }


def _measure(sessions, symbols, errors, dates):
    covered_dates, inverse, counts = np.unique(
        sessions, return_inverse=True, return_counts=True
    )
    errors_by_date = np.column_stack([
        np.bincount(inverse, weights=err) / counts for err in errors.T
    ]) * BASIS_POINTS
    gains = {}
    weights = np.ones(len(covered_dates))
    for name, (left, right) in COMPARISONS.items():
        delta = errors_by_date[:, left] - errors_by_date[:, right]
        gains[name] = {
            "estimate": float(delta.mean()),
            "ci95": {str(block): _interval(delta, weights, block) for block in BLOCKS},
            "improved_dates": int((delta > 0).sum()),
        }

    block = str(PRIMARY_BLOCK)
    if (
        gains["learned_vs_legacy"]["ci95"][block][0] > 0
        and gains["learned_vs_half"]["ci95"][block][0] > 0
    ):
        strategy = "learned"
        reason = "learned lower confidence bound positive against both legacy and half"
    elif gains["half_vs_legacy"]["ci95"][block][0] > 0:
        strategy = "half"
        reason = "half lower confidence bound positive against legacy"
    else:
        strategy = "legacy"
        reason = "neither fusion satisfied the retention rule"

    def diagnostic(selection):
        means = _estimate(errors_by_date[selection])
        return {
            "rows": int(counts[selection].sum()),
            "dates": int(selection.sum()),
            "mae_bp": means,
            "gains_bp": _differences(means),
        }

    years = np.array([dates[index][:4] for index in covered_dates])
    by_year = {year: diagnostic(years == year) for year in np.unique(years)}
    by_symbol = {}
    for symbol in np.unique(symbols):
        selection = symbols == symbol
        means = _estimate(errors[selection] * BASIS_POINTS)
        by_symbol[symbol] = {
            "rows": int(selection.sum()),
            "dates": int(len(np.unique(sessions[selection]))),
            "mae_bp": means,
            "gains_bp": _differences(means),
        }

    ranked = np.argsort(errors_by_date[:, 0], kind="stable")
    high_error = np.zeros(len(covered_dates), dtype=bool)
    high_error[ranked[-((len(ranked) + 3) // 4):]] = True
    high_baseline_error = {"top_quartile": diagnostic(high_error)}
    if (~high_error).any():
        high_baseline_error["remaining_dates"] = diagnostic(~high_error)

    return {
        "rows": int(len(sessions)),
        "dates": int(len(covered_dates)),
        "first_session": str(dates[covered_dates[0]]),
        "last_session": str(dates[covered_dates[-1]]),
        "mae_bp": _estimate(errors_by_date),
        "gains_bp": gains,
        "by_year": by_year,
        "by_symbol": by_symbol,
        "baseline_high_error": high_baseline_error,
        "retention": {"strategy": strategy, "reason": reason, "primary_block": PRIMARY_BLOCK},
    }


def _days(values):
    return np.array([date.fromisoformat(value).toordinal() for value in values])


def evaluate(rows, cutoff):
    """Run nested expanding development evaluation and refit the learned proposal."""
    started = perf_counter()
    cutoff_day = date.fromisoformat(cutoff).toordinal()
    history = [(index, row) for index, row in enumerate(rows) if row[0] < cutoff]
    if not history:
        raise ValueError("No decision sessions precede the cutoff")

    indices, data = zip(*history)
    indices = np.asarray(indices)
    sessions, symbols, label_ends, labels, legacy, split = zip(*data)
    dates, date_starts, session_id = np.unique(
        sessions, return_index=True, return_inverse=True
    )
    if len(dates) <= OUTER_START:
        raise ValueError(f"At least {OUTER_START + 1} OOF dates are required")
    limits = np.append(date_starts, len(data))
    date_days = _days(dates)
    label_days = _days(label_ends)
    symbols = np.asarray(symbols)
    labels, legacy, split = map(np.asarray, (labels, legacy, split))
    residual = labels - legacy
    disagreement = split - legacy
    stage_times = {"preparation": perf_counter() - started}

    def train(end, decision_day):
        fit_indices = np.flatnonzero(label_days[:end] < decision_day)
        training = _Training(
            residual[fit_indices], disagreement[fit_indices], session_id[fit_indices]
        )
        return training, fit_indices

    started_validation = perf_counter()
    inner_windows = []
    for first in range(INNER_START, len(dates) - WINDOW + 1, WINDOW):
        left, right = limits[first], limits[first + WINDOW]
        training, _ = train(left, date_days[first])
        if training.date_count:
            inner_windows.append((
                first + WINDOW,
                int(label_days[left:right].max()),
                _Validation(training, residual[left:right], disagreement[left:right],
                            session_id[left:right]),
            ))

    def completed(first, decision_day):
        return [window for last, maturity, window in inner_windows
                if last <= first and maturity < decision_day]

    outer_folds = []
    predictions = []
    evaluation_indices = []
    learned_arrays = []
    for fold, first in enumerate(range(OUTER_START, len(dates), WINDOW), start=1):
        last = min(first + WINDOW, len(dates))
        left, right = limits[first], limits[last]
        evaluation = np.flatnonzero(label_days[left:right] < cutoff_day) + left
        if not len(evaluation):
            continue

        validation = completed(first, date_days[first])
        spec, optimization = _select(validation)
        training, fit_indices = train(left, date_days[first])
        weight = training.fit(spec)
        half = legacy[evaluation] + 0.5 * disagreement[evaluation]
        learned = legacy[evaluation] + weight * disagreement[evaluation]
        predictions.extend(
            (int(index), fold, weight, float(half_prediction), float(learned_prediction))
            for index, half_prediction, learned_prediction
            in zip(indices[evaluation], half, learned)
        )
        evaluation_indices.append(evaluation)
        learned_arrays.append(learned)
        outer_folds.append({
            "fold": fold,
            "first_session": str(dates[first]),
            "last_session": str(dates[last - 1]),
            "evaluation_rows": int(len(evaluation)),
            "evaluation_dates": int(len(np.unique(session_id[evaluation]))),
            "fit_rows": int(len(fit_indices)),
            "fit_dates": training.date_count,
            "fit_last_label_maturity": date.fromordinal(int(label_days[fit_indices].max())).isoformat(),
            "inner_windows": len(validation),
            "spec": dict(spec._asdict()),
            "weight": weight,
            "optimization_rounds": optimization,
        })
    stage_times["rolling_validation"] = perf_counter() - started_validation
    if not evaluation_indices:
        raise ValueError("No mature common rows in the outer validation windows")

    started_final = perf_counter()
    validation = completed(len(dates), cutoff_day)
    final_spec, optimization = _select(validation)
    final_training, fit_indices = train(len(data), cutoff_day)
    final_weight = final_training.fit(final_spec)
    stage_times["final_fit"] = perf_counter() - started_final
    fit = {
        "cutoff_exclusive": cutoff,
        "fit_rows": int(len(fit_indices)),
        "fit_dates": final_training.date_count,
        "fit_first_session": str(dates[session_id[fit_indices[0]]]),
        "fit_last_session": str(dates[session_id[fit_indices[-1]]]),
        "fit_last_label_maturity": date.fromordinal(int(label_days[fit_indices].max())).isoformat(),
        "final_weight": final_weight,
        "final_spec": dict(final_spec._asdict()),
        "inner_windows": len(validation),
        "optimization_rounds": optimization,
        "outer_folds": outer_folds,
        "elapsed_seconds": stage_times,
    }

    started_metrics = perf_counter()
    selected = np.concatenate(evaluation_indices)
    errors = np.abs(
        np.column_stack((
            legacy[selected], split[selected],
            legacy[selected] + 0.5 * disagreement[selected],
            np.concatenate(learned_arrays),
        )) - labels[selected, None]
    )
    metrics = _measure(session_id[selected], symbols[selected], errors, dates)
    choice = metrics["retention"]["strategy"]
    fit["selected_strategy"] = choice
    fit["retained_weight"] = {"legacy": 0.0, "half": 0.5, "learned": final_weight}[choice]
    stage_times["metrics"] = perf_counter() - started_metrics
    stage_times["total"] = perf_counter() - started
    return fit, metrics, predictions
