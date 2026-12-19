"""Paired Elastic Net fitting and synthetic performance preflight for T3."""

from copy import deepcopy
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from . import data


@dataclass
class PairedModel:
    """Both arms use the same columns except for the challenger's final column."""

    baseline: ElasticNet
    challenger: ElasticNet
    baseline_scaler: StandardScaler | None
    challenger_scaler: StandardScaler
    shared_scoring: bool

    def predict(self, matrix):
        challenger = self.challenger_scaler.transform(matrix)
        if self.baseline_scaler is not None:
            baseline = self.baseline_scaler.transform(matrix[:, :-1])
        else:
            baseline = challenger[:, :-1]
        if self.shared_scoring:
            weights = np.column_stack((self.baseline.coef_, self.challenger.coef_[:-1]))
            scores = baseline @ weights
            scores[:, 1] += challenger[:, -1] * self.challenger.coef_[-1]
            return scores + [self.baseline.intercept_, self.challenger.intercept_]
        return np.column_stack((self.baseline.predict(baseline), self.challenger.predict(challenger)))


class PairedFit:
    """Fit each arm on the same immutable, maturity-ordered matrix prefix."""

    def __init__(self, params, stage):
        self.params = params
        self.stage = stage
        self._matrix = None
        self._prefix = 0
        self._scaler = None

    def _fit_challenger_scaler(self, matrix, stop, rows):
        if self.stage < 5:
            return StandardScaler().fit(rows)
        if matrix is not self._matrix or stop < self._prefix:
            self._scaler = StandardScaler().fit(rows)
        elif stop > self._prefix:
            self._scaler.partial_fit(rows[self._prefix:])
        self._matrix, self._prefix = matrix, stop
        return deepcopy(self._scaler)

    def fit_predict(self, matrix, labels, stop, prediction):
        """Return two score columns and a model that can score the same input schema."""
        if not 0 < stop <= len(matrix):
            raise ValueError("Empty or invalid Elastic Net training prefix")
        rows = matrix[:stop]
        if self.stage == 0:
            baseline_rows = np.asarray([tuple(row[:-1]) for row in rows])
            rows = np.asarray([tuple(row) for row in rows])
        else:
            baseline_rows = rows[:, :-1]

        challenger_scaler = self._fit_challenger_scaler(matrix, stop, rows)
        challenger_design = challenger_scaler.transform(rows)
        if self.stage >= 3:
            challenger_design = np.asfortranarray(challenger_design)
        baseline_scaler = None
        if self.stage >= 2:
            baseline_design = challenger_design[:, :-1]
        else:
            baseline_scaler = StandardScaler().fit(baseline_rows)
            baseline_design = baseline_scaler.transform(baseline_rows)

        y = labels[:stop]
        baseline = ElasticNet(**self.params).fit(baseline_design, y)
        challenger = ElasticNet(**self.params).fit(challenger_design, y)
        if baseline.n_iter_ >= baseline.max_iter or challenger.n_iter_ >= challenger.max_iter:
            raise ValueError("Elastic Net reached its iteration limit")
        model = PairedModel(baseline, challenger, baseline_scaler, challenger_scaler, self.stage >= 4)
        return model.predict(prediction), model


def profile(spec, meter):
    """Time five cumulative changes on synthetic folds and check prediction parity."""
    names = spec["performance_rounds"]
    if len(names) != 5:
        raise ValueError("Exactly five T3 performance rounds must be registered")
    params = spec["training"]["shared_elastic_net"]
    rng = np.random.default_rng(15539)
    matrix = rng.normal(size=(25_000, len(data.FEATURES) + 2))
    matrix[:, -1] = rng.uniform(size=len(matrix))
    labels = 0.008 * matrix[:, 2] + 0.004 * matrix[:, -1] + 0.025 * rng.normal(size=len(matrix))
    expected = None
    rounds = []
    for stage, name in enumerate(["independent preprocessing", *names]):
        timings = []
        max_error = 0.0
        for _ in range(3):
            start = perf_counter()
            engine = PairedFit(params, stage)
            scores = np.concatenate([
                engine.fit_predict(matrix, labels, stop, matrix[stop:stop + 750])[0]
                for stop in (6_000, 12_000, 18_000, 24_000)
            ])
            timings.append(perf_counter() - start)
            if not np.isfinite(scores).all():
                raise ValueError(f"Performance round {stage} produced nonfinite predictions")
            if expected is None:
                expected = scores
            max_error = max(max_error, float(np.max(np.abs(scores - expected))))
        if max_error > 1e-9:
            raise ValueError(f"Performance round {stage} changed predictions: {max_error}")
        rounds.append({
            "stage": stage,
            "change": name,
            "median_s": median(timings),
            "max_prediction_error": max_error,
            "cumulative_process_peak_bytes": meter.snapshot().get("process_peak_working_set_bytes"),
        })
    return {
        "input": "synthetic 25,000 rows, 4 expanding folds, 3 timings per stage",
        "selected_stage": min(rounds, key=lambda row: row["median_s"])["stage"],
        "rounds": rounds,
    }

