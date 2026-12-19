"""Paired expanding-window T3 Elastic Net fits on identical mature samples."""

import argparse
from bisect import bisect_left
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import pickle
import statistics
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from . import data, methods, storage
from .resources import JobMeter


MODEL = methods.DEFAULT_PAIR[0]
TARGETS = ("ordinary", "risk")
MAX_ABS_ERROR = 1e-10
STAGES = (
    "reference: independent incumbent pipelines with per-fit input packing",
    "share maturity-ordered dense training prefixes",
    "share the fold-fitted feature scaler across labels",
    "supply column-contiguous standardized training features",
    "share validation preprocessing and evaluate both coefficient vectors together",
    "update the shared fitted scaler from each newly mature sample slice",
)


@lru_cache(maxsize=16384)
def _clock(value):
    return methods._utc(value)


def _features(row):
    values = row.get("features")
    if (row.get("missing_reason") or values is None or len(values) != len(data.FEATURES)
            or any(value is None or not isfinite(value) for value in values)):
        return None
    if _clock(row["features_available_at"]) > _clock(row["decision_at"]):
        raise ValueError(f"Features published after decision: {row['sample_id']}")
    return values


class PairedPanel:
    """Retain one immutable, expanding training prefix indexed by joint label maturity."""

    def __init__(self, samples, cutoff, stage):
        if type(stage) is not int or not 0 <= stage < len(STAGES):
            raise ValueError("Unknown T3 dual-label optimization stage")
        self.cutoff = methods._utc(cutoff, cutoff=True)
        if self.cutoff > methods._utc(methods.HARD_CUTOFF, cutoff=True):
            raise ValueError("Development cutoff crosses the protected boundary")
        self.stage = stage
        self._history = []
        seen = set()
        for row in samples:
            key = row["sample_id"]
            if not key or key in seen:
                raise ValueError("T3 dual-label sample identities must be unique")
            seen.add(key)
            decision, endpoint = (_clock(row[field]) for field in ("decision_at", "end_at"))
            if not decision < endpoint < self.cutoff:
                raise ValueError(f"T3 sample crosses its development window: {key}")
            maturities = tuple(self._maturity(row, outcome, clock, endpoint) for outcome, clock in (
                ("y", "label_available_at"), ("risk_y", "risk_label_available_at"),
            ))
            if None not in maturities and _features(row) is not None:
                self._history.append((max(maturities), key, row))
        self._history.sort()
        self._maturities = [maturity for maturity, _, _ in self._history]
        self._first_date_indices = []
        dates = set()
        for index, (_, _, row) in enumerate(self._history):
            day = _clock(row["decision_at"]).date()
            if day not in dates:
                self._first_date_indices.append(index)
                dates.add(day)
        self._dense = None
        self._hashed_count = 0
        self._digest = hashlib.sha256()
        self._partial_scaler = None
        self._scaled_count = 0

    def _maturity(self, row, outcome, clock, endpoint):
        value = row.get(outcome)
        if value is None:
            return None
        if not isfinite(value) or not row.get(clock):
            raise ValueError(f"Realized label lacks a finite value or explicit availability: {row['sample_id']}")
        mature = _clock(row[clock])
        if not endpoint <= mature < self.cutoff:
            raise ValueError(f"Label maturity outside admitted range: {row['sample_id']}")
        return mature

    def _limit(self, origin):
        start = methods._utc(origin, cutoff=True)
        if start > self.cutoff:
            raise ValueError("Fit origin exceeds its registered development cutoff")
        return bisect_left(self._maturities, start)

    def fit_info(self, origin, *, min_dates=30):
        length = self._limit(origin)
        count = bisect_left(self._first_date_indices, length)
        if length < self._hashed_count:
            self._digest = hashlib.sha256()
            self._hashed_count = 0
        for index in range(self._hashed_count, length):
            self._digest.update(storage.encode(self._history[index][1]) + b"\n")
        self._hashed_count = length
        return dict(train_rows=length, train_dates=count, can_fit=length >= 2 and count >= min_dates,
                    last_label_available_at=self._maturities[length - 1].isoformat() if length else None,
                    train_ids_sha256=self._digest.hexdigest())

    def _matrix(self):
        if self._dense is None:
            n = len(self._history)
            features = np.fromiter((row["features"] for _, _, row in self._history),
                                   dtype=np.dtype((float, len(data.FEATURES))), count=n)
            labels = tuple(np.fromiter((row[field] for _, _, row in self._history), dtype=float, count=n)
                           for field in ("y", "risk_y"))
            for array in (features, *labels):
                array.setflags(write=False)
            self._dense = features, labels
        return self._dense

    def _scaler(self, model, x, length):
        scaler = model["standardscaler"]
        if self.stage < 5:
            return scaler.fit(x)
        if self._partial_scaler is None or self._scaled_count > length:
            self._partial_scaler = scaler
            self._scaled_count = 0
        if self._scaled_count < length:
            self._partial_scaler.partial_fit(x[self._scaled_count:length])
            self._scaled_count = length
        return deepcopy(self._partial_scaler)

    def fit_at(self, origin, *, min_dates=30):
        """Fit two identical incumbent pipelines, differing solely in their target values."""
        info = self.fit_info(origin, min_dates=min_dates)
        if not info["can_fit"]:
            return {}
        length = info["train_rows"]
        plans = {name: methods._model(MODEL) for name in TARGETS}
        with threadpool_limits(limits=1):
            if not self.stage:
                for plan, field in zip(plans.values(), ("y", "risk_y"), strict=True):
                    x = np.asarray([self._history[i][2]["features"] for i in range(length)], dtype=float)
                    y = np.asarray([self._history[i][2][field] for i in range(length)], dtype=float)
                    plan.fit(x, y)
                return plans
            features, labels = self._matrix()
            x = features[:length]
            if self.stage == 1:
                for plan, y in zip(plans.values(), labels, strict=True):
                    plan.fit(x, y[:length])
                return plans

            scaler = self._scaler(plans["ordinary"], x, length)
            if self.stage >= 3:
                x = scaler.transform(np.array(x, order="F", copy=True), copy=False)
            else:
                x = scaler.transform(x)
            for plan, y in zip(plans.values(), labels, strict=True):
                plan.set_params(standardscaler=scaler)
                plan["elasticnet"].fit(x, y[:length])
        return plans

    def predict(self, models, validation_rows):
        """Predict for admissible features independent of validation-label availability."""
        output = np.full((len(validation_rows), len(TARGETS)), np.nan)
        if not models:
            return output
        valid = [(index, values) for index, row in enumerate(validation_rows)
                 if (values := _features(row)) is not None]
        if not valid:
            return output
        indices, features = zip(*valid, strict=True)
        x = np.asarray(features, dtype=float)
        if self.stage >= 4:
            scaler = models["ordinary"]["standardscaler"]
            regressors = [models[name]["elasticnet"] for name in TARGETS]
            with threadpool_limits(limits=1):
                output[list(indices)] = scaler.transform(x) @ np.column_stack(
                    [regressor.coef_ for regressor in regressors]
                ) + [regressor.intercept_ for regressor in regressors]
        else:
            with threadpool_limits(limits=1):
                for column, name in enumerate(TARGETS):
                    output[list(indices), column] = models[name].predict(x)
        return output


def _fixture(rows):
    rng = np.random.default_rng(813)
    width = len(data.FEATURES)
    x = rng.normal(size=(rows, width))
    x[:, 6] += np.linspace(0., 1., rows)
    x[:, 7] = 0.25
    y = 0.015 * x[:, 0] - 0.02 * x[:, 2] + 0.015 * np.sin(x[:, 1]) + rng.normal(0, 0.02, rows)
    risk = y - 0.009 * x[:, 0] + 0.021 * x[:, 4] + rng.normal(0, 0.01, rows)
    start = datetime(2021, 1, 1, 21, tzinfo=timezone.utc)
    days = [(start + timedelta(days=day)).isoformat() for day in range(800)]
    counts = 400
    samples = []
    for i, (features, ordinary, adjusted) in enumerate(zip(x, y, risk, strict=True)):
        day = i * counts // rows
        samples.append(dict(sample_id=f"synthetic-{i:08d}", features=features, decision_at=days[day],
                            end_at=days[day + 5], features_available_at=days[day],
                            y=float(ordinary), label_available_at=days[day + 5],
                            risk_y=float(adjusted), risk_label_available_at=days[day + 5 + i % 3]))
    validation = [dict(row, risk_y=None, risk_label_available_at=None) for row in samples[-4097:]]
    return samples, validation, (days[221], days[340], days[410]), "2026-01-01"


def _benchmark_worker(stage, rows, repeats):
    meter = JobMeter()
    samples, validation, origins, cutoff = _fixture(rows)
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        panel = PairedPanel(samples, cutoff, stage)
        predictions = []
        coverage = []
        for origin in origins:
            models = panel.fit_at(origin)
            predictions.append(panel.predict(models, validation))
            coverage.append(panel.fit_info(origin))
        durations.append(time.perf_counter() - start)
    resources = meter.snapshot()
    models = pickle.loads(pickle.dumps(models))
    restored = panel.predict(models, validation)
    matrix = np.vstack(predictions)
    ranks = [np.argmax(block, axis=0).tolist() for block in predictions]
    return dict(stage=stage, optimization=STAGES[stage], median_seconds=statistics.median(durations),
                timed_seconds=durations, resources=resources, coverage=coverage, top_indices=ranks,
                max_roundtrip_error=float(np.max(np.abs(restored - predictions[-1]))),
                predictions=matrix.tolist())


def implementation():
    return dict(fit=storage.file_hash(Path(__file__)), methods=storage.file_hash(Path(methods.__file__)),
                packages={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
                python=sys.version.split()[0])


def benchmark(*, rows=64000, repeats=3):
    """Measure five cumulative optimization rounds before the research fit."""
    if rows < 24000 or repeats < 3:
        raise ValueError("Benchmark requires at least 24,000 rows and three repetitions")
    original = implementation()
    root = str(Path(__file__).resolve().parent.parent)
    cli = ["-c", "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
                 "runpy.run_module('tickmark.t3_dual_label_fit',run_name='__main__')", root]
    baseline = None
    rounds = []
    for stage in range(len(STAGES)):
        command = [sys.executable, "-B", *cli, "--worker", str(stage),
                   "--rows", str(rows), "--repeats", str(repeats)]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"Dual-label benchmark stage {stage} failed: {run.stderr.strip()}")
        receipt = json.loads(run.stdout)
        matrix = np.asarray(receipt.pop("predictions"))
        if baseline is None:
            baseline = matrix
        error = float(np.max(np.abs(matrix - baseline)))
        if (not np.isfinite(matrix).all() or error > MAX_ABS_ERROR
                or receipt["max_roundtrip_error"] > MAX_ABS_ERROR
                or rounds and any(receipt[key] != rounds[0][key] for key in ("coverage", "top_indices"))):
            raise ValueError(f"Benchmark optimization stage {stage} changed eligible rows or predictions")
        if not receipt["resources"].get("job_peak_commit_bytes", 0) > 0:
            raise ValueError("Missing job peak committed bytes in T3 optimization benchmark")
        receipt["max_error_from_baseline"] = error
        rounds.append(receipt)
    if implementation() != original:
        raise ValueError("Fit source changed during the measured benchmark")
    for receipt in rounds:
        receipt["time_x_memory_relative"] = (
            receipt["median_seconds"] / rounds[0]["median_seconds"]
            * receipt["resources"]["job_peak_commit_bytes"] / rounds[0]["resources"]["job_peak_commit_bytes"]
        )
    stage = min(rounds, key=lambda row: row["time_x_memory_relative"])["stage"]
    return dict(kind="synthetic_t3_dual_label_elastic_net", implementation=original, rounds=rounds,
                rows=rows, repetitions=repeats, max_abs_error=MAX_ABS_ERROR, selected_stage=stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(len(STAGES)))
    parser.add_argument("--rows", type=int, default=64000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    output = (benchmark(rows=args.rows, repeats=args.repeats) if args.worker is None
              else _benchmark_worker(args.worker, args.rows, args.repeats))
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()

