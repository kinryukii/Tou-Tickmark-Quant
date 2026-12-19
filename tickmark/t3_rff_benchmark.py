"""Run six isolated synthetic representative folds, one for each cumulative kernel."""

import argparse
import base64
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

if __package__:
    from . import storage, t3_rff_kernel as kernel
    from .resources import JobMeter
else:
    import t3_rff_kernel as kernel
    from tickmark import storage
    from tickmark.resources import JobMeter


MAX_ABS_ERROR = 1e-10


def _fixture(rows):
    generator = np.random.default_rng(3859)
    x = generator.normal(size=(rows, kernel.FEATURE_COUNT))
    x[:, 6] += np.linspace(-1, 1, rows)
    x[:, 7] = 0.25
    y = (0.008 + 0.017 * x[:, 0] - 0.01 * x[:, 1] * x[:, 2]
         + 0.012 * np.sin(x[:, 3]) + generator.normal(0, 0.02, rows))
    validation = generator.normal(0.25, 1.1, (4097, kernel.FEATURE_COUNT))
    validation[:, 7] = 0.25
    return x, y, validation


def _reference_error(x, y, validation, predictions):
    scaler = StandardScaler()
    train = scaler.fit_transform(x)
    test = scaler.transform(validation)
    weights, offsets = kernel._projection()
    factor = np.sqrt(2 / kernel.FEATURES_RFF)
    differences = []
    with threadpool_limits(limits=1, user_api="blas"):
        for name in kernel.METHODS:
            fit_x, pred_x = train, test
            if name == "rff_ridge":
                fit_x = factor * np.cos(train @ weights + offsets)
                pred_x = factor * np.cos(test @ weights + offsets)
            for column, penalty in enumerate(kernel.LAMBDAS):
                reference = Ridge(alpha=len(x) * penalty, solver="cholesky").fit(fit_x, y).predict(pred_x)
                differences.append(np.max(np.abs(reference - predictions[name][:, column])))
    return max(differences)


def _worker(stage, rows, repeats):
    meter = JobMeter()
    x, y, validation = _fixture(rows)
    durations = []
    for _ in range(repeats):
        before = time.perf_counter()
        fit = kernel.fit_grid(x, y, stage=stage)
        predictions = kernel.predict_grid(fit, validation)
        durations.append(time.perf_counter() - before)
    resources = meter.snapshot()
    record_error = max(float(np.max(np.abs(
        predictions[method][:, column] -
        kernel.predict_record(json.loads(json.dumps(kernel.model_record(fit, method, penalty))), validation)
    ))) for method in kernel.METHODS for column, penalty in enumerate(kernel.LAMBDAS))
    reference_error = _reference_error(x, y, validation, predictions) if stage == 0 else None
    return dict(
        stage=stage, optimization=kernel.STAGES[stage], blas_threads=kernel._threads(stage),
        median_seconds=statistics.median(durations), timed_seconds=durations, resources=resources,
        max_abs_roundtrip_error=record_error, max_abs_sklearn_error=reference_error,
        predictions=base64.b64encode(np.column_stack(list(predictions.values())).tobytes()).decode("ascii"),
    )


def benchmark(*, rows=24002, repeats=5):
    """Benchmark from fresh subprocesses and verify every synthetic prediction and stored model."""
    if rows < 24000 or repeats < 3:
        raise ValueError("A representative fold requires at least 24000 training rows and three repetitions")
    cli = ["-m", __spec__.name] if __spec__ else [__file__]
    reports = []
    expected = None
    for stage in range(len(kernel.STAGES)):
        run = subprocess.run(
            [sys.executable, "-B", *cli, "--worker", str(stage), "--rows", str(rows),
             "--repeats", str(repeats)], check=True, capture_output=True, text=True,
        )
        report = json.loads(run.stdout)
        predictions = np.frombuffer(base64.b64decode(report.pop("predictions")), dtype=np.float64)
        if expected is None:
            expected = predictions
        max_abs_error = float(np.max(np.abs(expected - predictions)))
        if (not np.isfinite(predictions).all()
                or max(max_abs_error, report["max_abs_roundtrip_error"],
                       report["max_abs_sklearn_error"] or 0) > MAX_ABS_ERROR):
            raise ValueError(f"Synthetic prediction mismatch in RFF stage {stage}")
        reports.append(dict(report, max_abs_error_from_baseline=max_abs_error))
    return dict(kind="synthetic_t3_rff_kernel_benchmark", training_rows=rows, validation_rows=4097,
                penalty_count=len(kernel.LAMBDAS), repetitions=repeats, max_abs_tolerance=MAX_ABS_ERROR,
                rounds=reports)



def _implementation():
    blas_fields = ("internal_api", "version", "architecture", "threading_layer")
    return dict(
        sources={"benchmark": storage.file_hash(__file__), "kernel": storage.file_hash(kernel.__file__)},
        packages={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        machine={"python": platform.python_version(), "os": platform.system(), "release": platform.release(),
                 "architecture": platform.machine(), "processor": platform.processor(), "logical_cpus": os.cpu_count()},
        blas=[{key: library.get(key) for key in blas_fields}
              for library in threadpool_info() if library["user_api"] == "blas"],
    )


def _selection(rounds):
    single_process = all(round["resources"].get("processes") == 1 for round in rounds)
    metric_names = (("process_peak_working_set_bytes", "job_peak_commit_bytes") if single_process
                    else ("job_peak_commit_bytes", "process_peak_working_set_bytes"))
    memory_metric = next((name for name in metric_names
                          if all(round["resources"].get(name, 0) > 0 for round in rounds)), None)
    if memory_metric is None:
        raise ValueError("The five rounds have no comparable measured memory peaks")
    baseline = rounds[0]
    time_base, memory_base = baseline["median_seconds"], baseline["resources"][memory_metric]
    score_by_stage = {str(round["stage"]): (round["median_seconds"] / time_base)
                      * (round["resources"][memory_metric] / memory_base) for round in rounds}
    selected = min(rounds, key=lambda item: (score_by_stage[str(item["stage"])], item["stage"]))
    return dict(selected_stage=selected["stage"], memory_metric=memory_metric, score_by_stage=score_by_stage,
                objective="minimize (median_seconds / baseline_seconds) * (peak_bytes / baseline_bytes)")


def publish(layout, *, rows=24002, repeats=5):
    """Measure and publish one immutable engineering receipt in the configured result domain."""
    report = benchmark(rows=rows, repeats=repeats)
    receipt = dict(report, **_selection(report["rounds"]), implementation=_implementation())
    benchmark_id = storage.digest(receipt)
    file = layout.path("results", "engineering", "t3", "rff-ridge", benchmark_id, "benchmark.json")
    if file.is_file():
        if storage.read(file) != receipt:
            raise ValueError("Conflicting RFF benchmark receipt identity")
    else:
        storage.atomic_write(file, receipt)
    return dict(receipt, benchmark_id=benchmark_id)


def read_receipt(layout, benchmark_id):
    """Require a current, measured and equivalent baseline plus all five optimization rounds."""
    if (not isinstance(benchmark_id, str) or len(benchmark_id) != 64
            or any(char not in "0123456789abcdef" for char in benchmark_id)):
        raise ValueError("Invalid RFF benchmark identity")
    receipt = storage.read(layout.path("results", "engineering", "t3", "rff-ridge",
                                       benchmark_id, "benchmark.json"))
    if storage.digest(receipt) != benchmark_id or receipt["implementation"] != _implementation():
        raise ValueError("RFF benchmark receipt differs from its identity, environment or implementation")
    if (receipt["kind"] != "synthetic_t3_rff_kernel_benchmark" or receipt["training_rows"] < 24000
            or receipt["validation_rows"] != 4097 or receipt["penalty_count"] != len(kernel.LAMBDAS)
            or receipt["repetitions"] < 3 or receipt["max_abs_tolerance"] != MAX_ABS_ERROR):
        raise ValueError("Incomplete RFF representative-fold benchmark")
    rounds = receipt["rounds"]
    if ([(item["stage"], item["optimization"]) for item in rounds] != list(enumerate(kernel.STAGES))
            or rounds[0]["max_abs_sklearn_error"] is None):
        raise ValueError("Benchmark lacks its baseline, reference, or five optimization rounds")
    for item in rounds:
        errors = (item["max_abs_error_from_baseline"], item["max_abs_roundtrip_error"],
                  item["max_abs_sklearn_error"] if item["max_abs_sklearn_error"] is not None else 0)
        timings = item["timed_seconds"]
        if (not all(0 <= error <= MAX_ABS_ERROR for error in errors)
                or len(timings) != receipt["repetitions"] or not all(0 < t < float("inf") for t in timings)
                or item["median_seconds"] != statistics.median(timings)):
            raise ValueError("RFF benchmark measurement or numerical equivalence failed")
    selection = _selection(rounds)
    if any(receipt[key] != value for key, value in selection.items()):
        raise ValueError("RFF benchmark tradeoff selection differs from its measurements")
    return dict(receipt, benchmark_id=benchmark_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=24002)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", type=int, choices=range(len(kernel.STAGES)), help=argparse.SUPPRESS)
    args = parser.parse_args()
    report = (benchmark(rows=args.rows, repeats=args.repeats) if args.worker is None else
              _worker(args.worker, args.rows, args.repeats))
    print(json.dumps(report))


if __name__ == "__main__":
    main()

