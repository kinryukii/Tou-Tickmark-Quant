"""Measure baseline and five equivalent T7 speed fit configurations on synthetic data."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DAYS = 1250
DEFAULT_ROWS_PER_DAY = 1
FIRST_TRAIN_DAYS = 30
FOLD_DAYS = 20
SEED = 72207
SCORE_RESOLUTION = 0.00001


def _phase(stage, rows_per_day):
    from tickmark.resources import JobMeter

    meter = JobMeter()
    import numpy as np
    from threadpoolctl import threadpool_limits
    from tickmark.t7_speed_fit import Fold, fit_oof

    rng = np.random.default_rng(SEED)
    days = np.repeat(np.arange(DAYS), rows_per_day)
    features = rng.normal(size=(len(days), 3))
    features[:, 1] = rng.lognormal(sigma=.5, size=len(days))
    target = features @ np.asarray([.8, -.2, .3]) + rng.normal(scale=2.0, size=len(days))
    maturity = days + rng.integers(1, 9, size=len(days))
    target[::17] = np.nan
    folds = [
        Fold(day, day * rows_per_day, min(DAYS, day + FOLD_DAYS) * rows_per_day)
        for day in range(FIRST_TRAIN_DAYS, DAYS, FOLD_DAYS)
    ]
    clock_check = list(fit_oof(np.zeros((4, 3)), [1, 3, 999, 0], [1, 2, 3, 4], [0, 1, 2, 3],
                               [Fold(3, 3, 4)], stage=stage))[0]
    if clock_check[1] != 2 or abs(clock_check[2][0] - 2) > SCORE_RESOLUTION:
        raise RuntimeError("labels available at the fold origin must be excluded")
    score_digest, action_digest, fold_digest = sha256(), sha256(), sha256()
    total, last_training = 0, 0
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        for fold, train_count, forecast in fit_oof(features, target, maturity, days, folds, stage=stage):
            score_digest.update(np.rint(forecast / SCORE_RESOLUTION).astype("<i8").tobytes())
            action_digest.update((forecast > 0.).tobytes())
            fold_digest.update(f"{fold.start_at}:{train_count}:{len(forecast)}\n".encode())
            total += len(forecast)
            last_training = train_count
        elapsed = time.perf_counter() - started
    return {
        "stage": stage, "seconds": elapsed, "prediction_sha256": score_digest.hexdigest(),
        "action_sha256": action_digest.hexdigest(), "fold_sha256": fold_digest.hexdigest(),
        "rows": len(days), "folds": len(folds), "predictions": total,
        "last_fold_training_rows": last_training, "resources": meter.snapshot(),
    }


def _run(repetitions, rows_per_day):
    from tickmark import pipeline, storage
    from tickmark.t7_speed_fit import OPTIMIZATIONS

    versions = {
        name: sha256((ROOT / filename).read_bytes()).hexdigest()
        for name, filename in (
            ("benchmark", "tools/t7_speed_fit_benchmark.py"),
            ("fit", "tickmark/t7_speed_fit.py"),
            ("ridge", "tickmark/t8_fit.py"),
            ("methods", "tickmark/methods.py"),
            ("resources", "tickmark/resources.py"),
        )
    }
    identity = {
        "schema": "t7-rebalance-speed-fit-benchmark-v1", "scope": "engineering",
        "fixture": {"seed": SEED, "decision_days": DAYS, "rows_per_day": rows_per_day,
                    "first_train_days": FIRST_TRAIN_DAYS, "fold_days": FOLD_DAYS},
        "versions": versions, "repetitions": repetitions,
        "score_resolution_in_nav_bp": SCORE_RESOLUTION, "optimizer": OPTIMIZATIONS,
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
    }
    key = storage.digest(identity)
    folder = pipeline.LAYOUT.path("training", "engineering", "t7_position", "speed_fit_benchmark", key)
    receipt = folder / "benchmark.json"
    def read_receipt():
        previous = storage.read(receipt)
        stages = previous["stages"]
        if (previous["benchmark_id"] != key or storage.digest(previous["identity"]) != key
                or [row["stage"] for row in stages] != list(range(len(OPTIMIZATIONS)))
                or any(not row["equivalent"] or len(row["runs"]) != repetitions
                       or row["seconds_x_peak_bytes"] <= 0 for row in stages)
                or previous["selected_stage"] != min(
                    stages, key=lambda row: (row["seconds_x_peak_bytes"], row["stage"])
                )["stage"]):
            raise ValueError("invalid cached benchmark receipt")
        return receipt, previous, True

    if receipt.is_file():
        return read_receipt()

    phases = [[] for _ in OPTIMIZATIONS]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    order = (0, 3, 1, 4, 2, 5)
    expected = None
    for rep in range(repetitions):
        for index in range(len(phases)):
            stage = order[(index + rep * 2) % len(phases)]
            response = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(stage),
                 "--rows-per-day", str(rows_per_day)],
                cwd=ROOT, env=env, capture_output=True, text=True, check=True, timeout=90,
            )
            row = json.loads(response.stdout)
            equivalence = tuple(row[k] for k in ("prediction_sha256", "action_sha256", "fold_sha256",
                                                  "rows", "folds", "predictions", "last_fold_training_rows"))
            if expected is None:
                expected = equivalence
            if expected != equivalence or row["stage"] != stage:
                raise ValueError(f"T7 fit benchmark stage {stage} failed equivalence")
            if row["seconds"] <= 0 or row["resources"].get("process_peak_working_set_bytes", 0) <= 0:
                raise ValueError(f"T7 fit benchmark stage {stage} has incomplete timing or memory")
            phases[stage].append(row)
    results = []
    for stage, runs in enumerate(phases):
        seconds = median(row["seconds"] for row in runs)
        peak_bytes = median(row["resources"]["process_peak_working_set_bytes"] for row in runs)
        results.append({
            "stage": stage, "change": OPTIMIZATIONS[stage], "median_seconds": seconds,
            "median_peak_working_set_bytes": peak_bytes, "seconds_x_peak_bytes": seconds * peak_bytes,
            "equivalent": True, "runs": runs,
        })
    best = min(results, key=lambda row: (row["seconds_x_peak_bytes"], row["stage"]))
    value = {
        "benchmark_id": key, "identity": identity, "selected_stage": best["stage"], "stages": results,
        "selection_rule": "minimum median seconds times median process peak working set",
        "validation_scope": "synthetic Ridge fitting, fold boundaries, predictions and zero-cutoff choices",
    }
    if not storage.publish(folder, lambda temp: storage.write(temp / receipt.name, value)):
        return read_receipt()
    return receipt, value, False


def main():
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--rows-per-day", type=int, default=DEFAULT_ROWS_PER_DAY, choices=(1, 32))
    parser.add_argument("--repetitions", type=int, default=3, choices=range(3, 8))
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(_phase(args.worker, args.rows_per_day)))
        return
    path, receipt, reused = _run(args.repetitions, args.rows_per_day)
    stages = [{key: value for key, value in row.items() if key != "runs"} for row in receipt["stages"]]
    print(json.dumps({"path": str(path), "selected_stage": receipt["selected_stage"],
                      "reused": reused, "stages": stages}))


if __name__ == "__main__":
    main()
