"""Measure five equivalent T5 GAM implementations on a synthetic development-sized fold."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEED = 51207


def _worker(args):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from tickmark.resources import JobMeter
    from tickmark.t5_gam import PenalizedSplineGAM

    rng = np.random.default_rng(SEED)
    meter = JobMeter()
    x = rng.normal(size=(args.train_rows, args.features))
    test = rng.normal(size=(args.predict_rows, args.features))
    # Known constant, tied values and differently scaled ledger columns.
    x[:, 1] = np.round(x[:, 1], 1)
    test[:, 1] = np.round(test[:, 1], 1)
    x[:, -1] = 10000
    test[:, -1] = rng.uniform(5000, 15000, len(test))
    x[:, -2] *= 1000
    test[:, -2] *= 1000
    test[0, :-1] *= 20
    y = 10 * np.sin(x[:, 0]) + 2 * x[:, 1] ** 2 + rng.normal(0, 12, len(x))
    fixture = hashlib.sha256()
    for array in (x, y, test):
        fixture.update(array.tobytes())
    timings = []
    with threadpool_limits(limits=1):
        for _ in range(args.iterations):
            start = time.perf_counter()
            model = PenalizedSplineGAM(optimization=args.worker).fit(x, y)
            forecasts = model.predict(test)
            timings.append(time.perf_counter() - start)
    return {"fit_predict_seconds": median(timings), "resources": meter.snapshot(),
            "fixture_sha256": fixture.hexdigest(), "predictions": forecasts.tolist()}


def _benchmark(args):
    from importlib.metadata import version
    import numpy as np
    from tickmark import storage
    from tickmark.t5_gam import OPTIMIZATIONS, PARAMS

    sources = {"engine": ROOT / "tickmark" / "t5_gam.py", "benchmark": Path(__file__)}
    hashes = {key: storage.file_hash(path) for key, path in sources.items()}
    runs = [[] for _ in OPTIMIZATIONS]
    reference = None
    for rep in range(args.repeats):
        for offset in range(len(OPTIMIZATIONS)):
            stage = (offset + rep) % len(OPTIMIZATIONS)
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(stage),
                       "--train-rows", str(args.train_rows), "--predict-rows", str(args.predict_rows),
                       "--features", str(args.features), "--iterations", str(args.iterations)]
            reply = subprocess.run(command, text=True, capture_output=True)
            if reply.returncode:
                raise RuntimeError(f"T5 benchmark stage {stage} failed: {reply.stderr}")
            row = json.loads(reply.stdout)
            values = np.asarray(row.pop("predictions"))
            if reference is None:
                reference, fixture = values, row["fixture_sha256"]
            if row["fixture_sha256"] != fixture or values.shape != (args.predict_rows,):
                raise ValueError("T5 benchmark input coverage changed")
            if not np.allclose(reference, values, atol=1e-8, rtol=1e-10):
                raise ValueError("T5 optimization changed held-out forecasts beyond tolerance")
            row["max_abs_prediction_error_usd"] = float(np.max(np.abs(values - reference)))
            row["action_mismatches"] = int(np.count_nonzero((values > 0) != (reference > 0)))
            if row["action_mismatches"]:
                raise ValueError("T5 optimization changed a zero-threshold hold/sell action")
            runs[stage].append(row)
    stages = []
    for i, records in enumerate(runs):
        seconds = median(r["fit_predict_seconds"] for r in records)
        peak = median(r["resources"]["process_peak_working_set_bytes"] for r in records)
        stages.append({"stage": i, "change": OPTIMIZATIONS[i], "fit_predict_seconds": seconds,
                       "peak_working_set_bytes": peak, "seconds_x_peak_bytes": seconds * peak,
                       "max_abs_prediction_error_usd": max(r["max_abs_prediction_error_usd"] for r in records),
                       "action_mismatches": sum(r["action_mismatches"] for r in records), "runs": records})
    selected = min(stages, key=lambda row: (row["seconds_x_peak_bytes"], row["stage"]))["stage"]
    if hashes != {key: storage.file_hash(path) for key, path in sources.items()}:
        raise ValueError("T5 benchmark sources changed during the measurements")
    return {"scope": "synthetic bounded representative fold; no strategy outcomes",
            "schema": "tickmark_t5_gam_performance_v1", "method_parameters": PARAMS, "source_hashes": hashes,
            "fixture": {"seed": SEED, "train_rows": args.train_rows, "predict_rows": args.predict_rows,
                        "features": args.features, "sha256": fixture}, "fresh_process_repeats": args.repeats,
            "fit_predict_iterations_per_process": args.iterations, "threads": 1,
            "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
            "selection_rule": "minimize median seconds times median process peak working set, then stage",
            "selected_by_measurement": selected, "stages": stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-rows", type=int, default=910)
    parser.add_argument("--predict-rows", type=int, default=128)
    parser.add_argument("--features", type=int, default=11)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if min(args.train_rows, args.predict_rows, args.iterations, args.repeats) < 1 or args.features < 4:
        parser.error("Positive row counts, iterations, repeats and at least four features required")
    if args.worker is not None:
        result = _worker(args)
    else:
        result = _benchmark(args)
        if args.publish:
            from tickmark import storage
            from tickmark.pipeline import LAYOUT
            key = storage.digest(result)
            path = LAYOUT.path("training", "engineering", "t5", "gam-benchmark", key)
            storage.publish(path, lambda temp: storage.write(temp / "benchmark.json", result))
            receipt_path = path / "benchmark.json"
            if storage.digest(storage.read(receipt_path)) != key:
                raise ValueError("Published T5 performance receipt changed")
            result = {"benchmark_id": key, "benchmark_path": str(receipt_path),
                      "selected_by_measurement": result["selected_by_measurement"],
                      "stages": [{k: v for k, v in row.items() if k not in {"change", "runs"}}
                                 for row in result["stages"]]}
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
