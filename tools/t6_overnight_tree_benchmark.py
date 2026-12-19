"""Benchmark five T6 quantile-tree optimizations on a synthetic fold."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEED = 61207


def _fixture(np, rows, predict_rows, features):
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(rows + predict_rows, features))
    x[:, 1] = np.round(x[:, 1], 1)
    x[:, -1] = 1.
    dates = np.sort(rng.integers(0, 80, size=rows))
    counts = np.bincount(dates)
    weights = 1. / (np.count_nonzero(counts) * counts[dates])
    gaps = .012 * np.tanh(x[:rows, 0]) - .008 * x[:rows, 1] ** 2 + rng.normal(0., .015, rows)
    anchors = np.column_stack((-.035 + .003 * x[:rows, 0], .02 + .003 * x[:rows, 1],
                               .032 + .005 * x[:rows, 1]))
    return x[:rows], gaps, anchors, weights, x[rows:]


def _digest(np, arrays):
    digest = hashlib.sha256()
    for values in arrays:
        array = np.ascontiguousarray(values)
        digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _tree_parts(model):
    yield model.init_.constant_
    for estimator in model.estimators_[:, 0]:
        tree = estimator.tree_
        for name in ("children_left", "children_right", "feature", "threshold", "value"):
            yield getattr(tree, name)


def _worker(args):
    import time

    import joblib
    import numpy as np
    import sklearn
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(ROOT))
    from tickmark.resources import JobMeter
    from tickmark.t6_overnight_tree_engine import fit_quantiles

    meter = JobMeter()
    inputs = _fixture(np, args.train_rows, args.predict_rows, args.features)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        models, prediction = fit_quantiles(*inputs, optimization=args.worker)
    elapsed = time.perf_counter() - start
    memory = meter.snapshot()
    model_size = 0
    for model in models:
        with io.BytesIO() as buffer:
            joblib.dump(model, buffer, compress=3)
            model_size += buffer.tell()
    hashes = {
        "fixture": _digest(np, inputs),
        "residual_predictions": _digest(np, (prediction,)),
        "tree_structure_and_values": _digest(np, (part for model in models for part in _tree_parts(model))),
    }
    return {
        "stage": args.worker, "fit_predict_seconds": elapsed, "compressed_model_bytes": model_size,
        "model_versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "hashes": hashes, "resources": memory,
    }


def _benchmark(args):
    sys.path.insert(0, str(ROOT))
    from tickmark.t6_overnight_tree_engine import DEFAULT_OPTIMIZATION, OPTIMIZATIONS, TREE_PARAMETERS

    from tickmark import storage

    engine_path = ROOT / "tickmark" / "t6_overnight_tree_engine.py"
    benchmark_path = Path(__file__).resolve()
    source_hashes = {"engine_sha256": storage.file_hash(engine_path),
                     "benchmark_sha256": storage.file_hash(benchmark_path)}
    measurements = [[] for _ in OPTIMIZATIONS]
    for repeat in range(args.repeats):
        # Rotate the order to avoid systematically favoring late stages when the host warms up.
        for stage in [(repeat + i) % len(OPTIMIZATIONS) for i in range(len(OPTIMIZATIONS))]:
            command = [
                sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(stage),
                "--train-rows", str(args.train_rows), "--predict-rows", str(args.predict_rows),
                "--features", str(args.features),
            ]
            output = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            if output.returncode:
                raise RuntimeError(f"T6 benchmark stage {stage} failed: {output.stderr.strip()}")
            measurements[stage].append(json.loads(output.stdout))
    reference = measurements[0][0]
    if any(sample["hashes"] != reference["hashes"]
           for runs in measurements for sample in runs):
        raise ValueError("T6 optimization changed fixture, raw predictions or fitted tree state")

    def median(records, name):
        values = [row.get(name) for row in records]
        return statistics.median(values) if all(value is not None for value in values) else None

    stages = []
    for stage, runs in enumerate(measurements):
        resources = [row["resources"] for row in runs]
        stages.append({
            "stage": stage,
            "change": OPTIMIZATIONS[stage],
            "median_fit_predict_seconds": median(runs, "fit_predict_seconds"),
            "median_peak_working_set_bytes": median(resources, "process_peak_working_set_bytes"),
            "median_peak_job_commit_bytes": median(resources, "job_peak_commit_bytes"),
            "median_job_read_bytes": median(resources, "io_read_bytes"),
            "median_job_written_bytes": median(resources, "io_write_bytes"),
            "median_compressed_model_bytes": median(runs, "compressed_model_bytes"),
            "runs": runs,
        })
    memory_key = "median_peak_working_set_bytes"
    for item in stages:
        item["relative_seconds"] = item["median_fit_predict_seconds"] / stages[0]["median_fit_predict_seconds"]
        item["relative_peak_working_set"] = (
            item[memory_key] / stages[0][memory_key] if item[memory_key] is not None else None
        )
        item["relative_seconds_x_peak_working_set"] = (
            item["relative_seconds"] * item["relative_peak_working_set"]
            if item["relative_peak_working_set"] is not None else None
        )
    ranked = min(
        stages,
        key=lambda item: (item["relative_seconds_x_peak_working_set"]
                          if item["relative_seconds_x_peak_working_set"] is not None
                          else item["relative_seconds"], item["stage"]),
    )
    if (storage.file_hash(engine_path) != source_hashes["engine_sha256"]
            or storage.file_hash(benchmark_path) != source_hashes["benchmark_sha256"]):
        raise ValueError("T6 benchmark sources changed during measurement")
    return {
        **source_hashes,
        "scope": "synthetic representative fit; no historical or formal-test data",
        "fixture": {"seed": SEED, "train_rows": args.train_rows, "predict_rows": args.predict_rows,
                    "max_train_dates": 80, "features": args.features},
        "tree_parameters": TREE_PARAMETERS, "fresh_process_repeats": args.repeats,
        "model_versions": reference["model_versions"], "identical_tree_and_prediction_hashes": reference["hashes"],
        "ranking_rule": "minimize median fit-predict seconds times median peak working set, then stage number",
        "selected_by_measurement": ranked["stage"], "engine_default": DEFAULT_OPTIMIZATION,
        "stages": stages,
    }


def _publish(receipt):
    from tickmark import storage
    from tickmark.pipeline import LAYOUT

    key = storage.digest(receipt)
    destination = LAYOUT.path("training", "engineering", "t6", "overnight-tree-benchmark", key)
    receipt_path = LAYOUT.path("training", "engineering", "t6", "overnight-tree-benchmark", key, "benchmark.json")
    storage.publish(destination, lambda temp: storage.write(temp / "benchmark.json", receipt))
    if storage.digest(storage.read(receipt_path)) != key:
        raise ValueError("T6 benchmark receipt differs from its recorded identity")
    return {"benchmark_id": key, "benchmark_path": str(receipt_path), "selected_by_measurement":
            receipt["selected_by_measurement"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-rows", type=int, default=16000)
    parser.add_argument("--predict-rows", type=int, default=4000)
    parser.add_argument("--features", type=int, default=18)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--publish", action="store_true", help="Publish a receipt in engineering training")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_rows < 100 or args.predict_rows < 1 or args.features < 3 or args.repeats < 1:
        parser.error("Need at least 100 train rows, 1 prediction row, 3 features and 1 repeat")
    result = _worker(args) if args.worker is not None else _benchmark(args)
    if args.publish and args.worker is None:
        result = _publish(result)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
