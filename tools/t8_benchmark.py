"""Benchmark the archived T8_ACTION_V3 action scorer in isolated engineering processes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from tickmark import methods, pipeline, storage, t8
from tickmark.resources import JobMeter


def source_scan(repeat):
    from tickmark import t8_data

    # The fixture is created by the parent, before the measured arms start.
    root = t8.engineering_root(pipeline.LAYOUT)
    gate = t8_data.preflight(root, cutoff=pipeline.CUTOFF, project=pipeline.LAYOUT, scope="engineering")
    if not gate["ready"] or gate["kind"] != "synthetic":
        raise ValueError("Benchmark requires an admitted engineering fixture")
    completed = []
    start = perf_counter()
    for _ in range(repeat):
        digest = hashlib.sha256()
        count = 0
        for row in t8_data.iter_t8(root, cutoff=gate["cutoff"], delivery_id=gate["delivery_id"],
                                   project=pipeline.LAYOUT, scope="engineering",
                                   position_sha256=gate["position_sha256"]):
            digest.update(storage.encode([row["sample_id"], row["features"], row["y"]]))
            count += 1
        completed.append((count, digest.hexdigest()))
    if not count or len(set(completed)) != 1:
        raise ValueError("Source scans disagree")
    return dict(seconds=perf_counter() - start, source_passes=repeat,
                projected_rows=count, source_rows_processed=count * repeat,
                projection_sha256=completed[0][1], delivery_id=gate["delivery_id"])


def ridge_kernel(streaming):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from tickmark import t8_data
    from tickmark.t8_fit import StreamingRidge

    width = len(t8_data.FEATURES)
    from tickmark.t8_fit import BATCH
    batch = BATCH
    batches = 96
    checkpoints = {24, 48, 72, 96}
    probe = np.random.default_rng(123).normal(size=(6, width))
    probes = []
    methods._model("ridge")  # Load both numerical libraries before limiting and timing their work.
    start = perf_counter()
    with threadpool_limits(limits=1):
        if streaming:
            moments = StreamingRidge(width)
        else:
            all_x = np.empty((batch * batches, width))
            all_y = np.empty(batch * batches)
        for part in range(batches):
            rng = np.random.default_rng(part)
            x = rng.standard_normal((batch, width))
            x[:, -1] = 1.0
            y = x[:, 0] + 2.5 * x[:, 1] + 7 + rng.normal(0, .25, batch)
            end = (part + 1) * batch
            if streaming:
                moments.update(x, y)
            else:
                all_x[end - batch:end] = x
                all_y[end - batch:end] = y
            if part + 1 in checkpoints:
                model = moments.model() if streaming else methods._model("ridge").fit(all_x[:end], all_y[:end])
                probes.extend(model.predict(probe).tolist())
    return dict(seconds=perf_counter() - start, projections=probes,
                mature_rows=batch * batches, feature_width=width, batch_rows=batch,
                checkpoints=len(checkpoints), blas_threads=1)


def main():
    if len(sys.argv) == 2:
        meter = JobMeter()
        arm = sys.argv[1]
        if arm in ("repeat_read", "one_read"):
            result = source_scan(4 if arm == "repeat_read" else 1)
        elif arm in ("batch_ridge", "streaming_ridge"):
            result = ridge_kernel(arm == "streaming_ridge")
        else:
            raise ValueError("Unknown benchmark arm")
        print(json.dumps({**result, "resources": meter.snapshot()}))
        return

    t8.engineering_root(pipeline.LAYOUT)
    arms = {}
    for arm in ("repeat_read", "one_read", "batch_ridge", "streaming_ridge"):
        command = [sys.executable, "-B", "-m", "tools.t8_benchmark", arm]
        worker = subprocess.run(command, capture_output=True, text=True)
        if worker.returncode:
            raise RuntimeError(f"{arm} failed in the engineering benchmark: {worker.stderr.strip()}")
        arms[arm] = json.loads(worker.stdout)
    a, b = arms["repeat_read"], arms["one_read"]
    if (a["projection_sha256"] != b["projection_sha256"]
            or a["projected_rows"] != b["projected_rows"] or a["delivery_id"] != b["delivery_id"]):
        raise ValueError("Single-pass source projection differs from the repeated projection")
    left = arms["batch_ridge"].pop("projections")
    right = arms["streaming_ridge"].pop("projections")
    import math
    if not all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9) for x, y in zip(left, right, strict=True)):
        raise ValueError("Streaming fit differs from the registered sklearn pipeline")
    receipt = dict(target="T8_ACTION_V3", scope="engineering", source="synthetic", real_observation_rows=0,
                   implementation={p.name: storage.file_hash(p) for p in [
                       Path(__file__), pipeline.ROOT / "tickmark/t8_fit.py", pipeline.ROOT / "tickmark/t8_data.py"]},
                   max_absolute_prediction_difference=max(abs(x-y) for x,y in zip(left, right)),
                   arms=arms)
    version = storage.digest([receipt["implementation"], b["delivery_id"]])[:16]
    dest = pipeline.LAYOUT.path("results", "engineering", "t8", f"optimization-{version}.json")
    storage.atomic_write(dest, receipt)
    print(json.dumps(dict(receipt=str(dest), **receipt), indent=2))


if __name__ == "__main__":
    main()