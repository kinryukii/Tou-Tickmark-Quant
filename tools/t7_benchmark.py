"""Measure both legacy T7_CAPACITY optimizations on their synthetic market-volume delivery."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from tickmark import methods, pipeline, registry, storage, t4_data, t4_fixture, t7_samples
from tickmark.resources import JobMeter


BATCH = 2048
ARMS = ("ten-minute-reads", "session-reads", "scalar-predict", "batch-predict")


def fixture_path():
    return pipeline.LAYOUT.path("training", "engineering", "fixtures",
                                "t4-" + storage.file_hash(t4_fixture.__file__)[:16])


def scan(arm, meter):
    root = fixture_path()
    gate = t7_samples.preflight(root)
    source_read = t4_data.read_minutes
    opens = 0

    def instrumented(*args, **kwargs):
        nonlocal opens
        if arm != "ten-minute-reads":
            opens += 1
            yield from source_read(*args, **kwargs)
            return
        first, last = (t4_data.timestamp(t4_data._stamp(kwargs[key])) for key in ("start", "end"))
        while first < last:
            end = min(last, first + timedelta(minutes=10))
            opens += 1
            yield from source_read(*args, **{**kwargs, "start": first.isoformat(), "end": end.isoformat()})
            first = end

    timer = perf_counter()
    before = meter.snapshot()
    rows = []
    fingerprint = hashlib.sha256()
    count = 0
    with patch.object(t4_data, "read_minutes", instrumented):
        for row in t7_samples.iter_samples(root, delivery_id=gate["delivery_id"], block_size=BATCH):
            fingerprint.update(storage.encode(row) + b"\n")
            count += 1
            if arm in ARMS[2:]:
                rows.append(row)
    after = meter.snapshot()
    if not count or not opens:
        raise ValueError("Expected synthetic samples and instrumented minute reads")
    return rows, {"sample_sha256": fingerprint.hexdigest(), "samples": count,
                  "minute_reader_calls": opens, "sample_wall_s": perf_counter() - timer,
                  "scan_read_bytes": after["io_read_bytes"] - before["io_read_bytes"],
                  "scan_write_bytes": after["io_write_bytes"] - before["io_write_bytes"]}


def predict(rows, batch_size):
    import numpy as np
    from threadpoolctl import threadpool_limits

    dates = sorted({row["decision_at"][:10] for row in rows})
    first_valid = min(r["decision_at"] for r in rows if r["decision_at"][:10] == dates[30])
    eligible = [r for r in rows if not r["missing_reason"] and not r["label_missing_reason"]
                and r["y"] is not None]
    train = [r for r in eligible if r["decision_at"] < first_valid
             and r["label_available_at"] < first_valid]
    valid = [r for r in eligible if r["decision_at"][:10] in dates[30:50]]
    if not train or not valid:
        raise ValueError("Representative fold lacks mature training or validation samples")
    x = np.ascontiguousarray([r["features"] for r in train], dtype=np.float32)
    y = np.asarray([r["y"] for r in train], dtype=np.float64)
    test_x = np.ascontiguousarray([r["features"] for r in valid], dtype=np.float32)
    with threadpool_limits(limits=1):
        model = methods._model(methods.list_methods("T7_CAPACITY")[0])
        start = perf_counter()
        model.fit(x, y)
        fitted = perf_counter()
        predictions = np.concatenate([model.predict(test_x[k:k+batch_size])
                                      for k in range(0, len(test_x), batch_size)])
        elapsed = perf_counter() - fitted
    return {"train_rows": len(train), "validation_rows": len(valid), "predict_batch": batch_size,
            "fit_wall_s": fitted - start, "predict_wall_s": elapsed,
            "prediction_sha256": hashlib.sha256(predictions.astype("<f8").tobytes()).hexdigest()}


def worker(arm):
    meter = JobMeter()
    rows, report = scan(arm, meter)
    if arm in ARMS[2:]:
        report.update(predict(rows, 1 if arm == ARMS[2] else BATCH))
    return dict(report, **meter.snapshot())


def run():
    import importlib.metadata as md

    root = t4_fixture.write_fixture(fixture_path())
    gate = t7_samples.preflight(root)
    protocol = {"scope": "engineering/synthetic", "target": registry.frozen_legacy_spec("T7_CAPACITY"),
                "delivery_id": gate["delivery_id"], "seed": methods.PARAMS["quantile_20"]["random_state"],
                "arms": ARMS, "prediction_batch_cap": BATCH, "workers": 1,
                "implementation": {Path(f).name: storage.file_hash(f) for f in
                                   (__file__, methods.__file__, t4_data.__file__, t7_samples.__file__,
                                    sys.modules["tickmark.minutes"].__file__, sys.modules["tickmark.resources"].__file__)},
                "versions": {p: md.version(p) for p in ("scikit-learn", "numpy", "pyarrow")}}
    output = pipeline.LAYOUT.path("results", "engineering", "t7_resources",
                                  storage.digest(protocol) + ".json")
    if output.exists():
        return output
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    runs = {}
    for arm in ARMS:
        cmd = [sys.executable, "-B", "-m", "tools.t7_benchmark", arm]
        result = subprocess.run(cmd, cwd=pipeline.ROOT, env=env, check=True,
                                stdout=subprocess.PIPE, text=True)
        runs[arm] = json.loads(result.stdout)
    if len({r["sample_sha256"] for r in runs.values()}) != 1:
        raise ValueError("Synthetic samples changed with physical access strategy")
    if runs[ARMS[2]]["prediction_sha256"] != runs[ARMS[3]]["prediction_sha256"]:
        raise ValueError("Point predictions changed with prediction batch size")
    if runs[ARMS[0]]["minute_reader_calls"] <= runs[ARMS[1]]["minute_reader_calls"]:
        raise ValueError("Requested source scan optimization was not exercised")
    storage.atomic_write(output, {"protocol": protocol, "runs": runs,
                                  "recorded_at": datetime.now(timezone.utc).isoformat(),
                                  "persistent_model_bytes": 0,
                                  "resource_scope": "isolated Windows jobs, system cache uncontrolled; "
                                  "short synthetic sessions only; real first-fold metering required"})
    return output


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(run())
    elif len(sys.argv) == 2 and sys.argv[1] in ARMS:
        print(json.dumps(worker(sys.argv[1])))
    else:
        raise SystemExit("Usage: python -B -m tools.t7_benchmark")