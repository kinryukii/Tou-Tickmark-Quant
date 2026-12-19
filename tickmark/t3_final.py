"""Final T3 estimators fitted after walk-forward evaluation to every mature eligible row."""
from contextlib import closing
import hashlib
import math
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import labels, methods, storage, study
from .layout import safe_child


class Capture:
    """Keep feature vectors only for the lifetime of one OOF/final fit pair."""
    def __init__(self, train_store):
        self.store = safe_child(train_store)
        self.count = 0
        self.width = 0

    def __enter__(self):
        self.store.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.store, prefix=".final-input-")
        self.db = sqlite3.connect(Path(self.temp.name) / "features.sqlite")
        self.db.execute("CREATE TABLE vectors(id TEXT PRIMARY KEY, features BLOB, y REAL) WITHOUT ROWID")
        return self

    def __exit__(self, *exc):
        self.db.close()
        self.temp.cleanup()

    def rows(self, source):
        for row in source:
            raw = row.get("features")
            blob = None
            if raw is not None and len(raw) and all(v is not None and math.isfinite(float(v)) for v in raw):
                values = np.asarray(raw, dtype="<f8")
                if values.ndim != 1 or self.width not in (0, len(values)):
                    raise ValueError("Inconsistent final feature width")
                self.width = len(values)
                blob = values.tobytes()
            self.db.execute("INSERT INTO vectors VALUES (?,?,?)", (row["sample_id"], blob, row.get("y")))
            self.count += 1
            yield row


def _artifacts(run_dir, result_store):
    run = safe_child(run_dir)
    plan = storage.read(safe_child(run, "manifest.json"))
    if run.parent.name != "runs" or storage.digest(plan) != run.name:
        raise ValueError("Unverified OOF run identity")
    shared = safe_child(result_store or run.parent.parent, "datasets", plan["dataset"])
    manifest = storage.read(safe_child(shared, "manifest.json"))
    checksum = manifest.pop("sha256")
    if storage.digest(manifest) != shared.name:
        raise ValueError("Unverified OOF dataset identity")
    return run, plan, manifest, safe_child(shared, "evaluation_inputs.jsonl"), checksum


def _method_sets(target, origin):
    standard = tuple(methods.list_methods(target))
    if target == "T3" and origin is None:
        return (standard, (*standard, methods.T3_CHALLENGER))
    return (standard,)


def _check_design(target, origin, parents, dataset, methods_used):
    if target not in ("T3", "T3_INTRADAY") or tuple(methods_used) not in _method_sets(target, origin):
        raise ValueError("Final T3 fit requires the full registered algorithm set")
    if origin is not None and (type(origin) is not int or origin <= 0 or origin % 30):
        raise ValueError("Invalid historical review origin")
    if tuple(dataset["upstream"]) != tuple(parents) or dataset["target"] != target:
        raise ValueError("Final target or OOF dependency mismatch")
    if target == "T3_INTRADAY":
        if origin is None or len(parents) != 1 or dataset["label_version"] != "same-origin-paired-equal-oof-residual-v1":
            raise ValueError("Residual models require the original paired OOF base")
    elif parents:
        raise ValueError("A T3 daily baseline has no upstream OOF")
    elif origin is not None and dataset["label_version"] != "t3-review-to-fifth-close-v1":
        raise ValueError("Same-origin daily model requires its review-specific return")


def _parameters(names):
    return {name: (methods.T3_CHALLENGER_PARAMS if name == methods.T3_CHALLENGER
                   else methods.PARAMS[name]) for name in names}


def _spec(target, origin, parents, data_version, cutoff, run_id=None, names=None):
    names = names or methods.list_methods(target)
    return {"delivery_id": data_version, "cutoff": methods._utc(cutoff, cutoff=True).isoformat(),
            "protocol": {"target": target, "purpose": "final_development_refit", "origin_minutes": origin,
                         "parent_oof": list(parents), "row_order": "decision_at_then_sample_id",
                         "algorithms": _parameters(names),
                         "implementation": storage.file_hash(__file__), "prior_oof_run": run_id}}


def _parent_labels(capture, run, result_store, parent):
    """Validate the original paired walk-forward prediction and the corresponding realized target."""
    parent_run, _, dataset, _, _ = _artifacts(safe_child(run.parent, parent), result_store)
    if dataset["target"] != "T3" or dataset["label_version"] != "t3-review-to-fifth-close-v1":
        raise ValueError("Residual parent is not a matching daily OOF baseline")
    capture.db.execute("CREATE TABLE paired(id TEXT PRIMARY KEY, identity TEXT, y REAL) WITHOUT ROWID")
    for fold in methods.iter_evaluation_folds(parent_run, result_store=result_store):
        obs = []
        for row in fold["predictions"]["equal"]:
            if row["coverage"] == "paired" and row["model_ready"] and row["y"] is not None:
                key = [row[k] for k in ("asset", "benchmark", "available_at", "end_at", "unit")]
                expected = labels.intraday_residual(row, row)
                obs.append((row["sample_id"], storage.digest(key), expected))
        capture.db.executemany("INSERT INTO paired VALUES(?,?,?)", obs)


def _matrix(capture, dataset, shared, checksum, residual):
    if storage.file_hash(shared) != checksum or capture.count != dataset["rows"]:
        raise ValueError("Captured rows disagree with shared OOF inputs")
    digest = hashlib.sha256()
    training_ids = hashlib.sha256()
    x = np.empty((capture.count, capture.width), dtype=float)
    y = np.empty(capture.count, dtype=float)
    cutoff = methods._utc(dataset["cutoff"])
    count = 0
    last_feature = last_decision = last_label = None
    for row in methods._read_rows(shared):
        found = capture.db.execute("SELECT features,y FROM vectors WHERE id=?", (row["sample_id"],)).fetchone()
        if found is None or found[1] != row["y"]:
            raise ValueError("Final sample identity or target differs from the OOF dataset")
        vector = np.frombuffer(found[0], dtype="<f8") if found[0] is not None else None
        digest.update(methods._encode([row, None if vector is None else vector.tolist()]) + b"\n")
        if vector is None or row["missing_reason"] or row["y"] is None:
            continue
        decision, feature, end, mature = (methods._utc(row[k]) for k in
                                         ("decision_at", "features_available_at", "end_at", "label_available_at"))
        if row["label_missing_reason"] or not feature <= decision < end <= mature < cutoff:
            raise ValueError("Final training row has invalid feature or label timing")
        if residual:
            key = [row[k] for k in ("asset", "benchmark", "available_at", "end_at", "unit")]
            expected = capture.db.execute("SELECT identity,y FROM paired WHERE id=?", (row["sample_id"],)).fetchone()
            if expected != (storage.digest(key), row["y"]):
                raise ValueError("Final residual label is not realized return minus its paired OOF prediction")
        x[count], y[count] = vector, row["y"]
        count += 1
        training_ids.update(methods._encode(row["sample_id"]) + b"\n")
        last_feature = max(feature, last_feature or feature)
        last_decision = max(decision, last_decision or decision)
        last_label = max(mature, last_label or mature)
    if digest.hexdigest() != dataset["content_hash"]:
        raise ValueError("Final feature content differs from the verified OOF dataset")
    if count < 2:
        raise ValueError("Fewer than two eligible mature development rows")
    evidence = {"rows": count, "feature_count": capture.width, "sample_ids_sha256": training_ids.hexdigest(),
                "last_decision": last_decision.isoformat(), "last_feature_available": last_feature.isoformat(),
                "last_label_available": last_label.isoformat()}
    return x[:count], y[:count], evidence


def _refit(capture, run_dir, result_store, target, origin, parents, meter, names=None):
    run, plan, dataset, shared, checksum = _artifacts(run_dir, result_store)
    names = tuple(names or methods.list_methods(target))
    _check_design(target, origin, parents, dataset, names)
    if methods._utc(dataset["cutoff"]) > methods._utc(methods.HARD_CUTOFF, cutoff=True):
        raise ValueError("Final cutoff crosses the development boundary")
    if any(plan["method_params"][n] != params for n, params in _parameters(names).items()):
        raise ValueError("Registered algorithm parameters differ from the OOF run")
    root = safe_child(run.parent.parent, "final")
    root.mkdir(parents=True, exist_ok=True)
    design = {"schema": 1, "purpose": "post_oof_full_development_fit", "target": target,
              "origin_minutes": origin, "data_version": dataset["data_version"], "dataset": plan["dataset"],
              "source_oof_run": run.name, "parent_oof": list(parents), "cutoff": dataset["cutoff"],
              "feature_version": dataset["feature_version"], "label_version": dataset["label_version"],
              "method_params": _parameters(names), "implementation": storage.file_hash(__file__),
              "estimator_code": storage.file_hash(methods.__file__), "sklearn": plan["sklearn"], "numpy": plan["numpy"]}
    key = storage.digest(design)
    directory = safe_child(root, key)
    fit_count = 0

    def build(staging):
        nonlocal fit_count
        if capture is None:
            raise ValueError("Missing captured features for a new final fit")
        if parents:
            _parent_labels(capture, run, result_store, parents[0])
        x, y, evidence = _matrix(capture, dataset, shared, checksum, bool(parents))
        hashes = {}
        before = meter() if meter else None
        with threadpool_limits(limits=1):
            for name in names:
                model = methods._model(name).fit(x, y)
                path = staging / (name + ".joblib")
                joblib.dump(model, path, compress=3)
                hashes[name] = storage.file_hash(path)
                fit_count += 1
        storage.write(staging / "receipt.json", {"design": design, **evidence, "model_sha256": hashes,
                      "job_before": before, "job_after": meter() if meter else None})

    # One OS-backed writer lock also covers process crashes; this file holds no catalog.
    with closing(sqlite3.connect(safe_child(root, ".writer-lock"), timeout=900)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        methods._publish(directory, build)
    receipt = storage.read(safe_child(directory, "receipt.json"))
    if receipt["design"] != design or set(receipt["model_sha256"]) != set(names):
        raise ValueError("Invalid final fit receipt")
    for name, expected in receipt["model_sha256"].items():
        path = safe_child(directory, name + ".joblib")
        if storage.file_hash(path) != expected:
            raise ValueError("Final estimator checksum failed")
        model = joblib.load(path)
        width = receipt["feature_count"]
        if model.n_features_in_ != width or not np.isfinite(model.predict(np.zeros((1, width)))).all():
            raise ValueError("Final estimator reload failed")
    return {"status": "complete", "id": key, "run_dir": str(directory), "fit_count": fit_count,
            "source_oof_run": run.name, "models": list(names), "train_rows": receipt["rows"],
            "last_label_available": receipt["last_label_available"]}


def fit_capture(capture, run_dir, result_store, *, scope_root, target, origin, parent_oof=(), resource_snapshot=None):
    """Attach a capture to a completed OOF run and publish the final estimators."""
    run, _, dataset, _, _ = _artifacts(run_dir, result_store)
    spec = _spec(target, origin, parent_oof, dataset["data_version"], dataset["cutoff"], run.name)
    with study.track(scope_root, "fit", spec) as trial:
        result = _refit(capture, run, result_store, target, origin, parent_oof, resource_snapshot)
        trial.result = {"final_id": result["id"], "run_dir": result["run_dir"]}
    return result


def run_and_refit(source, train_store, *, scope_root, target, origin, parent_oof=(), **kwargs):
    """Consume one source once; walk-forward models and final models have separate stores."""
    names = tuple(kwargs.get("methods", methods.DEFAULT_PAIR))
    if names not in _method_sets(target, origin) or tuple(kwargs.get("upstream", ())) != tuple(parent_oof):
        raise ValueError("Final fitting requires the registered algorithms and OOF dependencies")
    spec = _spec(target, origin, parent_oof, kwargs["data_version"], kwargs.get("cutoff", methods.HARD_CUTOFF), names=names)
    with study.track(scope_root, "fit", spec) as trial, Capture(train_store) as cap:
        fitted = methods.run_methods(cap.rows(source), train_store, **kwargs)
        if not fitted["representative_folds"]:
            result = {"status": "skipped", "reason": "no fitted OOF fold", "fit_count": 0}
        else:
            result = _refit(cap, fitted["run_dir"], kwargs.get("result_store"), target, origin,
                            parent_oof, kwargs.get("resource_snapshot"), names)
        trial.result = {"source_oof_run": Path(fitted["run_dir"]).name, "final_id": result.get("id")}
        return {**fitted, "final_refit": result}


def refit_daily(layout, root, meter, *, run_dir, cutoff=methods.HARD_CUTOFF, delivery_id=None):
    """Rebuild only the historical daily features for the already evaluated daily T3 run."""
    from . import data, t3_history
    scope = layout.scope("training", "development")
    train = layout.path("training", "development", "t3", "historical", "models")
    result_store = layout.path("results", "development", "t3", "historical", "models")
    run, plan, dataset, _, _ = _artifacts(run_dir, result_store)
    if (run.parent != safe_child(train, "runs") or safe_child(root) != layout.data
            or dataset["data_version"] != t3_history.identity(root, cutoff, delivery_id=delivery_id)
            or methods._utc(dataset["cutoff"]) != methods._utc(cutoff, cutoff=True)
            or dataset["feature_version"] != t3_history.REPLAY):
        raise ValueError("Daily OOF run does not match the current historical delivery")
    spec = _spec("T3", None, (), dataset["data_version"], cutoff, run.name)
    with study.track(scope, "fit", spec) as trial:
        for name in methods.DEFAULT_PAIR:
            for fold in range(plan["fold_count"]):
                methods._read_fold(safe_child(run, name, f"fold-{fold:05d}"), run.name, name, fold,
                                   check_model=True, result_store=result_store)
        with Capture(train) as capture:
            loaded = t3_history.load(root, cutoff, delivery_id=dataset["data_version"])
            for _ in capture.rows(data._iter_loaded(loaded, 32)):
                pass
            result = _refit(capture, run, result_store, "T3", None, (), meter.snapshot)
        trial.result = {"final_id": result["id"], "run_dir": result["run_dir"]}
        return result

