"""Versioned walk-forward fits and algorithm-independent OOF prediction fusion."""
import hashlib
import heapq
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import shutil
import tempfile
import time
import uuid

from .layout import safe_child


HARD_CUTOFF = "2026-01-01"
DEFAULT_PAIR = ("elastic_net", "shallow_gbr")
T2_POOL_METHOD = "hierarchical_ridge"
T3_CHALLENGER = "small_mlp"
REGISTRY = {
    "T1": ("ridge",), "T2": ("ridge",), "T3": DEFAULT_PAIR,
    "T3_INTRADAY": ("shallow_gbr",), "T4": ("shallow_gbr",),
    "T5": ("shallow_gbr",), "T6": ("quantile_10", "quantile_90"),
    "T7": (), "T8": (),  # Allocation and portfolio evaluation do not fit estimators.
    "T7_CAPACITY": ("quantile_20",), "T8_ACTION_V3": ("ridge",), "T8_CAPACITY_V2": ("ridge",),
}
PARAMS = {
    "ridge": {"alpha": 1.0},
    "elastic_net": {"alpha": 0.0001, "l1_ratio": 0.5, "max_iter": 10000},
    "shallow_gbr": {"max_depth": 2, "n_estimators": 48, "learning_rate": 0.05,
                    "loss": "squared_error", "random_state": 47},
}
for _q in (10, 20, 90):
    PARAMS[f"quantile_{_q}"] = {**PARAMS["shallow_gbr"], "loss": "quantile", "alpha": _q / 100}

T3_CHALLENGER_PARAMS = {
    "hidden_layer_sizes": [16], "activation": "relu", "solver": "adam", "alpha": 0.001,
    "batch_size": 256, "learning_rate_init": 0.001, "max_iter": 40, "early_stopping": False,
    "random_state": 47,
}


def list_methods(target):
    return REGISTRY[target]


def _model(name):
    if name == T2_POOL_METHOD:
        from .t2_pool import HierarchicalRidge, PARAMS as pool_params
        return HierarchicalRidge(**pool_params)

    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == T3_CHALLENGER:
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.neural_network import MLPRegressor

        regressor = make_pipeline(StandardScaler(), MLPRegressor(**T3_CHALLENGER_PARAMS))
        return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())
    if name in ("elastic_net", "ridge"):
        regression = ElasticNet if name == "elastic_net" else Ridge
        return make_pipeline(StandardScaler(), regression(**PARAMS[name]))
    return GradientBoostingRegressor(**PARAMS[name])


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _hash(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def _file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _put(path, value):
    path.write_bytes(_encode(value) + b"\n")


def _get(path):
    return json.loads(path.read_bytes())


def _write_rows(path, rows):
    with path.open("wb") as output:
        for item in rows:
            output.write(_encode(item) + b"\n")


def _read_rows(path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _utc(value, *, cutoff=False):
    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is None:
        if not cutoff or len(str(value)) != 10:
            raise ValueError("Observation and availability timestamps need an explicit UTC offset")
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def _publish(directory, writer):
    """Populate a private temporary directory, then expose one complete unit."""
    if directory.exists():
        return False
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".partial-", dir=directory.parent))
    try:
        writer(staging)
        try:
            staging.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            return False
        return True
    finally:
        if staging.exists():
            if staging.parent.resolve() != directory.parent.resolve() or not staging.name.startswith(".partial-"):
                raise ValueError("Unexpected staging path")
            shutil.rmtree(safe_child(staging))


def _blob(result_store, digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid prediction digest")
    return safe_child(result_store, "predictions", digest + ".jsonl")


def _publish_predictions(result_store, records, *, expected=None):
    """Commit one immutable result file; competing publishers share its checksum identity."""
    folder = safe_child(result_store, "predictions")
    folder.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(dir=folder, prefix=".partial-")
    temp = Path(raw)
    try:
        checksum = hashlib.sha256()
        with os.fdopen(fd, "wb") as stream:
            for record in records:
                line = _encode(record) + b"\n"
                stream.write(line)
                checksum.update(line)
        digest = checksum.hexdigest()
        if expected is not None and expected != digest:
            raise ValueError("Saved model did not reproduce its recorded prediction checksum")
        target = _blob(result_store, digest)
        try:
            # Windows rename is atomic and refuses an existing destination, including on
            # storage without hard-link support. POSIX rename would replace the winner.
            if os.name == "nt":
                temp.rename(target)
            else:
                os.link(temp, target)
        except FileExistsError:
            if _file_hash(target) != digest:
                raise ValueError(f"Prediction checksum failed: {target}")
            return digest, 0
        return digest, target.stat().st_size
    finally:
        temp.unlink(missing_ok=True)


def _two_stores(training, results):
    training = safe_child(training)
    if results is None:
        return training, None
    results = safe_child(results)
    if training.is_relative_to(results) or results.is_relative_to(training):
        raise ValueError("Training and result stores must be separate physical directories")
    return training, results


def _new_bytes(directory):
    """Only called on a single newly published unit, whose payload files are flat."""
    return sum(safe_child(directory, p.name).stat().st_size for p in directory.iterdir() if p.is_file())


def _rows_and_manifest(rows, cutoff):
    indexed = []
    fields = ("sample_id", "asset", "decision_at", "available_at", "end_at",
              "benchmark", "target", "unit")
    seen = set()
    panel_keys = set()
    feature_count = None

    @lru_cache(maxsize=512)
    def clock(value):
        stamp = _utc(value)
        return stamp, stamp.isoformat()

    for raw in rows:
        meta = {field: raw[field] for field in fields}
        key = meta["sample_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or duplicate sample_id: {key!r}")
        seen.add(key)
        time_fields = ("decision_at", "available_at", "end_at")
        times = [clock(str(meta[field])) for field in time_fields]
        (decision, _), (earliest, _), (end, _) = times
        if not decision <= earliest <= end or end <= decision or end >= cutoff:
            raise ValueError(f"Temporal contract failed for {key}")
        for field, (_, canonical) in zip(time_fields, times):
            meta[field] = canonical
        maturity = maturity_iso = None
        if meta["target"] in {"T1", "T2", "T3", "T3_INTRADAY", "T6", "T7"}:
            panel_key = (meta["target"], meta["asset"], decision)
            if panel_key in panel_keys:
                raise ValueError(f"Duplicate object in one decision cross-section: {key}")
            panel_keys.add(panel_key)
        if not meta["asset"] or not meta["benchmark"] or not meta["unit"]:
            raise ValueError(f"Incomplete identity for {key}")
        y = raw.get("y")
        if y is not None:
            if not raw.get("label_available_at"):
                raise ValueError(f"Observed target missing actual label availability: {key}")
            maturity, maturity_iso = clock(str(raw["label_available_at"]))
            if maturity < end:
                raise ValueError(f"Label availability precedes the target endpoint: {key}")
            y = float(y)
            if not math.isfinite(y):
                raise ValueError(f"Non-finite label for {key}")
        label_reason = str(raw.get("label_missing_reason") or ("label_unavailable" if y is None else ""))
        if y is not None and (label_reason or maturity >= cutoff):
            raise ValueError(f"Unusable label supplied for {key}")
        meta.update(label_available_at=maturity_iso, label_missing_reason=label_reason)
        source = raw.get("features")
        reason = str(raw.get("missing_reason") or "")
        features = None
        if source is not None and len(source):
            if all(v is not None and math.isfinite(float(v)) for v in source):
                if not raw.get("features_available_at"):
                    raise ValueError(f"Feature vector missing availability evidence: {key}")
                feature_asof, feature_asof_iso = clock(str(raw["features_available_at"]))
                if feature_asof > decision:
                    raise ValueError(f"Features published after the decision: {key}")
                meta["features_available_at"] = feature_asof_iso
                features = tuple(float(v) for v in source)
                if feature_count not in (None, len(features)):
                    raise ValueError("Inconsistent feature dimension")
                feature_count = len(features)
        if features is None and not reason:
            reason = "missing_features"
        for field in ("simple_baseline", "feature_version", "label_version", "clock", "horizon"):
            if field in raw:
                meta[field] = raw[field]
        if "simple_baseline" not in meta and "baseline" in raw:
            meta["simple_baseline"] = raw["baseline"]
        meta.update(y=y, missing_reason=reason)
        indexed.append((decision, maturity, meta, features))
    if not indexed:
        raise ValueError("Empty sample collection")
    indexed.sort(key=lambda row: (row[0], row[2]["sample_id"]))
    # A method never mixes targets, units or label contracts in one regression.
    for field in ("target", "unit", "clock", "horizon", "feature_version", "label_version"):
        if len({row[2].get(field) for row in indexed}) != 1:
            raise ValueError(f"Multiple {field} values in one fit")
    digest = hashlib.sha256()
    for _, _, meta, features in indexed:
        digest.update(_encode([meta, features]) + b"\n")
    return indexed, digest.hexdigest()


def _units(indexed, min_dates, width):
    days = sorted({row[0].date() for row in indexed})
    if len(days) <= min_dates:
        raise ValueError(f"Need more than {min_dates} distinct decision dates for OOF")
    by_date = defaultdict(list)
    for index, row in enumerate(indexed):
        by_date[row[0].date()].append(index)
    windows = [days[:min_dates]] + [days[i:i + width] for i in range(min_dates, len(days), width)]
    return [[i for day in window for i in by_date[day]] for window in windows]


def run_methods(rows, store, *, data_version, cutoff=HARD_CUTOFF, min_train_dates=10,
                fold_dates=5, feature_version=None, label_version=None, upstream=(),
                methods=DEFAULT_PAIR, resource_snapshot=None, result_store=None, only_fold=None):
    """Fit walk-forward models, or publish one fold under the same resumable run identity."""
    import joblib
    import numpy as np
    import sklearn
    from threadpoolctl import threadpool_limits

    if min_train_dates < 1 or fold_dates < 1 or not data_version or not methods:
        raise ValueError("Missing version, methods, or positive fold sizes")
    cutoff_dt = _utc(cutoff, cutoff=True)
    if cutoff_dt > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("Development cutoff extends into the protected window")
    indexed, content_id = _rows_and_manifest(rows, cutoff_dt)
    first = indexed[0][2]
    if ((feature_version and first.get("feature_version") not in (None, feature_version)) or
        (label_version and first.get("label_version") not in (None, label_version))):
        raise ValueError("Requested versions disagree with the supplied sample contract")
    feature_version = feature_version or first.get("feature_version") or "v1"
    label_version = label_version or first.get("label_version") or "v1"
    target = first["target"]
    available = set(list_methods(target))
    if target == "T2":
        available.add(T2_POOL_METHOD)
    if target == "T3":
        available.add(T3_CHALLENGER)
    if len(set(methods)) != len(methods) or not set(methods) <= available:
        raise ValueError(f"Unsupported methods for {target}: {methods}")
    method_params = PARAMS
    if T2_POOL_METHOD in methods:
        from .t2_pool import PARAMS as pool_params
        method_params = {**PARAMS, T2_POOL_METHOD: pool_params}
    if T3_CHALLENGER in methods:
        method_params = {**PARAMS, T3_CHALLENGER: T3_CHALLENGER_PARAMS}
    units = _units(indexed, min_train_dates, fold_dates)
    if only_fold is not None and (type(only_fold) is not int or not 0 <= only_fold < len(units)):
        raise ValueError("Selected fold is outside the validation plan")
    selected_folds = range(len(units)) if only_fold is None else (only_fold,)
    dataset = {"schema": 1, "content_hash": content_id, "data_version": data_version,
               "feature_version": feature_version, "label_version": label_version,
               "target": target, "unit": indexed[0][2]["unit"], "cutoff": cutoff_dt.isoformat(),
               "upstream": list(upstream), "rows": len(indexed)}
    store, result_store = _two_stores(store, result_store)
    samples = safe_child(result_store or store, "datasets", _hash(dataset))
    new_bytes = recovered = 0

    def write_shared(staging):
        dest = staging / "evaluation_inputs.jsonl"
        _write_rows(dest, (r[2] for r in indexed))
        _put(staging / "manifest.json", {**dataset, "sha256": _file_hash(dest)})

    if _publish(samples, write_shared):
        new_bytes += _new_bytes(samples)
    sample_manifest = _get(safe_child(samples, "manifest.json"))
    if sample_manifest != {**dataset, "sha256": _file_hash(safe_child(samples, "evaluation_inputs.jsonl"))}:
        raise ValueError("Shared evaluation input integrity failed")
    plan = {"schema": 2, "method_params": method_params, "dataset": samples.name, "min_train_dates": min_train_dates,
            "fold_dates": fold_dates, "fold_count": len(units), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "implementation": _file_hash(Path(__file__))}
    if result_store is not None:
        plan["prediction_layout"] = "external_sha256"
    run = safe_child(store, "runs", _hash(plan))

    def write_plan(staging):
        _put(staging / "manifest.json", plan)

    if _publish(run, write_plan):
        new_bytes += _new_bytes(run)
    if _get(safe_child(run, "manifest.json")) != plan:
        raise ValueError("Incompatible run plan")
    # The maturity-sorted prefix is the only region allowed into fitting.
    mature = sorted((end, i) for i, (_, end, meta, feats) in enumerate(indexed)
                    if feats is not None and not meta["missing_reason"] and meta["y"] is not None)
    # Evidence for each expanding prefix is accumulated once, independently of the number of methods.
    subset_hash = hashlib.sha256()
    train_days, fold_history = set(), []
    prefix = 0
    latest_decision = latest_feature = None
    for indices in units:
        start = indexed[indices[0]][0]
        while prefix < len(mature) and mature[prefix][0] < start:
            _, i = mature[prefix]
            decision, _, meta, _ = indexed[i]
            train_days.add(decision.date())
            latest_decision = max(decision, latest_decision) if latest_decision else decision
            latest_feature = max(latest_feature or "", meta["features_available_at"])
            subset_hash.update(_encode(meta["sample_id"]) + b"\n")
            prefix += 1
        fold_history.append({"train_rows": prefix, "train_dates": len(train_days),
                             "training_sample_ids_sha256": subset_hash.hexdigest(),
                             "training_features_available_through": latest_feature,
                             "train_decisions_through": latest_decision.isoformat() if latest_decision else None,
                             "training_labels_mature_through": mature[prefix - 1][0].isoformat() if prefix else None})
    fit_count = reused = 0
    representative_folds = {}
    representative_limit = fold_history[selected_folds[-1]]["train_rows"]
    first_fitted = next((fold for fold, history in enumerate(fold_history)
                         if fold and history["train_rows"] >= 2 and history["train_dates"] >= min_train_dates), None)
    dense_training = None
    matrix_pack_seconds = matrix_bytes = 0

    def training_prefix(length):
        nonlocal dense_training, matrix_pack_seconds, matrix_bytes
        if dense_training is None:
            pack_start = time.perf_counter()
            # Make the C-contiguous array once in the same maturity order used by every fold.
            count = representative_limit
            width = len(indexed[mature[0][1]][3])
            rows = (indexed[mature[position][1]] for position in range(count))
            features = np.fromiter((row[3] for row in rows), dtype=np.dtype((float, width)), count=count)
            outcomes = np.fromiter((indexed[mature[position][1]][2]["y"] for position in range(count)),
                                   dtype=float, count=count)
            features.setflags(write=False)
            outcomes.setflags(write=False)
            dense_training = features, outcomes
            matrix_pack_seconds = time.perf_counter() - pack_start
            matrix_bytes = features.nbytes + outcomes.nbytes
        features, outcomes = dense_training
        return features[:length], outcomes[:length]

    for name in methods:
        for fold in selected_folds:
            indices = units[fold]
            directory = safe_child(run, name, f"fold-{fold:05d}")
            start = indexed[indices[0]][0]

            def infer(model):
                if model is None:
                    return {}
                possible = [i for i in indices if indexed[i][3] is not None
                            and not indexed[i][2]["missing_reason"]]
                if not possible:
                    return {}
                with threadpool_limits(limits=1):
                    values = model.predict(np.asarray([indexed[i][3] for i in possible]))
                return dict(zip(possible, map(float, values), strict=True))

            def predictions(values):
                for i in indices:
                    meta = indexed[i][2]
                    reason = meta["missing_reason"] or (
                        "training_warmup" if fold == 0 else "insufficient_mature_training")
                    yield {**{k: v for k, v in meta.items() if k not in (
                               "y", "simple_baseline", "label_missing_reason", "label_available_at")},
                           "method": name, "method_version": plan["implementation"],
                           "label_version": label_version, "feature_version": feature_version,
                           "fold": fold, "prediction": values.get(i),
                           "missing_reason": "" if i in values else reason}

            def recover(receipt):
                nonlocal new_bytes, recovered
                # _read_fold has verified the committed model checksum before reaching here.
                model = joblib.load(safe_child(directory, "model.joblib")) if receipt["fit_count"] else None
                _, added = _publish_predictions(result_store, predictions(infer(model)),
                                                 expected=receipt["predictions_sha256"])
                new_bytes += added
                recovered += int(added > 0)

            if directory.exists():
                receipt, _ = _read_fold(directory, run.name, name, fold, check_model=True,
                                        result_store=result_store, recover=recover)
                if receipt["fit_count"]:
                    representative_folds.setdefault(name, fold)
                reused += 1
                continue
            history = fold_history[fold]
            train_length = history["train_rows"]
            fitted = bool(fold and train_length >= 2 and history["train_dates"] >= min_train_dates)
            if fitted:
                representative_folds.setdefault(name, fold)
            t0 = time.perf_counter()

            def write_fold(staging):
                nonlocal fit_count, new_bytes
                before = resource_snapshot() if resource_snapshot is not None else None
                model = None
                fit_seconds = predict_seconds = 0.0
                values = {}
                if fitted:
                    with threadpool_limits(limits=1):
                        model = _model(name)
                        fit_start = time.perf_counter()
                        fit_count += 1
                        model.fit(*training_prefix(train_length))
                        fit_seconds = time.perf_counter() - fit_start
                    predict_start = time.perf_counter()
                    values = infer(model)
                    predict_seconds = time.perf_counter() - predict_start
                    joblib.dump(model, staging / "model.joblib", compress=3)
                if result_store is None:
                    pred_path = staging / "predictions.jsonl"
                    _write_rows(pred_path, predictions(values))
                    pred_digest = _file_hash(pred_path)
                else:
                    # Publishing the receipt last makes it the sole completion signal.
                    pred_digest, added = _publish_predictions(result_store, predictions(values))
                    new_bytes += added
                _put(staging / "receipt.json", {
                    "status": "complete", "run": run.name, "method": name, "fold": fold,
                    "params": method_params[name], **history, "fit_count": int(fitted),
                    "threads": 1, "representative_fold": first_fitted == fold,
                    "fit_seconds": round(fit_seconds, 8), "inference_seconds": round(predict_seconds, 8),
                    "job_before": before,
                    "job_after": resource_snapshot() if resource_snapshot is not None else None,
                    "validation_start": start.isoformat(),
                    "prediction_count": len(indices), "predictions_sha256": pred_digest,
                    "model_sha256": _file_hash(staging / "model.joblib") if fitted else None,
                    "seconds": round(time.perf_counter() - t0, 6)})

            try:
                published = _publish(directory, write_fold)
                _read_fold(directory, run.name, name, fold, check_model=True, result_store=result_store)
                if published:
                    new_bytes += _new_bytes(directory)
                reused += int(not published)
            except Exception as error:
                failure = safe_child(run, "failures")
                failure.mkdir(exist_ok=True)
                _put(failure / (uuid.uuid4().hex + ".json"),
                     {"method": name, "fold": fold, "status": "failed",
                      "error": f"{type(error).__name__}: {error}"})
                raise
    return {"run_dir": str(run), "fit_count": fit_count, "reused_folds": reused,
            "fold_count": len(units), "methods": list(methods), "representative_folds": representative_folds,
            "incremental_bytes": new_bytes, "recovered_prediction_files": recovered,
            "training_matrix_pack_seconds": round(matrix_pack_seconds, 8), "training_matrix_bytes": matrix_bytes}


def _read_fold(directory, run_id, method, fold, *, check_model=False, result_store=None, recover=None):
    receipt = _get(safe_child(directory, "receipt.json"))
    if (receipt["status"], receipt["run"], receipt["method"], receipt["fold"]) != (
            "complete", run_id, method, fold):
        raise ValueError(f"Invalid training receipt: {directory}")
    if receipt["fit_count"]:
        start = _utc(receipt["validation_start"])
        if (_utc(receipt["training_labels_mature_through"]) >= start or
                _utc(receipt["train_decisions_through"]) >= start or
                ("training_features_available_through" in receipt and
                 _utc(receipt["training_features_available_through"]) > _utc(receipt["train_decisions_through"]))):
            raise ValueError(f"Training clocks are incompatible with the evaluation fold: {directory}")
    if receipt["fit_count"] not in (0, 1) or bool(receipt["model_sha256"]) != bool(receipt["fit_count"]):
        raise ValueError(f"Model checksum missing or inconsistent: {directory}")
    if check_model and receipt["model_sha256"]:
        model_file = safe_child(directory, "model.joblib")
        if not model_file.is_file() or _file_hash(model_file) != receipt["model_sha256"]:
            raise ValueError(f"Model checksum failed: {model_file}")
    digest = receipt["predictions_sha256"]
    pred_path = (_blob(result_store, digest) if result_store is not None
                 else safe_child(directory, "predictions.jsonl"))
    if not pred_path.exists() and result_store is not None:
        if recover is None:
            raise ValueError(f"Missing saved prediction {digest}; resume its original fit to restore it")
        recover(receipt)
    if _file_hash(pred_path) != digest:
        raise ValueError(f"Prediction checksum failed: {pred_path}")
    return receipt, pred_path


_ALIGNED_FIELDS = ("asset", "decision_at", "available_at", "end_at", "benchmark", "target", "unit")


def _evaluation_inputs(run, plan, result_store):
    if plan.get("prediction_layout") == "external_sha256":
        if result_store is None:
            raise ValueError("This run requires its configured external result_store")
        _, result_store = _two_stores(run.parent.parent, result_store)
    else:
        result_store = None
    samples = safe_child(result_store or run.parent.parent, "datasets", plan["dataset"])
    manifest = _get(safe_child(samples, "manifest.json"))
    checksum = manifest.pop("sha256")
    shared = safe_child(samples, "evaluation_inputs.jsonl")
    if _hash(manifest) != samples.name or _file_hash(shared) != checksum:
        raise ValueError("Shared evaluation input integrity failed")
    return result_store, manifest, iter(_read_rows(shared))


def iter_method_folds(run_dir, method, *, result_store=None):
    """Stream verified single-method OOF rows with their targets, one complete fold at a time."""
    run = safe_child(run_dir)
    plan = _get(safe_child(run, "manifest.json"))
    if _hash(plan) != run.name or method not in plan["method_params"]:
        raise ValueError("Invalid OOF run identity or method")
    result_store, manifest, metadata = _evaluation_inputs(run, plan, result_store)
    total = 0
    previous = None
    for fold in range(plan["fold_count"]):
        directory = safe_child(run, method, f"fold-{fold:05d}")
        receipt, path = _read_fold(directory, run.name, method, fold, result_store=result_store)
        if receipt["params"] != plan["method_params"][method]:
            raise ValueError("OOF receipt parameters differ from the run plan")
        ready = bool(receipt["fit_count"])
        rows = []
        dates = set()
        for prediction in _read_rows(path):
            meta = next(metadata, None)
            if meta is None or meta["sample_id"] != prediction["sample_id"]:
                raise ValueError("OOF sample identity mismatch")
            if any(prediction[field] != meta[field] for field in _ALIGNED_FIELDS):
                raise ValueError("Incompatible prediction contracts")
            if (prediction["method"], prediction["fold"], prediction["method_version"],
                    prediction["feature_version"], prediction["label_version"]) != (
                    method, fold, plan["implementation"], manifest["feature_version"], manifest["label_version"]):
                raise ValueError("OOF prediction provenance differs from the run plan")
            decision = _utc(meta["decision_at"])
            key = (decision, meta["sample_id"])
            if previous is not None and (key <= previous or (not rows and decision.date() <= previous[0].date())):
                raise ValueError("OOF fold splits a decision date or changes sample order")
            if not rows and decision != _utc(receipt["validation_start"]):
                raise ValueError("Misaligned validation start")
            previous = key
            dates.add(decision.date())
            rows.append({**meta, **prediction, "model_ready": ready, "method_ready": ready})
        width = plan["fold_dates"] if fold else plan["min_train_dates"]
        date_count_ok = (0 < len(dates) <= width if fold == plan["fold_count"] - 1 else len(dates) == width)
        if len(rows) != receipt["prediction_count"] or not date_count_ok:
            raise ValueError("Unexpected OOF fold size")
        total += len(rows)
        yield {"fold": fold, "receipt": receipt, "predictions": rows}
    if next(metadata, None) is not None or total != manifest["rows"]:
        raise ValueError("Incomplete OOF universe")


def iter_evaluation_folds(run_dir, *, fixed_weight=0.5, methods=DEFAULT_PAIR, second_run_dir=None,
                          result_store=None):
    """Stream a fold at a time from the two predictions and shared evaluation inputs."""
    if len(methods) != 2 or methods[0] == methods[1] or not 0 <= fixed_weight <= 1:
        raise ValueError("Expected two distinct methods and a weight between zero and one")
    runs = [safe_child(run_dir), safe_child(second_run_dir or run_dir)]
    plans = [_get(safe_child(path, "manifest.json")) for path in runs]
    if plans[0] != plans[1] or any(_hash(plan) != run.name for run, plan in zip(runs, plans)):
        raise ValueError("Incompatible datasets, fold plans or implementations")
    plan = plans[0]
    result_store, manifest, metadata = _evaluation_inputs(runs[0], plan, result_store)
    if result_store is not None:
        _two_stores(runs[1].parent.parent, result_store)
    total = 0
    weighted_history = []
    # Each mature decision date contributes one mean squared error to the blend objective.
    # Recompute a day's contribution when additional labels for that date arrive.
    by_decision_date = {}
    informative_dates = set()
    minimum_dates = max(2, plan["fold_dates"])
    numerator = denominator = 0.0
    mature_oof_rows = 0
    mature_through = None
    for fold in range(plan["fold_count"]):
        result = {name: [] for name in ("A", "B", "equal", "learned")}
        predictions = []
        receipts = []
        for run, method in zip(runs, methods):
            directory = safe_child(run, method, f"fold-{fold:05d}")
            receipt, pred_path = _read_fold(directory, run.name, method, fold, result_store=result_store)
            predictions.append(_read_rows(pred_path))
            receipts.append(receipt)
        if receipts[0]["validation_start"] != receipts[1]["validation_start"]:
            raise ValueError("Misaligned validation starts")
        ready = [bool(r["fit_count"]) for r in receipts]
        paired_ready = all(ready)
        fold_start = _utc(receipts[0]["validation_start"])
        while weighted_history and weighted_history[0][0] < fold_start:
            mature_through, _, day, cross, square = heapq.heappop(weighted_history)
            mature_oof_rows += 1
            count, sum_cross, sum_square = by_decision_date.get(day, (0, 0.0, 0.0))
            old_cross = sum_cross / count if count else 0.0
            old_square = sum_square / count if count else 0.0
            count, sum_cross, sum_square = count + 1, sum_cross + cross, sum_square + square
            by_decision_date[day] = (count, sum_cross, sum_square)
            numerator += sum_cross / count - old_cross
            denominator += sum_square / count - old_square
            if sum_square > 0:
                informative_dates.add(day)
        learn = len(informative_dates) >= minimum_dates and denominator > 0
        learned = min(1.0, max(0.0, numerator / denominator)) if learn else 0.5
        weight_record = {"fold": fold, "start": fold_start.isoformat(), "weight_a": learned,
                         "fallback_equal": not learn, "model_ready": paired_ready,
                         "mature_oof_dates": len(by_decision_date), "informative_oof_dates": len(informative_dates),
                         "minimum_oof_dates": minimum_dates, "loss_weighting": "equal_decision_dates",
                         "mature_oof_rows": mature_oof_rows,
                         "mature_oof_through": mature_through.isoformat() if mature_through else None,
                         "base_methods_ready": dict(zip(("A", "B"), ready))}
        count = 0
        for a, b in zip(*predictions, strict=True):
            key = a["sample_id"]
            meta = next(metadata, None)
            if meta is None or key != b["sample_id"] or key != meta["sample_id"]:
                raise ValueError("OOF sample identity mismatch")
            count += 1
            if any(a[field] != meta[field] or b[field] != meta[field] for field in _ALIGNED_FIELDS):
                raise ValueError("Incompatible prediction contracts")
            pa, pb = a["prediction"], b["prediction"]
            result["A"].append({**meta, **a, "model_ready": paired_ready, "method_ready": ready[0]})
            result["B"].append({**meta, **b, "model_ready": paired_ready, "method_ready": ready[1]})
            paired = pa is not None and pb is not None
            if paired and meta["y"] is not None:
                d = pa - pb
                heapq.heappush(weighted_history, (_utc(meta["label_available_at"]), key,
                                                      _utc(meta["decision_at"]).date(), d * (meta["y"] - pb), d * d))
            for name, weight in (("equal", fixed_weight), ("learned", learned)):
                if paired:
                    prediction = weight * pa + (1 - weight) * pb
                    reason, coverage = "", "paired"
                elif pa is not None or pb is not None:
                    prediction = pa if pa is not None else pb
                    reason, coverage = "", "only_A" if pa is not None else "only_B"
                else:
                    prediction = None
                    reason = a["missing_reason"] if a["missing_reason"] == b["missing_reason"] else (
                        f"A={a['missing_reason']} B={b['missing_reason']}")
                    coverage = "neither"
                result[name].append({**meta, "fold": fold, "method": name, "weight_a": weight,
                                     "model_ready": paired_ready, "prediction": prediction,
                                     "missing_reason": reason, "coverage": coverage})
        if any(count != receipt["prediction_count"] for receipt in receipts):
            raise ValueError("Unexpected prediction count")
        total += count
        yield {"weight": weight_record, "predictions": result}
    if next(metadata, None) is not None or total != manifest["rows"]:
        raise ValueError("Incomplete OOF universe")


def evaluate_methods(run_dir, *, fixed_weight=0.5, methods=DEFAULT_PAIR, second_run_dir=None,
                     result_store=None):
    """Collect four strategy tables; iter_evaluation_folds also supports bounded-memory consumers."""
    result = {name: [] for name in ("A", "B", "equal", "learned")}
    weights = []
    for fold in iter_evaluation_folds(run_dir, fixed_weight=fixed_weight, methods=methods,
                                      second_run_dir=second_run_dir, result_store=result_store):
        weights.append(fold["weight"])
        for name, rows in fold["predictions"].items():
            result[name].extend(rows)
    return {"predictions": result, "weights": weights, "fit_count": 0,
            "methods": dict(zip(("A", "B"), methods)), "fixed_weight": fixed_weight}
