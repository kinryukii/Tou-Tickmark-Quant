"""Versioned walk-forward fits and algorithm-independent OOF prediction fusion."""
import hashlib
import heapq
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
import time
import uuid


HARD_CUTOFF = "2026-01-01"
DEFAULT_PAIR = ("elastic_net", "shallow_gbr")
REGISTRY = {
    "T1": ("ridge",), "T2": ("ridge",), "T3": DEFAULT_PAIR,
    "T3_INTRADAY": ("shallow_gbr",), "T4": ("shallow_gbr",),
    "T5": ("shallow_gbr",), "T6": ("quantile_10", "quantile_90"),
    "T7": ("quantile_20",), "T8": ("ridge",),
}
PARAMS = {
    "ridge": {"alpha": 1.0},
    "elastic_net": {"alpha": 0.0001, "l1_ratio": 0.5, "max_iter": 10000},
    "shallow_gbr": {"max_depth": 2, "n_estimators": 48, "learning_rate": 0.05,
                    "loss": "squared_error", "random_state": 47},
}
for _q in (10, 20, 90):
    PARAMS[f"quantile_{_q}"] = {**PARAMS["shallow_gbr"], "loss": "quantile", "alpha": _q / 100}


def list_methods(target):
    return REGISTRY[target]


def _model(name):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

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
            shutil.rmtree(staging)


def _rows_and_manifest(rows, cutoff):
    indexed = []
    fields = ("sample_id", "asset", "decision_at", "available_at", "end_at",
              "benchmark", "target", "unit")
    seen = set()
    panel_keys = set()
    feature_count = None
    for raw in rows:
        meta = {field: raw[field] for field in fields}
        key = meta["sample_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or duplicate sample_id: {key!r}")
        seen.add(key)
        decision, earliest, end = (_utc(meta[k]) for k in ("decision_at", "available_at", "end_at"))
        if not decision <= earliest <= end or end <= decision or end >= cutoff:
            raise ValueError(f"Temporal contract failed for {key}")
        for field, stamp in zip(("decision_at", "available_at", "end_at"), (decision, earliest, end)):
            meta[field] = stamp.isoformat()
        maturity = None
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
            maturity = _utc(raw["label_available_at"])
            if maturity < end:
                raise ValueError(f"Label availability precedes the target endpoint: {key}")
            y = float(y)
            if not math.isfinite(y):
                raise ValueError(f"Non-finite label for {key}")
        label_reason = str(raw.get("label_missing_reason") or ("label_unavailable" if y is None else ""))
        if y is not None and (label_reason or maturity >= cutoff):
            raise ValueError(f"Unusable label supplied for {key}")
        meta.update(label_available_at=maturity.isoformat() if y is not None else None,
                    label_missing_reason=label_reason)
        source = raw.get("features")
        reason = str(raw.get("missing_reason") or "")
        features = None
        if source is not None and len(source):
            if all(v is not None and math.isfinite(float(v)) for v in source):
                if not raw.get("features_available_at"):
                    raise ValueError(f"Feature vector missing availability evidence: {key}")
                feature_asof = _utc(raw["features_available_at"])
                if feature_asof > decision:
                    raise ValueError(f"Features published after the decision: {key}")
                meta["features_available_at"] = feature_asof.isoformat()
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
                methods=DEFAULT_PAIR, resource_snapshot=None):
    """Fit one or more methods; compatible separate invocations share samples and folds."""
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
    if len(set(methods)) != len(methods) or not set(methods) <= set(list_methods(target)):
        raise ValueError(f"Unsupported methods for {target}: {methods}")
    units = _units(indexed, min_train_dates, fold_dates)
    dataset = {"schema": 1, "content_hash": content_id, "data_version": data_version,
               "feature_version": feature_version, "label_version": label_version,
               "target": target, "unit": indexed[0][2]["unit"], "cutoff": cutoff_dt.isoformat(),
               "upstream": list(upstream), "rows": len(indexed)}
    store = Path(store).resolve()
    samples = store / "datasets" / _hash(dataset)

    def write_shared(staging):
        dest = staging / "evaluation_inputs.jsonl"
        _write_rows(dest, (r[2] for r in indexed))
        _put(staging / "manifest.json", {**dataset, "sha256": _file_hash(dest)})

    _publish(samples, write_shared)
    sample_manifest = _get(samples / "manifest.json")
    if sample_manifest != {**dataset, "sha256": _file_hash(samples / "evaluation_inputs.jsonl")}:
        raise ValueError("Shared evaluation input integrity failed")
    plan = {"schema": 2, "method_params": PARAMS, "dataset": samples.name, "min_train_dates": min_train_dates,
            "fold_dates": fold_dates, "fold_count": len(units), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "implementation": _file_hash(Path(__file__))}
    run = store / "runs" / _hash(plan)

    def write_plan(staging):
        _put(staging / "manifest.json", plan)

    _publish(run, write_plan)
    if _get(run / "manifest.json") != plan:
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
    for name in methods:
        for fold, indices in enumerate(units):
            directory = run / name / f"fold-{fold:05d}"
            start = indexed[indices[0]][0]
            if directory.exists():
                receipt = _read_fold(directory, run.name, name, fold, check_model=True)
                if receipt["fit_count"]:
                    representative_folds.setdefault(name, fold)
                reused += 1
                continue
            history = fold_history[fold]
            train = [i for _, i in mature[:history["train_rows"]]]
            fitted = bool(fold and len(train) >= 2 and history["train_dates"] >= min_train_dates)
            if fitted:
                representative_folds.setdefault(name, fold)
            t0 = time.perf_counter()

            def write_fold(staging):
                nonlocal fit_count
                before = resource_snapshot() if resource_snapshot is not None else None
                model = None
                fit_seconds = predict_seconds = 0.0
                values = {}
                if fitted:
                    with threadpool_limits(limits=1):
                        model = _model(name)
                        fit_start = time.perf_counter()
                        fit_count += 1
                        model.fit(np.asarray([indexed[i][3] for i in train]),
                                  np.asarray([indexed[i][2]["y"] for i in train]))
                        fit_seconds = time.perf_counter() - fit_start
                        possible = [i for i in indices if indexed[i][3] is not None
                                    and not indexed[i][2]["missing_reason"]]
                        if possible:
                            predict_start = time.perf_counter()
                            values.update(zip(possible, map(float, model.predict(
                                np.asarray([indexed[i][3] for i in possible])))))
                            predict_seconds = time.perf_counter() - predict_start
                    joblib.dump(model, staging / "model.joblib", compress=3)
                pred_path = staging / "predictions.jsonl"
                def predictions():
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
                _write_rows(pred_path, predictions())
                _put(staging / "receipt.json", {
                    "status": "complete", "run": run.name, "method": name, "fold": fold,
                    "params": PARAMS[name], **history, "fit_count": int(fitted),
                    "threads": 1, "representative_fold": representative_folds.get(name) == fold,
                    "fit_seconds": round(fit_seconds, 8), "inference_seconds": round(predict_seconds, 8),
                    "job_before": before,
                    "job_after": resource_snapshot() if resource_snapshot is not None else None,
                    "validation_start": start.isoformat(),
                    "prediction_count": len(indices), "predictions_sha256": _file_hash(pred_path),
                    "model_sha256": _file_hash(staging / "model.joblib") if fitted else None,
                    "seconds": round(time.perf_counter() - t0, 6)})

            try:
                published = _publish(directory, write_fold)
                _read_fold(directory, run.name, name, fold, check_model=True)
                reused += int(not published)
            except Exception as error:
                failure = run / "failures"
                failure.mkdir(exist_ok=True)
                _put(failure / (uuid.uuid4().hex + ".json"),
                     {"method": name, "fold": fold, "status": "failed",
                      "error": f"{type(error).__name__}: {error}"})
                raise
    return {"run_dir": str(run), "fit_count": fit_count, "reused_folds": reused,
            "fold_count": len(units), "methods": list(methods), "representative_folds": representative_folds}


def _read_fold(directory, run_id, method, fold, *, check_model=False):
    receipt = _get(directory / "receipt.json")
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
    if _file_hash(directory / "predictions.jsonl") != receipt["predictions_sha256"]:
        raise ValueError(f"Prediction checksum failed: {directory}")
    if check_model and receipt["model_sha256"] and _file_hash(directory / "model.joblib") != receipt["model_sha256"]:
        raise ValueError(f"Model checksum failed: {directory}")
    return receipt


def iter_evaluation_folds(run_dir, *, fixed_weight=0.5, methods=DEFAULT_PAIR, second_run_dir=None):
    """Stream a fold at a time from the two predictions and shared evaluation inputs."""
    if len(methods) != 2 or methods[0] == methods[1] or not 0 <= fixed_weight <= 1:
        raise ValueError("Expected two distinct methods and a weight between zero and one")
    runs = [Path(run_dir).resolve(), Path(second_run_dir or run_dir).resolve()]
    plans = [_get(path / "manifest.json") for path in runs]
    if plans[0] != plans[1] or any(_hash(plan) != run.name for run, plan in zip(runs, plans)):
        raise ValueError("Incompatible datasets, fold plans or implementations")
    plan = plans[0]
    samples = runs[0].parent.parent / "datasets" / plan["dataset"]
    manifest = _get(samples / "manifest.json")
    checksum = manifest.pop("sha256")
    shared = samples / "evaluation_inputs.jsonl"
    if _hash(manifest) != samples.name or _file_hash(shared) != checksum:
        raise ValueError("Shared evaluation input integrity failed")
    metadata = iter(_read_rows(shared))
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
    aligned_fields = ("asset", "decision_at", "available_at", "end_at", "benchmark", "target", "unit")
    for fold in range(plan["fold_count"]):
        result = {name: [] for name in ("A", "B", "equal", "learned")}
        predictions = []
        receipts = []
        for run, method in zip(runs, methods):
            directory = run / method / f"fold-{fold:05d}"
            receipt = _read_fold(directory, run.name, method, fold)
            predictions.append(_read_rows(directory / "predictions.jsonl"))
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
            if any(a[field] != meta[field] or b[field] != meta[field] for field in aligned_fields):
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


def evaluate_methods(run_dir, *, fixed_weight=0.5, methods=DEFAULT_PAIR, second_run_dir=None):
    """Collect four strategy tables; iter_evaluation_folds also supports bounded-memory consumers."""
    result = {name: [] for name in ("A", "B", "equal", "learned")}
    weights = []
    for fold in iter_evaluation_folds(run_dir, fixed_weight=fixed_weight, methods=methods,
                                      second_run_dir=second_run_dir):
        weights.append(fold["weight"])
        for name, rows in fold["predictions"].items():
            result[name].extend(rows)
    return {"predictions": result, "weights": weights, "fit_count": 0,
            "methods": dict(zip(("A", "B"), methods)), "fixed_weight": fixed_weight}
