"""Develop the two T1 outcomes on the same decision panel, using the shared Ridge engine."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import inspect
import math
import shutil

from . import methods, storage, t1_anchor
from .layout import safe_child


OUTPUTS = ("own_return", "cash_relative")
METHOD = "ridge"
PRIMARY = "object_historical_mean"
PRIMARY_VERSION = "t1-object-mature-mean-v1"


class _FoldMeter:
    def __init__(self, meter, root, limits, required):
        self.meter = meter
        self.root = next(path for path in (root, *root.parents) if path.is_dir())
        self.limits = dict(limits or {})
        self.required = required or bool(self.limits)
        known = {"max_job_peak_commit_bytes", "max_job_io_write_bytes", "min_disk_free_bytes"}
        if self.limits.keys() - known or any(value < 0 for value in self.limits.values()):
            raise ValueError("Invalid T1 resource limits")
        self.start = self.snapshot()

    def snapshot(self):
        sample = dict(self.meter.snapshot())
        free = shutil.disk_usage(self.root).free
        sample["volume_free_bytes"] = free
        if self.required and not {"job_peak_commit_bytes", "io_read_bytes", "io_write_bytes"} <= sample.keys():
            raise RuntimeError("T1 development requires process-tree peak and I/O measurement")
        for cap, field in (("max_job_peak_commit_bytes", "job_peak_commit_bytes"),
                           ("max_job_io_write_bytes", "io_write_bytes")):
            if cap in self.limits and sample[field] > self.limits[cap]:
                raise RuntimeError(f"T1 resource budget exceeded: {cap}={self.limits[cap]}, observed {sample[field]}")
        if free < self.limits.get("min_disk_free_bytes", 1):
            raise RuntimeError(f"T1 volume free space below its resource floor: {free}")
        return sample


def _representative(run, result_store, fitted, *, method=METHOD):
    fold = fitted["representative_folds"].get(method)
    if fold is None:
        raise ValueError(f"{method} has no forward fold with enough mature training observations")
    folder = safe_child(run, method, f"fold-{fold:05d}")
    receipt, predictions = methods._read_fold(folder, run.name, method, fold, result_store=result_store)
    before, after = receipt["job_before"], receipt["job_after"]
    return {"fold": fold, "receipt": str(folder / "receipt.json"), "train_rows": receipt["train_rows"],
            "prediction_count": receipt["prediction_count"], "threads": receipt["threads"],
            "job_peak_commit_bytes": after.get("job_peak_commit_bytes"),
            "processes": after.get("processes"), "seconds": after["elapsed_s"] - before["elapsed_s"],
            "io_read_bytes": after.get("io_read_bytes", 0) - before.get("io_read_bytes", 0),
            "io_write_bytes": after.get("io_write_bytes", 0) - before.get("io_write_bytes", 0),
            "fold_payload_bytes": methods._new_bytes(folder) + predictions.stat().st_size}


def _summary(pairs):
    count = len(pairs)
    if not count:
        return {"rows": 0, "mae": None, "rmse": None, "mean_error": None,
                "direction_accuracy": None, "direction": {}, "lower_tail": None, "upper_tail": None}
    import numpy as np
    actual, forecast = np.asarray(pairs, dtype=float).T
    errors = forecast - actual
    signs, realized = np.sign(forecast), np.sign(actual)
    direction = {}
    for label, sign in (("positive", 1), ("zero", 0), ("negative", -1)):
        direction[label] = {"calls": int(np.sum(signs == sign)), "actual": int(np.sum(realized == sign)),
                            "correct": int(np.sum((signs == sign) & (realized == sign)))}
    values = {"rows": count, "mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors**2))),
              "mean_error": float(np.mean(errors)), "direction_accuracy": float(np.mean(signs == realized)),
              "direction": direction, "lower_tail": None, "upper_tail": None}
    low, high = np.quantile(forecast, [.1, .9])
    if low < high:
        for name, chosen in (("lower_tail", forecast <= low), ("upper_tail", forecast >= high)):
            values[name] = {"n": int(np.sum(chosen)), "predicted": float(np.mean(forecast[chosen])),
                            "observed": float(np.mean(actual[chosen])), "bias": float(np.mean(errors[chosen]))}
    return values


def _scores(metadata, predictions, adjusted=None):
    paired_daily = defaultdict(list)
    adjusted_counts = Counter()
    by_asset, by_year = defaultdict(list), defaultdict(list)
    eligible = []
    primary = []
    primary_by_asset = defaultdict(list)
    primary_by_year = defaultdict(list)
    counts = Counter()
    asset_counts = Counter()
    year_counts = Counter()
    pairs = zip(t1_anchor.object_means(metadata), predictions, strict=True)
    rows = ((pair, prediction, None) for pair, prediction in pairs)
    if adjusted is not None:
        rows = ((pair, prediction, candidate) for (pair, prediction), candidate in zip(pairs, adjusted, strict=True))
    for (row, anchor), prediction, candidate in rows:
        if row["sample_id"] != prediction["sample_id"] or row["decision_at"] != prediction["decision_at"]:
            raise ValueError("T1 evaluation prediction and sample are misaligned")
        asset = row["asset"]
        clock = datetime.fromisoformat(row["decision_at"])
        year = str(clock.year)
        asset_counts[asset] += 1
        year_counts[year] += 1
        target = row["y"]
        ridge = prediction["prediction"]
        trend = row.get("simple_baseline")
        if trend is not None and not math.isfinite(float(trend)):
            raise ValueError("Non-finite T1 trend baseline")
        counts["panel_rows"] += 1
        counts["labelled_rows"] += int(target is not None)
        counts["ridge_predictions"] += int(ridge is not None)
        counts["ridge_label_pairs"] += int(ridge is not None and target is not None)
        counts["historical_mean_predictions"] += int(anchor is not None)
        if target is not None and anchor is not None:
            point = target, anchor
            primary.append(point)
            primary_by_asset[asset].append(point)
            primary_by_year[year].append(point)
        if candidate is not None:
            if (candidate["sample_id"], candidate["decision_at"]) != (row["sample_id"], row["decision_at"]):
                raise ValueError("T1 adjusted forecast and sample are misaligned")
            value = candidate["prediction"]
            adjusted_counts["forecasts"] += int(value is not None)
            adjusted_counts["applied_corrections"] += int(candidate["correction_applied"])
            adjusted_counts["available_proposals"] += int(candidate["proposed_correction"] is not None)
            if target is not None and value is not None:
                paired_daily[clock.date()].append(abs(target - anchor) - abs(target - value))
                adjusted_counts["scored_forecasts"] += 1
                adjusted_counts["scored_applied_corrections"] += int(candidate["correction_applied"])
        common = (target, ridge, anchor, trend)
        if candidate is not None:
            common += (candidate["prediction"],)
        if None not in common:
            point = common
            eligible.append(point)
            by_asset[asset].append(point)
            by_year[year].append(point)

    names = (METHOD, PRIMARY, "simple_trend")
    if adjusted is not None:
        names += (t1_anchor.METHOD,)

    def compare(points, size):
        return {"panel_rows": size, "common_rows": len(points), "methods": {
            method: _summary([(row[0], row[index]) for row in points])
            for index, method in enumerate(names, 1)}}

    report = {"coverage": dict(counts), "overall": compare(eligible, counts["panel_rows"]),
              "by_asset": {a: compare(by_asset[a], count) for a, count in sorted(asset_counts.items())},
              "by_calendar_year": {y: compare(by_year[y], count) for y, count in sorted(year_counts.items())},
              "primary_forecast": {
                  "method": PRIMARY, "coverage": "all scored object decisions with earlier mature labels",
                  "overall": _summary(primary),
                  "by_asset": {name: _summary(primary_by_asset[name]) for name in sorted(asset_counts)},
                  "by_calendar_year": {year: _summary(primary_by_year[year]) for year in sorted(year_counts)},
              },
              "comparison": "all forecasts and observed label on the same object-decision rows",
              "tail_definition": "empirical forecast deciles including ties; undefined when cutoffs coincide",
              "mean_definition": "object-specific observed labels strictly mature before each decision",
              "account_evaluation": "not evaluated by the prediction fit"}
    if adjusted is not None:
        from statistics import mean

        # Forecasts that fall back to the mean remain in the primary paired comparison.
        adjusted_counts["paired_dates"] = len(paired_daily)
        report["mean_adjustment"] = {
            "design": t1_anchor.DESIGN,
            "coverage": dict(adjusted_counts),
            "daily_equal_weight_mae_gain_vs_mean": mean(map(mean, paired_daily.values())) if paired_daily else None,
        }
    return report


def _primary_binding(project, scope, plan, label_version, cutoff):
    source = {
        "schema": 1, "target": "T1", "method": PRIMARY, "feature_version": PRIMARY_VERSION,
        "dataset_id": plan["dataset"], "label_version": label_version, "cutoff": cutoff,
        "min_train_dates": plan["min_train_dates"], "fold_dates": plan["fold_dates"],
        "implementation": storage.digest([inspect.getsource(t1_anchor.object_means),
                                           inspect.getsource(_mean_forecasts)]),
    }
    folder = project.path("training", scope, "t1", "primary-forecasts", storage.digest(source))
    created = storage.publish(folder, lambda directory: storage.write(directory / "manifest.json", source))
    if storage.read(safe_child(folder, "manifest.json")) != source:
        raise ValueError("T1 historical mean forecast binding integrity failed")
    return {**source, "id": folder.name}, methods._new_bytes(folder) if created else 0


def _mean_forecasts(metadata, binding):
    last = None
    date_index = -1
    first_fold = binding["min_train_dates"]
    for row, anchor in t1_anchor.object_means(methods._read_rows(metadata)):
        day = row["decision_at"][:10]
        if last != day:
            last = day
            date_index += 1
        fold = 0 if date_index < first_fold else 1 + (date_index - first_fold) // binding["fold_dates"]
        yield {**{k: v for k, v in row.items() if k not in
                  ("y", "label_missing_reason", "label_available_at", "simple_baseline")},
               "method": PRIMARY, "method_version": binding["implementation"],
               "feature_version": binding["feature_version"], "features_available_at": row["decision_at"],
               "prediction": anchor, "fold": fold,
               "missing_reason": "no_mature_object_history" if anchor is None else ""}


def _fold_forecasts(run, fold_count, result_store):
    for fold in range(fold_count):
        directory = safe_child(run, METHOD, f"fold-{fold:05d}")
        _, blob = methods._read_fold(directory, run.name, METHOD, fold, result_store=result_store)
        yield from methods._read_rows(blob)


def _adjusted_forecasts(metadata, training, results, correction):
    run = safe_child(training, "runs", correction["run_id"])
    plan = storage.read(safe_child(run, "manifest.json"))
    if (storage.digest(plan) != run.name or plan["dataset"] != correction["dataset_id"]
            or plan["fold_count"] != correction["fold_count"]):
        raise ValueError("Inconsistent T1 residual forecast identity")
    if correction["implementation"] != storage.file_hash(t1_anchor.__file__):
        raise ValueError("T1 residual forecast rule version has changed")
    for dataset, source in ((metadata.parent, correction["source_dataset_id"]),
                            (safe_child(results, "datasets", plan["dataset"]), plan["dataset"])):
        dataset_manifest = storage.read(safe_child(dataset, "manifest.json"))
        expected_hash = dataset_manifest.pop("sha256")
        if storage.digest(dataset_manifest) != source:
            raise ValueError("T1 mean adjustment dataset identity mismatch")
        if dataset == metadata.parent and storage.file_hash(metadata) != expected_hash:
            raise ValueError("T1 historical mean source integrity failed")
        if dataset != metadata.parent and dataset_manifest["upstream"] != [correction["source_dataset_id"]]:
            raise ValueError("T1 residual dataset does not derive from the historical mean source")
    raw = _fold_forecasts(run, plan["fold_count"], results)
    yield from t1_anchor.adjusted_forecasts(methods._read_rows(metadata), raw, correction["implementation"])


def _report(layout, scope, run, plan, result_store, metadata, output, correction=None):
    key = {"schema": 1, "target": "T1", "output": output, "run": run.name,
           "evaluation_implementation": storage.digest([inspect.getsource(_scores), inspect.getsource(_summary),
                                                         inspect.getsource(t1_anchor.object_means)])}
    if correction is not None:
        key["residual_run"] = correction["run_id"]
        key["residual_implementation"] = correction["implementation"]
    folder = layout.path("analysis", scope, "t1", storage.digest(key))

    def write(directory):
        adjusted = None if correction is None else _adjusted_forecasts(metadata, run.parent.parent,
                                                                        result_store, correction)
        report = _scores(methods._read_rows(metadata), _fold_forecasts(run, plan["fold_count"], result_store), adjusted)
        storage.write(directory / "scores.json", report)
        storage.write(directory / "manifest.json", {"identity": key, "sha256": storage.file_hash(directory / "scores.json")})

    created = storage.publish(folder, write)
    report = safe_child(folder, "scores.json")
    if storage.read(safe_child(folder, "manifest.json")) != {"identity": key, "sha256": storage.file_hash(report)}:
        raise ValueError("T1 score report integrity failed")
    return report, methods._new_bytes(folder) if created else 0


def _final(layout, scope, output, plan, metadata, features, cutoff, meter, *, target="T1", method=METHOD):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    key = {"schema": 2, "dataset": plan["dataset"], "target": target, "output": output, "method": method,
           "params": plan["method_params"][method], "implementation": plan["implementation"],
           "sklearn": plan["sklearn"], "numpy": plan["numpy"], "cutoff": str(cutoff),
           "training": "all_feature_and_label_eligible_rows_ordered_by_decision_and_sample_id"}
    folder = layout.path("training", scope, target.lower(), "final", storage.digest(key))
    def write(directory):
        x, y, ids = [], [], []
        through = {"decision_at": "", "features_available_at": "", "label_available_at": ""}
        for row in methods._read_rows(metadata):
            if row["y"] is not None and not row["missing_reason"]:
                x.append(features[row["sample_id"]])
                y.append(row["y"])
                ids.append(row["sample_id"])
                for clock in through:
                    through[clock] = max(through[clock], row[clock])
        if len(y) < 2:
            raise ValueError(f"Too few {target} samples for the final model")
        probes = [ids[0], ids[len(ids) // 2], ids[-1]]
        meter.snapshot()
        with threadpool_limits(limits=1):
            model = methods._model(method).fit(np.asarray(x, dtype=float), np.asarray(y))
            expected = model.predict(np.asarray([features[k] for k in probes])).tolist()
        path = directory / "model.joblib"
        joblib.dump(model, path, compress=3)
        meter.snapshot()
        evidence = {"key": key, "train_rows": len(y), "through": through, "model_sha256": storage.file_hash(path),
                    "probe_samples": probes, "probe_predictions": expected}
        storage.write(directory / "receipt.json", {**evidence, "receipt_sha256": storage.digest(evidence)})

    created = storage.publish(folder, write)
    receipt = storage.read(safe_child(folder, "receipt.json"))
    recorded = receipt.pop("receipt_sha256")
    if recorded != storage.digest(receipt):
        raise ValueError(f"{target} final receipt integrity failed")
    probes = np.asarray([features[k] for k in receipt["probe_samples"]], dtype=float)
    model_path = safe_child(folder, "model.joblib")
    if receipt["key"] != key or receipt["model_sha256"] != storage.file_hash(model_path):
        raise ValueError(f"{target} final model integrity failed")
    with threadpool_limits(limits=1):
        actual = joblib.load(model_path).predict(probes)
    if not np.allclose(actual, receipt["probe_predictions"], rtol=1e-12, atol=1e-15):
        raise ValueError(f"{target} reloaded model failed its prediction check")
    return {"model_path": str(model_path), "model_sha256": receipt["model_sha256"], "receipt_sha256": recorded, "train_rows": receipt["train_rows"],
            "through": receipt["through"], "fit_count": int(created), "reload_verified": True,
            "incremental_bytes": methods._new_bytes(folder) if created else 0}


def _fit_adjustment(layout, scope, training, results, plan, metadata, features, output, cutoff, observer):
    fitted = methods.run_methods(t1_anchor.residual_rows(methods._read_rows(metadata), features), training,
                                 result_store=results, data_version=plan["dataset"], upstream=(plan["dataset"],),
                                 cutoff=cutoff, min_train_dates=plan["min_train_dates"], fold_dates=plan["fold_dates"],
                                 methods=(METHOD,), resource_snapshot=observer.snapshot)
    run = Path(fitted["run_dir"])
    residual_plan = storage.read(safe_child(run, "manifest.json"))
    residual_meta = safe_child(results, "datasets", residual_plan["dataset"], "evaluation_inputs.jsonl")
    final = _final(layout, scope, output + "_mean_residual", residual_plan, residual_meta, features, cutoff, observer)
    return {"method": t1_anchor.METHOD, "run_id": run.name, "dataset_id": residual_plan["dataset"],
            "source_dataset_id": plan["dataset"], "fold_count": fitted["fold_count"],
            "implementation": storage.file_hash(t1_anchor.__file__), "residual_final": final,
            "fit_count": fitted["fit_count"] + final["fit_count"],
            "incremental_bytes": fitted["incremental_bytes"] + final["incremental_bytes"]}


def fit(layout, scope, *, rows, data_version, cutoff, min_train_dates, fold_dates, meter, resource_limits=None,
        mean_anchored=False):
    """Persist walk-forward projections, their diagnostics and the final admitted-sample fits."""
    from .t1_samples import CASH_BASIS, output_rows

    rows = rows if isinstance(rows, (tuple, list)) else list(rows)
    training = layout.path("training", scope, "t1", "models")
    results = layout.path("results", scope, "t1", "models")
    observer = _FoldMeter(meter, training, resource_limits, scope == "development")
    outputs = {}
    added = fits = 0
    shared_with_cash = all(row.get("cash_basis") == CASH_BASIS and row["own_return"] == row["cash_relative"]
                           for row in rows)
    for output in OUTPUTS:
        if output == "cash_relative" and shared_with_cash:
            source = outputs["own_return"]
            contract = next(output_rows(rows, output))
            alias = {"schema": 1, "output": output, "benchmark": contract["benchmark"],
                     "label_version": contract["label_version"], "source_output": "own_return",
                     "source_run": source["run_id"], "source_dataset": source["dataset_id"],
                     "source_model": source["final"]["model_sha256"], "source_report": Path(source["report_path"]).parent.name,
                     "same_training_and_scoring_values_verified": len(rows),
                     "reason": "same features, clocks and simple trend; verified equal labels under zero USD cash return"}
            folder = layout.path("training", scope, "t1", "output-bindings", storage.digest(alias))
            created = storage.publish(folder, lambda directory: storage.write(directory / "binding.json", alias))
            if storage.read(safe_child(folder, "binding.json")) != alias:
                raise ValueError("T1 output binding integrity failed")
            added += methods._new_bytes(folder) if created else 0
            outputs[output] = {**source, "output": output, "benchmark": alias["benchmark"],
                               "label_version": alias["label_version"], "source_output": "own_return",
                               "binding_path": str(folder / "binding.json"), "binding_id": folder.name, "oof_new_fits": 0,
                               "reused_folds": source["fold_count"], "final": {**source["final"], "fit_count": 0,
                                                                             "incremental_bytes": 0}}
            if mean_anchored:
                adjustment = source["mean_adjustment"]
                outputs[output]["mean_adjustment"] = {
                    **adjustment, "fit_count": 0, "incremental_bytes": 0,
                    "residual_final": {**adjustment["residual_final"], "fit_count": 0, "incremental_bytes": 0},
                }
            continue
        features = {}

        def projected():
            for row in output_rows(rows, output):
                if row["target"] != "T1":
                    raise ValueError("T1 fit received a different target")
                features[row["sample_id"]] = row.get("features")
                yield row

        fitted = methods.run_methods(projected(), training, result_store=results, data_version=data_version,
                                     cutoff=cutoff, min_train_dates=min_train_dates, fold_dates=fold_dates,
                                     methods=(METHOD,), resource_snapshot=observer.snapshot)
        run = Path(fitted["run_dir"])
        plan = storage.read(safe_child(run, "manifest.json"))
        metadata = safe_child(results, "datasets", plan["dataset"], "evaluation_inputs.jsonl")
        representative = _representative(run, results, fitted)
        final = _final(layout, scope, output, plan, metadata, features, cutoff, observer)
        correction = None
        if mean_anchored:
            correction = _fit_adjustment(layout, scope, training, results, plan, metadata, features, output, cutoff,
                                         observer)
            added += correction["incremental_bytes"]
            fits += correction["fit_count"]
        report, size = _report(layout, scope, run, plan, results, metadata, output, correction)
        report_summary = storage.read(report)
        added += fitted["incremental_bytes"] + final["incremental_bytes"] + size
        fits += fitted["fit_count"] + final["fit_count"]
        contract = next(output_rows(rows, output))
        primary, bytes_written = _primary_binding(layout, scope, plan, contract["label_version"], cutoff)
        added += bytes_written
        outputs[output] = {"output": output, "source_output": output, "benchmark": contract["benchmark"],
                           "label_version": contract["label_version"], "run_id": run.name, "run_dir": str(run), "result_store": str(results),
                           "dataset_id": plan["dataset"], "fold_count": fitted["fold_count"],
                           "oof_scored_rows": report_summary["overall"]["common_rows"], "report_path": str(report),
                           "oof_new_fits": fitted["fit_count"], "reused_folds": fitted["reused_folds"],
                           "representative": representative, "final": final, "primary_forecast": primary,
                           "primary_scored_rows": report_summary["primary_forecast"]["overall"]["rows"]}
        if correction is not None:
            outputs[output]["mean_adjustment"] = correction
    return {"scope": scope, "data_version": data_version, "outputs": outputs,
            "fit_count": fits, "incremental_bytes": added, "resources": observer.snapshot()}

def iter_oof(layout, scope, reference, *, mean_anchored=False, method=None):
    """Read the registered primary forecast, or an explicitly requested comparator."""
    primary = reference.get("primary_forecast")
    if method is None:
        method = t1_anchor.METHOD if mean_anchored else PRIMARY if primary else METHOD
    if method not in (METHOD, PRIMARY, t1_anchor.METHOD):
        raise ValueError("Unknown T1 forecast method")
    run = layout.path("training", scope, "t1", "models", "runs", reference["run_id"])
    store = layout.path("results", scope, "t1", "models")
    plan = storage.read(safe_child(run, "manifest.json"))
    if storage.digest(plan) != run.name or plan["dataset"] != reference["dataset_id"]:
        raise ValueError("Inconsistent T1 forecast identity")
    alias = reference["output"] != reference["source_output"]
    if alias:
        directory = layout.path("training", scope, "t1", "output-bindings", reference["binding_id"])
        binding = storage.read(safe_child(directory, "binding.json"))
        if (storage.digest(binding) != directory.name or binding["source_run"] != run.name
                or binding["source_dataset"] != plan["dataset"] or any(binding[key] != reference[key]
                for key in ("output", "source_output", "label_version", "benchmark"))):
            raise ValueError("Inconsistent T1 output binding")
    elif reference["output"] not in OUTPUTS:
        raise ValueError("Unknown T1 forecast output")
    if method == PRIMARY:
        if primary is None:
            raise ValueError("T1 historical mean has no registered forecast binding")
        directory = layout.path("training", scope, "t1", "primary-forecasts", primary["id"])
        key = storage.read(safe_child(directory, "manifest.json"))
        current = storage.digest([inspect.getsource(t1_anchor.object_means), inspect.getsource(_mean_forecasts)])
        if (storage.digest(key) != directory.name or {**key, "id": directory.name} != primary
                or key["dataset_id"] != plan["dataset"] or key["implementation"] != current):
            raise ValueError("Inconsistent T1 historical mean forecast binding")
        folder = safe_child(store, "datasets", plan["dataset"])
        dataset = storage.read(safe_child(folder, "manifest.json"))
        expected = dataset.pop("sha256")
        metadata = safe_child(folder, "evaluation_inputs.jsonl")
        if (storage.digest(dataset) != plan["dataset"] or dataset["label_version"] != key["label_version"]
                or methods._utc(dataset["cutoff"]) != methods._utc(key["cutoff"], cutoff=True)
                or storage.file_hash(metadata) != expected):
            raise ValueError("T1 historical mean input integrity failed")
        rows = _mean_forecasts(metadata, key)
    elif method == t1_anchor.METHOD:
        correction = reference["mean_adjustment"]
        if correction["source_dataset_id"] != plan["dataset"]:
            raise ValueError("T1 mean adjustment refers to a different source dataset")
        metadata = safe_child(store, "datasets", plan["dataset"], "evaluation_inputs.jsonl")
        rows = _adjusted_forecasts(metadata, run.parent.parent, store, correction)
    else:
        rows = _fold_forecasts(run, plan["fold_count"], store)
    for row in rows:
        if not alias and (row["benchmark"] != reference["benchmark"]
                          or row["label_version"] != reference["label_version"]
                          or reference["output"] not in row["label_version"]):
            raise ValueError("Inconsistent native T1 forecast output")
        yield {**row, "output": reference["output"], "benchmark": reference["benchmark"],
               "label_version": reference["label_version"]}

