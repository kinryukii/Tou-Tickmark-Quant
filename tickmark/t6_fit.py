"""Fit and score the two signed T6 tails on the same development panel."""
from collections import Counter
from functools import partial
from itertools import groupby, islice
import math

from . import methods, storage
from .layout import safe_child


def _row_key(row):
    return methods._utc(row["decision_at"]), row["asset"]


def _check_panel(rows, name, version):
    q = methods.PARAMS[name]["alpha"]
    for row in rows:
        if row["target"] != "T6" or row.get("delivery_id", version) != version:
            raise ValueError("Incompatible T6 target or delivery")
        if not row.get("label_version") or not row.get("feature_version"):
            raise ValueError("T6 requires explicit label and feature versions")
        for value in (row.get("y"), row.get("simple_baseline")):
            if value is not None and (not math.isfinite(value) or
                                      (value > 0 if q < .5 else value < 0)):
                raise ValueError(f"Wrong signed tail for {name}")
        stress = row.get("stress_at_decision")
        if stress is not None and type(stress) is not bool:
            raise ValueError("Stress flag must be known true, known false, or unavailable")


def _model_receipt(directory):
    directory = safe_child(directory)
    receipt = storage.read(safe_child(directory, "receipt.json"))
    spec = receipt["spec"]
    if (storage.digest(spec) != directory.name or spec["target"] != "T6"
            or spec["method"] not in methods.list_methods("T6")
            or storage.file_hash(safe_child(directory, "model.joblib")) != receipt["model_sha256"]
            or receipt["train_rows"] < 2):
        raise ValueError("Invalid T6 final model identity, checksum or training count")
    return receipt


def load_t6_model(directory):
    """Load an immutable final model from a trusted, local project training store."""
    import joblib

    _model_receipt(directory)
    return joblib.load(safe_child(directory, "model.joblib"))


def _final_model(source, name, run, store):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    plan = storage.read(safe_child(run, "manifest.json"))
    spec = {"target": "T6", "method": name, "dataset": plan["dataset"],
            "params": plan["method_params"][name], "sklearn": plan["sklearn"],
            "numpy": plan["numpy"], "implementation": plan["implementation"],
            "final_fit": "all_mature_in_decision_and_sample_id_order_v1"}
    directory = safe_child(store, "final", storage.digest(spec))

    def build(temp):
        features, targets, dates = [], [], set()
        first = last = maturity = None
        for row in source():
            vector = row.get("features")
            if (row.get("y") is None or row.get("missing_reason") or vector is None or not len(vector)
                    or not all(v is not None and math.isfinite(v) for v in vector)):
                continue
            features.append(vector)
            targets.append(row["y"])
            dates.add(methods._utc(row["decision_at"]).date())
            first = first or row["decision_at"]
            last = row["decision_at"]
            arrived = methods._utc(row["label_available_at"])
            maturity = max(maturity, arrived) if maturity else arrived
        if len(targets) < 2:
            raise ValueError("T6 final fit requires at least two mature usable samples")
        model = methods._model(name)
        with threadpool_limits(limits=1):
            model.fit(np.asarray(features), np.asarray(targets))
        weights = temp / "model.joblib"
        joblib.dump(model, weights, compress=3)
        storage.write(temp / "receipt.json", {"spec": spec, "train_rows": len(targets),
                      "train_dates": len(dates), "first_decision_at": first, "last_decision_at": last,
                      "labels_mature_through": maturity.isoformat(),
                      "model_sha256": storage.file_hash(weights)})

    created = storage.publish(directory, build)
    return directory, _model_receipt(directory), created


class _Score:
    def __init__(self, q):
        self.q = q
        self.n = self.exceeded = 0
        self.loss = self.total_excess = 0.0

    def observe(self, y, p):
        error = y - p
        self.loss += self.q * error if error >= 0 else (self.q - 1) * error
        crossed = y < p if self.q < .5 else y > p
        self.exceeded += crossed
        if crossed:
            self.total_excess += abs(error)
        self.n += 1
        return crossed

    def report(self):
        return {"rows": self.n, "pinball": self.loss / self.n if self.n else None,
                "exceedance_rate": self.exceeded / self.n if self.n else None,
                "exceedances": self.exceeded,
                "mean_excess_on_exceedance": self.total_excess / self.exceeded if self.exceeded else None}


def _metrics(q):
    return {key: _Score(q) for key in ("model", "baseline", "paired_model", "paired_baseline",
                                     "stress_paired_model", "stress_paired_baseline")}


def _scores(rows, name, fit, result_store):
    run = safe_child(fit["run_dir"])
    q = methods.PARAMS[name]["alpha"]
    overall = _metrics(q)
    folds = []
    coverage = Counter()
    current = {"model": 0, "baseline": 0}
    longest = current.copy()
    regions = {}
    representative = None
    cursor = iter(rows)
    for fold in range(fit["fold_count"]):
        receipt, path = methods._read_fold(safe_child(run, name, f"fold-{fold:05d}"), run.name, name,
                                           fold, result_store=result_store)
        if receipt["representative_fold"]:
            representative = {k: receipt[k] for k in ("fold", "train_rows", "prediction_count", "fit_seconds",
                                                       "job_before", "job_after", "threads")}
        predictions = methods._read_rows(path)
        local = _metrics(q)
        aligned = zip(islice(cursor, receipt["prediction_count"]), predictions, strict=True)
        for _, day in groupby(aligned, key=lambda item: methods._utc(item[0]["decision_at"]).date()):
            stress_n = 0
            stress_hits = {"model": 0, "baseline": 0}
            for row, prediction in day:
                if (prediction["sample_id"] != row["sample_id"] or prediction["asset"] != row["asset"]
                        or prediction["method"] != name or prediction["fold"] != fold):
                    raise ValueError("T6 OOF row alignment failed")
                y, forecast, baseline = row.get("y"), prediction["prediction"], row.get("simple_baseline")
                coverage["population_rows"] += 1
                coverage["predicted_rows"] += int(forecast is not None)
                coverage["observed_labels"] += int(y is not None)
                coverage["known_stress_flags"] += int(row.get("stress_at_decision") is not None)
                if forecast is not None and (not math.isfinite(forecast) or
                                             (forecast > 0 if q < .5 else forecast < 0)):
                    raise ValueError("Invalid signed T6 prediction")
                where = (str(row.get("market") or "unknown"), str(row.get("sector") or "unknown"))
                if where not in regions:
                    regions[where] = _metrics(q)
                if y is None:
                    continue
                forecasts = {}
                if forecast is not None:
                    forecasts["model"] = forecast
                if baseline is not None:
                    forecasts["baseline"] = baseline
                if len(forecasts) == 2:
                    forecasts.update(paired_model=forecast, paired_baseline=baseline)
                    if row.get("stress_at_decision"):
                        stress_n += 1
                        forecasts.update(stress_paired_model=forecast, stress_paired_baseline=baseline)
                for key, p in forecasts.items():
                    crossed = local[key].observe(y, p)
                    overall[key].observe(y, p)
                    regions[where][key].observe(y, p)
                    if key.startswith("stress_paired_"):
                        stress_hits[key.removeprefix("stress_paired_")] += crossed
            for key, hits in stress_hits.items():
                # Every scored security day belongs to one of the two planned 10% tails.
                current[key] = current[key] + 1 if stress_n and hits * 10 > stress_n else 0
                longest[key] = max(longest[key], current[key])
        folds.append({"fold": fold, "validation_start": receipt["validation_start"],
                      "training_labels_mature_through": receipt["training_labels_mature_through"],
                      "rows": receipt["prediction_count"], "metrics": {k: v.report() for k, v in local.items()}})
    if next(cursor, None) is not None:
        raise ValueError("T6 validation folds omitted panel rows")
    return {"run": run.name, "method": name, "q": q, "coverage": dict(coverage),
            "metrics": {k: v.report() for k, v in overall.items()}, "folds": folds,
            "by_market_sector": [{"market": m, "sector": s, "metrics": {k: v.report() for k, v in metrics.items()}}
                                 for (m, s), metrics in sorted(regions.items())],
            "stress_longest_run_days": longest if overall["stress_paired_model"].n else None,
            "stress_run_definition": "consecutive decision days with paired stress samples and strict tail "
                                     "exceedances on more than 10% of these samples; missing days break the run",
            "representative_fold": representative}


def shared_panels(rows, outputs, *, projector=None):
    """Re-iterate each labelled tail from one canonical panel of shared feature vectors."""
    from .t6_samples import output_rows

    ordered = sorted(rows, key=lambda row: (methods._utc(row["decision_at"]), row["sample_id"]))
    project = projector or output_rows
    return {method: partial(project, ordered, direction) for direction, method in outputs.items()}


def _prepare_sources(rows_by_method, names, version):
    shared = ("asset", "target", "unit", "benchmark", "market", "sector", "features", "decision_at",
              "available_at", "end_at", "features_available_at", "clock", "horizon", "feature_version",
              "missing_reason", "stress_at_decision")
    buffers = {}
    if all(callable(rows_by_method[name]) for name in names):
        sources = rows_by_method
    else:
        # Existing low-level callers can pass unordered, single-use scalar iterators.
        for name in names:
            source = rows_by_method[name]
            buffers[name] = sorted(source() if callable(source) else source, key=_row_key)
        sources = {name: partial(iter, rows) for name, rows in buffers.items()}
    # Exact comparison in lockstep also catches the omitted last row of either tail.
    for left, right in zip(*(sources[name]() for name in names), strict=True):
        if any(left.get(key) != right.get(key) for key in shared) or left["label_version"] == right["label_version"]:
            raise ValueError("T6 tails need two distinct labels on the same decision panel")
        _check_panel((left,), names[0], version)
        _check_panel((right,), names[1], version)
    for rows in buffers.values():
        rows.sort(key=lambda row: (methods._utc(row["decision_at"]), row["sample_id"]))
    return sources


def fit_t6(rows_by_method, model_store, result_store, *, data_version, cutoff, min_train_dates,
           fold_dates, resource_snapshot=None):
    """Register upstream, then fit the signed tails separately and evaluate their OOF predictions."""
    names = methods.list_methods("T6")
    if set(rows_by_method) != set(names) or result_store is None:
        raise ValueError("T6 requires both registered tails and a distinct result store")
    model_store, result_store = methods._two_stores(model_store, result_store)
    sources = _prepare_sources(rows_by_method, names, data_version)
    result = {"fit_count": 0, "incremental_bytes": 0, "directions": {}}
    for name in names:
        source = sources[name]
        fit = methods.run_methods(source(), model_store, result_store=result_store, methods=(name,),
                                  data_version=data_version, cutoff=cutoff, min_train_dates=min_train_dates,
                                  fold_dates=fold_dates, resource_snapshot=resource_snapshot)
        scores = _scores(source(), name, fit, result_store)
        run = safe_child(fit["run_dir"])
        final, receipt, created = _final_model(source, name, run, model_store)
        report = safe_child(result_store, "scores", storage.digest(scores))
        published = storage.publish(report, lambda temp: storage.write(temp / "report.json", scores))
        report_file = safe_child(report, "report.json")
        if storage.read(report_file) != scores:
            raise ValueError("T6 score report integrity failed")
        result["fit_count"] += fit["fit_count"] + int(created)
        result["incremental_bytes"] += fit["incremental_bytes"]
        if created:
            result["incremental_bytes"] += methods._new_bytes(final)
        if published:
            result["incremental_bytes"] += report_file.stat().st_size
        result["directions"][name] = {"run_dir": str(run), "final_model": str(final),
                                      "score_report": str(report_file), "final_train_rows": receipt["train_rows"],
                                      "oof_scored_rows": scores["metrics"]["model"]["rows"],
                                      "paired_scored_rows": scores["metrics"]["paired_model"]["rows"],
                                      "representative_fold": scores["representative_fold"]}
    return result
