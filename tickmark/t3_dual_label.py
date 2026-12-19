"""Fit and evaluate the registered T3 dual-target Elastic Net experiment."""

import argparse
from collections import Counter
from importlib.metadata import version
from itertools import groupby, islice
import json
from math import isfinite
from pathlib import Path
import shutil
from time import perf_counter

import joblib

from . import data, methods, pipeline, storage, study, t3_history, t3_rff
from . import t3_dual_label_evaluation as evaluation
from . import t3_dual_label_fit as fitting
from . import t3_dual_label_inputs as inputs
from .layout import safe_child
from .resources import JobMeter
from .t3_nomination import TRADE_RANK
from .t3_rff_evaluation import ROUND_TRIP_BPS


FOLDER = "dual-label-elastic-net"
BASELINE_ID = "dc5e7b0b15e4b527f29da89e2cdadd8fc7b7c0888feb80b519fc8e969ca42b63"
MIB = 1024 ** 2
NAMES = ("ordinary", "risk")
ATTACH = ("sample_id", "rank", "own_return", "risk_y", "risk_label_available_at",
          "risk_label_missing_reason", "relative_beta")
ALIGN = ("sample_id", "asset", "benchmark", "decision_at", "available_at", "end_at", "y",
         "label_available_at", "feature_version", "label_version")

PROTOCOL = {
    "target": "T3", "design": "t3-paired-dual-label-elastic-net-v1",
    "linked_design_turn": "01a254f3-3e61-7fb2-a07c-1ea4daa3a147",
    "scope": "previously_exposed_development_historical_completed_bar_proxy",
    "models": {"family": "elastic_net", "params": methods.PARAMS["elastic_net"],
               "preprocessor": "fold-local StandardScaler", "sample_weight": "uniform"},
    "features": data.FEATURES,
    "training": "all ranks and all complete eligible rows with both labels mature strictly before fit origin",
    "validation": "frozen baseline decision windows, purge at fold start, ordinary realized outcome only",
    "ordinary_label": t3_rff.LABEL,
    "risk_label": "ordinary minus relative 120-session OLS beta times SPY same five-session gross return",
    "beta": "intercept OLS on stock-minus-peer versus SPY adjacent simple total-return rates, 120 sessions",
    "portfolio": {
        "cohort": f"as-of published 13F ranks 1–{TRADE_RANK}",
        "base": "unchanged A/B equal score", "blends": "2/3 base rank percentile + 1/3 new peer rank percentile",
        "quota": "one selected stock per frozen eligible peer group, equal-weight sleeves",
        "score_support": "before labels, same score support or both challenger sleeves fall back to baseline",
        "ties": "ascending permanent asset identity",
        "costs_bps": ROUND_TRIP_BPS,
        "risk_minus_ordinary": "difference of the two incremental net returns versus the shared baseline",
        "endpoints": ["risk_minus_ordinary", "risk_minus_baseline"],
        "primary_cost": "high", "block_days": 20, "proposed_retention": "both paired 95% lower bounds strictly positive",
    },
    "evidence_limits": "historical adjusted market bars with completed-bar proxy; no account fill or tax evidence",
}


def _implementation():
    modules = (inputs, fitting, evaluation, t3_history, data, methods)
    paths = [Path(__file__), *(Path(module.__file__) for module in modules)]
    return {path.name: storage.file_hash(path) for path in paths}


def _admission(layout, cutoff, baseline_id):
    delivery, resolved, baseline, base_results, plan, dataset = t3_rff._sources(layout, baseline_id, cutoff)
    if (plan["method_params"]["elastic_net"] != methods.PARAMS["elastic_net"]
            or methods._utc(dataset["cutoff"]) != methods._utc(resolved, cutoff=True)):
        raise ValueError("Frozen A/B baseline hyperparameters or cutoff differ from the paired protocol")
    inventory = inputs.inventory(layout, resolved, delivery)
    return delivery, resolved, baseline, base_results, plan, dataset, inventory


def _pack(rows, dataset, cutoff):
    extra = []

    def standard_samples():
        for row in rows:
            extra.append(tuple(row.get(key) for key in ATTACH))
            yield row

    upper = methods._utc(cutoff, cutoff=True)
    indexed, digest = methods._rows_and_manifest(standard_samples(), upper)
    if len(indexed) != dataset["rows"] or digest != dataset["content_hash"]:
        raise ValueError("Rebuilt ordinary feature and target panel does not match the frozen A/B dataset")
    samples = []
    for (_, _, row, features), additional in zip(indexed, extra, strict=True):
        if row["sample_id"] != additional[0]:
            raise ValueError("Paired target and ordinary sample clocks are misaligned")
        row.update(zip(ATTACH, additional, strict=True))
        row["features"] = features
        samples.append(row)
    return samples


def _hash_records(rows):
    import hashlib

    digest = hashlib.sha256()
    for row in rows:
        digest.update(storage.encode(row) + b"\n")
    return digest.hexdigest()


def _checked_fold(train, results, expected):
    receipt = storage.read(safe_child(train, "receipt.json"))
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Published paired fold differs from the current inputs")
    predictions = safe_child(results, "scores.jsonl")
    if storage.file_hash(predictions) != receipt["predictions_sha256"]:
        raise ValueError("Published paired predictions failed checksum")
    model = safe_child(train, "models.joblib")
    if receipt["paired_model_sha256"] is not None:
        if storage.file_hash(model) != receipt["paired_model_sha256"]:
            raise ValueError("Published paired estimators failed checksum")
    elif model.exists():
        raise ValueError("A warm-up fold unexpectedly has models")
    return storage.read_lines(predictions), receipt


def _predict_rows(samples, scores, fold, fit_ready):
    for row, (ordinary, risk) in zip(samples, scores, strict=True):
        ordinary, risk = float(ordinary), float(risk)
        if isfinite(ordinary) != isfinite(risk):
            raise ValueError("The paired arms must have identical prediction support")
        ready = isfinite(ordinary)
        yield {
            **{key: row[key] for key in ("sample_id", "asset", "benchmark", "decision_at", "available_at",
                                       "end_at", "feature_version", "unit", "rank")},
            "label_versions": {"ordinary": t3_rff.LABEL, "risk": inputs.RISK_LABEL},
            "fold": fold, "ordinary": ordinary if ready else None, "risk": risk if ready else None,
            "missing_reason": None if ready else row["missing_reason"] or (
                "insufficient_mature_paired_training" if not fit_ready else "unavailable_scoring_features"),
        }


def _published_fold(panel, validation, expected, train, results, min_dates, meter):
    if train.is_dir():
        records, receipt = _checked_fold(train, results, expected)
        return records, receipt, True
    start = perf_counter()
    models = panel.fit_at(expected["validation_start"], min_dates=min_dates) if expected["can_fit"] else {}
    fitted = perf_counter() - start
    if set(models) != (set(NAMES) if expected["can_fit"] else set()):
        raise ValueError("Fit readiness disagrees between paired arms or fold receipt")
    predictions = panel.predict(models, validation)
    records = list(_predict_rows(validation, predictions, expected["fold"], bool(models)))
    digest = _hash_records(records)
    storage.publish(results, lambda staging: storage.write_lines(staging / "scores.jsonl", records))
    if storage.file_hash(safe_child(results, "scores.jsonl")) != digest:
        raise ValueError("Previously published results disagree with recomputed predictions")

    def write_model(staging):
        model_hash = None
        if models:
            target = staging / "models.joblib"
            joblib.dump(models, target, compress=3)
            model_hash = storage.file_hash(target)
        storage.write(staging / "receipt.json", {
            **expected, "predictions_sha256": digest, "paired_model_sha256": model_hash,
            "fit_seconds": fitted, "resources": meter.snapshot(),
        })

    storage.publish(train, write_model)
    persisted, receipt = _checked_fold(train, results, expected)
    return persisted, receipt, False


def _evaluation_dates(validation, incumbent, scores, fold):
    aligned = zip(validation, incumbent, scores, strict=True)
    for day, rows in groupby(aligned, key=lambda triple: triple[0]["decision_at"]):
        candidates = []
        for sample, base, pair in rows:
            if (any(sample[key] != base[key] for key in ALIGN) or sample["sample_id"] != pair["sample_id"]
                    or base["fold"] != fold or pair["fold"] != fold):
                raise ValueError("Paired predictions differ from the frozen A/B comparison cross-section")
            candidates.append((sample["asset"], sample["rank"], sample["benchmark"], base["prediction"],
                               pair["ordinary"], pair["risk"], sample["own_return"], sample["y"]))
        yield day, fold, tuple(candidates)


def _terminal(panel, cutoff, min_dates, train, identity):
    origin = methods._utc(cutoff, cutoff=True).isoformat()
    info = panel.fit_info(origin, min_dates=min_dates)
    if not info["can_fit"]:
        raise ValueError("No terminal model qualifies on the complete paired development dataset")
    expected = dict(run_id=identity, origin=origin, **info)

    def write_final(staging):
        models = panel.fit_at(origin, min_dates=min_dates)
        if set(models) != set(NAMES):
            raise ValueError("Both terminal heads must be published together")
        path = staging / "models.joblib"
        joblib.dump(models, path, compress=3)
        storage.write(staging / "receipt.json", dict(expected, paired_model_sha256=storage.file_hash(path)))

    storage.publish(train, write_final)
    receipt = storage.read(safe_child(train, "receipt.json"))
    if (any(receipt.get(key) != value for key, value in expected.items())
            or storage.file_hash(safe_child(train, "models.joblib")) != receipt["paired_model_sha256"]):
        raise ValueError("Terminal paired model receipt failed validation")
    return receipt


def _bench_path(layout, identity):
    return layout.path("training", "engineering", "t3", FOLDER, t3_rff._identity(identity), "benchmark.json")


def _read_benchmark(layout, identity):
    result = storage.read(_bench_path(layout, identity))
    if (storage.digest(result) != identity or result["fitter_sha256"] != storage.file_hash(fitting.__file__)
            or result["methods_sha256"] != storage.file_hash(methods.__file__)
            or len(result["rounds"]) != 6 or result["selected_stage"] not in range(6)):
        raise ValueError("The required five-round engineering benchmark is missing or incompatible")
    return result


def publish_benchmark(layout):
    report = fitting.benchmark()
    report.update(fitter_sha256=storage.file_hash(fitting.__file__), methods_sha256=storage.file_hash(methods.__file__))
    identity = storage.digest(report)
    path = _bench_path(layout, identity)
    if not path.is_file():
        storage.atomic_write(path, report)
    return {"benchmark": identity, "path": str(path), "selected_stage": report["selected_stage"]}


def _resource_check(layout, rows, meter, representative):
    snap = meter.snapshot()
    current = snap.get("process_working_set_bytes")
    available = snap.get("system_available_physical_bytes")
    benchmark_peak = representative.get("process_peak_working_set_bytes")
    if current is None or available is None or benchmark_peak is None:
        raise RuntimeError("Physical-memory accounting is unavailable for the paired fit")
    # The representative run measures the resident fitter. Budget source projections,
    # the reconstructed row panel and a system reserve separately from virtual commit.
    peak = max(current, benchmark_peak) + rows * 1800 + 256 * MIB
    minimum = peak - current + 256 * MIB
    if available < minimum:
        raise RuntimeError(f"Insufficient available RAM ({available} bytes, need estimated {minimum} bytes)")
    for where in (layout.training, layout.results, layout.analysis):
        if shutil.disk_usage(where).free < max(256 * MIB, rows * 1000):
            raise RuntimeError(f"Insufficient space in configured output domain {where}")
    return dict(estimated_peak_working_set_bytes=peak, required_available_physical_bytes=minimum,
                available_physical_bytes=available)


def _progress(status, **kwargs):
    print(json.dumps(dict(status=status, **kwargs), ensure_ascii=True), flush=True)


def run(layout, baseline_id, benchmark_id):
    bench = _read_benchmark(layout, benchmark_id)
    upper = min(pipeline.CUTOFF, data.HARD_STOP)
    delivery, cutoff, baseline, base_results, plan, dataset, inventory = _admission(layout, upper, baseline_id)
    stage = bench["selected_stage"]
    meter = JobMeter()
    preflight = _resource_check(layout, dataset["rows"], meter, bench["rounds"][stage]["resources"])
    spec = dict(protocol=PROTOCOL, cutoff=cutoff, baseline_id=baseline_id, delivery_id=delivery,
                dataset=plan["dataset"], market_inventory=inventory, optimization_stage=stage, benchmark=benchmark_id,
                earliest_fit_dates=plan["min_train_dates"], fold_dates=plan["fold_dates"],
                implementation=_implementation(),
                dependencies={name: version(name) for name in ("numpy", "pyarrow", "scikit-learn", "joblib")})
    identity = storage.digest(spec)
    scope = layout.scope("training", "development")
    train = layout.path("training", "development", "t3", FOLDER, identity)
    results = layout.path("results", "development", "t3", FOLDER, identity)
    report = layout.path("analysis", "development", "t3", FOLDER, identity, "summary.json")
    for suffix in ("", "-wal", "-shm", "-journal"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    with study.track(scope, "fit", spec) as trial:
        _progress("registered", run_id=identity, attempt=trial.attempt, trial=trial.key,
                  cutoff=cutoff, folds=plan["fold_count"], stage=stage, **preflight)
        if report.is_file():
            saved = storage.read(report)
            if storage.digest(saved["spec"]) != identity:
                raise ValueError("Published dual-target report identity differs")
            for artifact in saved["artifacts"]:
                if storage.file_hash(Path(artifact["path"])) != artifact["sha256"]:
                    raise ValueError("Published dual-target output no longer matches its hash")
            trial.result = dict(run_id=identity, report=str(report), reused=True,
                                final_fit_rows=saved["final_fit"]["train_rows"])
            return trial.result

        loaded, stream, source_counts = inputs.load(layout, cutoff, delivery, expected_inventory=inventory)
        samples = _pack(stream, dataset, cutoff)
        del loaded, stream
        panel = fitting.PairedPanel(samples, cutoff, stage)
        min_dates = plan["min_train_dates"]
        _progress("inputs_verified", rows=len(samples), cutoff=cutoff, source_counts=dict(source_counts),
                  resources=meter.snapshot())
        iterator = iter(samples)
        folds, artifacts = [], []
        counts = Counter()

        def validation_days():
            baseline_folds = methods.iter_evaluation_folds(baseline, result_store=base_results)
            for fold, incumbent in zip(range(plan["fold_count"]), baseline_folds, strict=True):
                equal = incumbent["predictions"]["equal"]
                origin = incumbent["weight"]["start"]
                validation = list(islice(iterator, len(equal)))
                if not validation or len(validation) != len(equal) or validation[0]["decision_at"] != origin:
                    raise ValueError("Baseline fold dates or row coverage differ")
                # Align before fitting, including maturities and labels used only for scoring.
                if any(any(sample[key] != base[key] for key in ALIGN)
                       for sample, base in zip(validation, equal, strict=True)):
                    raise ValueError("Paired panel and frozen fold rows differ")
                info = panel.fit_info(origin, min_dates=min_dates)
                expected = dict(run_id=identity, fold=fold, validation_start=origin,
                                validation_end=validation[-1]["decision_at"],
                                prediction_rows=len(validation), **info)
                name = f"fold-{fold:05d}"
                fold_training, fold_result = safe_child(train, name), safe_child(results, name)
                scores, receipt, reused = _published_fold(panel, validation, expected,
                                                          fold_training, fold_result, min_dates, meter)
                folds.append(receipt)
                counts["reused_folds"] += int(reused)
                counts["paired_fitted_folds"] += int(info["can_fit"])
                counts["common_oof_predictions"] += sum(row["ordinary"] is not None for row in scores)
                for path in (safe_child(fold_training, "receipt.json"),
                             safe_child(fold_training, "models.joblib"), safe_child(fold_result, "scores.jsonl")):
                    if path.is_file():
                        artifacts.append(dict(path=str(path), sha256=storage.file_hash(path)))
                if (fold + 1) % 10 == 0 or fold + 1 == plan["fold_count"]:
                    _progress("walk_forward", completed=fold + 1, total=plan["fold_count"],
                              paired_training_rows=info["train_rows"], **counts)
                yield from _evaluation_dates(validation, equal, scores, fold)
            if next(iterator, None) is not None:
                raise ValueError("Not all admitted development rows were assigned a validation fold")

        metrics, daily = evaluation.evaluate(validation_days())
        terminal = _terminal(panel, cutoff, min_dates, safe_child(train, "final"), identity)
        daily_path = safe_child(results, "paired-evaluation", "daily.jsonl")
        storage.publish(daily_path.parent, lambda staging: storage.write_lines(staging / "daily.jsonl", daily))
        if storage.file_hash(daily_path) != _hash_records(daily):
            raise ValueError("Published paired decision results differ from the verified computation")
        for path in (daily_path, safe_child(train, "final", "receipt.json"),
                     safe_child(train, "final", "models.joblib")):
            artifacts.append(dict(path=str(path), sha256=storage.file_hash(path)))
        summary = dict(run_id=identity, spec=spec, trial=trial.key, final_fit=terminal, folds=folds,
                       coverage={**source_counts, **counts}, evaluation=metrics, resources=meter.snapshot(),
                       current_minimum_use_funds_usd=None, artifacts=artifacts)
        storage.atomic_write(report, summary)
        trial.result = dict(run_id=identity, report=str(report), final_fit_rows=terminal["train_rows"],
                            final_fit_dates=terminal["train_dates"], **counts,
                            retain_as_candidate=metrics["retain_as_candidate"])
        return trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "benchmark", "train"))
    parser.add_argument("--baseline", default=BASELINE_ID)
    parser.add_argument("--benchmark")
    args = parser.parse_args()
    layout = pipeline.LAYOUT
    if args.action == "benchmark":
        result = publish_benchmark(layout)
    elif args.action == "status":
        delivery, cutoff, _, _, plan, dataset, _ = _admission(layout, pipeline.CUTOFF, args.baseline)
        result = dict(delivery=delivery, cutoff=cutoff, frozen_rows=dataset["rows"], folds=plan["fold_count"])
    else:
        if not args.benchmark:
            parser.error("--benchmark is required for the registered training run")
        result = run(layout, args.baseline, args.benchmark)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()

