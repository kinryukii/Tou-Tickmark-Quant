"""Registered daily T3 paired Ridge and random Fourier feature study."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import shutil
import time

from . import data, methods, pipeline, storage, study, t3_history
from .layout import safe_child
from .resources import JobMeter


NAME = "t3-daily-rff-ridge-v1"
LABEL = "T3-contiguous-gross-open-to-fifth-close-v1"
METHODS = ("ridge", "rff_ridge")
PENALTIES = (0.0001, 0.001, 0.01)
FALLBACK = 0.001
MIB = 1024 ** 2
BLEND_WEIGHT = 1 / 3
PREDICTION_FIELDS = (
    "sample_id", "asset", "benchmark", "decision_at", "available_at",
    "end_at", "label_available_at", "label_missing_reason", "missing_reason",
    "target", "unit", "feature_version", "label_version",
)


def _identity(value):
    if len(value) != 64 or any(letter not in "0123456789abcdef" for letter in value):
        raise ValueError("Expected the complete lowercase SHA-256 identity.")
    return value


def _sources(layout, baseline_id, cutoff):
    delivery, manifest = t3_history._manifest(layout.data, cutoff)
    baseline = layout.path("training", "development", "t3", "historical", "models",
                           "runs", _identity(baseline_id))
    results = layout.path("results", "development", "t3", "historical", "models")
    plan = storage.read(safe_child(baseline, "manifest.json"))
    sample_path = safe_child(results, "datasets", _identity(plan["dataset"]), "manifest.json")
    sample = storage.read(sample_path)
    if (storage.digest(plan) != baseline_id or
            storage.digest({key: value for key, value in sample.items() if key != "sha256"}) != plan["dataset"]
            or sample["data_version"] != delivery or sample["target"] != "T3"
            or sample["feature_version"] != t3_history.REPLAY or sample["label_version"] != LABEL
            or sample["cutoff"][:10] != manifest["cutoff"]
            or not set(methods.DEFAULT_PAIR) <= plan["method_params"].keys()
            or (plan["min_train_dates"], plan["fold_dates"]) != (30, 20)):
        raise ValueError("The baseline is not the registered frozen same-sample T3 daily replay.")
    return delivery, manifest["cutoff"], baseline, results, plan, sample


def _samples(layout, delivery, cutoff, sample):
    import numpy as np

    loaded = t3_history.load(layout.data, cutoff, include_unclassified=True)
    coverage = Counter()
    own = {}
    universe_days = set()

    def stream():
        for row in data._iter_loaded(loaded, 32):
            universe_days.add(row["decision_at"][:10])
            coverage["pit_candidate_rows"] += 1
            if not row["benchmark"]:
                coverage["missing_admissible_industry"] += 1
                continue
            coverage["industry_bound_rows"] += 1
            if row["missing_reason"]:
                coverage["feature_missing:" + row["missing_reason"].split(":", 1)[0]] += 1
            if row["label_missing_reason"]:
                coverage["label_missing:" + row["label_missing_reason"].split(":", 1)[0]] += 1
            if row["own_return"] is not None:
                own[row["sample_id"]] = row["own_return"]
            row.update(feature_version=t3_history.REPLAY, label_version=LABEL)
            yield row

    upper = methods._utc(cutoff, cutoff=True)
    indexed, content = methods._rows_and_manifest(stream(), upper)
    if loaded[0]["version"] != delivery or content != sample["content_hash"] or len(indexed) != sample["rows"]:
        raise ValueError(f"The reconstructed T3 inputs differ from the registered baseline dataset: {content}")
    history_counts = dict(loaded[-1].counts)
    del loaded
    mature = sorted((maturity, pos) for pos, (_, maturity, row, x) in enumerate(indexed)
                    if x is not None and not row["missing_reason"] and row["y"] is not None)
    if not mature:
        raise ValueError("No eligible, mature development labels.")
    x = np.asarray([indexed[pos][3] for _, pos in mature])
    y = np.asarray([indexed[pos][2]["y"] for _, pos in mature])
    coverage.update(fit_eligible_rows=len(mature), pit_candidate_decision_dates=len(universe_days),
                    industry_bound_decision_dates=len({item[0].date() for item in indexed}),
                    fit_eligible_decision_dates=len({indexed[pos][0].date() for _, pos in mature}),
                    fit_eligible_stocks=len({indexed[pos][2]["asset"] for _, pos in mature}),
                    finite_feature_rows=sum(item[3] is not None and not item[2]["missing_reason"] for item in indexed),
                    mature_label_rows=sum(item[2]["y"] is not None for item in indexed))
    return indexed, own, mature, x, y, dict(coverage), history_counts


def _penalties(history, start):
    import numpy as np

    usable = [item["daily_ic"] for item in history if item["known_at"] < start]
    if not usable:
        return {name: FALLBACK for name in METHODS}, 0
    mean = np.mean(usable, axis=0)
    choices = {}
    for index, name in enumerate(METHODS):
        best = max(mean[index])
        choices[name] = max(penalty for penalty, value in zip(PENALTIES, mean[index], strict=True)
                            if abs(value - best) <= 1e-12)
    return choices, len(usable)


def _daily_ic(indexed, valid_indices, scores):
    """Save one equally weighted score vector only when the whole available date is mature."""
    import numpy as np
    from scipy.stats import rankdata

    days = defaultdict(lambda: defaultdict(list))
    for offset, pos in enumerate(valid_indices):
        decision, maturity, row, _ = indexed[pos]
        if maturity is not None and row["y"] is not None:
            days[decision.date()][row["benchmark"]].append((offset, maturity, row["y"]))
    result = []
    for day, sectors in sorted(days.items()):
        groups = []
        scored_maturity = []
        for group in sectors.values():
            offsets, maturity, targets = zip(*group)
            if len(group) < 2 or min(targets) == max(targets):
                continue
            target_rank = rankdata(targets)
            target_rank -= target_rank.mean()
            actual_norm = np.linalg.norm(target_rank)
            mapped = []
            for name in METHODS:
                prediction_rank = rankdata(scores[name][list(offsets)], axis=0)
                prediction_rank -= prediction_rank.mean(axis=0)
                denominator = actual_norm * np.linalg.norm(prediction_rank, axis=0)
                numer = target_rank @ prediction_rank
                mapped.append(np.divide(numer, denominator, out=np.zeros_like(numer), where=denominator > 0))
            groups.append(mapped)
            scored_maturity.extend(maturity)
        if groups:
            result.append(dict(day=str(day), known_at=max(scored_maturity).isoformat(),
                               daily_ic=np.mean(groups, axis=0).tolist()))
    return result


def _coverage_hash(state, indexed, mature, old_prefix, prefix):
    for _, pos in mature[old_prefix:prefix]:
        state.update(storage.encode(indexed[pos][2]["sample_id"]) + b"\n")
    return state.hexdigest()


def _paired_predictions(indexed, indices, x, y, prefix, use, stage):
    import numpy as np
    from . import t3_rff_kernel as kernel

    chosen = {}
    model_rows = {}
    inner = []
    ready = bool(use and prefix >= 2)
    valid = [pos for pos in indices if ready and indexed[pos][3] is not None
             and not indexed[pos][2]["missing_reason"]]
    if ready:
        fitted = kernel.fit_grid(x[:prefix], y[:prefix], stage=stage)
        model_rows = {name: kernel.model_record(fitted, name, use[name]) for name in METHODS}
    if valid:
        x_val = np.asarray([indexed[pos][3] for pos in valid])
        grids = kernel.predict_grid(fitted, x_val)
        inner = _daily_ic(indexed, valid, grids)
        for name in METHODS:
            target = grids[name][:, PENALTIES.index(use[name])]
            np.testing.assert_allclose(kernel.predict_record(model_rows[name], x_val), target,
                                       rtol=1e-9, atol=1e-11)
        chosen = {pos: [float(grids[name][j, PENALTIES.index(use[name])]) for name in METHODS]
                  for j, pos in enumerate(valid)}
    records = [
        {**{field: indexed[pos][2].get(field) for field in PREDICTION_FIELDS},
         "scores": dict(zip(METHODS, chosen.get(pos, [None, None]), strict=True)),
         "prediction_missing_reason": ("" if pos in chosen else
             indexed[pos][2]["missing_reason"] or "insufficient_mature_training")}
        for pos in indices
    ]
    return records, model_rows, inner


def _result_rows(records, fold_id, indexed, indices, baseline, own):
    for pos, record, e, h in zip(indices, records, baseline["predictions"]["equal"],
                                 baseline["predictions"]["learned"], strict=True):
        metadata = indexed[pos][2]
        if record["sample_id"] != e["sample_id"] or record["sample_id"] != h["sample_id"] or any(
               reference[field] != metadata[field] for reference in (e, h)
               for field in ("decision_at", "available_at", "end_at", "benchmark", "unit",
                             "label_available_at", "label_missing_reason", "y")):
            raise ValueError("OOF baseline differs in sample, point-in-time fields, label or fold.")
        if e["fold"] != fold_id or h["fold"] != fold_id:
            raise ValueError("Baseline fold number differs.")
        L, R = (record["scores"][name] for name in METHODS)
        E, H = e["prediction"], h["prediction"]

        def blend(base, candidate):
            return ((2 * base + candidate) / 3
                    if base is not None and candidate is not None else None)

        yield {**metadata, "fold": fold_id, "long_y": own.get(metadata["sample_id"]),
               "scores": dict(L=L, R=R, E=E, H=H, ER=blend(E, R), EL=blend(E, L), HR=blend(H, R))}


def _write_fold(train_path, pred_path, records, model_rows, receipt):
    def predictions(staging):
        storage.write_lines(staging / "predictions.jsonl", records)

    storage.publish(pred_path, predictions)
    predictions_file = safe_child(pred_path, "predictions.jsonl")
    expected = hashlib.sha256()
    for row in records:
        expected.update(storage.encode(row) + b"\n")
    receipt["predictions_sha256"] = storage.file_hash(predictions_file)
    if receipt["predictions_sha256"] != expected.hexdigest():
        raise ValueError("Previously published predictions differ from the expected fold.")
    receipt["models_sha256"] = storage.digest(model_rows)

    def models(staging):
        if model_rows:
            storage.write(staging / "models.json", model_rows)
        storage.write(staging / "receipt.json", receipt)

    storage.publish(train_path, models)


def _reused_fold(train_path, pred_path, expected):
    receipt = storage.read(safe_child(train_path, "receipt.json"))
    records = safe_child(pred_path, "predictions.jsonl")
    model_path = safe_child(train_path, "models.json")
    model_rows = storage.read(model_path) if model_path.is_file() else {}
    if (any(receipt[key] != val for key, val in expected.items())
            or storage.file_hash(records) != receipt["predictions_sha256"]
            or storage.digest(model_rows) != receipt["models_sha256"]):
        raise ValueError("The existing fold failed its input or checksum verification.")
    return storage.read_lines(records), receipt


def _finalize(train_path, x, y, mature, indexed, cutoff, chosen, count, stage, identity):
    import numpy as np
    from . import t3_rff_kernel as kernel

    last_maturity = mature[-1][0].isoformat()
    expected = dict(run_id=identity, selection_as_of=cutoff, fit_rows=len(x), inner_dates=count,
                    chosen_penalties=chosen, labels_mature_through=last_maturity,
                    first_decision_at=min(indexed[pos][0] for _, pos in mature).isoformat(),
                    last_decision_at=max(indexed[pos][0] for _, pos in mature).isoformat())
    if train_path.is_dir():
        receipt = storage.read(safe_child(train_path, "receipt.json"))
        model_rows = storage.read(safe_child(train_path, "models.json"))
        if (any(receipt[key] != val for key, val in expected.items()) or
                storage.digest(model_rows) != receipt["models_sha256"]):
            raise ValueError("The terminal whole-window model failed its checksum.")
        return receipt, 0
    fitted = kernel.fit_grid(x, y, stage=stage)
    model_rows = {name: kernel.model_record(fitted, name, chosen[name]) for name in METHODS}
    indices = np.unique(np.linspace(0, len(x) - 1, min(len(x), 64), dtype=int))
    sample = x[indices]
    grids = kernel.predict_grid(fitted, sample)
    for name in METHODS:
        np.testing.assert_allclose(kernel.predict_record(model_rows[name], sample),
                                   grids[name][:, PENALTIES.index(chosen[name])], rtol=1e-9, atol=1e-11)
    receipt = {**expected, "models_sha256": storage.digest(model_rows)}

    def write(staging):
        storage.write(staging / "models.json", model_rows)
        storage.write(staging / "receipt.json", receipt)

    if not storage.publish(train_path, write):
        return _finalize(train_path, x, y, mature, indexed, cutoff, chosen, count, stage, identity)
    return receipt, len(METHODS)


def _progress(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, ensure_ascii=True, default=str), flush=True)


def train(layout, baseline_id, benchmark_id, meter):
    from . import t3_rff_benchmark as benchmark, t3_rff_evaluation as evaluation, t3_rff_kernel as kernel

    cutoff = min(pipeline.CUTOFF, data.HARD_STOP)
    delivery, cutoff, baseline, base_results, plan, sample = _sources(layout, baseline_id, cutoff)
    perf = benchmark.read_receipt(layout, _identity(benchmark_id))
    stage = perf["selected_stage"]
    implementation = {
        Path(module.__file__).name: storage.file_hash(module.__file__)
        for module in (kernel, evaluation, methods, t3_history, data)
    }
    implementation[Path(__file__).name] = storage.file_hash(__file__)
    protocol = dict(target="T3", research=NAME, clock=t3_history.REPLAY, label=LABEL,
                    features=data.FEATURES, delivery_and_training="frozen historical T3 daily, include every eligible mature row",
                    exposure="previously_used_development_window",
                    baseline_run=baseline.name, baseline_dataset=plan["dataset"],
                    fit_methods=dict(ridge="fold-standardized linear Ridge with intercept",
                        rff_ridge=dict(components=256, gamma=1 / 8, seed=47)),
                    ridge_objective="mean squared error plus lambda times squared coefficient norm",
                    sample_weights="equal", penalty_grid=PENALTIES, fallback_penalty=FALLBACK,
                    inner="expanding earlier chronological OOF dates with fully mature labels; date-equal peer Spearman; stronger ties",
                    first_train_dates=plan["min_train_dates"], fold_dates=plan["fold_dates"],
                    blend_weight=BLEND_WEIGHT, evaluation=evaluation.EVALUATION_PROTOCOL,
                    adoption="development estimate; no minimum useful delta or risk tolerance supplied",
                    benchmark_id=benchmark_id, optimization_stage=stage, implementation=implementation,
                    environment={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pyarrow")})
    synthetic_peak = perf["rounds"][stage]["resources"]["job_peak_commit_bytes"]
    # Add room for Python row metadata, raw projections and the OS alongside the measured kernel.
    memory_required = synthetic_peak + sample["rows"] * 4096 + 512 * MIB
    space_required = sample["rows"] * 2048
    for name in ("training", "results", "analysis"):
        if shutil.disk_usage(getattr(layout, name)).free < space_required:
            raise RuntimeError(f"Insufficient free space in {name}.")
    available = meter.snapshot().get("system_available_physical_bytes")
    if available is None or available < memory_required:
        raise RuntimeError(f"Available physical memory {available} bytes is below the {memory_required}-byte estimate.")
    spec = dict(delivery_id=delivery, cutoff=cutoff, protocol=protocol)
    run_id = storage.digest(spec)
    train_root = layout.path("training", "development", "t3", "rff-ridge", run_id)
    result_root = layout.path("results", "development", "t3", "rff-ridge", run_id)
    report_root = layout.path("analysis", "development", "t3", "rff-ridge", run_id)
    scope = layout.scope("training", "development")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    with study.track(scope, "fit", spec) as trial:
        _progress("registered", run_id=run_id, trial=trial.key, attempt=trial.attempt,
                  estimated_memory_bytes=memory_required, resources=meter.snapshot())
        started = time.perf_counter()
        indexed, own, mature, x, y, coverage, source_counts = _samples(layout, delivery, cutoff, sample)
        _progress("admitted", seconds=round(time.perf_counter() - started, 2), coverage=coverage,
                  resources=meter.snapshot())
        units = methods._units(indexed, plan["min_train_dates"], plan["fold_dates"])
        if len(units) != plan["fold_count"]:
            raise ValueError("The candidate outer fold count differs from the baseline.")
        prior_scores, rows = [], []
        prefix = new_models = verified_folds = 0
        train_hash = hashlib.sha256()
        baseline_folds = methods.iter_evaluation_folds(baseline, result_store=base_results)
        for fold_id, (indices, original) in enumerate(zip(units, baseline_folds, strict=True)):
            validation = indexed[indices[0]][0]
            start = validation.isoformat()
            old_prefix = prefix
            while prefix < len(mature) and mature[prefix][0] < validation:
                prefix += 1
            sample_hash = _coverage_hash(train_hash, indexed, mature, old_prefix, prefix)
            penalties, inner_dates = _penalties(prior_scores, start)
            expected = dict(run_id=run_id, fold=fold_id, validation_start=start, train_rows=prefix,
                            train_sample_ids_sha256=sample_hash, penalty=penalties, inner_dates=inner_dates,
                            labels_mature_through=mature[prefix - 1][0].isoformat() if prefix else None,
                            prediction_rows=len(indices), model_version=storage.digest(implementation))
            train_fold = safe_child(train_root, f"fold-{fold_id:05d}")
            result_fold = safe_child(result_root, f"fold-{fold_id:05d}")
            if train_fold.is_dir():
                records, receipt = _reused_fold(train_fold, result_fold, expected)
                fold_rows = list(_result_rows(records, fold_id, indexed, indices, original, own))
                verified_folds += 1
            else:
                predictions, models, inner = _paired_predictions(
                    indexed, indices, x, y, prefix, penalties if fold_id else {}, stage)
                fold_rows = list(_result_rows(predictions, fold_id, indexed, indices, original, own))
                receipt = {**expected, "inner_daily_ic": inner}
                _write_fold(train_fold, result_fold, predictions, models, receipt)
                new_models += len(models)
            rows.extend(fold_rows)
            prior_scores.extend(receipt["inner_daily_ic"])
            if fold_id and (fold_id % 10 == 0 or fold_id + 1 == len(units)):
                _progress("folds", completed=fold_id + 1, total=len(units), fit_rows=prefix)
        chosen, count = _penalties(prior_scores, methods._utc(cutoff, cutoff=True).isoformat())
        final, terminal_models = _finalize(safe_child(train_root, "final"), x, y, mature, indexed, cutoff,
                                           chosen, count, stage, run_id)
        _progress("final_fit", rows=final["fit_rows"], penalties=chosen, resources=meter.snapshot())
        metrics, decisions = evaluation.evaluate(rows)
        outcome = dict(run_id=run_id, protocol=protocol, cutoff=cutoff, delivery_id=delivery,
                       scope="exposed_development_historical_bar_proxy", coverage=coverage,
                       source_price_counts=source_counts, final_fit=final, metrics=metrics,
                       registered_fit=trial.key, fold_count=len(units))
        switch_file = safe_child(result_root, "selection-decisions", "decisions.jsonl")

        decisions = list(decisions)
        def publish_decisions(staging):
            storage.write_lines(staging / "decisions.jsonl", decisions)

        storage.publish(switch_file.parent, publish_decisions)
        expected_switch_hash = hashlib.sha256()
        for decision in decisions:
            expected_switch_hash.update(storage.encode(decision) + b"\n")
        if storage.file_hash(switch_file) != expected_switch_hash.hexdigest():
            raise ValueError("Published selection decisions differ from the recomputed study.")
        outcome["selection_decisions"] = {"path": str(switch_file), "sha256": expected_switch_hash.hexdigest()}
        report = safe_child(report_root, "summary.json")
        if report.is_file():
            if storage.digest(storage.read(report)) != storage.digest(outcome):
                raise ValueError("Recomputed study differs from its published report.")
        else:
            storage.atomic_write(report, outcome)
        trial.result = dict(run_id=run_id, report=str(report), models=str(train_root),
                            new_models=new_models + terminal_models, verified_folds=verified_folds,
                            resources=meter.snapshot())
        return {**trial.result, "status": "completed", "final_fit_rows": final["fit_rows"],
                "final_fit_penalty": final["chosen_penalties"], "fold_count": len(units)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "benchmark", "train"))
    parser.add_argument("--baseline-run")
    parser.add_argument("--benchmark")
    args = parser.parse_args()
    if args.action == "benchmark":
        from . import t3_rff_benchmark
        result = t3_rff_benchmark.publish(pipeline.LAYOUT)
    else:
        if not args.baseline_run:
            parser.error("--baseline-run is required")
        if args.action == "status":
            delivery, cutoff, _, _, plan, sample = _sources(pipeline.LAYOUT, args.baseline_run, pipeline.CUTOFF)
            result = dict(delivery=delivery, cutoff=cutoff, baseline_run=args.baseline_run,
                          fold_count=plan["fold_count"], baseline_sample_rows=sample["rows"])
        else:
            if not args.benchmark:
                parser.error("--benchmark is required")
            result = train(pipeline.LAYOUT, args.baseline_run, args.benchmark, JobMeter())
    print(json.dumps(result, ensure_ascii=True, default=str), flush=True)


if __name__ == "__main__":
    main()

