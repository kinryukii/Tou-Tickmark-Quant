"""T5 development training and paired out-of-fold review of the frozen exit rule."""
import json
from importlib.metadata import version
from pathlib import Path

from . import methods, registry, storage, study, t5_data
from .layout import safe_child


def _paired_review(run, result_store, method):
    """Aggregate matched decisions without summing their overlapping account paths."""
    plan = storage.read(safe_child(run, "manifest.json"))
    evaluation = safe_child(result_store, "datasets", plan["dataset"], "evaluation_inputs.jsonl")
    outcomes = {name: {"rows": 0, "incremental_usd": 0.0} for name in
                ("early_exit_avoided_loss", "early_exit_missed_gain", "extension_gain", "extension_loss")}
    fitted_folds = paired = predicted = scored_folds = unchanged = flat = 0
    scored = baseline_unavailable = 0
    delta_sum = absolute_error = 0.0
    with evaluation.open("rb") as inputs:
        for fold in range(plan["fold_count"]):
            folder = safe_child(run, method, f"fold-{fold:05d}")
            receipt = storage.read(safe_child(folder, "receipt.json"))
            fitted_folds += receipt["fit_count"]
            predictions = methods._blob(result_store, receipt["predictions_sha256"])
            scored_before = scored
            for forecast in methods._read_rows(predictions):
                line = inputs.readline()
                if not line:
                    raise ValueError("More predictions than T5 review inputs")
                row = json.loads(line)
                if row["sample_id"] != forecast["sample_id"] or forecast["fold"] != fold:
                    raise ValueError("T5 prediction and review identities disagree")
                if row["simple_baseline"] is None:
                    baseline_unavailable += 1
                if forecast["prediction"] is None:
                    continue
                predicted += 1
                if row["y"] is None:
                    continue
                scored += 1
                absolute_error += abs(forecast["prediction"] - row["y"])
                if row["simple_baseline"] is None:
                    continue
                hold = forecast["prediction"] > 0
                fixed_hold = bool(row["simple_baseline"])
                delta = (int(hold) - int(fixed_hold)) * row["y"]
                paired += 1
                delta_sum += delta
                if hold == fixed_hold:
                    unchanged += 1
                elif delta == 0:
                    flat += 1
                else:
                    if hold:
                        bucket = "extension_gain" if delta > 0 else "extension_loss"
                    else:
                        bucket = "early_exit_avoided_loss" if delta > 0 else "early_exit_missed_gain"
                    outcomes[bucket]["rows"] += 1
                    outcomes[bucket]["incremental_usd"] += delta
            scored_folds += int(scored > scored_before)
        if inputs.readline():
            raise ValueError("T5 review inputs remain after the last prediction")
    if not scored_folds:
        raise ValueError("No scored T5 out-of-fold predictions with mature paired labels")
    for outcome in outcomes.values():
        total = outcome.pop("incremental_usd")
        outcome["mean_delta_usd"] = total / outcome["rows"] if outcome["rows"] else None
    return {"fitted_folds": fitted_folds, "scored_folds": scored_folds, "predicted_rows": predicted,
            "scored_rows": scored, "forecast_mae_usd": absolute_error / scored,
            "comparison_scope": "one review starting from the same holding",
            "baseline_unavailable_rows": baseline_unavailable, "baseline_unavailable_scored_rows": scored - paired,
            "paired_rows": paired, "mean_paired_delta_usd": delta_sum / paired if paired else None,
            "same_action_rows": unchanged, "changed_action_zero_delta_rows": flat, "outcomes": outcomes}


def fit(rows_factory, training, results, *, delivery_id, cutoff, upstream,
        min_train_dates, fold_dates, resource_snapshot=None, historical_replay=False):
    """Register the design before the delivery adapter starts reading evidence."""
    if not delivery_id or set(upstream) != {"T1", "T2", "T3"} or not all(upstream.values()):
        raise ValueError("T5 requires a delivery identity and frozen market, sector and stock OOF runs")
    if methods._utc(cutoff, cutoff=True) > methods._utc(methods.HARD_CUTOFF, cutoff=True):
        raise ValueError("T5 cutoff extends into the protected window")
    if min_train_dates < 1 or fold_dates < 1:
        raise ValueError("T5 requires positive training and validation window lengths")
    training, results = methods._two_stores(training, results)
    safe_child(training, "research_trials.sqlite3")
    algorithm = registry.describe("T5")
    mode, label_version, horizon = t5_data.label_contract(historical_replay)
    registered = tuple(algorithm["methods"])
    method, = registered
    protocol = {"target": "T5", "algorithm": algorithm, "features": list(t5_data.FEATURES),
                "feature_version": t5_data.FEATURE_VERSION, "label_version": label_version,
                "evidence_mode": mode, "horizon": horizon,
                "min_train_dates": min_train_dates,
                "fold_dates": fold_dates, "decision_rule": "extend iff predicted hold-minus-sell USD > 0",
                "comparison": "fixed_horizon_exit", "primary_endpoint": "mean_paired_delta_usd",
                "versions": {n: version(n) for n in ("numpy", "scikit-learn")},
                "code": {name: storage.file_hash(Path(__file__).with_name(name + ".py"))
                         for name in ("t5", "t5_data", "registry", "methods", "labels", "study")}}
    if historical_replay:
        protocol["execution_proxy"] = "bar open with whole post-submission minute volume; common endpoint at next review plus one minute"
        for name in ("t5_replay", "t4_samples", "account"):
            protocol["code"][name] = storage.file_hash(Path(__file__).with_name(name + ".py"))
    spec = {"delivery_id": delivery_id, "cutoff": cutoff, "upstream": upstream, "protocol": protocol}
    summary = {"input_rows": 0, "first_decision": None, "last_decision": None}

    def checked_rows():
        required = {"target": "T5", "delivery_id": delivery_id, "unit": "USD",
                    "benchmark": "fixed_horizon_exit", "clock": "regular_half_hour",
                    "horizon": horizon,
                    "feature_version": t5_data.FEATURE_VERSION, "label_version": label_version}
        for row in rows_factory():
            if row.get("evidence_mode", "certified") != mode or any(row.get(k) != v for k, v in required.items()):
                raise ValueError("T5 sample disagrees with the registered identity or target contract")
            if "simple_baseline" not in row or row["simple_baseline"] not in (None, 0, 1):
                raise ValueError("T5 sample requires a frozen exit action or an explicit unavailable value")
            if row.get("features") is not None and len(row["features"]) != len(t5_data.FEATURES):
                raise ValueError("T5 daily, minute, OOF and position features must follow the frozen schema")
            decision = methods._utc(row["decision_at"]).date().isoformat()
            summary["input_rows"] += 1
            summary["first_decision"] = min(summary["first_decision"] or decision, decision)
            summary["last_decision"] = max(summary["last_decision"] or decision, decision)
            yield row

    result_store = safe_child(results, "models")
    with study.track(training, "fit", spec) as trial:
        trained = methods.run_methods(
            checked_rows(), safe_child(training, "models", "T5"), data_version=delivery_id,
            cutoff=cutoff, upstream=[{"target": t, "run": upstream[t]} for t in sorted(upstream)],
            feature_version=t5_data.FEATURE_VERSION, label_version=label_version,
            methods=registered, min_train_dates=min_train_dates, fold_dates=fold_dates,
            result_store=result_store, resource_snapshot=resource_snapshot)
        run = Path(trained["run_dir"])
        review = _paired_review(run, result_store, method)
        trial.result = {"target": "T5", "run_id": run.name, "evidence_mode": mode,
                        "label_version": label_version, "paired_review": review, **summary}
    return {**trained, **trial.result, "fitted_folds": review["fitted_folds"],
            "registered_fit": trial.key, "study_classification": trial.classification}
