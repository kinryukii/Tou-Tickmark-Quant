"""Walk-forward T3 forecasts for own up/down and industry-relative opportunity."""
from collections import Counter, defaultdict
from itertools import groupby
import hashlib
import json
import sys
from time import perf_counter

from . import data, storage, study, t3_expanded_input
from . import t3_direction_calibration as calibration
from . import t3_direction_features as features
from . import t3_direction_models as models
from . import t3_direction_evaluation as evaluation
from .t3_rank_study import FROZEN_RUN, _old_reference, _old_scores, _report

DESIGN = "historical-t3-direction-by-industry-v1"
TRAIN_RANK = 200
TRADE_RANK = 150
VIEWS = {
    "base": "base_features", "enhanced": "enhanced_features",
    "signal_path": "signal_path_features", "peer_context": "peer_context_features",
}
DIRECTION = tuple(f"{view}_{method}" for view in ("base", "enhanced")
                  for method in ("logistic", "double_ridge", "direct_ridge"))
RANK = ("relative_10", "relative_20", "frozen_three",
        *(f"{view}_{method}" for view in VIEWS for method in ("elastic_net", "shallow_gbr")))
FUSION = {
    view + "_equal_percentile": (view + "_elastic_net", view + "_shallow_gbr")
    for view in ("base", "enhanced")
}
COMPARISONS = {m: "relative_20" for m in (*RANK, *FUSION) if m != "relative_20"}
COMPARISONS.update({m: "base_" + m.split("_", 2)[-1] for m in RANK
                    if m.startswith(("signal_path_", "peer_context_"))})
COMPARISONS.update(enhanced_elastic_net="base_elastic_net", enhanced_shallow_gbr="base_shallow_gbr")


def _progress(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)


def status(layout, cutoff):
    _old_reference(layout, cutoff)
    return {
        "target": "T3", "design": DESIGN, "cutoff": cutoff, "no_cross_sector_models": True,
        "training_rank_inclusive": TRAIN_RANK, "trade_rank_inclusive": TRADE_RANK,
        "frozen_oof": FROZEN_RUN, "daily_inventory": t3_expanded_input.inventory(layout.data, cutoff),
        "official_account": data.preflight(layout.data, cutoff=cutoff),
    }


def _project(loaded, frozen, *, enrich=None):
    rows, summary, missing = [], defaultdict(Counter), Counter()
    digest = hashlib.sha256()
    calendar = {}
    for raw in features.iter_rows(loaded):
        if not 1 <= raw["rank"] <= TRAIN_RANK:
            continue
        industry = raw["benchmark"]
        day = raw["decision_at"][:10]
        calendar[day] = raw["decision_at"]
        counts = summary[industry or "unclassified"]
        counts["training_roster_stock_days"] += 1
        counts["trade_roster_stock_days"] += int(raw["rank"] <= TRADE_RANK)
        counts["own_label_rows"] += int(raw["own_return"] is not None)
        counts["relative_label_rows"] += int(raw["y"] is not None)
        counts["base_available"] += int(raw["base_features"] is not None)
        counts["enhanced_available"] += int(raw["enhanced_features"] is not None)
        counts["base_plus_own_label"] += int(raw["base_features"] is not None and raw["own_return"] is not None)
        counts["base_plus_relative_label"] += int(raw["base_features"] is not None and raw["y"] is not None)
        signal = ({key: raw[key] for key in (
            "signal_at", "signal_direction", "signal_age_sessions", "signal_realized_change",
            "signal_realized_relative_change", "signal_directional_realized_change",
            "signal_directional_realized_relative_change", "prior_other_peers", "peer_slope_prior_pairs",
        )} if raw.get("signal_at") else None)
        if signal:
            days, sessions = loaded[-1].days, loaded[2]
            origin = loaded[-1].index[raw["signal_at"][:10]]
            signal["original_signal_end_at"] = sessions[days[origin + 5]][1]
            signal["realized_forecast_fraction"] = None
        counts["observable_signal_rows"] += int(signal is not None)
        if raw["own_label_missing_reason"]:
            missing["own: " + raw["own_label_missing_reason"].partition(":")[0]] += 1
        if raw["label_missing_reason"]:
            missing["relative: " + raw["label_missing_reason"].partition(":")[0]] += 1
        reference = frozen.get(raw["sample_id"])
        if reference is not None and raw["y"] != reference[1]:
            raise ValueError("Frozen T3 relative label disagrees with current source")
        if (raw["rank"] > TRADE_RANK and raw["own_return"] is None and raw["y"] is None
                and raw["base_features"] is None and reference is None):
            continue
        row = {key: raw[key] for key in (
            "sample_id", "asset", "rank", "decision_at", "available_at", "end_at", "features_available_at",
            "own_label_available_at", "label_available_at", "own_return", "y", "benchmark_return",
            "pre_entry_gap_own", "pre_entry_gap_industry", *VIEWS.values(),
        )}
        row["industry"] = industry
        row["signal_event"] = signal
        row["rank_predictions"] = {"relative_10": raw["strength10"], "relative_20": raw["strength20"],
                                   "frozen_three": reference[0] if reference is not None else None}
        if enrich is not None:
            supplemental = enrich(raw, row)
            if row.keys() & supplemental.keys():
                raise ValueError("T3 projection extension attempted to replace frozen fields")
            row.update(supplemental)
        digest.update(storage.encode(row) + b"\n")
        rows.append(row)
    if not rows:
        raise ValueError("Direction input has no admitted point-in-time roster")
    return rows, calendar, digest.hexdigest(), {k: dict(v) for k, v in sorted(summary.items())}, dict(missing)


def _forecast(estimators, validation):
    import numpy as np
    result = {row["sample_id"]: {"direction_predictions": {}, "rank_predictions": {}} for row in validation}
    sectors = defaultdict(list)
    for row in validation:
        sectors[row["industry"]].append(row)
    for industry, group in sectors.items():
        estimator = estimators.get(industry)
        if estimator is None:
            continue
        if estimator.historical_probabilities is not None:
            for row in group:
                result[row["sample_id"]]["historical_probabilities"] = list(estimator.historical_probabilities)
        for name, view in estimator.views.items():
            available = [row for row in group if row[VIEWS[name]] is not None]
            if not available:
                continue
            guess = view.predict(np.asarray([row[VIEWS[name]] for row in available], dtype=float))
            for i, row in enumerate(available):
                point = result[row["sample_id"]]
                for method, values in guess["direction_predictions"].items():
                    point["direction_predictions"][name + "_" + method] = {
                        field: projection[i].tolist() for field, projection in values.items()
                    }
                for method, values in guess["rank_predictions"].items():
                    point["rank_predictions"][name + "_" + method] = float(values[i])
    return result


def _unit(folder, packed, start, minimum, validation):
    import joblib

    def build(work):
        fitted, history = packed.fit(start, min_train_dates=minimum)
        path = work / "models.joblib"
        if fitted:
            joblib.dump(fitted, path, compress=3)
        predictions = _forecast(fitted, validation)
        target = work / "predictions.jsonl"
        storage.write_lines(target, ({"sample_id": key, **value} for key, value in predictions.items()))
        storage.write(work / "receipt.json", {
            "start": start, "history": history, "n_validation": len(validation),
            "models_sha256": storage.file_hash(path) if fitted else None,
            "predictions_sha256": storage.file_hash(target),
        })
    saved = storage.publish(folder, build) if not folder.exists() else False
    receipt = storage.read(folder / "receipt.json")
    p = folder / "predictions.jsonl"
    if (receipt["start"] != start or receipt["n_validation"] != len(validation)
            or receipt["predictions_sha256"] != storage.file_hash(p)):
        raise ValueError("Verification failed for a published direction fold")
    if receipt["models_sha256"]:
        path = folder / "models.joblib"
        if storage.file_hash(path) != receipt["models_sha256"]:
            raise ValueError("Direction fold model checksum failed")
    result = list(storage.read_lines(p))
    if any(r["sample_id"] != value["sample_id"] for r, value in zip(validation, result, strict=True)):
        raise ValueError("Direction fold predictions were associated with a different cohort")
    return receipt, result, bool(saved and receipt["models_sha256"])


def _terminal_probe(folder, rows):
    import joblib
    import numpy as np

    found = set()
    count = 0
    fitted = joblib.load(folder / "models.joblib")
    for row in rows:
        estimator = fitted.get(row["industry"])
        if estimator is None:
            continue
        for view, x in estimator.views.items():
            key = row["industry"], view
            if key in found or row[VIEWS[view]] is None:
                continue
            forecast = x.predict(np.asarray([row[VIEWS[view]]], dtype=float))
            for outputs in forecast["direction_predictions"].values():
                if not all(np.isfinite(v).all() for v in outputs.values()):
                    raise ValueError("Reloaded direction estimator gave nonfinite forecast")
            if not all(np.isfinite(v).all() for v in forecast["rank_predictions"].values()):
                raise ValueError("Reloaded relative method gave nonfinite forecast")
            found.add(key)
            count += len(forecast["direction_predictions"]) + len(forecast["rank_predictions"])
    if found != {(industry, view) for industry, model in fitted.items() for view in model.views}:
        raise ValueError("A terminal industry feature view lacks a reload probe")
    return {"industry_views": len(found), "method_outputs": count}


def _event_ledger(folder, rows):
    def create(work):
        ledger = work / "signals.jsonl"
        count = 0
        with ledger.open("wb") as stream:
            for row in rows:
                event = row.get("signal_event")
                if not event:
                    continue
                payload = {key: row[key] for key in (
                    "sample_id", "asset", "industry", "decision_at", "available_at", "end_at",
                    "pre_entry_gap_own", "pre_entry_gap_industry",
                    "own_return", "benchmark_return", "y", "own_label_available_at", "label_available_at",
                )}
                stream.write(storage.encode({**payload, **event}) + b"\n")
                count += 1
        storage.write(work / "receipt.json", {"rows": count, "sha256": storage.file_hash(ledger)})
    folder.parent.mkdir(parents=True, exist_ok=True)
    storage.publish(folder, create)
    ledger = folder / "signals.jsonl"
    receipt = storage.read(folder / "receipt.json")
    if storage.file_hash(ledger) != receipt["sha256"]:
        raise ValueError("Published signal ledger did not verify")
    return {"path": str(ledger), **receipt}


def _windows(calendar, config, rows):
    days = sorted(calendar)
    first, size = config["first_train_dates"], config["fold_dates"]
    projections = {day: list(group) for day, group in groupby(
        (r for r in rows if r["rank"] <= TRADE_RANK), key=lambda r: r["decision_at"][:10])}
    result = []
    for number, offset in enumerate(range(first, len(days), size), 1):
        start = calendar[days[offset]]
        validation = [row for day in days[offset:offset+size] for row in projections.get(day, ())]
        result.append((f"fold-{number:04}", start, validation))
    return result


def _rounds():
    one = features.benchmark()
    two = models.benchmark()
    before, after = one["without_shared_context"], one["shared_context"]
    if (not one["identical_rows"] or after["seconds"] >= before["seconds"]
            or after["peak_python_bytes"] >= before["peak_python_bytes"]):
        raise ValueError("Round one did not improve exact-output feature calculation")
    before, after = two["repeated_build"], two["retained_slices"]
    if not (two["identical_training_prefixes"] and two["identical_fit_histories"]
            and two["serialized_prediction_max_abs_delta"] <= 1e-12
            and after["elapsed_seconds"] < before["elapsed_seconds"]
            and after["traced_peak_bytes"] < before["traced_peak_bytes"]):
        raise ValueError("Round two did not improve exact-output training preparation")
    for number, receipt in ((1, one), (2, two)):
        _progress("verified_optimization", round=number, evidence=receipt)
    return [one, two]


def run(layout, config, meter):
    cutoff = config["development_end_exclusive"]
    admitted = status(layout, cutoff)
    optimizations = _rounds()
    spec = {
        "input": admitted,
        "protocol": {
            "target": "T3", "design": DESIGN, "train_rank": TRAIN_RANK, "trade_rank": TRADE_RANK,
            "flat_abs_return_threshold": models.PARAMS["flat_abs_return"], "features": features.RULES,
            "minimum_and_fold_dates": [config["first_train_dates"], config["fold_dates"]],
            "methods": models.PARAMS, "calibration": calibration.RULES, "rank_fusion": FUSION,
            "source_code": {m.__name__: storage.file_hash(m.__file__) for m in
                            (features, models, evaluation, calibration, t3_expanded_input, data)},
            "runner": storage.file_hash(__file__),
        },
    }
    scope = layout.scope("training", "development")
    with study.track(scope, "fit", spec) as trial:
        _progress("admitting_development_history", study=trial.key[:12])
        loaded, daily = t3_expanded_input.load(layout.data, cutoff,
                                              expected_inventory=admitted["daily_inventory"],
                                              include_unclassified=True)
        frozen = _old_scores(*_old_reference(layout, cutoff))
        rows, calendar, digest, coverage, missing = _project(loaded, frozen)
        del loaded, frozen
        identity = storage.digest([trial.key, daily["delivery_id"], digest])
        root = layout.path("training", "development", "t3", "direction", identity)
        root.mkdir(parents=True, exist_ok=True)
        ledger = _event_ledger(layout.path("results", "development", "t3", "direction", identity, "signal-ledger"), rows)
        packed = models.pack(rows, cutoff=cutoff)
        jobs = _windows(calendar, config, rows)
        if not jobs:
            raise ValueError("No representative validation fold")
        minimum = config["first_train_dates"]
        probe_id, probe_start, val = jobs[-1]
        t0 = perf_counter()
        probe, _, increment = _unit(root / probe_id, packed, probe_start, minimum, val)
        evidence = {"fold": probe_id, "seconds": round(perf_counter()-t0, 3),
                    "validation_rows": len(val), "model_written": bool(probe["models_sha256"]),
                    "resources": meter.snapshot()}
        if not probe["models_sha256"]:
            raise ValueError("Latest fold lacks eligible sector estimators")
        _progress("representative_fold_complete", **evidence)
        history = calibration.History()
        fit_receipts, new_units = {}, int(increment)
        for number, (name, start, validation) in enumerate(jobs, 1):
            receipt, predictions, new = _unit(root / name, packed, start, minimum, validation)
            fit_receipts[name] = receipt["history"]
            new_units += int(new)
            calibrators = history.fit(start)
            for row, pred in zip(validation, predictions, strict=True):
                row["direction_predictions"] = pred["direction_predictions"]
                row["rank_predictions"].update(pred["rank_predictions"])
                row["historical_probabilities"] = pred.get("historical_probabilities")
                estimates = calibration.apply(row["direction_predictions"], calibrators.get(row["industry"], {}))
                history.remember(row)
                row["direction_predictions"].update(estimates)
            if number % 15 == 0:
                _progress("walk_forward_checkpoint", completed=number, planned=len(jobs))
        end = cutoff + "T00:00:00+00:00"
        final, _, new = _unit(root / "final", packed, end, minimum, ())
        if not final["models_sha256"]:
            raise ValueError("No final direction models fitted")
        new_units += int(new)
        reloaded = _terminal_probe(root / "final", rows)
        terminal_calibrators = history.fit(end)
        _report(root / "final-calibration.json", terminal_calibrators)
        del packed, history
        ordered = sorted((r for r in rows if r["rank"] <= TRADE_RANK),
                         key=lambda r: (r["decision_at"], r["industry"] or "", r["asset"]))
        score = evaluation.evaluate(
            ordered, direction_methods=(*DIRECTION, *(name + "_calibrated" for name in DIRECTION)),
            rank_methods=RANK, rank_baseline="relative_20", rank_fusion=FUSION,
            rank_comparisons=COMPARISONS, cutoff=cutoff,
        )
        report = layout.path("analysis", "development", "t3", "direction", identity, "report.json")
        result = {
            "status": "complete", "classification": "exploratory_development_exposed", "cutoff": cutoff,
            "design": DESIGN, "data_id": daily["delivery_id"], "projection_sha256": digest,
            "coverage_by_industry": coverage, "missing": missing, "fold_count": len(jobs),
            "training_model_store": str(root), "final_models": final,
            "terminal_reload": reloaded, "signal_ledger": ledger, "terminal_calibration_industries": sorted(terminal_calibrators),
            "evaluation": score, "official_account": admitted["official_account"],
            "event_scope": "daily price-signal replay; no verified news release/first discovery, no held-asset ledger",
        }
        _report(report, result)
        trial.result = {"report": str(report), "new_fit_units": new_units, "optimized": optimizations,
                        "representative": evidence, "resources": meter.snapshot()}
    return {"status": "complete", "report": str(report), "model_store": str(root), "folds": len(jobs),
            "new_fit_units": new_units, "terminal_reload": reloaded,
            "optimized": optimizations, "resources": meter.snapshot()}
