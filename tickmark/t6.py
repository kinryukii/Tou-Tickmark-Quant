"""T6 development entry points for two risk tails on one daily/minute panel."""
from collections import Counter
from importlib.metadata import version
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from . import pipeline, registry, storage, study
from .resources import JobMeter


def _coverage(rows):
    days = {row["decision_at"][:10] for row in rows}
    coverage = {
        "candidate_security_days": len(rows), "securities": len({r["asset"] for r in rows}),
        "decision_days": len(days), "first_decision": min(days), "last_decision": max(days),
        "daily_ready_security_days": sum(r["daily_ready"] for r in rows),
        "minute_ready_security_days": sum(r["minute_ready"] for r in rows),
        "dual_frequency_security_days": sum(r["features"] is not None for r in rows),
        "minute_bars_observed": sum(r["minute_window_bars"] for r in rows),
        "minute_bars_on_usable_rows": sum(r["minute_window_bars"] for r in rows if r["features"] is not None),
        "dual_frequency_securities": len({r["asset"] for r in rows if r["features"] is not None}),
        "minute_status": dict(Counter(r["minute_status"] for r in rows)),
        "missing_features": dict(Counter(r["missing_reason"] for r in rows if r["missing_reason"])),
        "missing_labels": dict(Counter(r["label_missing_reason"] for r in rows if r["label_missing_reason"])),
    }
    if "reference_age_days" in rows[0]:
        coverage["minute_bar_uses_across_decisions"] = coverage.pop("minute_bars_observed")
        coverage["minute_bar_uses_on_usable_decisions"] = coverage.pop("minute_bars_on_usable_rows")
        fitted = [r for r in rows if r["features"] is not None and
                  any(r[side] is not None for side in ("downside", "upside"))]
        inputs = {}
        for row in fitted:
            for asset, session, digest, count in row["minute_components"]:
                key = asset, session, digest
                if inputs.setdefault(key, count) != count:
                    raise ValueError("Conflicting minute counts for an identical tape")
        coverage["unique_minute_bars_in_final_fits"] = sum(inputs.values())
        coverage["unique_minute_security_days_in_final_fits"] = len(inputs)
        coverage["security_days_with_at_least_one_mature_target"] = len(fitted)
        coverage["securities_in_final_fits"] = len({r["asset"] for r in fitted})
        coverage["fitted_rows_by_asset"] = dict(Counter(r["asset"] for r in fitted))
        if fitted:
            coverage["first_fitted_decision"] = fitted[0]["decision_at"][:10]
            coverage["last_fitted_decision"] = fitted[-1]["decision_at"][:10]
            coverage["calendar_day_ages"] = {}
            for name in ("reference", "daily", "minute"):
                age = [r[name + "_age_days"] for r in fitted]
                coverage["calendar_day_ages"][name] = {"min":min(age), "median":median(age), "max":max(age)}
    return coverage


def _save_if_changed(path, value):
    if not path.is_file() or storage.read(path) != value:
        storage.atomic_write(path, value)


def _fit(root, scope, state, meter):
    from . import t6_fit, t6_samples

    project = pipeline.LAYOUT
    kind = "real" if scope == "development" else "synthetic"
    if not state["ready"] or state.get("kind") != kind:
        raise ValueError("T6 input not admitted for the requested scope")
    protocol = dict(registry.describe("T6"),
                    first_train_dates=pipeline.CONFIG["first_train_dates"],
                    fold_dates=pipeline.CONFIG["fold_dates"], workers=1,
                    metric="paired OOF pinball loss for each tail versus its mature rolling quantile",
                    versions={p: version(p) for p in ("numpy", "pyarrow", "scikit-learn")},
                    code=pipeline._implementation("data", "minutes", "t1_samples", "labels", "methods",
                                                  "t6_samples", "t6_fit", "t6"))
    lagged = state.get("input_clock") == "as_published"
    selected = protocol.pop("as_published")
    adapter, projector = t6_samples, t6_samples.output_rows
    if lagged:
        from . import t6_vintage, t6_vintage_delivery
        adapter, projector = t6_vintage_delivery, t6_vintage.output_rows
        protocol.update(selected)
        protocol["code"].update(pipeline._implementation("t6_vintage", "t6_vintage_delivery", "t6_roster"))
    else:
        protocol["input_clock"] = "same_session"
    spec = {"protocol": protocol, "delivery_id": state["delivery_id"], "cutoff": state["cutoff"]}
    catalog = None
    if lagged:
        from .layout import safe_child
        candidate = safe_child(root, "T6", "frozen-vintages", state["delivery_id"] + ".json")
        if candidate.is_file():
            if storage.read(candidate)["state"]["delivery_id"] != state["delivery_id"]:
                raise ValueError("Frozen T6 metadata catalog has an inconsistent delivery identity")
            catalog = str(candidate)
    project.path("training", scope, "research_trials.sqlite3")
    with study.track(project.scope("training", scope), "fit", spec) as trial:
        started = perf_counter()
        load_args = {"expected_delivery_id": state["delivery_id"]} if lagged else {}
        rows = adapter.prepare_t6(root, cutoff=state["cutoff"], **load_args)
        prepared = perf_counter()
        after_inputs = meter.snapshot()
        if not rows or any(r["delivery_id"] != state["delivery_id"] for r in rows):
            raise ValueError("T6 samples empty or frozen delivery changed after registration")
        coverage = _coverage(rows)
        if not coverage["dual_frequency_security_days"]:
            raise ValueError("No eligible security days with both daily and minute features")
        panels = t6_fit.shared_panels(rows, protocol["outputs"], projector=projector)
        fit = t6_fit.fit_t6(panels, project.path("training", scope, "models"),
                            project.path("results", scope, "models"),
                            data_version=state["delivery_id"], cutoff=state["cutoff"],
                            min_train_dates=protocol["first_train_dates"], fold_dates=protocol["fold_dates"],
                            resource_snapshot=meter.snapshot)
        probe = next(r["features"] for r in rows if r["features"] is not None)
        references = {}
        for name, entry in fit["directions"].items():
            model = t6_fit.load_t6_model(entry["final_model"])
            if not math.isfinite(float(model.predict([probe])[0])):
                raise ValueError("T6 final model failed its reloaded prediction check")
            references[name] = {key: entry[key] for key in
                                ("final_model", "run_dir", "score_report", "final_train_rows",
                                 "oof_scored_rows", "paired_scored_rows")}
        reference = {"scope": scope, "kind": kind, "target": "T6", "delivery_id": state["delivery_id"],
                     "cutoff": state["cutoff"], "registered_fit": trial.key, "input_clock": protocol["input_clock"],
                     "features": protocol["features"], "feature_version": protocol["feature_version"],
                     "coverage": coverage, "directions": references}
        if catalog:
            reference["input_catalog"] = catalog
        trial.result = {"target": "T6", "delivery_id": state["delivery_id"],
                        "models": {k: Path(v["final_model"]).name for k, v in references.items()},
                        "new_fits": fit["fit_count"], "new_model_and_result_bytes": fit["incremental_bytes"],
                        "resources": meter.snapshot()}
    ref_file = project.path("training", scope, "t6", "last_fit.json")
    _save_if_changed(ref_file, reference)
    timing = {"prepare": round(prepared - started, 4), "fit_score_reload": round(perf_counter() - prepared, 4)}
    end_resources = meter.snapshot()
    result = {"reference": str(ref_file), "identity": reference, **fit, "timing_s": timing,
              "resources_after_inputs": after_inputs, "resources_at_end": end_resources}
    if scope == "development":
        directory = project.path("results", scope, "t6", trial.key)
        name = "training-receipt.json"
        receipt = {"registered_fit":trial.key, "delivery_id":state["delivery_id"], "input_clock":protocol["input_clock"],
                   "reference":str(ref_file), "models":trial.result["models"], "coverage":coverage,
                   "scores":{k:v["score_report"] for k,v in references.items()}, "timing_s":timing,
                   "first_completed_attempt":trial.attempt, "new_fits":fit["fit_count"],
                   "new_model_and_result_bytes":fit["incremental_bytes"], "resources":end_resources}
        storage.publish(directory, lambda tmp: storage.write(tmp / name, receipt))
        path = project.path("results", scope, "t6", trial.key, name)
        saved = storage.read(path)
        if any(saved[k] != receipt[k] for k in ("registered_fit","delivery_id","models","coverage","scores")):
            raise ValueError("Saved T6 completion receipt disagrees with the registered fit")
        result["receipt"] = str(path)
    return result


def command(action):
    from . import t6_samples

    project = pipeline.LAYOUT
    if action not in ("status", "train", "acceptance"):
        raise ValueError("Unknown T6 action")
    synthetic = action == "acceptance"
    scope = "engineering" if synthetic else "development"
    root = project.data
    if synthetic:
        from . import t6_fixture
        root = t6_fixture.write_fixture(project.path("training", scope, "fixtures", "t6-dual-frequency-v1"))
    state = t6_samples.preflight(root, cutoff=pipeline.CUTOFF)
    if not synthetic and not state["ready"]:
        from . import t6_vintage_delivery
        vintage = t6_vintage_delivery.preflight(root, cutoff=pipeline.CUTOFF)
        same_session_missing = state.get("missing", [])
        if vintage["ready"]:
            state = vintage
            state["same_session_missing"] = same_session_missing
        else:
            state["as_published_missing"] = vintage.get("missing", [])
    kind = "synthetic" if synthetic else "real"
    if state["ready"] and state.get("kind") != kind:
        state.update(ready=False, status="wrong_delivery_kind", missing=[kind + " T6 delivery"])
    state.update(target="T6", data_root=str(root), scope=scope)
    if action == "status":
        return state, 0
    if not state["ready"]:
        state.update(real_training_started=False, fit_count=0, observation_rows_read=0)
        receipt = project.path("training", scope, "t6", "last_preflight.json")
        _save_if_changed(receipt, state)
        return {**state, "receipt": str(receipt)}, 2
    meter = JobMeter()
    first = _fit(root, scope, state, meter)
    paired_validation = all(min(v["oof_scored_rows"], v["paired_scored_rows"], v["final_train_rows"]) > 0
                            for v in first["directions"].values())
    if not synthetic:
        status = "development_fit_complete" if paired_validation else "development_fit_complete_validation_pending"
        return {"status": status, "target": "T6", "paired_validation_available": paired_validation, **first}, 0
    if not paired_validation:
        raise ValueError("T6 engineering acceptance requires paired and standalone OOF scores in each tail")
    repeated = _fit(root, scope, state, meter)
    if (first["identity"] != repeated["identity"] or repeated["fit_count"] or repeated["incremental_bytes"]):
        raise ValueError("T6 resume published duplicate payloads or changed the result")
    outcome = {"status": "synthetic_acceptance_passed", "target": "T6", "kind": kind,
               "real_training_started": False, "real_observation_rows": 0,
               "reference": first["reference"], "coverage": first["identity"]["coverage"],
               "directions": first["directions"], "new_fits_this_call": first["fit_count"],
               "repeat_new_fits": repeated["fit_count"], "repeat_payload_bytes": repeated["incremental_bytes"],
               "first_pass_timing_s": first["timing_s"], "repeat_timing_s": repeated["timing_s"],
               "first_pass_resources": first["resources_at_end"], "resources": meter.snapshot()}
    receipt = project.path("results", scope, "t6", "acceptance.json")
    storage.atomic_write(receipt, outcome)
    return {**outcome, "receipt": str(receipt)}, 0
