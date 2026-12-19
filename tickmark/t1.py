"""Run the T1 market/sector experiment in the configured development or engineering domains."""
from collections import Counter
from importlib.metadata import version
from time import perf_counter

from . import data, layout, pipeline, registry, storage, study, t1_anchor, t1_fit, t1_samples
from .resources import JobMeter


def _protocol():
    return {**registry.describe("T1"), "first_train_dates": pipeline.CONFIG["first_train_dates"],
            "fold_dates": pipeline.CONFIG["fold_dates"], "development_end_exclusive": pipeline.CUTOFF,
            "versions": {pkg: version(pkg) for pkg in ("numpy", "scikit-learn", "pyarrow", "joblib")},
            "implementation": pipeline._implementation("t1", "t1_samples", "t1_fit", "minutes", "data",
                                                       "labels", "methods")}


def _state(root, scope):
    state = t1_samples.preflight(root, cutoff=pipeline.CUTOFF)
    expected = "real" if scope == "development" else "synthetic"
    if state["ready"] and state.get("kind") != expected:
        state.update(ready=False, status="wrong_delivery_kind", missing=[expected + " delivery"])
    # data.preflight's certificate list describes the older account ticket. T1 uses its own inputs.
    state.pop("required_evidence", None)
    return {**state, "target": "T1", "scope": scope, "data_root": str(root)}


def _run(project, scope, root, meter, block_size=2048, *, historical_replay=False,
         historical_snapshot=None, mean_anchored=False):
    if scope == "development":
        if root != project.data:
            raise ValueError("T1 development requires the configured data root")
    elif scope == "engineering":
        fixtures = project.path("training", scope, "fixtures")
        layout.safe_child(fixtures, *root.relative_to(fixtures).parts)
        if root == fixtures:
            raise ValueError("Expected a dedicated synthetic T1 fixture")
    else:
        raise ValueError("Unknown T1 scope")
    protocol = _protocol()
    if mean_anchored:
        protocol["mean_adjustment"] = t1_anchor.DESIGN
        protocol["implementation"].update(pipeline._implementation("t1_anchor"))
    if historical_replay:
        from . import t1_history, t1_history_panel
        if scope != "development":
            raise ValueError("Historical T1 requires the development data root")
        rules = t1_history.FULL_RULES
        if historical_snapshot:
            rules = t1_history_panel.rules_for(project, historical_snapshot, pipeline.CUTOFF)
            state = t1_history_panel.state_for(project, historical_snapshot, pipeline.CUTOFF, rules)
        else:
            state, files = t1_history.preflight(root, pipeline.CUTOFF, rules=rules)
        protocol.update(historical_rules=rules, objects=t1_history.OBJECTS,
                        historical_implementation=pipeline._implementation(
                            "t1_history", "t1_history_daily", "t1_history_members", "t1_history_minutes", "t1_history_panel"),
                        membership_implementation=storage.file_hash(project.source / "tools" / "t3_sector_membership.py"))
    else:
        state = _state(root, scope)
    if not state["ready"]:
        # A blocked admission has no fit, design attempt, model or observation count.
        receipt = {**state, "algorithm": registry.describe("T1"), "training_started": False,
                   "real_rows_read": 0, "fit_count": 0}
        folder = project.path("training", scope, "t1", "admission", storage.digest(receipt))
        storage.publish(folder, lambda tmp: storage.write(tmp / "receipt.json", receipt))
        path = layout.safe_child(folder, "receipt.json")
        if storage.read(path) != receipt:
            raise ValueError("T1 admission receipt mismatch")
        return {**receipt, "receipt": str(path)}, 2

    spec = {"delivery_id": state["delivery_id"], "cutoff": state["cutoff"], "protocol": protocol}
    training = project.scope("training", scope)
    layout.safe_child(training, "research_trials.sqlite3")
    with study.track(training, "fit", spec) as trial:
        start = perf_counter()
        limits = pipeline.CONFIG.get("t1_resource_limits", {})
        guard = t1_fit._FoldMeter(meter, training, limits, scope == "development")
        audit = {}
        if historical_replay:
            if historical_snapshot:
                rows, audit = t1_history_panel.load(project, state)
            else:
                rows, audit = t1_history.prepare(root, state, files, guard, rules=rules)
                snapshot_id, _ = t1_history_panel.freeze(project, rows, state, audit, rules)
                state = {**state, "delivery_id": snapshot_id}
                for row in rows:
                    row["delivery_id"] = snapshot_id
        else:
            rows = t1_samples.prepare_t1(root, cutoff=state["cutoff"], block_size=block_size)
        if not rows or any(row["delivery_id"] != state["delivery_id"] for row in rows):
            raise ValueError("T1 samples do not match the preregistered delivery")
        sample_resources = guard.snapshot()
        prepared = perf_counter()
        coverage = Counter(row["asset"] for row in rows if row["features"] is not None
                           and not row["missing_reason"] and row["own_return"] is not None)
        outcome = t1_fit.fit(project, scope, rows=rows, data_version=state["delivery_id"],
                             cutoff=state["cutoff"], min_train_dates=protocol["first_train_dates"],
                             fold_dates=protocol["fold_dates"], meter=meter, resource_limits=limits,
                             mean_anchored=mean_anchored)
        if not all(ref["final"]["reload_verified"] and ref["oof_scored_rows"] > 0 and ref["primary_scored_rows"] > 0
                   for ref in outcome["outputs"].values()):
            raise ValueError("T1 requires scored forward predictions and a reload-verified final model")
        expected = Counter(row["asset"] for row in rows)
        label_rows = Counter(row["asset"] for row in rows if row["own_return"] is not None)
        stats = {"joint_eligible_rows_by_object": {obj: coverage[obj] for obj in sorted(expected)},
                 "label_rows_by_object": {obj: label_rows[obj] for obj in sorted(expected)},
                 "label_rows": sum(label_rows.values()),
                 "scored_primary_rows": outcome["outputs"]["own_return"]["primary_scored_rows"],
                 "panel_rows_by_object": dict(sorted(expected.items())), "panel_rows": len(rows),
                 "feature_exclusions": dict(Counter(row["missing_reason"] for row in rows if row["missing_reason"])),
                 "label_exclusions": dict(Counter(row["label_missing_reason"] for row in rows if row["label_missing_reason"])),
                 "eligible_rows": sum(coverage.values()), "minute_partitions": state["minute_partitions"],
                 "first_decision": min(row["decision_at"] for row in rows),
                 "last_decision": max(row["decision_at"] for row in rows)}
        trial.result = {"target": "T1", "delivery_id": state["delivery_id"], "coverage": stats,
                        "runs": {key: out["run_id"] for key, out in outcome["outputs"].items()},
                        "primary_forecasts": {key: out["primary_forecast"] for key, out in outcome["outputs"].items()}}
        if mean_anchored:
            trial.result["mean_adjustment_runs"] = {
                key: out["mean_adjustment"]["run_id"] for key, out in outcome["outputs"].items()}
        result = {**outcome, "status": "development_fit_complete" if scope == "development" else "engineering_fit_complete",
                  "target": "T1", "coverage": stats, "study_id": trial.key, "study_attempt": trial.attempt,
                  "sample_resources": sample_resources, "seconds_preparing_samples": round(prepared-start, 4),
                  "seconds_fit_and_evaluation": round(perf_counter()-prepared, 4)}
        if historical_replay:
            result.update(status="historical_replay_fit_complete", evidence_mode=t1_history.MODE,
                          historical_rules=rules, input_audit=audit,
                          input_inventory_id=state["input_inventory_id"], eligible_for_certified_pit_or_live_use=False)
            for output in result["outputs"].values():
                output["evidence_mode"] = t1_history.MODE
            result["snapshot_id"] = state["delivery_id"]
            result["snapshot_folder"] = str(project.path("training", scope, "t1", "historical-inputs", state["delivery_id"]))
            trial.result["evidence_mode"] = t1_history.MODE
        path = project.path("training", scope, "t1", "attempts", f"{trial.attempt}.json")
        storage.atomic_write(path, result)
    return {**result, "receipt": str(path)}, 0


def dispatch(action, *, historical_replay=False, historical_snapshot=None, mean_anchored=False):
    project = pipeline.LAYOUT
    if action == "status" and historical_replay:
        from . import t1_history
        state, _ = t1_history.preflight(project.data, pipeline.CUTOFF, rules=t1_history.FULL_RULES)
        return state, 0
    if action == "status":
        return _state(project.data, "development"), 0
    # Initialize numeric runtimes with the one thread used by Ridge before NumPy loads.
    # In-process clients that already loaded BLAS are covered by the fit-level thread limit.
    import os
    threads = {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    try:
        for key in threads:
            os.environ[key] = "1"
        return _compute(project, action, JobMeter(), historical_replay=historical_replay,
                        historical_snapshot=historical_snapshot, mean_anchored=mean_anchored)
    finally:
        for key, previous in threads.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def _compute(project, action, meter, *, historical_replay=False, historical_snapshot=None, mean_anchored=False):
    if action == "train":
        return _run(project, "development", project.data, meter, historical_replay=historical_replay,
                    historical_snapshot=historical_snapshot, mean_anchored=mean_anchored)
    if action != "acceptance":
        raise ValueError("Unknown T1 action")

    from . import fixture, t1_fixture
    fixture_id = storage.digest([storage.file_hash(module.__file__) for module in (fixture, t1_fixture)])
    root = project.path("training", "engineering", "fixtures", "t1-" + fixture_id[:16])
    t1_fixture.write_t1_fixture(root)
    first, code = _run(project, "engineering", root, meter, mean_anchored=mean_anchored)
    if code:
        raise ValueError("Synthetic T1 input failed admission")
    second, code = _run(project, "engineering", root, meter, block_size=257, mean_anchored=mean_anchored)
    if code or second["fit_count"] or second["incremental_bytes"]:
        raise ValueError("Changing minute batch size or resuming duplicated T1 results")
    for key, output in first["outputs"].items():
        later = second["outputs"][key]
        if (output["dataset_id"], output["final"]["model_sha256"]) != (later["dataset_id"], later["final"]["model_sha256"]):
            raise ValueError("T1 features or final model changed with minute batch size")
        if output["primary_forecast"]["id"] != later["primary_forecast"]["id"]:
            raise ValueError("T1 historical mean forecast identity changed with minute batch size")
        if mean_anchored and output["mean_adjustment"]["run_id"] != later["mean_adjustment"]["run_id"]:
            raise ValueError("T1 residual model changed with minute batch size")
    return {"target": "T1", "status": "engineering_acceptance_passed", "coverage": first["coverage"],
            "representative": first["outputs"]["own_return"]["representative"],
            "first_fit_count": first["fit_count"], "first_new_bytes": first["incremental_bytes"],
            "repeat_fit_count": second["fit_count"], "repeat_new_bytes": second["incremental_bytes"],
            "first_receipt": first["receipt"], "repeat_receipt": second["receipt"],
            "resources": meter.snapshot()}, 0
