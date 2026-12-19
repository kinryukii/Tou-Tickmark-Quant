"""Ticket 001 orchestration. Evaluation reads compact replay inputs and saved OOF only."""
import hashlib
import math
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from . import account, attribution, data, evaluation, layout, methods, replay, storage, study

ROOT = Path(__file__).resolve().parents[1]
CONFIG = storage.read(ROOT / "config" / "project.json")
CUTOFF = CONFIG["development_end_exclusive"]
LAYOUT = layout.Layout.from_config(ROOT, CONFIG)


def _implementation(*names):
    return {n: storage.file_hash(Path(__file__).parent / (n + ".py")) for n in names}


def _verified_manifest(folder, expected, *, execution_id=None):
    layout.check_tree(folder)
    manifest = storage.read(folder / "manifest.json")
    if set(manifest["files"]) != set(expected):
        raise ValueError(f"Unexpected artifact members: {folder}")
    content = hashlib.sha256() if execution_id is not None else None
    for name in expected:
        if content is None:
            member = storage.file_hash(folder / name)
        else:
            digest = hashlib.sha256()
            with (folder / name).open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                    content.update(block)
            member = digest.hexdigest()
            content.update(b"\n")
        if member != manifest["files"][name]:
            raise ValueError(f"Artifact failed integrity check: {folder / name}")
    if content is not None and content.hexdigest() != execution_id:
        raise ValueError("execution bundle bytes differ from its frozen content identity")
    return manifest


def _payload_bytes(folder, names):
    return (folder / "manifest.json").stat().st_size + sum((folder / name).stat().st_size for name in names)


def _artifact(folder, payload, lists, documents=None):
    for key, items in lists.items():
        storage.write_lines(folder / key, items)
    documents = documents or {}
    for name, value in documents.items():
        storage.write(folder / name, value)
    manifest = {**payload, "files": {name: storage.file_hash(folder / name) for name in (*lists, *documents)}}
    storage.write(folder / "manifest.json", manifest)


def _study_scope(name):
    scope = LAYOUT.scope("training", name)
    for suffix in ("", "-journal", "-wal", "-shm"):
        layout.safe_child(scope, "research_trials.sqlite3" + suffix)
    return scope


def status():
    out = data.preflight(layout.safe_child(LAYOUT.data), cutoff=CUTOFF)
    if out["ready"] and out.get("kind") != "real":
        out.update(ready=False, status="waiting_for_real_data", missing=["real development delivery"])
    if not out["ready"]:
        normalized = layout.safe_child(LAYOUT.data, "training-input")
        out["delivery_tables_present"] = {role: any(
            p.suffix.lower() in (".csv", ".parquet") for p in layout.safe_child(normalized, role).glob("*")
        ) for role in ("calendar", "universe", "prices")}
    training = _study_scope("development")
    return {**out, "brief": CONFIG["brief"], "source_root": str(LAYOUT.source),
            "data_root": str(LAYOUT.data), "training_root": str(LAYOUT.training),
            "results_root": str(LAYOUT.results), "analysis_root": str(LAYOUT.analysis),
            "formal_test_root": str(LAYOUT.formal), "target": CONFIG["first_target"],
            "real_training_started_by_status": False,
            "registered_development": study.summary(training)}


def _bundle(scope_name, rows, tape, *, admission=None):
    keys = ("sample_id", "asset", "decision_at", "available_at", "end_at", "benchmark",
            "sector", "market", "trade_eligible", "baseline", "rank")
    meta = [{k: r[k] for k in (*keys, "execution_day", "review", "t6") if k in keys or k in r} for r in rows]
    h = hashlib.sha256()
    for collection in (meta, tape):
        for row in collection:
            h.update(storage.encode(row) + b"\n")
        h.update(b"\n")
    folder = LAYOUT.path("results", scope_name, "execution_inputs", h.hexdigest())
    names = ("roster.jsonl", "tape.jsonl")
    info = {"id": folder.name}
    if admission is not None:
        info["admission"] = admission
    created = storage.publish(folder, lambda temp: _artifact(temp, info, {
        names[0]: meta, names[1]: tape
    }))
    if not created and _verified_manifest(folder, names)["id"] != folder.name:
        raise ValueError("Execution input identity mismatch")
    return folder.name, _payload_bytes(folder, names) if created else 0


def _protocol():
    return {"target": CONFIG["first_target"], "features": list(data.FEATURES),
            "methods": {name: methods.PARAMS[name] for name in methods.DEFAULT_PAIR},
            "method_order": list(methods.DEFAULT_PAIR), "initial_cash": CONFIG["initial_cash_usd"],
            "first_train_dates": CONFIG["first_train_dates"], "fold_dates": CONFIG["fold_dates"],
            "costs": account.COST_SCENARIOS, "comparisons": ["A", "B", "equal", "learned"],
            "primary_endpoint": study.PRIMARY, "fixed_weight_A": study.PLANNED_FIXED_WEIGHT,
            "development_limit": CUTOFF, "versions": {n: version(n) for n in ("numpy", "scikit-learn")},
            "code": _implementation("data", "labels", "methods", "evaluation", "account",
                                    "replay", "attribution", "pipeline", "study")}


def fit(scope_name, data_root, meter, *, block_size=32):
    if scope_name not in ("engineering", "development"):
        raise ValueError("Unknown training scope")
    training = _study_scope(scope_name)
    candidate = Path(data_root).absolute()
    if scope_name == "development":
        if candidate != LAYOUT.data:
            raise ValueError("Development fits require the configured data delivery root")
        data_root = layout.safe_child(LAYOUT.data)
    else:
        fixtures = LAYOUT.path("training", "engineering", "fixtures")
        if not candidate.is_relative_to(fixtures) or candidate == fixtures:
            raise ValueError("Engineering fits require a generated training fixture")
        data_root = layout.safe_child(fixtures, *candidate.relative_to(fixtures).parts)
    pf = data.preflight(data_root, cutoff=CUTOFF)
    kind = "synthetic" if scope_name == "engineering" else "real"
    if not pf["ready"] or pf.get("kind") != kind:
        raise ValueError("Data preflight: " + str(pf))
    spec = {"delivery_id": pf["delivery_id"], "cutoff": pf["cutoff"], "protocol": _protocol()}
    with study.track(training, "fit", spec) as trial:
        result = _fit(scope_name, kind, data_root, meter, block_size, spec)
        ref = result["reference"]
        trial.result = dict(ref)
        ref["registered_fit"] = trial.key
    storage.atomic_write(LAYOUT.path("training", scope_name, "last_fit.json"), ref)
    return result


def _fit(scope_name, kind, data_root, meter, block_size, spec):
    start = perf_counter()
    cutoff = spec["cutoff"]
    rows, tape = data.prepare_t3(data_root, cutoff=cutoff, block_size=block_size)
    prepared = perf_counter()
    if {r["delivery_id"] for r in rows} != {spec["delivery_id"]}:
        raise ValueError("Delivery changed after study registration")
    admission = dict(scope=scope_name, kind=kind, cutoff=cutoff, delivery_id=spec["delivery_id"])
    bundle_id, bundle_bytes = _bundle(scope_name, rows, tape, admission=admission)
    del tape
    stored = perf_counter()
    fit_result = methods.run_methods(
        rows, LAYOUT.path("training", scope_name, "models"), data_version=rows[0]["delivery_id"],
        result_store=LAYOUT.path("results", scope_name, "models"),
        feature_version=rows[0]["feature_version"], label_version="T3-5-session-relative-v1",
        cutoff=cutoff, min_train_dates=CONFIG["first_train_dates"], fold_dates=CONFIG["fold_dates"],
        resource_snapshot=meter.snapshot,
    )
    del rows
    run_id = Path(fit_result["run_dir"]).name
    ref = {"scope": scope_name, "run_id": run_id, "execution_inputs": bundle_id, "kind": kind}
    return {**fit_result, "reference": ref, "timing_s": {
        "read_and_prepare": round(prepared - start, 5),
        "publish_replay_inputs": round(stored - prepared, 5),
        "fit_and_save": round(perf_counter() - stored, 5)},
        "resources_after_fit": meter.snapshot(), "incremental_bytes": fit_result["incremental_bytes"] + bundle_bytes}


def _saved_replay(scope_name, ref, scores, meta, tape, scenario, passive, impl, *, cutoff, sector_neutral=False):
    # Merge variants/reruns which actually generated an identical execution signal.
    h = hashlib.sha256()
    for r in scores:
        h.update(storage.encode([r["sample_id"], r["fold"], r["model_ready"],
                                 None if passive else r["prediction"],
                                 None if passive else r.get("missing_reason")]) + b"\n")
    key = {"execution_inputs": ref["execution_inputs"], "signal": h.hexdigest(), "cutoff": cutoff,
           "cost": scenario, "passive": passive, "sector_neutral": sector_neutral, "initial_cash": CONFIG["initial_cash_usd"],
           "implementation": impl}
    folder = LAYOUT.path("results", scope_name, "replays", storage.digest(key))
    def build(temp):
        out = replay.replay_scores(scores, meta, tape, initial_cash=CONFIG["initial_cash_usd"],
                                   scenario=scenario, passive=passive, sector_neutral=sector_neutral, cutoff=cutoff)
        contributions = attribution.account_contributions(out["journal"], tape, meta, out["metrics"])
        _artifact(temp, {"identity": key, "metrics": out["metrics"]},
                  {name + ".jsonl": out[name] for name in ("trace", "journal", "curve")},
                  {"contributions.json": contributions})
    created = storage.publish(folder, build)
    members = ("trace.jsonl", "journal.jsonl", "curve.jsonl", "contributions.json")
    manifest = _verified_manifest(folder, members)
    if manifest["identity"] != key:
        raise ValueError("Replay identity mismatch")
    artifact = Path("replays") / folder.name
    return {"artifact": str(artifact), "metrics": manifest["metrics"],
            "contributions": str(artifact / "contributions.json")}, _payload_bytes(folder, members) if created else 0


def _position_execution_admission(folder, scope, bundle_id, cutoff):
    """Validate physical-domain evidence before hashing or reading execution rows."""
    import sqlite3
    from contextlib import closing

    manifest = storage.read(layout.safe_child(folder, "manifest.json"))
    if manifest.get("id") != bundle_id:
        raise ValueError("execution input identity differs from its manifest")
    expected_kind = "real" if scope == "development" else "synthetic"
    admission = manifest.get("admission")
    if admission is not None:
        if (admission.get("scope") != scope or admission.get("kind") != expected_kind
                or not admission.get("delivery_id") or data._day(admission["cutoff"]) > cutoff):
            raise ValueError("execution admission does not match the T7 scope or cutoff")
        return admission

    # Earlier immutable bundles only recorded their payload ID. The original completed
    # fit bound that ID to an admitted source and cutoff before any execution replay.
    db = LAYOUT.path("training", scope, "research_trials.sqlite3")
    if db.is_file():
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
            record = connection.execute("""
                SELECT json_extract(d.spec, '$.cutoff'), json_extract(d.spec, '$.delivery_id')
                FROM designs d JOIN attempts a ON a.design_id=d.id
                WHERE d.stage='fit' AND a.status='completed'
                  AND json_extract(d.spec, '$.protocol.target')='T3'
                  AND json_extract(a.result, '$.execution_inputs')=?
                  AND json_extract(a.result, '$.scope')=? AND json_extract(a.result, '$.kind')=?
                  AND json_extract(d.spec, '$.cutoff')<=?
                ORDER BY json_extract(d.spec, '$.cutoff') LIMIT 1
            """, (bundle_id, scope, expected_kind, cutoff)).fetchone()
        if record and record[1] and data._day(record[0]) <= cutoff:
            return dict(scope=scope, kind=expected_kind, cutoff=record[0], delivery_id=record[1])
    raise ValueError("execution bundle lacks a matching frozen scope and cutoff receipt")


def evaluate_position(*, scope_name, execution_inputs, run_id, account_id, variant, scenario,
                      execution_model=account.VOLUME_CAPPED, execution=None, reproduce=False, t4_runtime=None):
    """Replay a chosen T7 allocation against an admitted execution bundle, without fitting models."""
    import re
    from . import t7_position

    if (scope_name not in ("engineering", "development") or scenario not in t7_position.POSITION_COSTS
            or execution_model not in account.EXECUTION_MODELS
            or not account_id or variant not in t7_position.VARIANTS
            or not re.fullmatch("[0-9a-f]{64}", execution_inputs)):
        raise ValueError("invalid position replay scope, scenario, selection or execution identity")
    limit = min(data._day(CUTOFF), data.HARD_STOP)
    position = replay.position_receipt(LAYOUT, scope_name, run_id, cutoff=limit)
    folder = LAYOUT.path("results", scope_name, "execution_inputs", execution_inputs)
    admission = _position_execution_admission(folder, scope_name, execution_inputs, position["cutoff"])
    # Either physical source may have an earlier cutoff. Without certified narrower
    # partitions it is unsafe to inspect the broader source looking for matching days.
    if data._day(admission["cutoff"]) != position["cutoff"]:
        raise ValueError("T7 and execution inputs need a common frozen cutoff before row access")
    spec = dict(schema="t7-position-account-replay-v2", scope=scope_name, execution_inputs=execution_inputs,
                admission=admission, position_run=run_id, position_checksum=position["sha256"],
                account_id=account_id, variant=variant, scenario=scenario, costs=t7_position.POSITION_COSTS[scenario],
                execution_model=execution_model,
                initial_cash=CONFIG["initial_cash_usd"], implementation=_implementation(
                    "pipeline", "replay", "account", "attribution", "t7_position", "t7_plan"))
    if t4_runtime is not None:
        from . import t4_routing
        if not execution or execution["timing"] != t4_routing.GROUPED:
            raise ValueError("T4 runtime requires grouped minute execution")
        spec["t4_runtime"] = t4_routing.core.runtime_identity(t4_runtime)
    if variant in t7_position.THEORY_VARIANTS:
        if execution is not None:
            raise ValueError("Theory V1 uses scheduled execution only")
        spec["implementation"].update(_implementation("t7_review", "t7_theory", "t7_v1"))
    if execution is not None:
        from . import m4_intraday
        checked = m4_intraday.policy(execution["timing"], execution["holding"], execution["rules"],
                                     position["cutoff"], protection=execution.get("protection"))
        if execution != checked or execution_model != account.VOLUME_CAPPED:
            raise ValueError("Invalid frozen T4/T5 policy, clock or execution model")
        spec["execution"] = execution
        spec["implementation"].update(_implementation(*m4_intraday.MEMBERS))
        if "protection" in execution:
            spec["implementation"].update(_implementation(*m4_intraday.T6_MEMBERS))
    identity = storage.digest(spec)
    output = LAYOUT.path("results", scope_name, "replays", identity)
    names = ("plans.jsonl", "trace.jsonl", "journal.jsonl", "curve.jsonl", "contributions.json")

    def calculate():
        rows = storage.read_lines(folder / "roster.jsonl")
        meta = {row["sample_id"]: row for row in rows}
        if len(meta) != len(rows):
            raise ValueError("duplicate frozen position replay sample ID")
        # T7 still owns all targets. Explicit minute inputs must reproduce their frozen routes.
        if execution and scope_name == "development":
            from . import t4_backtest
            for row in rows:
                if row.get("execution_day") is not None:
                    t4_backtest.verify(row, position["cutoff"])
        panel = (dict(row, fold=1) for row in rows)
        tape = storage.read_lines(folder / "tape.jsonl")
        out = replay.replay_t7_publication(panel, meta, tape, project=LAYOUT, scope=scope_name,
                                           run_id=run_id, account_id=account_id, variant=variant,
                                           initial_cash=spec["initial_cash"], scenario=scenario,
                                           cutoff=position["cutoff"], expected_sha256=spec["position_checksum"],
                                           execution_model=execution_model, execution=execution, t4_runtime=t4_runtime)
        contributions = attribution.account_contributions(out["journal"], tape, meta, out["metrics"])
        return out, contributions

    def build(temp):
        out, contributions = calculate()
        _artifact(temp, {"identity": spec, "metrics": out["metrics"]},
                  {k + ".jsonl": out[k] for k in ("plans", "trace", "journal", "curve")},
                  {"contributions.json": contributions})

    registration = {"protocol_id": identity, "fit_identity": {"run_id": run_id}, "protocol": spec}
    with study.track(_study_scope(scope_name), "evaluation", registration) as trial:
        inputs = _verified_manifest(folder, ("roster.jsonl", "tape.jsonl"), execution_id=execution_inputs)
        if inputs["id"] != execution_inputs:
            raise ValueError("execution input identity mismatch")
        if reproduce and not output.is_dir():
            raise ValueError("Reproduction requires an existing replay")
        created = storage.publish(output, build)
        if not created:
            source = LAYOUT.path("results", scope_name, "t7_position", run_id, "targets.jsonl")
            if storage.file_hash(source) != position["sha256"]:
                raise ValueError("T7 publication changed since account replay")
        result = _verified_manifest(output, names)
        if result.get("identity") != spec:
            raise ValueError("T7 account replay identity mismatch")
        if reproduce:
            rerun, contributions = calculate()
            for component in ("plans", "trace", "journal", "curve"):
                check = hashlib.sha256()
                for row in rerun[component]:
                    check.update(storage.encode(row) + b"\n")
                if check.hexdigest() != result["files"][component+".jsonl"]:
                    raise ValueError("Recomputed account differs: " + component)
            if (storage.digest(rerun["metrics"]) != storage.digest(result["metrics"])
                    or storage.digest(contributions) != storage.digest(storage.read(output/"contributions.json"))):
                raise ValueError("Recomputed metrics or attribution differ")
        trial.result = {"replay_id": identity, "fit_count": 0, "reproduced": reproduce}
    return dict(status="position_replay_complete", scope=scope_name, replay_id=identity,
                replay_path=str(output), metrics=result["metrics"], created=created,
                fit_count=0, incremental_bytes=_payload_bytes(output, names) if created else 0)


def _attach_traces(scope_name, cases, accounts):
    wanted = {v["sample_id"] for v in cases.values() if v}
    traces = {}
    import json
    for variant, entry in accounts.items():
        if variant not in ("A", "B"):
            continue
        with LAYOUT.path("results", scope_name, entry["artifact"], "trace.jsonl").open("rb") as stream:
            for line in stream:
                r = json.loads(line)
                if r.get("sample_id") in wanted:
                    traces.setdefault(r["sample_id"], {}).setdefault(variant, []).append(r)
    for case in cases.values():
        if case:
            case["normal_cost_account_traces"] = traces.get(case["sample_id"], {})


def evaluate(ref, meter, *, fixed_weight=study.PLANNED_FIXED_WEIGHT):
    if (ref["scope"], ref["kind"]) not in (("engineering", "synthetic"), ("development", "real")):
        raise ValueError("Invalid evaluation scope")
    for key in ("run_id", "execution_inputs"):
        if len(ref[key]) != 64 or any(c not in "0123456789abcdef" for c in ref[key]):
            raise ValueError("Invalid local artifact identity")
    if not math.isfinite(fixed_weight) or not 0 <= fixed_weight <= 1:
        raise ValueError("Fixed weight must be within [0, 1]")
    scope_name = ref["scope"]
    training = _study_scope(scope_name)
    identity = {k: ref[k] for k in ("run_id", "scope", "kind", "execution_inputs")}
    spec = {"fit_identity": identity, "registered_fit": ref.get("registered_fit"),
            "fixed_weight": float(fixed_weight), "protocol_id": storage.digest(_protocol())}
    with study.track(training, "evaluation", spec, planned_fit=ref.get("registered_fit"), weight=fixed_weight) as trial:
        result = _evaluate(ref, scope_name, meter, fixed_weight, trial)
        trial.result = {"report": result["report"]}
    result["study_totals"] = study.summary(training)
    storage.atomic_write(LAYOUT.path("results", scope_name, "last_evaluation.json"), result)
    return result


def _evaluate(ref, scope_name, meter, fixed_weight, trial):
    start = perf_counter()
    folder = LAYOUT.path("results", scope_name, "execution_inputs", ref["execution_inputs"])
    cutoff = _position_execution_admission(folder, scope_name, ref["execution_inputs"],
                                           min(CUTOFF, data.HARD_STOP))["cutoff"]
    if _verified_manifest(folder, ("roster.jsonl", "tape.jsonl"))["id"] != folder.name:
        raise ValueError("Execution input identity mismatch")
    meta = {r["sample_id"]: r for r in storage.read_lines(folder / "roster.jsonl")}
    tape = storage.read_lines(folder / "tape.jsonl")
    result = methods.evaluate_methods(LAYOUT.path("training", scope_name, "models", "runs", ref["run_id"]),
                                      fixed_weight=fixed_weight, result_store=LAYOUT.path("results", scope_name, "models"))
    scores = result.pop("predictions")
    if fixed_weight != 0.5:
        scores["fixed"] = scores.pop("equal")
    if result["fit_count"] != 0:
        raise RuntimeError("Evaluation invoked fitting")
    predictive = evaluation.prediction_report(scores, meta)
    scored = perf_counter()
    outcomes, attribution, sector_comparison = {}, {}, {}
    new_count = 0
    new_bytes = 0
    impl = _implementation("account", "replay", "attribution")
    available_assets = {r["asset"] for r in tape}
    simple = [{**r, "prediction": meta[r["sample_id"]]["baseline"] if r["model_ready"] else None,
               "missing_reason": "" if r["model_ready"] and meta[r["sample_id"]]["baseline"] is not None
               else "simple_signal_unavailable"} for r in scores["A"]]
    for scenario in ("normal", "high"):
        variants = {k: (v, None) for k, v in scores.items()}
        for etf in ("SPY", "QQQ"):
            if etf in available_assets:
                variants[etf] = (scores["A"], etf)
        group = {}
        for name, (rows, passive) in variants.items():
            entry, size = _saved_replay(scope_name, ref, rows, meta, tape, scenario, passive, impl, cutoff=cutoff)
            group[name] = entry
            new_count += int(size > 0)
            new_bytes += size
        outcomes[scenario] = group
        attribution[scenario] = evaluation.account_differences(group)
        neutral = {}
        for name, rows in {**scores, "past_20_session_peer_strength": simple}.items():
            entry, size = _saved_replay(scope_name, ref, rows, meta, tape, scenario, None,
                                        impl, cutoff=cutoff, sector_neutral=True)
            neutral[name] = entry
            new_count += int(size > 0)
            new_bytes += size
        sector_comparison[scenario] = {"accounts": neutral, "changes_vs_A": evaluation.account_differences(neutral)}
    _attach_traces(scope_name, predictive["examples"], outcomes["normal"])
    unavailable = {}
    for scenario in outcomes:
        for allocation, group in (("unrestricted", outcomes[scenario]),
                                  ("fixed_sectors", sector_comparison[scenario]["accounts"])):
            for name, entry in group.items():
                metrics = entry["metrics"]
                if metrics["evaluation_status"] == "not_evaluable":
                    unavailable[f"{scenario}/{allocation}/{name}"] = metrics["evaluation_issues"]
        for etf in sorted({"SPY", "QQQ"} - available_assets):
            unavailable[f"{scenario}/unrestricted/{etf}"] = ["benchmark_tape_absent"]
    spec = {**ref, "study_evaluation_id": trial.key, "fixed_weight": fixed_weight, "initial_cash": CONFIG["initial_cash_usd"],
            "cutoff": cutoff,
            "implementation": _implementation("pipeline", "evaluation", "replay", "account", "attribution", "methods")}
    report = {"identity": spec, "research_use": "engineering_fixture" if ref["kind"] == "synthetic" else "development_only",
              "selection": {"classification": trial.classification, "primary_endpoint": study.PRIMARY,
                            "independent_test_evidence": False, "automatic_model_adoption": False},
              "replay_reference_base": {"role": "results", "scope": scope_name},
              "prediction": predictive, "accounts": outcomes, "changes_vs_A": attribution,
              "fixed_sector_budgets": sector_comparison, "accounts_unavailable": unavailable,
              "unavailable_passive_benchmarks": sorted({"SPY", "QQQ"} - available_assets),
              "combination": result, "fixed_variant_label": "equal" if fixed_weight == 0.5 else "fixed",
              "population": "All historical eligible samples; common support reported separately",
              "costs": "Engineering normal/high execution proxies. See account.COST_SCENARIOS."}
    path = LAYOUT.path("analysis", scope_name, "reports", storage.digest(spec) + ".json")
    if path.exists():
        if storage.read(path) != report:
            raise ValueError("Different evaluation for identical inputs and implementation")
    else:
        storage.atomic_write(path, report)
        new_bytes += path.stat().st_size
    receipt = {"incremental_bytes": new_bytes, "reference": ref, "report": str(path), "common_rows": predictive["common_rows"],
               "fit_count": 0, "study_classification": trial.classification, "new_replays": new_count, "fixed_weight": fixed_weight, "accounts_unavailable": unavailable,
               "timing_s": {"load_blend_score": round(scored-start, 5),
                            "accounts_and_attribution": round(perf_counter()-scored, 5)},
               "resources": meter.snapshot()}
    return receipt
