"""Ticket 001 orchestration. Evaluation reads compact replay inputs and saved OOF only."""
import hashlib
import math
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from . import account, attribution, data, evaluation, methods, replay, storage, study

ROOT = Path(__file__).resolve().parents[1]
CONFIG = storage.read(ROOT / "config" / "project.json")
CUTOFF = CONFIG["development_end_exclusive"]
VAR = ROOT / CONFIG["artifacts"]


def _implementation(*names):
    return {n: storage.file_hash(Path(__file__).parent / (n + ".py")) for n in names}


def _verify_files(folder, manifest):
    for name, checksum in manifest["files"].items():
        if storage.file_hash(folder / name) != checksum:
            raise ValueError(f"Artifact failed integrity check: {folder / name}")


def _artifact(folder, payload, lists, documents=None):
    for key, items in lists.items():
        storage.write_lines(folder / key, items)
    documents = documents or {}
    for name, value in documents.items():
        storage.write(folder / name, value)
    manifest = {**payload, "files": {name: storage.file_hash(folder / name) for name in (*lists, *documents)}}
    storage.write(folder / "manifest.json", manifest)


def status():
    out = data.preflight(CONFIG["data_root"], cutoff=CUTOFF)
    if out["ready"] and out.get("kind") != "real":
        out.update(ready=False, status="waiting_for_real_data", missing=["real development delivery"])
    if not out["ready"]:
        normalized = Path(CONFIG["data_root"]) / "training-input"
        out["delivery_tables_present"] = {role: any(
            p.suffix.lower() in (".csv", ".parquet") for p in (normalized / role).glob("*")
        ) for role in ("calendar", "universe", "prices")}
    return {**out, "brief": CONFIG["brief"], "source_root": str(ROOT),
            "data_root": CONFIG["data_root"], "artifacts": str(VAR), "target": CONFIG["first_target"],
            "real_training_started_by_status": False,
            "registered_development": study.summary(VAR / "development")}


def _bundle(scope, rows, tape):
    keys = ("sample_id", "asset", "decision_at", "available_at", "end_at", "benchmark",
            "sector", "market", "trade_eligible", "baseline", "rank")
    meta = [{k: r[k] for k in keys} for r in rows]
    h = hashlib.sha256()
    for collection in (meta, tape):
        for row in collection:
            h.update(storage.encode(row) + b"\n")
        h.update(b"\n")
    folder = scope / "execution_inputs" / h.hexdigest()
    storage.publish(folder, lambda temp: _artifact(temp, {"id": folder.name}, {
        "roster.jsonl": meta, "tape.jsonl": tape
    }))
    return folder.name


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
    scope = VAR / scope_name
    pf = data.preflight(data_root, cutoff=CUTOFF)
    kind = "synthetic" if scope_name == "engineering" else "real"
    if not pf["ready"] or pf.get("kind") != kind:
        raise ValueError("Data preflight: " + str(pf))
    spec = {"delivery_id": pf["delivery_id"], "cutoff": pf["cutoff"], "protocol": _protocol()}
    with study.track(scope, "fit", spec) as trial:
        result = _fit(scope, kind, data_root, meter, block_size, spec)
        ref = result["reference"]
        trial.result = dict(ref)
        ref["registered_fit"] = trial.key
    storage.atomic_write(scope / "last_fit.json", ref)
    return result


def _fit(scope, kind, data_root, meter, block_size, spec):
    start = perf_counter()
    cutoff = spec["cutoff"]
    old_size = storage.tree_bytes(scope)
    rows, tape = data.prepare_t3(data_root, cutoff=cutoff, block_size=block_size)
    prepared = perf_counter()
    if {r["delivery_id"] for r in rows} != {spec["delivery_id"]}:
        raise ValueError("Delivery changed after study registration")
    bundle_id = _bundle(scope, rows, tape)
    del tape
    stored = perf_counter()
    fit_result = methods.run_methods(
        rows, scope / "models", data_version=rows[0]["delivery_id"],
        feature_version=rows[0]["feature_version"], label_version="T3-5-session-relative-v1",
        cutoff=cutoff, min_train_dates=CONFIG["first_train_dates"], fold_dates=CONFIG["fold_dates"],
        resource_snapshot=meter.snapshot,
    )
    del rows
    run_id = Path(fit_result["run_dir"]).name
    ref = {"scope": scope.name, "run_id": run_id, "execution_inputs": bundle_id, "kind": kind}
    return {**fit_result, "reference": ref, "timing_s": {
        "read_and_prepare": round(prepared - start, 5),
        "publish_replay_inputs": round(stored - prepared, 5),
        "fit_and_save": round(perf_counter() - stored, 5)},
        "resources_after_fit": meter.snapshot(), "incremental_bytes": storage.tree_bytes(scope) - old_size}


def _saved_replay(scope, ref, scores, meta, tape, scenario, passive, impl, *, sector_neutral=False):
    # Merge variants/reruns which actually generated an identical execution signal.
    h = hashlib.sha256()
    for r in scores:
        h.update(storage.encode([r["sample_id"], r["fold"], r["model_ready"],
                                 None if passive else r["prediction"],
                                 None if passive else r.get("missing_reason")]) + b"\n")
    key = {"execution_inputs": ref["execution_inputs"], "signal": h.hexdigest(),
           "cost": scenario, "passive": passive, "sector_neutral": sector_neutral, "initial_cash": CONFIG["initial_cash_usd"],
           "implementation": impl}
    folder = scope / "replays" / storage.digest(key)
    def build(temp):
        out = replay.replay_scores(scores, meta, tape, initial_cash=CONFIG["initial_cash_usd"],
                                   scenario=scenario, passive=passive, sector_neutral=sector_neutral)
        contributions = attribution.account_contributions(out["journal"], tape, meta, out["metrics"])
        _artifact(temp, {"identity": key, "metrics": out["metrics"]},
                  {name + ".jsonl": out[name] for name in ("trace", "journal", "curve")},
                  {"contributions.json": contributions})
    created = storage.publish(folder, build)
    manifest = storage.read(folder / "manifest.json")
    if manifest["identity"] != key:
        raise ValueError("Replay identity mismatch")
    _verify_files(folder, manifest)
    return {"artifact": str(folder.relative_to(scope)), "metrics": manifest["metrics"],
            "contributions": str((folder / "contributions.json").relative_to(scope))}, created


def _attach_traces(scope, cases, accounts):
    wanted = {v["sample_id"] for v in cases.values() if v}
    traces = {}
    import json
    for variant, entry in accounts.items():
        if variant not in ("A", "B"):
            continue
        with (scope / entry["artifact"] / "trace.jsonl").open("rb") as stream:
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
    scope = VAR / ref["scope"]
    identity = {k: ref[k] for k in ("run_id", "scope", "kind", "execution_inputs")}
    spec = {"fit_identity": identity, "registered_fit": ref.get("registered_fit"),
            "fixed_weight": float(fixed_weight), "protocol_id": storage.digest(_protocol())}
    with study.track(scope, "evaluation", spec, planned_fit=ref.get("registered_fit"), weight=fixed_weight) as trial:
        result = _evaluate(ref, scope, meter, fixed_weight, trial)
        trial.result = {"report": result["report"]}
    result["study_totals"] = study.summary(scope)
    storage.atomic_write(scope / "last_evaluation.json", result)
    return result


def _evaluate(ref, scope, meter, fixed_weight, trial):
    start = perf_counter()
    folder = scope / "execution_inputs" / ref["execution_inputs"]
    manifest = storage.read(folder / "manifest.json")
    _verify_files(folder, manifest)
    meta = {r["sample_id"]: r for r in storage.read_lines(folder / "roster.jsonl")}
    tape = storage.read_lines(folder / "tape.jsonl")
    result = methods.evaluate_methods(scope / "models" / "runs" / ref["run_id"], fixed_weight=fixed_weight)
    scores = result.pop("predictions")
    if fixed_weight != 0.5:
        scores["fixed"] = scores.pop("equal")
    if result["fit_count"] != 0:
        raise RuntimeError("Evaluation invoked fitting")
    predictive = evaluation.prediction_report(scores, meta)
    scored = perf_counter()
    outcomes, attribution, sector_comparison = {}, {}, {}
    new_count = 0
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
            entry, created = _saved_replay(scope, ref, rows, meta, tape, scenario, passive, impl)
            group[name] = entry
            new_count += int(created)
        outcomes[scenario] = group
        attribution[scenario] = evaluation.account_differences(group)
        neutral = {}
        for name, rows in {**scores, "past_20_session_peer_strength": simple}.items():
            entry, created = _saved_replay(scope, ref, rows, meta, tape, scenario, None,
                                           impl, sector_neutral=True)
            neutral[name] = entry
            new_count += int(created)
        sector_comparison[scenario] = {"accounts": neutral, "changes_vs_A": evaluation.account_differences(neutral)}
    _attach_traces(scope, predictive["examples"], outcomes["normal"])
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
            "implementation": _implementation("pipeline", "evaluation", "replay", "account", "attribution", "methods")}
    report = {"identity": spec, "research_use": "engineering_fixture" if ref["kind"] == "synthetic" else "development_only",
              "selection": {"classification": trial.classification, "primary_endpoint": study.PRIMARY,
                            "independent_test_evidence": False, "automatic_model_adoption": False},
              "prediction": predictive, "accounts": outcomes, "changes_vs_A": attribution,
              "fixed_sector_budgets": sector_comparison, "accounts_unavailable": unavailable,
              "unavailable_passive_benchmarks": sorted({"SPY", "QQQ"} - available_assets),
              "combination": result, "fixed_variant_label": "equal" if fixed_weight == 0.5 else "fixed",
              "population": "All historical eligible samples; common support reported separately",
              "costs": "Engineering normal/high execution proxies. See account.COST_SCENARIOS."}
    path = scope / "reports" / (storage.digest(spec) + ".json")
    if path.exists():
        if storage.read(path) != report:
            raise ValueError("Different evaluation for identical inputs and implementation")
    else:
        storage.atomic_write(path, report)
    receipt = {"reference": ref, "report": str(path), "common_rows": predictive["common_rows"],
               "fit_count": 0, "study_classification": trial.classification, "new_replays": new_count, "fixed_weight": fixed_weight, "accounts_unavailable": unavailable,
               "timing_s": {"load_blend_score": round(scored-start, 5),
                            "accounts_and_attribution": round(perf_counter()-scored, 5)},
               "resources": meter.snapshot()}
    return receipt
