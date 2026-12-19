"""T2 development admission, shared Ridge fitting and within-parent OOF rankings."""
from collections import Counter, defaultdict
from contextlib import closing
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
import json
import sqlite3
from time import perf_counter

from . import data, evaluation, layout, methods, pipeline, registry, storage, study, t1_fit, t2_samples


def _state(project, scope, config):
    if scope not in ("development", "engineering"):
        raise ValueError("Invalid development scope")
    root = (layout.safe_child(project.data) if scope == "development" else
            project.path("training", scope, "fixtures", "t2"))
    state = t2_samples.preflight(root, cutoff=config["development_end_exclusive"])
    kind = "real" if scope == "development" else "synthetic"
    if state["ready"] and state.get("kind") != kind:
        state.update(ready=False, status="wrong_delivery_kind", missing=[kind + " delivery"])
    return root, {**state, "target": "T2", "scope": scope, "data_root": str(root)}


def _t1_reference(project, scope, identity, cutoff, *, historical=False):
    """Use only a completed T1 run on the identical frozen feed and development cutoff."""
    path = project.path("training", scope, "research_trials.sqlite3")
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        match = db.execute("""
            SELECT json_extract(a.result, '$.runs.own_return'),
                   json_extract(a.result, '$.primary_forecasts.own_return')
            FROM designs d JOIN attempts a ON a.design_id=d.id
            WHERE d.stage='fit' AND a.status='completed'
              AND json_extract(a.result, '$.target')='T1'
              AND (json_extract(d.spec, '$.delivery_id')=? OR json_extract(a.result, '$.delivery_id')=?)
              AND json_extract(d.spec, '$.cutoff')=?
            ORDER BY a.id DESC LIMIT 1""", (identity, identity, cutoff)).fetchone()
    if not match or not match[0]:
        return None
    run = project.path("training", scope, "t1", "models", "runs", match[0])
    plan = storage.read(layout.safe_child(run, "manifest.json"))
    if storage.digest(plan) != run.name:
        raise ValueError("Invalid T1 OOF plan identity")
    label_version = "t1-historical-5d-own_return-v1" if historical else "t1-5d-own_return-v1"
    reference = dict(run_id=run.name, dataset_id=plan["dataset"], output="own_return", source_output="own_return",
                     label_version=label_version, benchmark="self")
    if match[1]:
        reference["primary_forecast"] = json.loads(match[1])
    return reference


def _score(project, scope, run, results, plan, metadata, reference):
    """Stream ordered T2 and T1 records. Only one timestamp's forecasts need RAM."""
    method, = methods.list_methods("T2")
    key = {"run": run.name, "t1": reference,
           "scoring": pipeline._implementation("t2_training", "evaluation", "t1_fit")}
    directory = project.path("results", scope, "t2", "scores", storage.digest(key))
    def predictions():
        for fold in range(plan["fold_count"]):
            folder = layout.safe_child(run, method, f"fold-{fold:05d}")
            _, blob = methods._read_fold(folder, run.name, method, fold, result_store=results)
            yield from methods._read_rows(blob)

    def build(temp):
        t1 = t1_fit.iter_oof(project, scope, reference) if reference else ()
        t1_by_day = groupby(t1, key=lambda r: r["decision_at"])
        t1_date, t1_group = next(t1_by_day, (None, ()))
        totals = defaultdict(lambda: [0.0, 0])
        n_oof = n_common = n_t1 = n_comparable = 0
        aligned = zip(methods._read_rows(metadata), predictions(), strict=True)
        for day, panel in groupby(aligned, key=lambda pair: pair[0]["decision_at"]):
            while t1_date is not None and t1_date < day:
                t1_date, t1_group = next(t1_by_day, (None, ()))
            upstream = {}
            if t1_date == day:
                upstream = {(r["asset"], r["available_at"], r["end_at"], r["unit"]): r["prediction"]
                            for r in t1_group if r["prediction"] is not None}
            panels = defaultdict(lambda: defaultdict(list))
            for entry, forecast in panel:
                if forecast["sample_id"] != entry["sample_id"] or forecast["target"] != "T2":
                    raise ValueError("T2 evaluation input and OOF identities differ")
                value, actual = forecast["prediction"], entry["y"]
                n_oof += int(value is not None)
                if value is None or actual is None or entry["simple_baseline"] is None:
                    continue
                n_common += 1
                parent = entry["benchmark"]
                scores = panels[parent]
                scores["ridge"].append((value, actual))
                scores["relative_strength_20_sessions"].append((entry["simple_baseline"], actual))
                clock = (entry["available_at"], entry["end_at"], entry["unit"])
                sector_forecast = upstream.get((entry["asset"], *clock))
                parent_forecast = upstream.get((parent, *clock))
                if sector_forecast is not None and parent_forecast is not None:
                    n_t1 += 1
                    scores["ridge_paired_with_t1"].append((value, actual))
                    scores["t1_oof_own_return_difference"].append((sector_forecast-parent_forecast, actual))
            for scores in panels.values():
                for name, pairs in scores.items():
                    corr = evaluation.rank_ic(pairs)
                    if corr is not None:
                        totals[name][0] += corr
                        totals[name][1] += 1
                n_comparable += int(len(scores["ridge"]) >= 2)
        report = {"oof_predictions": n_oof, "paired_mature_rows": n_common, "comparable_parent_dates": n_comparable,
                  "mean_rank_ic_by_parent_date": {k: {"mean": v / n, "panels": n} for k,(v,n) in totals.items()},
                  "matching_t1_rows": n_t1, "t1_run": reference["run_id"] if reference else None}
        if not n_common:
            raise ValueError("No dual-frequency T2 samples with a scored walk-forward forecast")
        storage.write(temp / "report.json", report)
        storage.write(temp / "manifest.json", {"key": key, "sha256": storage.file_hash(temp / "report.json")})
    created = storage.publish(directory, build)
    report = layout.safe_child(directory, "report.json")
    if storage.read(layout.safe_child(directory, "manifest.json")) != {"key": key, "sha256": storage.file_hash(report)}:
        raise ValueError("Invalid T2 score receipt")
    return storage.read(report), methods._new_bytes(directory) if created else 0


def train(project, scope, config, meter, *, historical=False, snapshot=None, label_index=None):
    if label_index is not None and not historical:
        raise ValueError("A versioned T2 label index requires historical replay")
    root = project.data
    if historical:
        if scope != "development":
            raise ValueError("T2 historical replay is a development workflow")
        from . import t2_history
        state = t2_history.preflight(project, config["development_end_exclusive"], snapshot, label_index=label_index)
    else:
        root, state = _state(project, scope, config)
    if not state["ready"]:
        receipt = {**state, "training_started": False, "observations_read": 0, "fit_count": 0, "final_fit_count": 0}
        folder = project.path("training", scope, "t2", "admission", storage.digest(receipt))
        storage.publish(folder, lambda tmp: storage.write(tmp / "receipt.json", receipt))
        path = layout.safe_child(folder, "receipt.json")
        if storage.read(path) != receipt:
            raise ValueError("T2 admission receipt failed verification")
        return {**receipt, "receipt": str(path)}, 2
    names = state["feature_names"]
    protocol = {**registry.describe("T2"), "feature_names": names, "feature_version": state.get("feature_version", t2_samples.FEATURE_VERSION),
                "label_version": t2_samples.LABEL_VERSION, "first_train_dates": config["first_train_dates"],
                "fold_dates": config["fold_dates"], "scoring": "within_parent_date_rank_ic",
                "resources": config.get("t2_resource_limits", {}), "threads": 1,
                "versions": {p: version(p) for p in ("numpy", "scikit-learn", "pyarrow", "joblib")},
                "implementation": pipeline._implementation("data", "minutes", "labels", "t1_samples", "t2_samples",
                                                           "methods", "t1_fit", "t2_training", "evaluation")}
    if historical:
        protocol["source_binding"] = state["source_binding"]
        protocol["implementation"].update(pipeline._implementation("t2_history", "t1_history_panel"))
    cutoff = state["cutoff"]
    spec = {"delivery_id": state["delivery_id"], "cutoff": cutoff, "protocol": protocol}
    training = project.scope("training", scope)
    for suffix in ("", "-journal", "-wal", "-shm"):
        layout.safe_child(training, "research_trials.sqlite3" + suffix)
    with study.track(training, "fit", spec) as trial:
        observer = t1_fit._FoldMeter(meter, training, protocol["resources"], scope == "development")
        start = perf_counter()
        rows = t2_history.prepare(project, state) if historical else t2_samples.prepare_t2(root, cutoff=cutoff)
        prepared = perf_counter()
        if not rows or any(r["delivery_id"] != spec["delivery_id"] or r["target"] != "T2" for r in rows):
            raise ValueError("T2 input differs from the registered delivery")
        eligible = Counter()
        missing = Counter()
        features = {}
        for r in rows:
            if not r.get("missing_reason") and r.get("features") is not None:
                if len(r["features"]) != len(names) or r["minute_member_count"] < 1:
                    raise ValueError("T2 feature contract requires daily inputs and observed minutes")
                features[r["sample_id"]] = r["features"]
                if r["y"] is not None:
                    eligible[r["asset"]] += 1
            if r.get("missing_reason") or r.get("label_missing_reason"):
                missing[(r.get("missing_reason") or r.get("label_missing_reason"))] += 1
        if sum(eligible.values()) < 2:
            raise ValueError("Too few mature T2 rows with both daily and published minute features")
        coverage = {"scheduled_rows": len(rows), "eligible_rows": sum(eligible.values()),
                    "eligible_by_sector": dict(eligible), "missing_reasons": dict(missing),
                    "first_decision": min(r["decision_at"] for r in rows), "last_decision": max(r["decision_at"] for r in rows),
                    "minute_partitions": state.get("minute_partitions")}
        results = project.path("results", scope, "t2", "models")
        method, = methods.list_methods("T2")
        fitted = methods.run_methods(rows, project.path("training", scope, "t2", "models"), result_store=results,
                methods=(method,), data_version=spec["delivery_id"], cutoff=cutoff,
                min_train_dates=protocol["first_train_dates"], fold_dates=protocol["fold_dates"],
                resource_snapshot=observer.snapshot)
        del rows
        run = Path(fitted["run_dir"])
        plan = storage.read(layout.safe_child(run, "manifest.json"))
        metadata = layout.safe_child(results, "datasets", plan["dataset"], "evaluation_inputs.jsonl")
        representative = t1_fit._representative(run, results, fitted)
        reference = _t1_reference(project, scope, state["dual_frequency_id"], cutoff, historical=historical)
        scores, score_bytes = _score(project, scope, run, results, plan, metadata, reference)
        final = t1_fit._final(project, scope, t2_samples.LABEL_VERSION, plan, metadata, features, cutoff, observer, target="T2")
        if final["train_rows"] != coverage["eligible_rows"]:
            raise ValueError("T2 final fit omitted eligible mature samples")
        trial.result = {"target": "T2", "run": run.name, "dataset": plan["dataset"], "model_sha256": final["model_sha256"]}
        result = {**trial.result, "status": scope + "_fit_complete", "study_id": trial.key,
                  "delivery_id": spec["delivery_id"], "cutoff": cutoff, "coverage": coverage, "scores": scores,
                  "feature_names": names, "fit_count": fitted["fit_count"] + final["fit_count"],
                  "final_fit_count": final["fit_count"], "model": final["model_path"], "reload_verified": final["reload_verified"],
                  "incremental_bytes": fitted["incremental_bytes"] + final["incremental_bytes"] + score_bytes,
                  "representative_fold": representative, "resources": observer.snapshot(),
                  "prepare_seconds": round(prepared-start, 4), "fit_and_score_seconds": round(perf_counter()-prepared, 4)}
        if historical:
            result.update(status="historical_replay_fit_complete", evidence_mode=state["evidence_mode"],
                          source_binding=state["source_binding"], eligible_for_certified_pit_or_live_use=False)
        receipt = project.path("training", scope, "t2", "attempts", f"{trial.attempt}.json")
        storage.atomic_write(receipt, result)
    return {**result, "receipt": str(receipt)}, 0
