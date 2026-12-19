"""T4 development training and engineering acceptance on the same paired-order path."""
from collections import Counter
from contextlib import ExitStack
from datetime import date
import gzip
import hashlib
from importlib.metadata import version
import json
from itertools import islice
from pathlib import Path
import shutil
import tempfile
import tracemalloc

from . import methods, pipeline, registry, storage, study
from .layout import safe_child
from .resources import JobMeter


def _lines(path):
    if isinstance(path, tuple):
        for part in path:
            yield from _lines(part)
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _spool(root, cutoff, temp, sides, block_size, delivery_id, historical_replay, decision_month=None):
    from . import t4_data
    paths = {side: temp / (side + ".jsonl.gz") for side in sides}
    dates = Counter()
    compact_rows = 0
    missing_by_date = {}
    with ExitStack() as stack:
        coverage_file = stack.enter_context((temp / "coverage.jsonl").open("wb")) if historical_replay else None
        writers = {s: stack.enter_context(gzip.open(p, "wb", compresslevel=1)) for s, p in paths.items()}
        def coverage(day, clock, skipped, kept, label_failures, anchor):
            nonlocal compact_rows
            omitted = sum(skipped.values())
            if kept + omitted == 0:
                return
            if day not in missing_by_date:
                if shutil.disk_usage(temp).free < 256 * 1024**2:
                    raise ValueError("Insufficient free space for T4 temporary projection")
                if not kept:
                    for row in anchor:
                        writers[row["side"]].write(storage.encode({**row, "calendar_anchor": True}) + b"\n")
                    compact_rows += 1
                missing_by_date[day] = Counter()
            counts = missing_by_date[day]
            counts["orders"] += omitted
            counts["missing_future_label"] += sum(n for (_, label), n in skipped.items() if label)
            complete = kept - sum(label_failures.values())
            counts["with_features"] += kept
            counts["paired_complete"] += complete
            labels = complete + sum(n for (_, reason), n in skipped.items() if not reason)
            counts["with_labels"] += labels
            dates[day] += omitted
            summary = {"session": day, "decision_at": clock, "orders_per_side": omitted + kept,
                       "with_features_per_side": kept, "with_labels_per_side": labels,
                       "features_and_labels_per_side": complete,
                       "missing_label_with_features_per_side": dict(label_failures),
                       "without_features_per_side": [[reason, label, n] for (reason, label), n in sorted(skipped.items())]}
            coverage_file.write(storage.encode(summary) + b"\n")
        for pair in t4_data.iter_pairs(root, cutoff, block_size=block_size, expected_delivery_id=delivery_id,
                                      historical_replay=historical_replay, coverage=coverage if historical_replay else None,
                                      decision_month=decision_month):
            if len(pair) != len(sides) or {row["side"] for row in pair} != set(sides):
                raise ValueError("A T4 order must include both sides")
            first = pair[0]
            key = (first["asset"], first["decision_at"], first["session"])
            if any((r["asset"], r["decision_at"], r["session"]) != key for r in pair):
                raise ValueError("T4 sides disagree on order identity")
            dates[first["session"]] += 1
            compact_rows += 1
            if dates[first["session"]] == 1 and shutil.disk_usage(temp).free < 256 * 1024**2:
                raise ValueError("Insufficient free space for temporary T4 projection")
            for row in pair:
                writers[row["side"]].write(storage.encode(row) + b"\n")
    if decision_month is None and len(dates) <= pipeline.CONFIG["first_train_dates"]:
        raise ValueError("Insufficient distinct T4 sessions for walk-forward validation")
    return paths, dates, compact_rows, missing_by_date



def _projection(root, gate, training, work, sides, block_size, replay):
    arguments = (sides, block_size, gate["delivery_id"], replay)
    if not replay:
        values = _spool(root, gate["cutoff"], work, *arguments)
        return *values, work
    from inspect import getsource
    dependencies = {"schema": "t4-compact-monthly-orders-1", "projection": storage.digest(getsource(_spool)),
                    "delivery": gate["delivery_id"],
                    "cutoff": gate["cutoff"], "code": pipeline._implementation(
                        "t4_data", "t4_samples", "data", "minutes", "labels", "account")}
    folder = safe_child(training, "cache", "projections", storage.digest(dependencies))
    payloads = tuple(side + ".jsonl.gz" for side in sides) + ("coverage.jsonl", "counts.json")
    first, last = (date.fromisoformat(gate[k]) for k in ("first_decision", "last_decision"))
    dates, count, omitted = {}, 0, {}
    chunks = []

    def prepare(stage, month):
        _, batch_dates, batch_count, batch_omitted = _spool(root, gate["cutoff"], stage, *arguments, month)
        storage.write(stage / "counts.json", {"dates": batch_dates, "rows": batch_count, "omitted": batch_omitted})
        storage.write(stage / "manifest.json", {"dependencies": dependencies, "month": month,
                      "files": {name: storage.file_hash(stage / name) for name in payloads}})

    for period in range(first.year * 12 + first.month - 1, last.year * 12 + last.month):
        year, zero_month = divmod(period, 12)
        month = f"{year:04d}-{zero_month + 1:02d}"
        chunk = safe_child(folder, month)
        storage.publish(chunk, lambda stage: prepare(stage, month))
        manifest = pipeline._verified_manifest(chunk, payloads)
        if manifest["dependencies"] != dependencies or manifest["month"] != month:
            raise ValueError("T4 projection cache provenance mismatch")
        totals = storage.read(chunk / "counts.json")
        if any(not day.startswith(month) for day in totals["dates"]) or dates.keys() & totals["dates"].keys():
            raise ValueError("T4 date outside projection month")
        dates.update(totals["dates"])
        count += totals["rows"]
        omitted.update(totals["omitted"])
        chunks.append(chunk)
    if len(dates) <= pipeline.CONFIG["first_train_dates"]:
        raise ValueError("Insufficient distinct T4 sessions for walk-forward validation")
    return ({side: tuple(p / (side + ".jsonl.gz") for p in chunks) for side in sides}, dates,
            count, omitted, tuple(p / "coverage.jsonl" for p in chunks))


def _check_projected_memory(path, count, cutoff, meter):
    # Measure the existing trainer's row representation before materialising an entire side.
    available = meter.snapshot().get("system_available_physical_bytes")
    if available is None:
        raise ValueError("Resource accounting unavailable before T4 sample expansion")
    tracemalloc.start()
    try:
        indexed, _ = methods._rows_and_manifest(islice(_lines(path), 128), methods._utc(cutoff, cutoff=True))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Reserve capacity for sklearn matrices, sorted indexes, the interpreter and other jobs.
    required = 2 * count * peak / len(indexed)
    if required > available * 0.75:
        raise MemoryError(f"T4 projected working set exceeds available budget for {count} orders")

def _oof(run, result_store, name):
    directory = safe_child(run["run_dir"])
    first = None
    fitted_paths = []
    measured = []
    for fold in range(run["fold_count"]):
        record, path = methods._read_fold(safe_child(directory, name, f"fold-{fold:05d}"),
                                         directory.name, name, fold, result_store=result_store)
        if fold and first is None:
            first = record["validation_start"][:10]
        if record["fit_count"]:
            if record["representative_fold"]:
                measured.append({key: record[key] for key in ("fold", "train_rows", "fit_seconds",
                                "job_before", "job_after", "training_labels_mature_through", "validation_start")})
            fitted_paths.append(path)
    if first is None or not fitted_paths or not measured:
        raise ValueError("T4 produced no scored out-of-fold predictions")
    def forecasts():
        for path in fitted_paths:
            for row in _lines(path):
                if row["prediction"] is not None:
                    yield row["decision_at"][:10], row["sample_id"], row["prediction"]
    return first, forecasts(), measured


def _full_model(path, side, name, run, training, cutoff, count, meter, feature_names):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits

    folder = safe_child(training, "full_fit", Path(run["run_dir"]).name, side)
    files = ("model.joblib", "receipt.json")

    def build(stage):
        # Walk-forward validation above checks every row's clock and content identity.
        x = np.empty((count, len(feature_names)), dtype=np.float32)
        y = np.empty(count, dtype=np.float64)
        used = 0
        bounds = {}
        for r in _lines(path):
            if r["features"] is None or r.get("missing_reason") or r["y"] is None:
                continue
            maturity = methods._utc(r["label_available_at"])
            if maturity >= methods._utc(cutoff, cutoff=True):
                raise ValueError("Final T4 refit received an immature label")
            if r.get("label_missing_reason"):
                raise ValueError("Final T4 refit received an ambiguous label")
            x[used], y[used] = r["features"], r["y"]
            used += 1
            for k in ("session", "features_available_at", "label_available_at"):
                value = r[k] if k == "session" else methods._utc(r[k]).isoformat()
                before, after = bounds.get(k, (value, value))
                bounds[k] = (min(before, value), max(after, value))
        if used < 2:
            raise ValueError("Too few mature T4 orders for final refit")
        before = meter.snapshot()
        with threadpool_limits(limits=1):
            model = methods._model(name).fit(x[:used], y[:used])
        joblib.dump(model, stage / files[0], compress=3)
        storage.write(stage / files[1], {"side": side, "train_rows": used, "ranges": bounds,
                      "cutoff": cutoff, "features": feature_names, "model": name,
                      "walk_forward_run": Path(run["run_dir"]).name, "job_before": before,
                      "job_after": meter.snapshot()})
        storage.write(stage / "manifest.json", {"files": {k: storage.file_hash(stage / k) for k in files}})

    added = storage.publish(folder, build)
    pipeline._verified_manifest(folder, files)
    receipt = storage.read(folder / files[1])
    if receipt["side"] != side or receipt["walk_forward_run"] != Path(run["run_dir"]).name:
        raise ValueError("Wrong T4 final-model receipt")
    return {"model": str(folder / files[0]), "receipt": str(folder / files[1]),
            "train_rows": receipt["train_rows"], "ranges": receipt["ranges"]}, int(added)


def _fit(scope, root, gate, meter, *, block_size=2048):
    from . import t4_data, t4_evaluation, t4_samples
    if scope == "development":
        allowed_root = pipeline.LAYOUT.data
        permitted = Path(root) == allowed_root and gate.get("kind") == "real"
    elif scope == "engineering":
        allowed_root = pipeline.LAYOUT.path("training", scope, "fixtures")
        permitted = (Path(root).is_relative_to(allowed_root) and Path(root) != allowed_root
                     and gate.get("kind") == "synthetic")
    else:
        raise ValueError("Unknown T4 training scope")
    if not permitted:
        raise ValueError("T4 delivery is outside the selected training domain")
    safe_child(allowed_root, *Path(root).relative_to(allowed_root).parts)
    catalog = registry.describe("T4")
    sides = catalog["fit_by"]
    (name,) = catalog["methods"]
    training = pipeline.LAYOUT.path("training", scope, "t4")
    results = pipeline.LAYOUT.path("results", scope, "t4")
    protocol = {"catalog": catalog, "features": list(t4_samples.FEATURES), "execution": gate["execution"],
                "account_assumption": "hypothetical order with two reference notionals of buying power; sell starts with planned shares",
                "fill_proxy": "minute open with capped participation, explicit fees and slippage; before account taxes",
                "first_train_dates": pipeline.CONFIG["first_train_dates"],
                "fold_dates": pipeline.CONFIG["fold_dates"], "zero_prediction": "immediate",
                "primary": "equal_date_mean_paired_net_bps_vs_always_immediate_by_side",
                "fixed_time": "scheduled ten minutes after each eligible decision",
                "versions": {n: version(n) for n in ("numpy", "scikit-learn", "pyarrow", "joblib")},
                "code": pipeline._implementation("t4", "t4_data", "t4_samples", "t4_evaluation",
                                                  "data", "minutes", "account", "labels", "methods")}
    replay = gate.get("evidence_mode") == "historical_bar_proxy"
    if replay and scope == "development":
        reference = gate.get("preregistered_protocol")
        if not isinstance(reference, str) or len(reference) != 64 or any(c not in "0123456789abcdef" for c in reference):
            raise ValueError("A T4 real historical replay must reference its pre-observation protocol")
        protocol_path = pipeline.LAYOUT.path("training", scope, "t4", "protocols", reference, "protocol.json")
        recorded = storage.read(protocol_path)
        if (storage.digest(recorded) != reference or recorded.get("target") != "T4"
                or recorded.get("execution") != gate["execution"] or recorded.get("algorithm") != catalog
                or recorded.get("cutoff_exclusive") != gate["cutoff"]
                or recorded["fold"]["min_train_sessions"] != protocol["first_train_dates"]
                or recorded["fold"]["walk_forward_sessions"] != protocol["fold_dates"]):
            raise ValueError("Historical protocol differs from the registered T4 scope, algorithm or execution")
        protocol["pre_observation_protocol"] = reference
    if replay:
        protocol.update(evidence_mode=gate["evidence_mode"], historical_rules=gate["historical_rules"],
                        source=gate["source"], bar_label=gate["bar_label"],
                        daily_feature_price_bases=gate["daily_price_bases"],
                        publication_delay_seconds=gate["publication_delay_seconds"],
                        historical_first_releases_verified=False)
    spec = {"target": "T4", "delivery_id": gate["delivery_id"], "cutoff": gate["cutoff"], "protocol": protocol}
    with study.track(pipeline._study_scope(scope), "fit", spec) as trial:
        training.mkdir(parents=True, exist_ok=True)
        # Only the bounded feature/label projection is spooled. No quote archive per fold or side.
        with tempfile.TemporaryDirectory(prefix=".partial-orders-", dir=training) as work:
            paths, dates, compact_count, omitted, projection = _projection(
                root, gate, training, Path(work), sides, block_size, replay)
            checked = t4_data.preflight(root, gate["cutoff"], historical_replay=replay)
            if not checked["ready"] or checked["delivery_id"] != gate["delivery_id"]:
                raise ValueError("T4 delivery changed after trial registration")
            count = sum(dates.values())
            coverage_ref = None
            if replay:
                checksum = hashlib.sha256()
                for source_file in projection:
                    with source_file.open("rb") as stream:
                        for block in iter(lambda: stream.read(256 * 1024), b""):
                            checksum.update(block)
                coverage_hash = checksum.hexdigest()
                folder = safe_child(results, "coverage", coverage_hash)
                def save_coverage(stage):
                    with (stage / "coverage.jsonl").open("wb") as output:
                        for source_file in projection:
                            with source_file.open("rb") as stream:
                                shutil.copyfileobj(stream, output, length=256 * 1024)
                storage.publish(folder, save_coverage)
                coverage_ref = str(safe_child(folder, "coverage.jsonl"))
                if storage.file_hash(coverage_ref) != coverage_hash:
                    raise ValueError("T4 eligibility coverage checksum mismatch")
            reports, models, runs, measurement = {}, {}, {}, {}
            new_fits = new_bytes = 0
            for side in sides:
                path = paths[side]
                _check_projected_memory(path, compact_count, gate["cutoff"], meter)
                def measure():
                    current = meter.snapshot()
                    free = current.get("system_available_physical_bytes")
                    if free is not None and free < 256 * 1024**2:
                        raise MemoryError("Insufficient memory for the next T4 fitting unit")
                    return current
                run = methods.run_methods(_lines(path), training / "models",
                          data_version=storage.digest({"delivery": gate["delivery_id"], "side": side}),
                          cutoff=gate["cutoff"], methods=(name,),
                          min_train_dates=protocol["first_train_dates"], fold_dates=protocol["fold_dates"],
                          resource_snapshot=measure, result_store=results / "models")
                start, predictions, measured = _oof(run, results / "models", name)
                measurement[side] = measured
                scored_rows = (r for r in _lines(path) if r["session"] >= start and not r.get("calendar_anchor"))
                reports[side] = t4_evaluation.score(side, scored_rows, predictions)
                if replay:
                    counts = reports[side]["counts"]
                    skip = sum(c["orders"] for day, c in omitted.items() if day >= start)
                    for field in ("orders", "missing_current_features", "missing_prediction"):
                        counts[field] += skip
                    counts["missing_future_label"] += sum(c["missing_future_label"] for day, c in omitted.items()
                                                          if day >= start)
                    reports[side]["validation_sessions"] = sum(day >= start for day in dates)
                    if counts["orders"] != sum(n for day,n in dates.items() if day >= start):
                        raise ValueError("Compact T4 scored and omitted candidates do not reconcile")
                if reports[side]["counts"]["paired"] == 0:
                    raise ValueError("No comparable T4 orders with predictions and mature labels")
                del predictions
                models[side], final_fit = _full_model(path, side, name, run, training, gate["cutoff"],
                                                     compact_count, meter, list(t4_samples.FEATURES))
                new_fits += run["fit_count"] + final_fit
                new_bytes += run["incremental_bytes"]
                runs[side] = run["run_dir"]
        report = {"target": "T4", "kind": gate["kind"], "registered_fit": trial.key, "spec": spec,
                  "first_decision_session": min(dates), "last_decision_session": max(dates),
                  "decision_sessions": len(dates), "orders_per_side": count, "by_side": reports,
                  "models": models, "walk_forward_runs": runs, "representative_folds": measurement,
                  "coverage_by_clock": coverage_ref, "compact_rows_per_side": compact_count,
                  "execution_evidence": "minute_bar_proxy", "independent_test_evidence": False,
                  "evidence_mode": gate.get("evidence_mode", "source_verified")}
        if replay:
            complete_counts = {k: sum(v[k] for v in omitted.values())
                               for k in ("with_features", "with_labels", "paired_complete")}
            report["availability_per_side"] = {"all_candidates": count, **complete_counts}
            if any(m["train_rows"] != complete_counts["paired_complete"] for m in models.values()):
                raise ValueError("Final T4 fit disagrees with the complete historical candidate count")
        folder = pipeline.LAYOUT.path("analysis", scope, "t4", trial.key)
        created = storage.publish(folder, lambda stage: pipeline._artifact(stage, {"design": trial.key}, {},
                                                                    {"report.json": report}))
        verified = pipeline._verified_manifest(folder, ("report.json",))
        if verified["design"] != trial.key or storage.read(folder / "report.json") != json.loads(storage.encode(report)):
            raise ValueError("Existing T4 report disagrees with this run")
        trial.result = {"report": str(folder / "report.json"), "models": models}
        return {"status": "synthetic_acceptance_fit" if scope == "engineering" else (
                    "historical_replay_fit_complete" if replay else "development_fit_complete"),
                "registered_fit": trial.key, "evidence_mode": report["evidence_mode"], "kind": gate["kind"], "new_fits": new_fits,
                "new_walk_forward_bytes": new_bytes, "new_report": created,
                "orders_per_side": count, "sessions": len(dates), **trial.result}


def execute(action, *, historical_replay=False):
    from . import t4_data
    synthetic = action == "acceptance"
    scope = "engineering" if synthetic else "development"
    root = pipeline.LAYOUT.data
    if synthetic:
        from . import t4_fixture
        root = pipeline.LAYOUT.path("training", scope, "fixtures", "t4-" + storage.file_hash(t4_fixture.__file__)[:16])
        t4_fixture.write_fixture(root)
    gate = t4_data.preflight(root, pipeline.CUTOFF, historical_replay=historical_replay)
    if not synthetic and gate["ready"] and gate["kind"] != "real":
        gate.update(ready=False, status="waiting_for_real_data", missing=["real T4 development delivery"])
    if action == "status":
        return dict(gate, target="T4"), 0
    if not gate["ready"]:
        record = {**gate, "target": "T4", "real_training_started": False,
                  "real_orders_fitted": 0, "algorithm": registry.describe("T4")}
        if not synthetic:
            filename = "last_historical_preflight.json" if historical_replay else "last_preflight.json"
            dest = pipeline.LAYOUT.path("training", scope, "t4", filename)
            if not dest.is_file() or storage.read(dest) != record:
                storage.atomic_write(dest, record)
        return record, 2
    if gate["kind"] != ("synthetic" if synthetic else "real"):
        raise ValueError("T4 delivery kind disagrees with the selected domain")
    meter = JobMeter()
    first = _fit(scope, root, gate, meter)
    if synthetic:
        again = _fit(scope, root, gate, meter, block_size=17)
        if (again["new_fits"] or again["new_walk_forward_bytes"] or again["new_report"] or
                first["registered_fit"] != again["registered_fit"] or first["models"] != again["models"]):
            raise ValueError("Identical T4 engineering design refitted or duplicated a published payload")
        first.update(status="synthetic_acceptance_passed", repeat_new_fits=0,
                     repeat_new_walk_forward_bytes=0, repeat_new_reports=0, real_orders_fitted=0)
    return first, 0
