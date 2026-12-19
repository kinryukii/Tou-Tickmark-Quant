"""Fit the registered T7 volume quantile on a bounded projection of admitted windows."""
from array import array
from collections import Counter
from contextlib import closing, nullcontext
from datetime import timedelta
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

from . import labels, methods, registry, storage, study
from .layout import safe_child


MIB = 1 << 20
BATCH = 2048
USABLE = "x IS NOT NULL AND y IS NOT NULL AND maturity < ? AND decision < ?"
SELECT = "SELECT id, decision, asset, x, y, maturity, base, status, stress, kind, session, cancel_shares, cancel_reported_minutes FROM windows"


def _panel(db, rows, delivery_id, cutoff, scratch_limit, recipe):
    db.execute("PRAGMA journal_mode=OFF")  # Private, disposable scratch database.
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-8192")
    pages = scratch_limit // db.execute("PRAGMA page_size").fetchone()[0]
    db.execute(f"PRAGMA max_page_count={pages}")
    db.execute("""CREATE TABLE windows(
        decision TEXT NOT NULL, asset TEXT NOT NULL, id TEXT UNIQUE NOT NULL,
        x BLOB, y INTEGER, maturity TEXT, base REAL, status TEXT NOT NULL,
        stress INTEGER, kind TEXT, session TEXT, cancel_shares INTEGER, cancel_reported_minutes INTEGER,
        PRIMARY KEY(decision,asset)) WITHOUT ROWID""")
    digest = hashlib.sha256()
    versions = recipe["feature_version"], recipe["label_version"]
    width = len(recipe["feature_names"])
    feature_rows = 0
    total = 0
    for row in rows:
        key, asset = row["sample_id"], row["asset"]
        if not all(isinstance(v, str) and 0 < len(v) <= 512 for v in (key, asset)):
            raise ValueError("T7 needs compact nonempty sample and asset identities")
        if row.get("target", "T7") != "T7" or row.get("delivery_id", delivery_id) != delivery_id:
            raise ValueError("T7 sample target or delivery mismatch")
        version = row["feature_version"], row["label_version"]
        if versions != version:
            raise ValueError("T7 feature and label versions must be fixed")
        decision, end = (methods._utc(row[k]) for k in ("decision_at", "end_at"))
        if end - decision != timedelta(minutes=10) or end >= cutoff:
            raise ValueError("T7 needs a ten-minute window strictly before cutoff")
        y, status = labels.volume_label(row.get("y"), row["volume_status"])
        mature = methods._utc(row["label_available_at"]) if y is not None else None
        if mature is not None and not end <= mature < cutoff:
            raise ValueError("T7 label maturity outside admitted time")
        x = None
        values = row.get("features")
        if values is not None and len(values) and not row.get("missing_reason"):
            if methods._utc(row["features_available_at"]) > decision:
                raise ValueError("T7 features observed after the decision")
            if width != len(values):
                raise ValueError("T7 feature width mismatch")
            packed = array("f", values)
            if not all(math.isfinite(v) for v in packed):
                raise ValueError("T7 features must be finite at float32 precision")
            feature_rows += 1
            x = packed.tobytes()
        baseline = row.get("simple_baseline")
        if baseline is not None:
            asof = row.get("baseline_available_at") or row.get("features_available_at")
            if not asof or methods._utc(asof) > decision or not math.isfinite(baseline) or baseline < 0:
                raise ValueError("Invalid T7 baseline or availability evidence")
        stress = row.get("stress_at_decision")
        if stress is not None and type(stress) is not bool:
            raise ValueError("T7 stress indicator must be known at the decision")
        when = decision.isoformat(timespec="microseconds")
        mat = mature.isoformat(timespec="microseconds") if mature else None
        kind, session = (str(row.get(k) or "unknown") for k in ("asset_type", "session_segment"))
        cancelled = row.get("cancel_shares")
        reported = row.get("cancel_reported_minutes")
        if reported is not None and (type(reported) is not int or not 0 <= reported <= 10):
            raise ValueError("T7 cancel_reported_minutes must be an integer from zero to ten")
        if cancelled is not None and (type(cancelled) is not int or not 0 <= cancelled < 2**63 or not reported):
            raise ValueError("T7 cancel_shares requires a nonnegative integer and a reported minute")
        db.execute("INSERT INTO windows VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (when, asset, key, x, y, mat, baseline, status, stress, kind, session, cancelled, reported))
        digest.update(storage.encode([key, when, asset, mat, y, baseline, status, stress, kind, session,
                                      cancelled, reported]))
        digest.update(x or b"")
        total += 1
    db.commit()
    if not total or not feature_rows:
        raise ValueError("No eligible T7 windows with aligned daily and minute features")
    return {"projection_sha256": digest.hexdigest(), "rows": total, "features": width,
            "feature_version": versions[0], "label_version": versions[1]}


def _train(db, start, width, budget, snapshot):
    import numpy as np
    from threadpoolctl import threadpool_limits

    eligible = " FROM windows WHERE " + USABLE
    args = (start, start)
    count, latest = db.execute("SELECT count(*), max(maturity)" + eligible, args).fetchone()
    if count < 2:
        raise ValueError("T7 requires at least two mature training labels before validation")
    available = snapshot().get("system_available_physical_bytes")
    # Include sklearn sorting, sample-weight, residual, tree-builder and prediction buffers.
    estimate = 64 * MIB + count * (8 * width + 192)
    limit = min(budget, available // 2) if available is not None else budget
    if estimate > limit:
        raise MemoryError(f"T7 full fold estimate {estimate} exceeds RAM budget {limit} for {count} rows")
    x = np.empty((count, width), dtype=np.float32)
    y = np.empty(count, dtype=np.float64)
    for i, (packed, target) in enumerate(db.execute("SELECT x,y" + eligible + " ORDER BY decision,asset", args)):
        x[i] = np.frombuffer(packed, dtype=np.float32)
        y[i] = target
    model = methods._model(methods.list_methods("T7_CAPACITY")[0])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(x, y)
    return model, {"train_rows": count, "training_labels_mature_through": latest,
                   "estimated_working_bytes": estimate, "budget_bytes": limit,
                   "fit_seconds": time.perf_counter() - started, "resources": snapshot()}


def _report_score(scores, rate):
    return {key: {"rows": n, "pinball_loss_shares": loss / n, "volume_overestimate_rate": high / n,
                  "mean_overestimate_shares": excess / n,
                  "simulated_partial_fill_rate_at_predicted_capacity": partial / orders if rate and orders else None,
                  "simulated_zero_fill_rate_at_predicted_capacity": empty / orders if rate and orders else None}
            for key, (n, loss, high, excess, orders, partial, empty) in scores.items()}


def _predict(db, start, until, model, rate, output):
    import numpy as np

    q = methods.PARAMS[methods.list_methods("T7_CAPACITY")[0]]["alpha"]
    cursor = db.execute(SELECT + " WHERE decision>=? AND decision<? ORDER BY decision,asset", (start, until))
    counts, scores = Counter(), {}
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=3, newline="\n") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "decision_at", "asset", "volume_status", "predicted_market_shares_q20",
                         "historical_q20", "capacity_shares_at_participation_rate", "observed_market_shares",
                         "label_available_at", "stress_at_decision", "asset_type", "session_segment",
                         "cancel_shares", "cancel_reported_minutes"])
        while block := cursor.fetchmany(BATCH):
            valid = [np.frombuffer(r[3], dtype=np.float32) for r in block if r[3] is not None]
            predictions = iter(model.predict(np.asarray(valid)) if valid else ())
            for key, when, asset, packed, y, maturity, base, status, stress, kind, session, cancelled, reported in block:
                p = float(next(predictions)) if packed is not None else None
                if p is not None and not math.isfinite(p):
                    raise ValueError("T7 quantile prediction is non-finite")
                p = max(p, 0.0) if p is not None else None
                cap = p * rate if p is not None and rate is not None else None
                writer.writerow((key, when, asset, status, p, base, cap, y, maturity, stress, kind, session,
                                 cancelled, reported))
                counts["windows"] += 1
                counts["predicted"] += int(p is not None)
                counts["status_" + status] += 1
                if y is None:
                    continue
                for method, value in (("model", p), ("baseline", base)):
                    if value is None:
                        continue
                    groups = ["all"]
                    if p is not None and base is not None:
                        groups.extend(("paired", "asset_type_" + kind, "session_" + session))
                        if stress:
                            groups.append("paired_stress")
                    for group in groups:
                        acc = scores.setdefault(group + "/" + method, [0, 0., 0, 0., 0, 0, 0])
                        err = y - value
                        acc[0] += 1
                        acc[1] += max(q * err, (q - 1) * err)
                        acc[2] += int(err < 0)
                        acc[3] += max(-err, 0.0)
                        acc[4] += int(value > 0)
                        acc[5] += int(0 < y < value)
                        acc[6] += int(y == 0 < value)
    return dict(counts), scores


def _receipt(folder, filename, expected):
    folder = safe_child(folder)
    rec = storage.read(safe_child(folder, "receipt.json"))
    if rec["identity"] != expected or rec["sha256"] != storage.file_hash(safe_child(folder, filename)):
        raise ValueError("T7 artifact identity or payload checksum mismatch")
    return rec


def load_model(directory):
    """Verify an immutable T7 final artifact in the trusted training store before loading."""
    import joblib
    directory = safe_child(directory)
    _receipt(directory, "model.joblib", directory.name)
    return joblib.load(safe_child(directory, "model.joblib"))


def _reuse(training, results, trial, verify_delivery, delivery_id):
    dbpath = safe_child(training, "research_trials.sqlite3")
    with closing(sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True)) as book:
        hit = book.execute("SELECT result FROM attempts WHERE design_id=? AND status='completed' "
                           "ORDER BY id DESC LIMIT 1", (trial.key,)).fetchone()
    if hit is None:
        return None
    if verify_delivery() != delivery_id:
        raise ValueError("Frozen T7 delivery does not match the registered successful fit")
    receipt = json.loads(hit[0])
    key = receipt["identity"]
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid saved T7 identity")
    run = safe_child(results, "t7", key)
    report = safe_child(run, "summary", "report.json")
    final = safe_child(training, "models", "t7", key)
    if (str(report) != receipt["report"] or storage.file_hash(report) != receipt["summary_sha256"]
            or storage.file_hash(safe_child(final, "receipt.json")) != receipt["final_receipt_sha256"]):
        raise ValueError("T7 saved summary or final model receipt checksum mismatch")
    outcome = storage.read(report)
    _receipt(final, "model.joblib", key)
    folds = []
    for index in range(outcome["folds"]):
        folder = safe_child(run, f"fold-{index:05d}")
        meta = storage.read(safe_child(folder, "receipt.json"))
        identity = storage.digest([key, index, meta["validation_start"], meta["validation_end_exclusive"]])
        folds.append(_receipt(folder, "predictions.csv.gz", identity))
    if storage.digest(folds) != receipt["fold_receipts_digest"]:
        raise ValueError("T7 saved fold receipts checksum mismatch")
    trial.result = receipt
    return dict(outcome, report=str(report), fit_count=0, incremental_bytes=0, scratch_peak_bytes=0,
                registration=trial.key, attempt=trial.attempt)


def fit(row_factory, training, results, *, delivery_id, cutoff, min_train_dates, fold_dates,
        sample_recipe, source_coverage=None, resource_snapshot=None, participation_rate=None, verify_delivery=None, ram_budget_bytes=4 << 30,
        scratch_budget_bytes=12 << 30, shared_sample_scratch=False):
    """Register, fit expanding past-only folds and publish one model covering all mature windows."""
    import numpy as np
    import sklearn
    import joblib

    cutoff_dt = methods._utc(cutoff, cutoff=True)
    if cutoff_dt > methods._utc(methods.HARD_CUTOFF, cutoff=True):
        raise ValueError("T7 development cutoff exceeds project boundary")
    if not delivery_id or min_train_dates < 1 or fold_dates < 1:
        raise ValueError("Expected delivery identity and positive T7 walk-forward date counts")
    if participation_rate is not None and not (0 < participation_rate <= 1):
        raise ValueError("Invalid T7 participation rate")
    if ram_budget_bytes <= 0 or scratch_budget_bytes < MIB:
        raise ValueError("Invalid T7 resource budgets")
    training, results = methods._two_stores(training, results)
    if results is None:
        raise ValueError("T7 requires a separate result store")
    snapshot = resource_snapshot or (lambda: {})
    names = sample_recipe.get("feature_names", ())
    if (not isinstance(names, (list, tuple)) or not 0 < len(names) <= 1024 or len(set(names)) != len(names)
            or not all(isinstance(k, str) and k for k in names)
            or any(not sample_recipe.get(k) for k in
                   ("feature_version", "label_version", "baseline_lookback", "sampling_implementation"))):
        raise ValueError("T7 requires a preregistered feature schema, versions, baseline lookback and sample implementation")
    # Normalize tuples and equivalent JSON inputs for stable study and receipt comparison.
    sample_recipe = json.loads(storage.encode(sample_recipe))
    impl = {Path(p).name: storage.file_hash(p) for p in
            (__file__,)}
    # Only the selected estimator constructor and shared label/time semantics affect T7 here.
    import inspect
    impl["estimator"] = storage.digest(inspect.getsource(methods._model))
    impl["utc"] = storage.digest(inspect.getsource(methods._utc))
    impl["volume_label"] = storage.digest([inspect.getsource(labels.volume_label), inspect.getsource(labels.number)])
    protocol = dict(registry.frozen_legacy_spec("T7_CAPACITY"), baseline="historical_same_clock_rolling_q20",
                    min_train_dates=min_train_dates, fold_dates=fold_dates, cutoff=cutoff_dt.isoformat(),
                    scoring="paired_oof_q20_pinball_and_volume_overestimation", participation_rate=participation_rate,
                    sample_recipe=sample_recipe)
    spec = {"protocol": protocol, "delivery_id": delivery_id, "implementation": impl,
            "sklearn": sklearn.__version__, "numpy": np.__version__}
    with study.track(training, "fit", spec) as trial:
        if verify_delivery is not None:
            cached = _reuse(training, results, trial, verify_delivery, delivery_id)
            if cached is not None:
                return cached
        scratch = safe_child(training, "scratch")
        scratch.mkdir(parents=True, exist_ok=True)
        disk_budget = min(scratch_budget_bytes, shutil.disk_usage(scratch).free - (512 * MIB))
        if disk_budget < MIB:
            raise OSError("Insufficient scratch space for T7 projection")
        with tempfile.TemporaryDirectory(dir=scratch, prefix="t7-") as tmp:
            scratch_file = Path(tmp) / "panel.sqlite3"
            with closing(sqlite3.connect(scratch_file)) as db:
                source = closing(row_factory(db)) if shared_sample_scratch else nullcontext(row_factory())
                with source as rows:
                    panel = _panel(db, rows, delivery_id, cutoff_dt, disk_budget, sample_recipe)
                if source_coverage is not None:
                    panel["source_coverage"] = json.loads(storage.encode(source_coverage))
                first_instants = [r[0] for r in db.execute("SELECT min(decision) FROM windows "
                                                         "GROUP BY substr(decision,1,10) ORDER BY min(decision)")]
                days = [instant[:10] for instant in first_instants]
                if len(days) <= min_train_dates:
                    raise ValueError("Insufficient distinct decision dates for T7 walk-forward scoring")
                key = storage.digest({"design": trial.key, "panel": panel})
                bound = cutoff_dt.isoformat(timespec="microseconds")
                starts = first_instants[min_train_dates::fold_dates]
                ends = [*starts[1:], bound]
                folds = []
                fit_count = new_bytes = 0
                for index, (start, until) in enumerate(zip(starts, ends, strict=True)):
                    folder = safe_child(results, "t7", key, f"fold-{index:05d}")
                    identity = storage.digest([key, index, start, until])

                    def build_fold(staging):
                        model, stats = _train(db, start, panel["features"], ram_budget_bytes, snapshot)
                        path = staging / "predictions.csv.gz"
                        coverage, totals = _predict(db, start, until, model, participation_rate, path)
                        storage.write(staging / "receipt.json", dict(identity=identity, fold=index,
                                      validation_start=start, validation_end_exclusive=until, sha256=storage.file_hash(path),
                                      coverage=coverage, totals=totals, scores=_report_score(totals, participation_rate), **stats))

                    published = storage.publish(folder, build_fold)
                    rec = _receipt(folder, "predictions.csv.gz", identity)
                    fit_count += int(published)
                    if published:
                        new_bytes += methods._new_bytes(folder)
                    folds.append(rec)
                final = safe_child(training, "models", "t7", key)

                def build_final(staging):
                    model, stats = _train(db, bound, panel["features"], ram_budget_bytes, snapshot)
                    file = staging / "model.joblib"
                    joblib.dump(model, file, compress=3)
                    storage.write(staging / "receipt.json", dict(identity=key, sha256=storage.file_hash(file),
                                                panel=panel, protocol=protocol, delivery_id=delivery_id, **stats))

                published = storage.publish(final, build_final)
                fit_count += int(published)
                if published:
                    new_bytes += methods._new_bytes(final)
                final_rec = _receipt(final, "model.joblib", key)
                merged = {}
                for f in folds:
                    for name, values in f["totals"].items():
                        previous = merged.setdefault(name, [0] * len(values))
                        for k, value in enumerate(values):
                            previous[k] += value
                if "paired/model" not in merged:
                    raise ValueError("T7 has no scored model and baseline pairs in validation")
                outcome = dict(identity=key, delivery_id=delivery_id, final_model=str(final),
                               fold_directory=str(safe_child(results, "t7", key)), folds=len(folds),
                               scores=_report_score(merged, participation_rate), final_train_rows=final_rec["train_rows"],
                               first_date=days[0], last_date=days[-1], panel=panel,
                               market_capacity_only=True, actual_order_fill_metrics=None)
                reports = safe_child(results, "t7", key, "summary")
                saved = storage.publish(reports, lambda s: storage.write(s / "report.json", outcome))
                if saved:
                    new_bytes += methods._new_bytes(reports)
                if storage.read(safe_child(reports, "report.json")) != outcome:
                    raise ValueError("T7 summary identity mismatch")
                trial.result = {"identity": key, "report": str(reports / "report.json"),
                                "summary_sha256": storage.file_hash(reports / "report.json"),
                                "final_receipt_sha256": storage.file_hash(final / "receipt.json"),
                                "fold_receipts_digest": storage.digest(folds)}
                return dict(outcome, report=trial.result["report"], fit_count=fit_count,
                            incremental_bytes=new_bytes, scratch_peak_bytes=scratch_file.stat().st_size,
                            registration=trial.key, attempt=trial.attempt)

