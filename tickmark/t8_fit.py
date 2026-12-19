"""Bounded expanding-window Ridge fits for registered, paired T8 account actions."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from . import methods, registry, storage, study
from .layout import safe_child


BATCH = 512


class StreamingRidge:
    """Accumulate centred cross-products; solve the registered standardized Ridge."""
    def __init__(self, n_features):
        self.width = n_features
        self.scaler = methods._model("ridge").steps[0][1]
        self.n = 0
        self.y_mean = 0.
        self.xx = np.zeros((n_features, n_features))
        self.xy = np.zeros(n_features)

    def update(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.shape != (len(y), self.width) or y.ndim != 1 or not len(y):
            raise ValueError("Invalid T8 Ridge batch")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite T8 Ridge batch")
        size = len(y)
        mean = X.mean(axis=0)
        ymean = y.mean()
        centered = X - mean
        self.xx += centered.T @ centered
        self.xy += centered.T @ (y - ymean)
        if self.n:
            delta = mean - self.scaler.mean_
            weight = self.n * size / (self.n + size)
            self.xx += np.outer(delta, delta) * weight
            self.xy += delta * ((ymean - self.y_mean) * weight)
        self.y_mean += (ymean - self.y_mean) * size / (self.n + size)
        self.n += size
        self.scaler.partial_fit(X)

    def model(self):
        import copy
        if self.n < 2:
            raise ValueError("T8 requires two mature training rows")
        pipeline = methods._model("ridge")
        scaler = copy.deepcopy(self.scaler)
        pipeline.steps[0] = (pipeline.steps[0][0], scaler)
        ridge = pipeline.steps[-1][1]
        gram = self.xx / scaler.scale_[:, None] / scaler.scale_[None, :]
        gram.flat[::self.width + 1] += ridge.alpha
        ridge.coef_ = np.linalg.solve(gram, self.xy / scaler.scale_)
        ridge.intercept_ = self.y_mean
        ridge.n_features_in_ = self.width
        return pipeline


def _stamp(value, *, cutoff=False):
    return methods._utc(value, cutoff=cutoff).isoformat(timespec="microseconds")


def _panel(db, rows, cutoff, delivery, protocol):
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE actions (id TEXT PRIMARY KEY, decision TEXT, account TEXT, panel TEXT, "
               "action TEXT, kind TEXT, size INTEGER, mature TEXT, y REAL, x BLOB, hash TEXT, "
               "UNIQUE(decision,account,action))")
    db.execute("CREATE INDEX maturity ON actions(mature,id) WHERE x IS NOT NULL AND y IS NOT NULL")
    width = len(protocol["features"])
    count = 0
    first_decisions, first_maturities = {}, {}
    for row in rows:
        if (row["target"] != "T8" or row["feature_version"] != protocol["feature_version"]
                or row["label_version"] != protocol["label_version"] or row["delivery_id"] != delivery):
            raise ValueError("T8 sample contract differs from its registered delivery")
        decision, start, end = map(_stamp, (row["decision_at"], row["available_at"], row["end_at"]))
        if not decision <= start <= end < cutoff or decision >= end:
            raise ValueError("Invalid T8 decision or label endpoint")
        y = row.get("y")
        if y is not None:
            y = float(y)
        mature = _stamp(row["label_available_at"]) if y is not None else None
        if y is not None and (not end <= mature < cutoff or not np.isfinite(y)):
            raise ValueError("Invalid T8 label maturity or value")
        x = row.get("features")
        if x is not None:
            vec = np.asarray(x, dtype="<f8")
            if vec.shape != (width,) or not np.isfinite(vec).all() or _stamp(row["features_available_at"]) > decision:
                raise ValueError("Invalid T8 features or availability")
            x = vec.tobytes()
        ids = [row[k] for k in ("sample_id", "account_id", "panel_id", "action_id")]
        if any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("Missing T8 action identity")
        key, account, panel, action = ids
        size, kind = row["panel_size"], row["action_kind"]
        if (not isinstance(size, int) or size < 1 or kind not in {"maintain", "hold", "buy", "reduce", "switch"}
                or (kind == "maintain" and y not in (None, 0))):
            raise ValueError("Invalid size, action or maintain label in T8 panel")
        db.execute("INSERT INTO actions VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            key, decision, account, panel, action, kind, size, mature, y, x, storage.digest(row)))
        day = decision[:10]
        if day not in first_decisions or decision < first_decisions[day]:
            first_decisions[day] = decision
        if x is not None and y is not None and (day not in first_maturities or mature < first_maturities[day]):
            first_maturities[day] = mature
        count += 1
    if not count:
        raise ValueError("Empty T8 action panel")
    wrong = db.execute("SELECT 1 FROM actions GROUP BY decision,account HAVING MIN(panel)!=MAX(panel) "
                       "OR MIN(size)!=COUNT(*) OR MAX(size)!=COUNT(*) OR SUM(kind='maintain')!=1 LIMIT 1").fetchone()
    if wrong:
        raise ValueError("Incomplete T8 feasible action panel or missing maintain action")
    db.commit()
    digest = sha256()
    for (h,) in db.execute("SELECT hash FROM actions ORDER BY decision,account,action"):
        digest.update(bytes.fromhex(h))
    panel = {"rows": count, "sha256": digest.hexdigest(), "features": width}
    return panel, sorted(first_decisions.values()), sorted(first_maturities.values())


def _advance(db, moments, previous, before, dates, hasher):
    query = db.execute("SELECT decision,mature,id,x,y FROM actions WHERE mature>=? AND mature<? "
                       "AND x IS NOT NULL AND y IS NOT NULL ORDER BY mature,id", (previous, before))
    latest = None
    while chunk := query.fetchmany(BATCH):
        moments.update(np.stack([np.frombuffer(r[3], "<f8") for r in chunk]), [r[4] for r in chunk])
        for decision, latest, key, _, _ in chunk:
            dates.add(decision[:10])
            hasher.update(storage.encode(key) + b"\n")
    return latest


def _scores(db, start, until, model, output):
    totals = Counter()
    query = db.execute("SELECT decision,account,panel,id,action,kind,x,y FROM actions WHERE decision>=? "
                       "AND decision<? ORDER BY decision,account,action", (start, until))

    def predicted():
        while batch := query.fetchmany(BATCH):
            valid = [np.frombuffer(row[6], "<f8") for row in batch if row[6] is not None]
            estimates = iter(model.predict(np.stack(valid))) if valid else None
            for row in batch:
                pred = float(next(estimates)) if estimates is not None and row[6] is not None else None
                yield (*row[:6], pred, row[7])

    def records():
        for (decision, account, panel), group in groupby(predicted(), key=lambda row: row[:3]):
            winner = None
            complete = True
            for _, _, _, key, action, kind, pred, y in group:
                totals["validation_rows"] += 1
                complete &= pred is not None
                if pred is not None:
                    totals["oof_rows"] += 1
                    value = 0. if kind == "maintain" else pred
                    rank = (value, kind == "maintain")
                    if winner is None or rank > winner[0]:
                        winner = (rank, action, kind, y)
                    if y is not None:
                        totals["paired_rows"] += 1
                        totals["ridge_absolute_error"] += abs(pred - y)
                        totals["maintain_zero_absolute_error"] += abs(y)
                yield dict(record="prediction", decision_at=decision, account_id=account, panel_id=panel,
                           sample_id=key, action_id=action, action_kind=kind, prediction=pred,
                           maintain_reference=0.)
            if complete and winner is not None:
                totals["selected_panels"] += 1
                if winner[3] is not None:
                    totals["scored_selections"] += 1
                    totals["selected_delta_vs_maintain_sum"] += winner[3]
                yield dict(record="selection", decision_at=decision, account_id=account, panel_id=panel,
                           action_id=winner[1], action_kind=winner[2], estimated_delta=winner[0][0])
    storage.write_lines(output, records())
    return dict(totals)


def _seal(folder, receipt):
    storage.write(folder / "receipt.json", {"receipt": receipt, "digest": storage.digest(receipt)})


def _receipt(folder, identity, payload):
    envelope = storage.read(safe_child(folder, "receipt.json"))
    rec = envelope["receipt"]
    if (storage.digest(rec) != envelope["digest"] or rec["identity"] != identity
            or storage.file_hash(safe_child(folder, payload)) != rec["sha256"]):
        raise ValueError("T8 artifact failed integrity verification")
    return rec


def load_model(directory):
    """Load the verified final standardized sklearn Ridge pipeline."""
    import joblib
    directory = safe_child(directory)
    receipt = _receipt(directory, directory.name, "model.joblib")
    if storage.digest(receipt["inputs"]) != directory.name:
        raise ValueError("Incorrect T8 final model identity")
    model = joblib.load(safe_child(directory, "model.joblib"))
    scaler = model.steps[0][1]
    probes = [scaler.mean_, scaler.mean_ + scaler.scale_]
    if not np.allclose(model.predict(probes), receipt["probe_predictions"], rtol=1e-12, atol=1e-12):
        raise ValueError("T8 model reload changed its predictions")
    return model


def fit(project, scope, state, config, meter, rows_factory):
    from threadpoolctl import threadpool_limits
    from . import t8_data
    if scope not in {"engineering", "development"} or not state.get("ready"):
        raise ValueError("T8 fitting requires a ready development or engineering delivery")
    expected = {"development": "real", "engineering": "synthetic"}[scope]
    if state.get("kind") != expected or not state.get("delivery_id"):
        raise ValueError("Mismatched T8 delivery kind or identity")
    training = project.scope("training", scope)
    safe_child(training, "research_trials.sqlite3")
    cutoff = _stamp(state["cutoff"], cutoff=True)
    first, width = config["first_train_dates"], config["fold_dates"]
    if min(first, width) < 1 or cutoff > min(_stamp(v, cutoff=True) for v in
            (methods.HARD_CUTOFF, config["development_end_exclusive"])):
        raise ValueError("Invalid T8 development cutoff or fold configuration")
    legacy = state.get("schema", 3) == 2
    contract = registry.frozen_legacy_spec("T8_CAPACITY_V2" if legacy else "T8_ACTION_V3")
    protocol = {**contract, "first_train_dates": first, "fold_dates": width, "cutoff": cutoff,
                "action_selection": "maximum feasible value; maintain at zero wins ties; other ties by action id"}
    from . import account, data, labels, t5_data
    files = [Path(module.__file__) for module in (t8_data, methods, account, labels, data, t5_data)]
    if not legacy:
        from . import replay, t7_position
        files.extend([Path(replay.__file__), Path(t7_position.__file__)])
    files.append(Path(__file__))
    spec = {"protocol": protocol, "delivery_id": state["delivery_id"], "implementation":
            {f.name: storage.file_hash(f) for f in files},
            "versions": {p: version(p) for p in ("numpy", "scikit-learn", "joblib")}}
    if "position_sha256" in state:
        spec["position_publication_sha256"] = state["position_sha256"]
    scratch = project.path("training", scope, "t8", "scratch")
    with study.track(training, "fit", spec) as trial, threadpool_limits(limits=1):
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="t8-", dir=scratch) as temp:
            spool = Path(temp) / "actions.sqlite3"
            with closing(sqlite3.connect(spool)) as db:
                panel, days, maturities = _panel(db, rows_factory(), cutoff, state["delivery_id"], protocol)
                inputs = {"design": trial.key, "delivery_id": state["delivery_id"], "panel": panel}
                identity = storage.digest(inputs)
                folders = project.path("results", scope, "t8", identity)
                final = project.path("training", scope, "t8", "models", identity)
                result = _run(db, spool, panel, days, maturities, inputs, identity, folders, final,
                              meter, first, width, cutoff)
        trial.result = {k: result[k] for k in ("identity", "report", "model_sha256")}
        return dict(result, registration=trial.key, attempt=trial.attempt,
                    classification=trial.classification, resources=meter.snapshot())


def _run(db, spool, panel, days, maturities, inputs, identity, folders, final, meter, first, width, cutoff):
    import joblib
    # Find the first decision at which enough distinct decision dates actually matured.
    # Maturity may fall within a session; retain eligible decisions later on that day.
    nth = maturities[first - 1] if len(maturities) >= first else None
    second = db.execute("SELECT mature FROM actions WHERE x IS NOT NULL AND y IS NOT NULL "
                        "ORDER BY mature,id LIMIT 1 OFFSET 1").fetchone()
    earliest = db.execute("SELECT MIN(decision) FROM actions WHERE decision>?",
                          (max(nth, second[0]),)).fetchone()[0] if nth and second else None
    if earliest is None:
        raise ValueError("Insufficient mature T8 history for forward validation")
    later_days = [clock for clock in days if clock[:10] > earliest[:10]]
    starts = [earliest, *later_days[width - 1::width]]
    moments = StreamingRidge(panel["features"])
    mature_dates, train_ids = set(), sha256()
    previous, latest = "", None
    fits = added = 0
    totals = Counter()
    representative = None
    receipt_hashes = []
    checkpoints = iter([*starts, cutoff])
    def advance(before):
        nonlocal latest, previous
        # Recovered folds retain the original numeric batch boundaries even across cache hits.
        for checkpoint in checkpoints:
            latest = _advance(db, moments, previous, checkpoint, mature_dates, train_ids) or latest
            previous = checkpoint
            if checkpoint == before:
                break

    for index, (start, end) in enumerate(zip(starts, [*starts[1:], cutoff], strict=True)):
        folder = safe_child(folders, f"fold-{index:05d}")
        fold_id = storage.digest([identity, index, start, end])

        def publish_fold(stage):
            before = meter.snapshot()
            advance(start)
            model = moments.model()
            file = stage / "predictions.jsonl"
            scores = _scores(db, start, end, model, file)
            _seal(stage, dict(identity=fold_id, validation_start=start, validation_end_exclusive=end,
                  train_rows=moments.n, mature_train_dates=len(mature_dates), training_labels_mature_through=latest,
                  training_sample_ids_sha256=train_ids.hexdigest(), scores=scores, fitted=True,
                  sha256=storage.file_hash(file), resources_before=before, resources_after=meter.snapshot(),
                  threads=1, scratch_bytes=spool.stat().st_size))
        created = storage.publish(folder, publish_fold)
        rec = _receipt(folder, fold_id, "predictions.jsonl")
        totals.update(rec["scores"])
        if representative is None:
            representative = str(folder / "receipt.json")
        receipt_hashes.append(storage.digest({key: value for key, value in rec.items()
                                             if key not in {"resources_before", "resources_after", "scratch_bytes"}}))
        fits += int(created)
        added += storage.tree_bytes(folder) if created else 0
    if not totals["paired_rows"] or not totals["scored_selections"]:
        raise ValueError("No mature T8 forward predictions and complete scored action panels")

    def publish_model(stage):
        advance(cutoff)
        model = moments.model()
        scaler = model.steps[0][1]
        file = stage / "model.joblib"
        joblib.dump(model, file, compress=3)
        probes = model.predict([scaler.mean_, scaler.mean_ + scaler.scale_]).tolist()
        _seal(stage, dict(identity=identity, inputs=inputs, sha256=storage.file_hash(file),
              train_rows=moments.n, train_dates=len(mature_dates), training_labels_mature_through=latest,
              training_sample_ids_sha256=train_ids.hexdigest(), cutoff=cutoff, probe_predictions=probes))
    created = storage.publish(final, publish_model)
    fits += int(created)
    added += storage.tree_bytes(final) if created else 0
    rec = _receipt(final, identity, "model.joblib")
    load_model(final)
    scores = dict(totals)
    scores["ridge_mae"] = totals["ridge_absolute_error"] / totals["paired_rows"]
    scores["maintain_zero_mae"] = totals["maintain_zero_absolute_error"] / totals["paired_rows"]
    scores["mean_selected_delta_vs_maintain"] = totals["selected_delta_vs_maintain_sum"] / totals["scored_selections"]
    report = dict(identity=identity, delivery_id=inputs["delivery_id"], panel=panel,
                  fold_receipts_sha256=storage.digest(receipt_hashes), final_model=str(final),
                  model_sha256=rec["sha256"], final_train_rows=rec["train_rows"], fold_count=len(starts),
                  oof_rows=totals["oof_rows"], scores=scores, representative_fold=representative,
                  fold_directory=str(folders), first_decision_at=days[0], last_decision_day=days[-1][:10],
                  evaluation="paired single-decision action values vs maintain; sequential portfolio replay pending")
    summary = safe_child(folders, "summary")
    created = storage.publish(summary, lambda dest: storage.write(dest / "report.json", report))
    file = safe_child(summary, "report.json")
    if storage.read(file) != report:
        raise ValueError("Inconsistent T8 summary")
    added += storage.tree_bytes(summary) if created else 0
    return dict(report, report=str(file), final_reload_verified=True, fit_count=fits, incremental_bytes=added)
