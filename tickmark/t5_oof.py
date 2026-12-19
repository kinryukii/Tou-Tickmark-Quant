"""Causal, streaming T5 joins against completed T1/T2/T3 out-of-fold predictions."""
from collections import defaultdict
from contextlib import closing
from math import isfinite
import json
import re
import sqlite3

from . import methods, storage, t1_history, t2_history, t2_samples, t3_history
from .layout import safe_child

LABELS = {"T1": "t1-5d-own_return-v1", "T2": t2_samples.LABEL_VERSION,
          "T3": "T3-5-session-relative-v1"}
RUN_KEYS = {"T1": "$.runs.own_return", "T2": "$.run", "T3": "$.run_id"}


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid frozen upstream identity")
    return value


def _source_contract(target, historical_replay):
    prefix = () if target == "T3" else (target.lower(),)
    if historical_replay and target == "T3":
        return ("t3", "historical"), "T3-contiguous-gross-open-to-fifth-close-v1", t3_history.REPLAY, t3_history.REPLAY
    if historical_replay and target == "T1":
        return prefix, "t1-historical-5d-own_return-v1", t1_history.FEATURE_VERSION, t1_history.MODE
    if target == "T2":
        feature = t2_history.FEATURE_VERSION if historical_replay else t2_samples.FEATURE_VERSION
        mode = t2_history.MODE if historical_replay else "certified"
        return prefix, LABELS[target], feature, mode
    return prefix, LABELS[target], None, "certified"


def _registry_path(project, scope):
    path = project.path("training", scope, "research_trials.sqlite3")
    for suffix in ("-wal", "-shm", "-journal"):
        safe_child(path.parent, path.name + suffix)
    return path


def _registration_markers(target, mode):
    if target == "T2":
        return (None, None, None, None)
    if mode == t1_history.MODE:
        return (None, None, mode, mode)
    if mode == t3_history.REPLAY:
        return (mode, mode, None, None)
    return (None, None, None, None)


def registration_status(project, scope, *, cutoff, historical_replay=False):
    """Read identities and attempt states only. Never open scores, predictions or model blobs."""
    limit = methods._utc(cutoff, cutoff=True)
    if limit > methods._utc(methods.HARD_CUTOFF, cutoff=True):
        raise ValueError("T5 upstream status exceeds development cutoff")
    requested = {t: _source_contract(t, historical_replay)[3] for t in LABELS}
    out = {t: {"evidence_mode": mode, "status": "not_registered"} for t, mode in requested.items()}
    path = _registry_path(project, scope)
    if not path.is_file():
        return out
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        tables = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('designs','attempts')").fetchone()[0]
        if tables != 2:
            return out
        for target in LABELS:
            for mode in dict.fromkeys(_source_contract(target, historical)[3] for historical in (False, True)):
                p_mode, result_mode, p_historical, result_historical = _registration_markers(target, mode)
                binding_type = "object" if target == "T2" and mode == t2_history.MODE else None
                # T5 historical v1 binds the original T1 feature contract.
                found = db.execute("""SELECT a.status, d.id, a.id, json_extract(d.spec,'$.delivery_id'),
                           CASE WHEN a.status='completed' AND json_valid(a.result) THEN json_extract(a.result,?) END,
                           CASE WHEN a.status='completed' AND json_valid(a.result) THEN json_extract(a.result,'$.mode') END,
                           CASE WHEN a.status='completed' AND json_valid(a.result) THEN json_extract(a.result,'$.evidence_mode') END
                    FROM designs d JOIN attempts a ON d.id=a.design_id
                    WHERE d.stage='fit' AND json_extract(d.spec,'$.protocol.target')=?
                      AND json_extract(d.spec,'$.cutoff')<=? AND json_extract(d.spec,'$.protocol.mode') IS ?
                      AND json_extract(d.spec,'$.protocol.historical_rules.evidence_mode') IS ?
                      AND (CASE WHEN ?='T2' THEN json_type(d.spec,'$.protocol.source_binding') END) IS ?
                      AND (CASE WHEN ?='T1' THEN
                          json_type(d.spec,'$.protocol.historical_rules.additional_minute_sources') END) IS NULL
                    ORDER BY (a.status='completed') DESC, a.id DESC LIMIT 1""",
                                   (RUN_KEYS[target], target, limit.date().isoformat(), p_mode, p_historical, target, binding_type, target)).fetchone()
                if not found:
                    continue
                stage, design, attempt, feed, run, r_mode, r_historical = found
                entry = dict(evidence_mode=mode, status=stage, study_id=design, attempt_id=attempt, delivery_id=feed)
                if stage == "completed":
                    if ((r_mode, r_historical) == (result_mode, result_historical) and
                            isinstance(run, str) and re.fullmatch("[0-9a-f]{64}", run)):
                        entry["run_id"] = run
                    else:
                        entry["status"] = "inconsistent_completed_registration"
                if mode == requested[target]:
                    out[target].update(entry)
                else:
                    out[target].setdefault("other_registrations", []).append(entry)
    return out


def _sources(project, scope, run_ids, delivery_ids, limit, historical_replay=False, *, targets=tuple(LABELS)):
    if type(historical_replay) is not bool:
        raise ValueError("Invalid T5 upstream evidence selection")
    selected = set(targets)
    if (scope not in ("development", "engineering") or not selected or not selected <= set(LABELS)
            or len(selected) != len(targets) or set(run_ids) != selected or set(delivery_ids) != selected):
        raise ValueError("Expected one frozen run and delivery per requested upstream target")
    db_path = _registry_path(project, scope)
    if not db_path.is_file():
        raise ValueError("No completed upstream design registry in the requested scope")
    sources = {}
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        for target in targets:
            run_id, feed = _sha(run_ids[target]), _sha(delivery_ids[target])
            prefix, expected_label, historical_feature, mode = _source_contract(target, historical_replay)
            run = project.path("training", scope, *prefix, "models", "runs", run_id)
            store = project.path("results", scope, *prefix, "models")
            plan = storage.read(safe_child(run, "manifest.json"))
            if storage.digest(plan) != run_id or plan["prediction_layout"] != "external_sha256":
                raise ValueError("Upstream plan identity mismatch: " + target)
            dataset = _sha(plan["dataset"])
            meta = storage.read(safe_child(store, "datasets", dataset, "manifest.json"))
            core = {k: v for k, v in meta.items() if k != "sha256"}
            cap = methods._utc(meta["cutoff"], cutoff=True)
            if (storage.digest(core) != dataset or meta["target"] != target or meta["unit"] != "return"
                    or meta["label_version"] != expected_label or meta["data_version"] != feed
                    or (historical_feature is not None and meta["feature_version"] != historical_feature)
                    or cap > limit or cap.time().isoformat() != "00:00:00"):
                raise ValueError("Upstream delivery, cutoff or output mismatch: " + target)
            registration = db.execute("""SELECT json_extract(d.spec, '$.protocol.mode'),
                    json_extract(a.result, '$.mode'), json_extract(d.spec, '$.protocol.historical_rules.evidence_mode'),
                    json_extract(a.result, '$.evidence_mode'),
                    CASE WHEN ?='T2' THEN json_extract(d.spec,'$.protocol.source_binding') END
                FROM designs d JOIN attempts a ON d.id=a.design_id
                WHERE d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')=?
                  AND json_extract(d.spec,'$.delivery_id')=? AND json_extract(d.spec,'$.cutoff')=?
                  AND json_extract(a.result,?)=?""",
                               (target, target, feed, cap.date().isoformat(), RUN_KEYS[target], run_id))
            evidence = _registration_markers(target, mode)
            historical_t2 = target == "T2" and mode == t2_history.MODE
            if not any(record[:4] == evidence and (
                    storage.digest(json.loads(record[4])) == feed if historical_t2 and record[4] is not None
                    else record[4] is None and not historical_t2) for record in registration):
                raise ValueError("Unregistered or incomplete upstream fit: " + target)
            sources[target] = (run, store, plan, cap, meta["feature_version"], expected_label, mode)
    return sources


def _forecasts(target, run, store, plan, cap, feature_version, label_version, evidence_mode):
    names = methods.list_methods(target)
    if names != (methods.DEFAULT_PAIR if target == "T3" else ("ridge",)):
        raise ValueError("T5 upstream method specification changed: " + target)
    previous = None
    for fold in range(plan["fold_count"]):
        receipts, streams = [], []
        try:
            for method in names:
                folder = safe_child(run, method, f"fold-{fold:05d}")
                receipt, blob = methods._read_fold(folder, run.name, method, fold, check_model=True, result_store=store)
                if receipt["fit_count"] and not receipt.get("training_features_available_through"):
                    raise ValueError("Upstream fold lacks its training feature availability clock")
                if receipt["params"] != plan["method_params"][method]:
                    raise ValueError("Upstream fold parameters disagree with its frozen plan")
                receipts.append(receipt)
                streams.append(methods._read_rows(blob))
            start = methods._utc(receipts[0]["validation_start"])
            if any(methods._utc(r["validation_start"]) != start for r in receipts) or start >= cap:
                raise ValueError("Misaligned upstream validation fold")
            seen = 0
            for aligned in zip(*streams, strict=True):
                seen += 1
                row = aligned[0]
                identity = ("sample_id", "asset", "decision_at", "available_at", "end_at", "benchmark",
                            "target", "unit", "label_version", "feature_version")
                if (row["target"] != target or row["unit"] != "return" or row["label_version"] != label_version
                        or row["feature_version"] != feature_version
                        or (target == "T1" and row["benchmark"] != "self")
                        or (target == "T2" and row["benchmark"] == row["asset"])
                        or any(any(r[k] != row[k] for k in identity) or r["method"] != method
                               or r["fold"] != fold or r["method_version"] != plan["implementation"]
                               for r, method in zip(aligned, names))):
                    raise ValueError("Inconsistent upstream prediction identity")
                decision, entry, end = (methods._utc(row[k]) for k in ("decision_at", "available_at", "end_at"))
                key = (decision, row["sample_id"])
                if not start <= decision < entry < end < cap or (previous is not None and key <= previous):
                    raise ValueError("Non-causal or unordered upstream prediction")
                previous = key
                if any(r["prediction"] is None for r in aligned):
                    continue
                if (fold == 0 or any(not r["fit_count"] for r in receipts)
                        or any(r["missing_reason"] or not isfinite(r["prediction"])
                               or methods._utc(r["features_available_at"]) > decision for r in aligned)):
                    raise ValueError("Prediction lacks a causal fitted upstream fold")
                mature = max(methods._utc(r["training_labels_mature_through"]) for r in receipts)
                # Reconstructed EOD signal. The next execution time is a conservative use
                # boundary, distinct from an observed publication time. Honor later evidence.
                known = max([entry, *(methods._utc(r[k]) for r in (*aligned, *receipts)
                            for k in ("prediction_published_at", "model_available_at") if r.get(k))])
                if known >= end:
                    continue
                value = sum(r["prediction"] / len(aligned) for r in aligned)
                data = dict(run_id=run.name, subject=row["asset"], benchmark=row["benchmark"], fold=fold,
                            train_labels_through=mature.isoformat(), fold_validation_start_at=start.isoformat(),
                            upstream_evidence_mode=evidence_mode, upstream_label_version=label_version,
                            decision_at=decision.isoformat(),
                            available_at=known.isoformat(), target_start_at=entry.isoformat(), end_at=end.isoformat(),
                            forecast_clock_basis="reconstructed_eod_no_earlier_than_execution_and_known_clocks",
                            prediction=value)
                yield decision, known, end, data
            if any(r["prediction_count"] != seen for r in receipts):
                raise ValueError("Upstream prediction count disagrees with its fold receipt")
        finally:
            for stream in streams:
                stream.close()


class OOFJoin:
    """Consume reviews in chronological order. Only unexpired forecasts stay in RAM."""
    def __init__(self, project, scope, *, run_ids, delivery_ids, cutoff, historical_replay=False):
        self.limit = methods._utc(cutoff, cutoff=True)
        if self.limit > methods._utc(methods.HARD_CUTOFF, cutoff=True):
            raise ValueError("T5 upstream read exceeds the development boundary")
        sources = _sources(project, scope, run_ids, delivery_ids, self.limit, historical_replay)
        self.streams = {t: _forecasts(t, *source) for t, source in sources.items()}
        self.pending = {}
        self.live = {t: defaultdict(list) for t in LABELS}
        self.review = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        for stream in self.streams.values():
            stream.close()
        self.live.clear()

    def lookup(self, review_at, *, market, sector, asset):
        review = methods._utc(review_at)
        if review >= self.limit or (self.review is not None and review < self.review):
            raise ValueError("T5 review clock is outside the sequential development window")
        if review != self.review:
            for target, stream in self.streams.items():
                pool = self.live[target]
                for subject in list(pool):
                    pool[subject] = [item for item in pool[subject] if review < item[2]]
                    if not pool[subject]:
                        del pool[subject]
                event = self.pending[target] if target in self.pending else next(stream, None)
                while event is not None and event[0] <= review:
                    if review < event[2]:
                        pool[event[3]["subject"]].append(event)
                    event = next(stream, None)
                self.pending[target] = event
            self.review = review
        result = {}
        for target, subject in zip(LABELS, (market, sector, asset)):
            for _, known, _, record in reversed(self.live[target].get(subject, ())):
                if known <= review and (target != "T3" or record["benchmark"] == sector):
                    result[target] = record.copy()
                    break
        return result

