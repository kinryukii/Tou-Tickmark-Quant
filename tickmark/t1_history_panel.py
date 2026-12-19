"""Immutable, content-addressed T1 historical-bar sample projections."""
import gzip
import hashlib
import json
import math
import re
from datetime import datetime, timezone

from . import data, labels, storage, t1_history, t1_samples
from .layout import safe_child


def _folder(project, identity):
    if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("Expected a full T1 snapshot digest")
    return project.path("training", "development", "t1", "historical-inputs", identity)


def _stop(cutoff):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T1 snapshot crosses development cutoff")
    return datetime.fromisoformat(cutoff).replace(tzinfo=timezone.utc)


def _row(raw, stop):
    row = {k: v for k, v in raw.items() if k != "delivery_id"}
    if (row["target"] != "T1" or row["unit"] != "return" or row["asset"] not in t1_history.OBJECTS
            or row["clock"] != "historical_bar_proxy_close_plus_5"
            or row["cash_basis"] != t1_samples.CASH_BASIS or row["horizon"] != "5_sessions"):
        raise ValueError("Invalid T1 historical row contract")
    times = {}
    for key in ("decision_at", "available_at", "end_at", "features_available_at", "label_available_at"):
        stamp = row[key]
        if stamp is not None:
            t = labels.timestamp(stamp)
            if t >= stop:
                raise ValueError("Historical sample clock reaches development cutoff")
            times[key] = t
            row[key] = t.isoformat()
    decision = times["decision_at"]
    if not decision < times["available_at"] <= times["end_at"]:
        raise ValueError("T1 snapshot execution horizon is inconsistent")
    sample_id = f"T1|{t1_history.MODE}|{row['asset']}|{decision.date().isoformat()}"
    if row["sample_id"] != sample_id:
        raise ValueError("T1 snapshot sample identity mismatch")
    features = row["features"]
    if features is None:
        if not row["missing_reason"] or "features_available_at" in times:
            raise ValueError("Incomplete T1 feature absence record")
    elif (row["missing_reason"] or len(features) != len(t1_samples.FEATURES)
          or not all(math.isfinite(value) for value in features)
          or times.get("features_available_at", stop) > decision):
        raise ValueError("Invalid T1 decision features or availability")
    if row["own_return"] is None:
        if row["cash_relative"] is not None or not row["label_missing_reason"] or "label_available_at" in times:
            raise ValueError("Incomplete T1 label absence record")
    elif (row["label_missing_reason"] or row["cash_relative"] != row["own_return"]
          or not math.isfinite(row["own_return"]) or "label_available_at" not in times
          or times["label_available_at"] < times["end_at"]):
        raise ValueError("Invalid T1 zero-cash label value or maturity")
    return row


def _identity_key(cutoff, rule_digest, digest, count):
    return dict(schema=1, target="T1", mode=t1_history.MODE, cutoff=cutoff,
                rules_sha256=rule_digest, canonical_rows_sha256=digest, rows=count)


def _manifest(project, snapshot, cutoff, rule_digest):
    _stop(cutoff)
    folder = _folder(project, snapshot)
    manifest = storage.read(safe_child(folder, "manifest.json"))
    key = manifest["identity"]
    if (storage.digest(key) != snapshot or key != _identity_key(cutoff, rule_digest,
            key["canonical_rows_sha256"], key["rows"]) or key["rows"] <= 0):
        raise ValueError("Historical snapshot identity, rules, or cutoff mismatch")
    origin = storage.read(safe_child(folder, "source.json"))
    if storage.digest(origin) != manifest["source_sha256"]:
        raise ValueError("Historical snapshot provenance integrity failed")
    return folder, manifest, origin


def rules_for(project, snapshot_id, cutoff):
    """Resolve known snapshot rules using only its immutable manifest and provenance."""
    _stop(cutoff)
    folder = _folder(project, snapshot_id)
    rule_digest = storage.read(safe_child(folder, "manifest.json"))["identity"]["rules_sha256"]
    for rules in (t1_history.RULES, t1_history.PREVIOUS_FULL_RULES, t1_history.FULL_RULES):
        if storage.digest(rules) == rule_digest:
            _manifest(project, snapshot_id, cutoff, rule_digest)
            return rules
    raise ValueError("Unknown T1 historical snapshot rules")


def state_for(project, snapshot_id, cutoff, rules):
    _, manifest, origin = _manifest(project, snapshot_id, cutoff, storage.digest(rules))
    return {**origin["input"], "target": "T1", "scope": "development", "kind": "real",
            "status": "historical_snapshot_ready", "ready": True, "missing": [],
            "evidence_mode": t1_history.MODE, "delivery_id": snapshot_id, "snapshot_id": snapshot_id,
            "cutoff": cutoff, "rules_sha256": manifest["identity"]["rules_sha256"],
            "eligible_for_certified_pit_or_live_use": False}


def freeze(project, rows, state, audit, rules):
    if (not state["ready"] or state["scope"] != "development" or state["target"] != "T1"
            or state["kind"] != "real" or state["evidence_mode"] != t1_history.MODE):
        raise ValueError("Expected a registered real historical development input")
    cutoff = state["cutoff"]
    stop = _stop(cutoff)
    ordered = sorted(rows, key=lambda r: (labels.timestamp(r["decision_at"]), r["sample_id"]))
    if not ordered:
        raise ValueError("Empty T1 historical snapshot")
    def lines():
        previous = None
        for raw in ordered:
            if raw["delivery_id"] != state["delivery_id"]:
                raise ValueError("Historical sample differs from registered input")
            row = _row(raw, stop)
            key = row["decision_at"], row["sample_id"]
            if previous is not None and key <= previous:
                raise ValueError("Duplicate historical sample decision/object")
            previous = key
            yield storage.encode(row) + b"\n"
    digest = hashlib.sha256()
    for line in lines():
        digest.update(line)
    identity = _identity_key(cutoff, storage.digest(rules), digest.hexdigest(), len(ordered))
    snapshot = storage.digest(identity)
    folder = _folder(project, snapshot)
    def write(staging):
        path = staging / "panel.jsonl.gz"
        written = hashlib.sha256()
        with path.open("wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", compresslevel=3, mtime=0) as gz:
            for line in lines():
                written.update(line)
                gz.write(line)
        if written.hexdigest() != identity["canonical_rows_sha256"]:
            raise ValueError("T1 samples changed during publication")
        origin = {"input": {key: state[key] for key in ("input_inventory_id", "role_ids", "files_per_role",
                                                        "minute_partitions") if key in state},
                  "source_delivery_id": state["delivery_id"], "rules": rules, "audit": audit}
        storage.write(staging / "source.json", origin)
        storage.write(staging / "manifest.json", {"identity": identity, "gzip_sha256": storage.file_hash(path),
                                                 "source_sha256": storage.digest(origin)})
    storage.publish(folder, write)
    _, manifest, _ = _manifest(project, snapshot, cutoff, storage.digest(rules))
    path = safe_child(folder, "panel.jsonl.gz")
    if storage.file_hash(path) != manifest["gzip_sha256"]:
        raise ValueError("T1 frozen panel integrity failed")
    return snapshot, path


def load(project, state):
    snapshot = state["delivery_id"]
    folder, manifest, origin = _manifest(project, snapshot, state["cutoff"], state["rules_sha256"])
    stop = _stop(state["cutoff"])
    digest = hashlib.sha256()
    rows = []
    previous = None
    path = safe_child(folder, "panel.jsonl.gz")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["gzip_sha256"]:
            raise ValueError("T1 frozen panel integrity failed before decoding")
        stream.seek(0)
        with gzip.GzipFile(fileobj=stream, mode="rb") as gz:
            for line in gz:
                digest.update(line)
                row = _row(json.loads(line), stop)
                key = row["decision_at"], row["sample_id"]
                if previous is not None and key <= previous:
                    raise ValueError("Historical projection order or identity changed")
                previous = key
                rows.append({**row, "delivery_id": snapshot})
    identity = manifest["identity"]
    if len(rows) != identity["rows"] or digest.hexdigest() != identity["canonical_rows_sha256"]:
        raise ValueError("Canonical historical projection hash mismatch")
    return rows, origin["audit"]
