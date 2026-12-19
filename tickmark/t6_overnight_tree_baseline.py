"""Bind and consume the same-panel linear baseline for the T6 next-open tree study."""
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from . import storage, t6_overnight_proxy_fit as linear
from .layout import safe_child

DEFAULT_BASELINE = "e0cdda428c3fa5fadc0941e90f727afa77f4ac7d2299dcfdf3a54bb14f4a0cb9"
_ARCHIVE = "overnight-daily-proxy"
_OUTPUTS = ("oof.jsonl.gz", "scores.json")
_ROW_FIELDS = ("day", "asset", "sector", "label_day", "maturity_day", "gap", "close")
_LINE_FIELDS = ("stop", "defer", "resume")
_HASH = re.compile(r"[0-9a-f]{64}")


def _digest(value):
    if not isinstance(value, str) or _HASH.fullmatch(value) is None:
        raise ValueError("Invalid T6 linear baseline SHA-256")
    return value


def _paths(project, run):
    _digest(run)
    return (
        project.path("results", "development", "t6", _ARCHIVE, run),
        project.path("training", "development", "t6", _ARCHIVE, run),
    )


def _json(path, digest=None):
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if digest is not None and actual != _digest(digest):
        raise ValueError(f"T6 linear baseline checksum mismatch: {path.name}")
    return json.loads(payload), actual


def _receipt(results, training, run, digest=None):
    document, actual = _json(safe_child(results, "receipt.json"), digest)
    spec = document["spec"]
    registration = safe_child(training, "registration.json")
    if (document["run"] != run or document["status"] != "development_proxy_oof_complete"
            or storage.digest({"stage": "fit", "spec": spec}) != run
            or storage.digest(spec["protocol"]) != spec["protocol_id"]
            or spec["protocol"]["action"] != "train"
            or Path(document["training_registration"]) != registration
            or storage.encode(storage.read(registration)) != storage.encode(spec)
            or set(document["outputs"]) != set(_OUTPUTS)):
        raise ValueError("Invalid T6 linear baseline receipt or training registration")
    return document, actual


def _archive_ref(run, receipt, receipt_sha):
    return {
        "run": run,
        "receipt_sha256": receipt_sha,
        "folds_sha256": _digest(receipt["summary"]["folds_sha256"]),
        "outputs": {name: _digest(receipt["outputs"][name]) for name in _OUTPUTS},
    }


def plan(project, proxy_spec, baseline_run=DEFAULT_BASELINE):
    """Register the exact linear comparison and its bounded price-panel identity."""
    results, training = _paths(project, baseline_run)
    receipt, receipt_sha = _receipt(results, training, baseline_run)
    archived = receipt["spec"]
    compare_fields = ("delivery_id", "etfs", "protocol", "protocol_id", "contract_sha256")
    differences = [name for name in compare_fields
                   if storage.encode(proxy_spec[name]) != storage.encode(archived[name])]
    old_code, new_code = archived["implementation"], proxy_spec["implementation"]
    for name in sorted(old_code.keys() | new_code.keys()):
        # Sharing fold/array preparation changed this source hash while preserving the fit.
        # Future fit behavior changes must be treated as a new baseline.
        if old_code.get(name) == new_code.get(name):
            continue
        if (name == "t6_overnight_proxy_fit"
                and old_code.get(name) == "e7b4f40f58133479b7cd4c104ebeeb3c93201d41416162aa37ac6e71e8004081"
                and new_code.get(name) == "a4fcb6a46afd65b9f34c77e8e73102322f49935662a2a2fd9aade9c217e2a792"):
            continue
        differences.append(f"implementation.{name}")

    protocol = proxy_spec["protocol"]
    return {
        "mode": "refit" if differences else "archived",
        "requested_run": baseline_run,
        "reason": {"changed_dependencies": differences} if differences else None,
        "archive": _archive_ref(baseline_run, receipt, receipt_sha),
        "current_proxy_spec_id": storage.digest(proxy_spec),
        "scope": protocol["scope"],
        "delivery_id": proxy_spec["delivery_id"],
        "protocol_id": proxy_spec["protocol_id"],
        "first_decision": protocol["first_decision"],
        "last_decision": protocol["last_decision"],
        "cutoff": protocol["cutoff"],
    }


def _calendar_folds(folds, days):
    fold_days = linear.FOLD_DAYS
    starts = range(0, len(days), fold_days)
    if len(folds) != len(starts):
        raise ValueError("T6 linear baseline fold count differs from the panel")
    for i, start in enumerate(starts):
        record = folds[i]
        end = min(start + fold_days, len(days)) - 1
        if (record["fold"] != i or record["first_day"] != days[start]
                or record["last_day"] != days[end]
                or set(record["methods"]) != set(linear.METHODS[1:])):
            raise ValueError("T6 linear baseline fold identity differs from the panel")


def _bounds(parent, rows, days, cutoff):
    if (not days or not days[-1] < cutoff <= linear.CUTOFF
            or tuple(sorted(set(days))) != tuple(days)
            or (parent["first_decision"], parent["last_decision"], parent["cutoff"]) !=
               (days[0], days[-1], cutoff)):
        raise ValueError("T6 linear baseline uses a different development window")
    date_folds = {day: i // linear.FOLD_DAYS for i, day in enumerate(days)}
    positions = {}
    for i, row in enumerate(rows):
        day, asset = row["day"], row["asset"]
        label, maturity = row["label_day"], row.get("maturity_day")
        key = (day, asset)
        if (day not in date_folds or not asset or key in positions
                or (label is not None and not day < label < cutoff)
                or (maturity is not None and (label is None or not label <= maturity < cutoff))
                or (row["gap"] is not None and maturity is None)):
            raise ValueError("T6 linear baseline panel contains an invalid identity or date")
        positions[key] = i
    return date_folds, positions


def _anchor(value):
    return tuple(value) if value is not None else None


def _price(value):
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise ValueError("Invalid T6 linear baseline price line")
    return value if value is not None else np.nan


def _consume(payload, rows, date_folds, positions, folds):
    forecasts = {method: np.full((len(rows), 3), np.nan) for method in linear.METHODS}
    lines = {method: np.full((len(rows), 3), np.nan) for method in linear.METHODS}
    native_counts = [{method: 0 for method in linear.METHODS[1:]} for _ in folds]
    for record in payload:
        key = (record["day"], record["asset"])
        i = positions.pop(key, None)
        if i is None:
            raise ValueError("T6 linear baseline has a duplicate or unknown stock-day")
        row = rows[i]
        fold = date_folds[key[0]]
        expected_anchor = _anchor(row["anchor"])
        if (record["fold"] != fold
                or any(record[field] != row.get(field) for field in _ROW_FIELDS)
                or _anchor(record["anchor"]) != expected_anchor
                or set(record["methods"]) != set(linear.METHODS)):
            raise ValueError("T6 linear baseline stock-day payload differs from the current panel")
        previous, quantiles = None, None
        for method in linear.METHODS:
            prediction = record["methods"][method]
            native = expected_anchor is not None
            if method != "E":
                native = (native and row["features"].get(method) is not None
                          and folds[fold]["methods"][method]["status"] == "fit")
            actual = _anchor(prediction["quantiles"])
            if native:
                if (actual is None or len(actual) != 3 or not all(math.isfinite(q) for q in actual)
                        or not actual[0] <= actual[1] <= actual[2]
                        or (method == "E" and actual != expected_anchor)):
                    raise ValueError("Invalid native T6 linear quantiles")
                forecasts[method][i] = actual
                if method != "E":
                    native_counts[fold][method] += 1
                previous, quantiles = method, actual
            if prediction["used_method"] != previous or actual != quantiles:
                raise ValueError("T6 linear baseline fallback differs from its native predictions")
            lines[method][i] = [_price(prediction[field]) for field in _LINE_FIELDS]
    if positions:
        raise ValueError("T6 linear baseline is missing stock-day rows")
    for fold, counts in zip(folds, native_counts, strict=True):
        for method, count in counts.items():
            record = fold["methods"][method]
            expected = record["eligible_prediction_rows"] if record["status"] == "fit" else 0
            if count != expected:
                raise ValueError(f"T6 linear baseline native {method} coverage differs from its fold")
    return forecasts, folds, lines


def load(project, parent, rows, days, cutoff):
    """Recover native E/A/B/C forecasts and the issued S/U/H lines for the registered panel."""
    date_folds, positions = _bounds(parent, rows, days, cutoff)
    if parent["mode"] == "refit":
        fitted = linear.fit_oof(rows, days, cutoff=cutoff)
        _calendar_folds(fitted["folds"], days)
        return _consume(fitted["predictions"], rows, date_folds, positions, fitted["folds"])
    if parent["mode"] != "archived":
        raise ValueError("Unknown T6 linear baseline mode")

    run = parent["requested_run"]
    results, training = _paths(project, run)
    archive = parent["archive"]
    receipt, receipt_sha = _receipt(results, training, run, archive["receipt_sha256"])
    if (_archive_ref(run, receipt, receipt_sha) != archive
            or receipt["spec"]["delivery_id"] != parent["delivery_id"]
            or receipt["spec"]["protocol_id"] != parent["protocol_id"]
            or receipt["spec"]["protocol"]["scope"] != parent["scope"]):
        raise ValueError("T6 linear baseline differs from its pinned reference")

    folds, _ = _json(safe_child(training, "folds.json"), archive["folds_sha256"])
    _calendar_folds(folds, days)
    if (receipt["summary"]["oof_rows"] != len(rows) or receipt["summary"]["folds"] != len(folds)
            or storage.file_hash(safe_child(results, "scores.json")) != archive["outputs"]["scores.json"]):
        raise ValueError("T6 linear baseline output differs from its registered receipt")

    with safe_child(results, "oof.jsonl.gz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != archive["outputs"]["oof.jsonl.gz"]:
            raise ValueError("T6 linear baseline OOF checksum mismatch")
        stream.seek(0)
        with gzip.GzipFile(fileobj=stream, mode="rb") as zipped:
            return _consume((json.loads(line) for line in zipped), rows, date_folds, positions, folds)
