"""Authenticate a frozen T8 formal-test registration without opening observation data."""
import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path

from .layout import safe_child

REGISTRATION_SCHEMA = "t8-formal-registration-v1"
MANIFEST_SCHEMA = "t8-formal-data-manifest-v1"
PURPOSE = "t8-formal-comparison"
SCOPE = "formal_test"
TEST_START = date(2026, 1, 1)
TEST_END = date(2027, 1, 1)
METADATA_LIMIT = 1024 * 1024
BINDINGS = {"model", "feature_transform", "weights", "strategy", "costs", "baseline",
            "funding", "evaluation", "implementation"}


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 identity")
    return value


def _day(value):
    if not isinstance(value, str):
        raise ValueError("Expected an ISO calendar date")
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return result


def _window(value):
    start, end = (_day(value[key]) for key in ("start", "end_exclusive"))
    if end <= start:
        raise ValueError("Expected a nonempty half-open date window")
    return start, end


def _relative(value):
    if not isinstance(value, str):
        raise ValueError("Expected a relative artifact path")
    path = Path(value)
    if (path.anchor or not path.parts or any(
            part == ".." or ":" in part or "\\" in part or part.endswith((".", " "))
            for part in path.parts)):
        raise ValueError("Expected a relative artifact path below its configured root")
    return path


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate keys in pinned formal metadata")
    return result


def _read_metadata(path, expected, schema):
    if path.suffix.lower() != ".json" or not path.is_file():
        raise ValueError(f"Expected an existing JSON metadata file: {path}")
    with path.open("rb") as handle:
        raw = handle.read(METADATA_LIMIT + 1)
    if len(raw) > METADATA_LIMIT:
        raise ValueError("Formal preflight accepts metadata of at most 1 MiB")
    if hashlib.sha256(raw).hexdigest() != _sha(expected):
        raise ValueError(f"Checksum mismatch for pinned formal metadata: {path}")
    obj = json.loads(raw, object_pairs_hook=_object)
    if (not isinstance(obj, dict) or obj.get("schema") != schema
            or obj.get("purpose") != PURPOSE or obj.get("scope") != SCOPE):
        raise ValueError(f"Wrong formal metadata schema, purpose or scope: {path}")
    return obj


def _registration(project, requested, expected):
    path = Path(requested)
    if not path.is_absolute() or not path.is_relative_to(project.formal):
        raise ValueError("Registration must be an absolute path below the configured formal root")
    path = safe_child(project.formal, _relative(path.relative_to(project.formal).as_posix()))
    spec = _read_metadata(path, expected, REGISTRATION_SCHEMA)
    if not isinstance(spec["study_id"], str) or not spec["study_id"].strip():
        raise ValueError("A formal study identity must be specified")
    frozen = datetime.fromisoformat(spec["frozen_at"])
    if frozen.utcoffset() is None:
        raise ValueError("Formal freeze timestamp needs an explicit timezone")
    if _day(spec["development_end_exclusive"]) > TEST_START:
        raise ValueError("Development must end before formal observations begin")
    start, end = _window(spec["window"])
    if not TEST_START <= start < end <= TEST_END:
        raise ValueError("Formal observations and targets must be within calendar year 2026")
    bindings = spec["bindings"]
    if set(bindings) != BINDINGS:
        raise ValueError("Formal registration does not bind every required study decision")
    for identity in bindings.values():
        _sha(identity)
    exposure = spec["exposure"]
    _sha(exposure["ledger_sha256"])
    if exposure["complete"] is not True or not isinstance(exposure["windows"], list):
        raise ValueError("Formal freeze requires a completed, pinned exposure declaration")
    return spec, start, end


def _manifest(project, reference, start, end):
    expected = _sha(reference["sha256"])
    path = safe_child(project.formal, _relative(reference["path"]))
    manifest = _read_metadata(path, expected, MANIFEST_SCHEMA)
    covered_start, covered_end = _window(manifest["window"])
    observed = _day(manifest["observations_available_end_exclusive"])
    matured = _day(manifest["mature_targets_end_exclusive"])
    if not (TEST_START <= covered_start <= start < end <= min(covered_end, observed, matured)
            <= TEST_END and covered_end <= TEST_END and matured <= observed <= covered_end):
        raise ValueError("Pinned input metadata does not attest the complete test window and target maturity")
    _sha(manifest["availability_clock_sha256"])
    refs = manifest["data_refs"]
    if not isinstance(refs, dict) or not refs:
        raise ValueError("Pinned data manifest needs data-root-relative input identities")
    for reference in refs.values():
        _relative(reference["path"])
        _sha(reference["sha256"])


def preflight(project, registration=None, registration_sha256=None):
    """Validate metadata explicitly supplied by the caller, with no directory or payload reads."""
    result = dict(target="T8", scope=SCOPE, ready=False, metadata_ready=False,
                  observation_rows_read=0, data_coverage_verified=False)
    if not registration or not registration_sha256:
        return dict(result, status="formal_registration_required", blockers=[
            "Supply the exact frozen registration path and its independently recorded SHA-256."
        ])
    try:
        spec, start, end = _registration(project, registration, _sha(registration_sha256))
        for window in spec["exposure"]["windows"]:
            exposed_start, exposed_end = _window(window)
            if max(start, exposed_start) < min(end, exposed_end):
                return dict(result, status="formal_window_overlaps_exposure", blockers=[
                    "The requested window overlaps an already exposed interval."
                ])
        _manifest(project, spec["data_manifest"], start, end)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return dict(result, status="formal_metadata_not_admitted", blockers=[str(exc)])
    return dict(result, status="formal_runner_unavailable", metadata_ready=True,
                study_id=spec["study_id"], registration_sha256=registration_sha256, blockers=[
                    "A separate formal T8 replay runner is not implemented."
                ])
