"""Consume the producer's frozen, date-partitioned T5 review projections (ticket 003).

The calendar and review JSONL partitions contain no raw price history. The producer
computes daily/minute projections and replays both paths using its frozen inputs.
In each filename first_last_lastKnowledge, first is a conservative lower bound
for *all* historical observation and knowledge timestamps in the partition,
including each OOF fit's last mature training label. Last includes the target
endpoint; lastKnowledge also covers later receipt publication. fixed_exit_at
is a precommitted schedule, known with the position, rather than an observation.
The producer must emit every eligible account/asset/review from the frozen
holdings calendar, including reviews without usable inputs or mature labels.
The adapter cannot detect an omitted holding absent a separate source ledger.
See the synthetic delivery in tests/test_t5_data.py for the wire format.
"""
import codecs
import csv
import hashlib
import io
import os
import json
import re
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from zoneinfo import ZoneInfo

from . import storage
from .data import HARD_STOP, PARTITION_NAME, _day, _stamp
from .labels import account_difference, number, positive, timestamp
from .layout import safe_child

MANIFEST = "tickmark-t5-delivery-v1.json"
HISTORICAL_MANIFEST = "tickmark-t5-historical-delivery-v1.json"
HISTORICAL_LABEL_VERSION = "t5-hold-minus-sell-tax-paid-usd-minute-open-v2"
FEATURE_VERSION = "t5-daily-minute-oof-account-v1"
LABEL_VERSION = "t5-hold-minus-sell-tax-paid-usd-v1"
FEATURES = ("daily_return_1d", "daily_volatility_20d", "minute_return_30m",
            "minute_dollar_volume_30m", "market_oof", "sector_oof", "stock_oof",
            "quantity", "cost_basis_usd", "cash_usd", "realized_ytd_usd")
SOURCES = ("calendar", "daily", "minute", "minute_clock", "minute_vintage", "account",
           "policy", "cost", "tax")
TARGETS = ("T1", "T2", "T3")
ROLES = ("t5_calendar", "t5_reviews")


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing evidence identity")
    return value


# Repeated holdings within and across review panels share one security identifier.
_asset_id = lru_cache(maxsize=2048)(_id)


@lru_cache(maxsize=2048)
def _review_timestamp(value):
    return timestamp(_stamp(value))


def shared_calendar_parts(root, entries, cutoff):
    """Resolve authenticated common calendar files from the configured data root."""
    parts = []
    for item in entries:
        part = {key: item[key] for key in ("path", "first", "last", "last_knowledge_date", "sha256")}
        name = Path(part["path"])
        if name.parts[:-1] != ("training-input", "calendar") or name.suffix != ".csv":
            raise ValueError("Invalid shared T5 calendar path")
        bounds = tuple(_day(part[k]) for k in ("first", "last", "last_knowledge_date"))
        match = PARTITION_NAME.fullmatch(name.stem)
        if not match or match.groups() != bounds or not bounds[0] <= bounds[1] <= bounds[2]:
            raise ValueError("Invalid shared T5 calendar bounds")
        if bounds[0] >= cutoff:
            continue
        if bounds[2] >= cutoff or not re.fullmatch("[0-9a-f]{64}", part["sha256"]):
            raise ValueError("Mixed-boundary calendar or invalid SHA256")
        part["role"] = "t5_calendar"
        path = safe_child(root, *name.parts)
        if not path.is_file():
            raise ValueError("Missing shared T5 calendar partition")
        parts.append((part, path))
    if not parts or len({p for _, p in parts}) != len(parts):
        raise ValueError("Missing or duplicate shared T5 calendar partition")
    return sorted(parts, key=lambda pair: pair[0]["first"])


def label_contract(historical_replay):
    if type(historical_replay) is not bool:
        raise ValueError("T5 evidence mode must be selected explicitly")
    return (("historical_rules", HISTORICAL_LABEL_VERSION, "next_session_same_clock_plus_one_minute")
            if historical_replay else ("certified", LABEL_VERSION, "next_session_same_clock"))


def _check_contract(record, historical_replay):
    mode, version, _ = label_contract(historical_replay)
    if (record.get("evidence_mode", "certified") != mode or
            record.get("label_version", LABEL_VERSION) != version):
        raise ValueError("T5 historical and certified label evidence cannot be mixed")


def _delivery(root, cutoff, shared_root=None, historical_replay=False):
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T5 cutoff exceeds the development boundary")
    manifest = storage.read(safe_child(root, HISTORICAL_MANIFEST if historical_replay else MANIFEST))
    _check_contract(manifest, historical_replay)
    if manifest["schema"] != 1 or manifest["kind"] not in ("real", "synthetic"):
        raise ValueError("unsupported T5 delivery")
    _id(manifest["version"])
    for group, keys in (("sources", SOURCES), ("upstream", TARGETS)):
        for key in keys:
            _id(manifest[group][key])
    limit = min(_day(manifest["exclusive_cutoff"]), cutoff)
    parts = {role: [] for role in ROLES}
    seen = set()
    for part in manifest["partitions"]:
        role = part["role"]
        name = Path(part["path"])
        if role not in parts or name.parts[:-1] != ("training-input", role):
            raise ValueError("unexpected T5 delivery path")
        match = PARTITION_NAME.fullmatch(name.stem)
        bounds = tuple(_day(part[k]) for k in ("first", "last", "last_knowledge_date"))
        if name.suffix != ".jsonl" or not match or match.groups() != bounds:
            raise ValueError("T5 partition filename contradicts its bounds")
        first, last, known = bounds
        if first > last or known < last or name in seen:
            raise ValueError("invalid T5 partition bounds or duplicate")
        seen.add(name)
        if first >= limit:
            continue
        if max(last, known) >= limit:
            raise ValueError("physically split mixed-boundary T5 partition before reading")
        path = safe_child(root, *name.parts)
        if not path.is_file() or not re.fullmatch("[0-9a-f]{64}", part["sha256"]):
            raise ValueError("missing T5 partition or digest")
        parts[role].append((part, path))
    if "shared_calendar" in manifest:
        if shared_root is None or safe_child(shared_root, "T5") != safe_child(root) or parts["t5_calendar"]:
            raise ValueError("Shared calendar requires the T5 producer directory and a single calendar source")
        shared = shared_calendar_parts(shared_root, manifest["shared_calendar"], limit)
        if manifest["sources"]["calendar"] != storage.digest([p for p, _ in shared]):
            raise ValueError("Shared T5 calendar identity mismatch")
        parts["t5_calendar"] = shared
    if not all(parts.values()):
        raise ValueError("T5 requires both calendar and review partitions")
    return manifest, parts, limit


def preflight(root, *, cutoff=HARD_STOP, shared_root=None, historical_replay=False, required_accounting=None):
    """Read only manifest and path metadata; leave source digest/rows for registered fit."""
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T5 cutoff exceeds the development boundary")
    report = dict(ready=False, status="waiting_for_t5_delivery", cutoff=cutoff, missing=[])
    mode, version, _ = label_contract(historical_replay)
    report.update(evidence_mode=mode, label_version=version)
    filename = HISTORICAL_MANIFEST if historical_replay else MANIFEST
    if not safe_child(root, filename).is_file():
        return {**report, "missing": [filename]}
    try:
        m, parts, limit = _delivery(root, cutoff, shared_root, historical_replay)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        return {**report, "status": "invalid_t5_delivery", "missing": [str(exc)]}
    if required_accounting is not None:
        actual = m["sources"]["cost"], m["sources"]["tax"]
        expected = required_accounting["cost_version"], required_accounting["tax_version"]
        if actual != expected:
            return {**report, "status": "t5_accounting_mismatch",
                    "delivery_accounting": dict(cost_version=actual[0], tax_version=actual[1]),
                    "missing": ["T5 review delivery with the planned cost and tax versions"]}
    return dict(ready=True, status="t5_manifest_ready", missing=[], cutoff=limit,
                kind=m["kind"], version=m["version"], delivery_id=storage.digest(m),
                evidence_mode=mode, label_version=version,
                upstream=m["upstream"], partitions=sum(map(len, parts.values())))


# Small physical partitions can be authenticated in memory without a second read.
SMALL_PARTITION_BYTES = 4 * 1024 * 1024


def _records(partitions):
    for part, path in partitions:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size <= SMALL_PARTITION_BYTES:
                payload = stream.read(size + 1)
                if len(payload) != size:
                    raise ValueError("T5 partition size changed during validation: " + str(path))
                digest = hashlib.sha256(payload).hexdigest()
                records = io.BytesIO(payload)
                del payload
            else:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                records = stream
            if digest != part["sha256"]:
                raise ValueError("T5 partition digest mismatch: " + str(path))
            if path.suffix == ".csv":
                reader = csv.DictReader(codecs.iterdecode(records, "utf-8-sig"))
                for row in reader:
                    yield {k: row[k] for k in ("session", "open_at", "close_at")}, part
            else:
                for line in records:
                    yield json.loads(line), part
            del records


def _time(value, part, *, knowledge=False):
    stamp = _review_timestamp(value)
    day = stamp.date().isoformat()
    upper = part["last_knowledge_date"] if knowledge else part["last"]
    if not part["first"] <= day <= upper:
        raise ValueError("T5 timestamp contradicts physical partition bounds")
    return stamp


def _calendar(parts, source):
    sessions = {}
    for row, part in _records(parts):
        day = _day(row["session"])
        op, cl = (_time(row[k], part) for k in ("open_at", "close_at"))
        if (not op < cl or any(t.date().isoformat() != day or t.second or t.microsecond
                                for t in (op, cl)) or (not part["path"].endswith(".csv") and row["source"] != source) or day in sessions):
            raise ValueError("invalid T5 calendar")
        sessions[day] = (op, cl)
    days = sorted(sessions)
    return sessions, dict(zip(days, days[1:]))


def next_review_at(review, next_op):
    local = ZoneInfo("America/New_York")
    next_date = next_op.astimezone(local).date()
    clock = review.astimezone(local)
    return clock.replace(year=next_date.year, month=next_date.month, day=next_date.day).astimezone(review.tzinfo)


def fixed_exit_clock(state):
    value = state.get("fixed_exit_at")
    reason = state.get("baseline_missing_reason")
    if value is None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("unscheduled T5 holding requires a baseline missing reason")
        return None
    if not isinstance(value, str) or reason not in (None, ""):
        raise ValueError("conflicting T5 fixed exit schedule and baseline missing reason")
    return _review_timestamp(value)


def _project(row, part, manifest, sessions, successor, delivery_id):
    sources = manifest["sources"]
    day = _day(row["session"])
    asset, sector, market = _asset_id(row["asset"]), _id(row["sector"]), _id(row["market"])
    op, cl = sessions[day]
    next_op, next_cl = sessions[successor[day]]
    review = _time(row["decision_at"], part)
    offset = review - op
    historical = manifest.get("evidence_mode", "certified") == "historical_rules"
    _check_contract(manifest, historical)
    _check_contract(row, historical)
    mode, label_version, horizon = label_contract(historical)
    deferred = next_review_at(review, next_op)
    window = timedelta(minutes=int(historical))
    end = deferred + window
    grid = timedelta(minutes=30)
    if offset < grid or offset % grid or review >= cl or end.date().isoformat() > part["last"]:
        raise ValueError("invalid regular-session T5 review or next-session boundary")
    state = row["state"]
    if state["asset"] != asset or state["source"] != sources["account"] or state["currency"] != "USD":
        raise ValueError("T5 holding identity mismatch")
    account_id = _id(state["account_id"])
    state_id = storage.digest(state)
    quantity = positive(state["quantity"])
    basis, cash, realized = (number(state[k]) for k in ("cost_basis_usd", "cash_usd", "realized_ytd_usd"))
    state_at = _time(state["known_at"], part, knowledge=True)
    if state_at > review or min(basis, cash) < 0 or state["tax_year"] != review.year:
        raise ValueError("invalid T5 position/tax state")
    _id(state["snapshot_receipt"])
    fixed_exit = fixed_exit_clock(state)
    features = None
    clocks = [state_at]
    missing = str(row.get("missing_reason") or "")
    # The producer keeps eligible reviews with unavailable data and states the reason.
    # A partial vector is never used; a supplied block is still validated.
    values = {}
    for role, names in (("daily", FEATURES[:2]), ("minute", FEATURES[2:4])):
        block = row.get(role)
        if block is None:
            if not missing:
                raise ValueError("missing T5 " + role + " projection without reason")
            continue
        observed = _time(block["end_at"], part)
        known = _time(block["known_at"], part, knowledge=True)
        if block["source"] != sources[role] or block["asset"] != asset or not observed <= known <= review:
            raise ValueError("late or mismatched T5 " + role + " projection")
        if role == "daily" and observed >= op:
            raise ValueError("T5 daily projection must use a completed prior session")
        if role == "minute":
            start = _time(block["start_at"], part)
            if (observed - start != grid or start < op or review - observed >= grid or
                    block["clock_evidence"] != sources["minute_clock"] or
                    block["vintage_evidence"] != sources["minute_vintage"]):
                raise ValueError("invalid bounded T5 minute window or clock evidence")
        clocks.append(known)
        vals = [number(block[k]) for k in names]
        if vals[1] < 0:
            raise ValueError("negative risk or dollar volume")
        values[role] = vals
    forecasts = row.get("oof", {})
    for target, subject in zip(TARGETS, (market, sector, asset)):
        pred = forecasts.get(target)
        if pred is None:
            if not missing:
                raise ValueError("missing T5 upstream forecast without reason")
            continue
        last = _time(pred["train_labels_through"], part, knowledge=True)
        decision = _time(pred["decision_at"], part)
        known = _time(pred["available_at"], part, knowledge=True)
        if (pred["run_id"] != manifest["upstream"][target] or pred["subject"] != subject or
                type(pred["fold"]) is not int or pred["fold"] < 1 or not last < decision <= known <= review):
            raise ValueError("T5 upstream OOF identity or validation boundary mismatch")
        values[target] = [number(pred["prediction"])]
        clocks.append(known)
    if not missing:
        features = sum((values[k] for k in ("daily", "minute", *TARGETS)), []) + [quantity, basis, cash, realized]
    reason = str(row.get("label_missing_reason") or "")
    paths = row.get("paths")
    y = maturity = None
    if paths is None:
        if not reason:
            raise ValueError("missing T5 replay pair without reason")
    else:
        if reason or not next_op <= deferred < next_cl or end > next_cl or review + window > cl:
            raise ValueError("T5 pair has no common executable next-session review")
        compared, receipts, published = {}, set(), []
        for action, at in (("hold", deferred), ("sell", review)):
            replay = paths[action]
            _check_contract(replay, historical)
            if historical and (_time(replay["execution_start_at"], part) != at or
                               _time(replay["execution_end_at"], part) != at + window):
                raise ValueError("T5 historical execution must use the minute following submission")
            if (replay["action"] != action or replay["account_state"] != state_id or
                    replay["asset"] != asset or number(replay["quantity"]) != quantity or
                    replay["currency"] != "USD" or replay["policy"] != sources["policy"] or
                    replay["cost_version"] != sources["cost"] or replay["tax_version"] != sources["tax"] or
                    _time(replay["start_at"], part) != review or _time(replay["end_at"], part) != end or
                    _time(replay["sell_review_at"], part) != at):
                raise ValueError("T5 replay is not paired to the frozen holding or execution terms")
            receipts.add(_id(replay["replay_receipt"]))
            published.append(_time(replay["available_at"], part, knowledge=True))
            compared[action] = {**replay, "target": "T5", "net_wealth": replay["nav_after_tax_usd"]}
        if len(receipts) != 2 or min(published) < end:
            raise ValueError("T5 replay receipts or label maturity invalid")
        y = account_difference(compared["hold"], compared["sell"])
        maturity = max(published).isoformat()
    baseline = None
    if fixed_exit is not None and fixed_exit <= review:
        baseline = 0
    elif fixed_exit is not None and fixed_exit >= deferred:
        baseline = 1
    return dict(sample_id=storage.digest([account_id, asset, review.isoformat()]), asset=asset,
                decision_at=review.isoformat(), available_at=review.isoformat(), end_at=end.isoformat(),
                features_available_at=max(clocks).isoformat(), label_available_at=maturity,
                features=features, y=y, missing_reason=missing, label_missing_reason=reason,
                benchmark="fixed_horizon_exit", target="T5", unit="USD", simple_baseline=baseline,
                clock="regular_half_hour", horizon=horizon, delivery_id=delivery_id,
                feature_version=FEATURE_VERSION, label_version=label_version, evidence_mode=mode)


def iter_t5(root, *, cutoff=HARD_STOP, delivery_id=None, shared_root=None, historical_replay=False):
    manifest, parts, _ = _delivery(root, cutoff, shared_root, historical_replay)
    identity = storage.digest(manifest)
    if delivery_id is not None and identity != delivery_id:
        raise ValueError("T5 delivery changed after preflight")
    sessions, successor = _calendar(parts["t5_calendar"], manifest["sources"]["calendar"])
    for row, part in _records(parts["t5_reviews"]):
        yield _project(row, part, manifest, sessions, successor, identity)
