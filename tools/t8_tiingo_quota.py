"""Rolling Tiingo request budget shared by T8 development and supply workers."""

from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import re
import sqlite3

from tickmark import storage
from tickmark.layout import safe_child


MAX_REQUESTS = 35
SHARED_POLICY = "t8-tiingo-attempt-ledger-v1"
HOUR = timedelta(hours=1)
THROTTLED = {"http_429", "provider_rate_limit"}
FORMAL_DAILY_SCHEMA = "t8-formal-replenishment-v1"
MINUTE_SCHEMA = "t8-consolidated-minute-source-probe-v1"
DEVELOPMENT_SCHEMA = "t8-development-daily-intake-v1"
IDENTITY = re.compile(r"[0-9a-f]{64}")


@contextmanager
def session_lock(root):
    import msvcrt

    parent = _quota_directory(root)
    parent.mkdir(parents=True, exist_ok=True)
    with safe_child(parent, "worker.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _quota_directory(root):
    return safe_child(root, "T8", "provider-quota", "tiingo")


def _attempt_db(root):
    return safe_child(_quota_directory(root), "attempts.sqlite3")


def _cutoff(now):
    if now.utcoffset() is None:
        raise ValueError("Tiingo quota requires a timezone-aware timestamp")
    return (now - HOUR).timestamp()


def _snapshot(db, cutoff):
    statuses = [status for (status,) in db.execute(
        "SELECT status FROM attempts WHERE counted_at > ?", (cutoff,)
    )]
    return len(statuses), bool(THROTTLED.intersection(statuses))


def shared_snapshot(root, now):
    """Return counts from the provider journal without entering any supply partition."""
    cutoff = _cutoff(now)
    path = _attempt_db(root)
    if not path.exists():
        return 0, False
    with closing(sqlite3.connect(path)) as db:
        return _snapshot(db, cutoff)


def reserve_attempt(root, *, now=None):
    """Commit a counted attempt immediately before a provider request."""
    now = datetime.now(timezone.utc) if now is None else now
    cutoff = _cutoff(now)
    path = _attempt_db(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS attempts ("
                   "id INTEGER PRIMARY KEY AUTOINCREMENT, counted_at REAL NOT NULL, status TEXT)")
        db.execute("DELETE FROM attempts WHERE counted_at <= ?", (cutoff,))
        used, throttled = _snapshot(db, cutoff)
        if throttled or used >= MAX_REQUESTS:
            return None
        return db.execute("INSERT INTO attempts (counted_at) VALUES (?)", (now.timestamp(),)).lastrowid


def finish_attempt(root, attempt, status, *, now=None):
    """Record the response and retain the attempt through the next rolling hour."""
    now = datetime.now(timezone.utc) if now is None else now
    _cutoff(now)
    with closing(sqlite3.connect(_attempt_db(root))) as db, db:
        result = db.execute("UPDATE attempts SET counted_at = MAX(counted_at, ?), status = ? "
                            "WHERE id = ? AND status IS NULL", (now.timestamp(), status, attempt))
        if result.rowcount != 1:
            raise ValueError("Tiingo quota attempt is missing or already finished")


def formal_daily_root(root, period):
    return safe_child(root, "美股日线", "2026" if period == "2026" else "2025", "T8-formal-as-traded-v1")


def development_daily_root(root, year):
    return safe_child(root, "美股日线", year, "T8-development-as-traded-v1")


def minute_vendor(root, sector_etf):
    market = ("T3", "sector-etf-minutes", "美股分钟线") if sector_etf else ("美股分钟线",)
    return safe_child(root, *market, "tiingo_consolidated", "year=2026")


def _receipts(base):
    for path in base.glob("*/receipt.json"):
        if IDENTITY.fullmatch(path.parent.name):
            receipt = storage.read(safe_child(base, path.relative_to(base)))
            protocol = receipt["protocol"]
            if storage.digest(protocol) != path.parent.name:
                raise ValueError("Tiingo quota receipt does not match its registered identity")
            yield path.parent.name, receipt, protocol


def _recent(receipt, now):
    stamp = datetime.fromisoformat(receipt.get("completed_at_utc") or receipt["retrieved_at_utc"])
    if stamp.utcoffset() is None or now.utcoffset() is None:
        raise ValueError("Tiingo quota requires timezone-aware receipt timestamps")
    return now - stamp < HOUR


def _bound(registration, protocol):
    if storage.read(registration) != protocol:
        raise ValueError("Tiingo quota receipt data does not match its request registration")


def _formal_daily_statuses(root, now):
    supply = safe_child(root, "T8", "formal-supply")
    for period in ("2026", "warmup-pre2026"):
        for identity, receipt, protocol in _receipts(formal_daily_root(root, period)):
            if not _recent(receipt, now):
                continue
            if protocol["partition"] != period:
                raise ValueError("Tiingo formal quota receipt uses the wrong partition")
            if protocol.get("schema") == FORMAL_DAILY_SCHEMA:
                registered = safe_child(supply, FORMAL_DAILY_SCHEMA, "registrations", identity, "request.json")
            elif IDENTITY.fullmatch(protocol.get("plan", "")):
                registered = safe_child(supply, protocol["plan"], period, "intake-registrations", identity, "request.json")
            else:
                raise ValueError("Unknown Tiingo formal daily quota receipt schema")
            _bound(registered, protocol)
            yield from (response["status"] for response in receipt["responses"])


def _development_daily_statuses(root, now):
    for year in ("2025", "2024"):
        for identity, receipt, protocol in _receipts(development_daily_root(root, year)):
            if protocol.get("quota_policy") == SHARED_POLICY or not _recent(receipt, now):
                continue
            if protocol.get("schema") != DEVELOPMENT_SCHEMA or not IDENTITY.fullmatch(protocol.get("plan", "")):
                raise ValueError("Unknown Tiingo development daily quota receipt schema")
            registered = safe_child(root, "T8", "development", "price-supply", protocol["plan"],
                                    "intake-registrations", identity, "request.json")
            _bound(registered, protocol)
            yield from (response["status"] for response in receipt["responses"])


def _minute_statuses(root, now):
    for sector_etf in (False, True):
        base = safe_child(minute_vendor(root, sector_etf), "T8-formal-minute-v1")
        for identity, receipt, protocol in _receipts(base):
            if not _recent(receipt, now):
                continue
            if protocol.get("schema") != MINUTE_SCHEMA or receipt["attempted_provider_requests"] != 1:
                raise ValueError("Unknown Tiingo minute quota receipt schema or attempt count")
            registered = safe_child(root, "T8", "formal-supply", "minute-intake-registrations", identity, "request.json")
            _bound(registered, protocol)
            yield receipt["status"]


def minute_snapshot(root, now):
    statuses = tuple(_minute_statuses(root, now))
    return len(statuses), bool(THROTTLED.intersection(statuses))


def snapshot(root, now):
    """Count completed worker attempts in the last hour and detect supplier throttling."""
    statuses = (*_formal_daily_statuses(root, now), *_minute_statuses(root, now), *_development_daily_statuses(root, now))
    shared_used, shared_throttled = shared_snapshot(root, now)
    return shared_used + len(statuses), shared_throttled or bool(THROTTLED.intersection(statuses))
