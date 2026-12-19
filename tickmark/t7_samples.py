"""T7 ten-minute market volume. Consume the shared PIT daily/minute certificate.

A target-specific 't7' certificate may use the T4 feed fields with only
execution.participation. A shared 't4' certificate is also accepted. A minute
partition may attest halt_intervals as [start, end, evidence_id, notice_at] records
with timezone-aware instants and their provenance. No row or notice means unknown volume.
"""
import hashlib
import math
import statistics
import sqlite3
from contextlib import closing, nullcontext
from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import data, labels, t4_data
from .layout import safe_child
from .minutes import STEP

LOOKBACK = 20
HORIZON = 10
FIRST_DECISION_MINUTES = 30
DECISION_STEP_MINUTES = 30
FEATURE_VERSION = "t7-daily-published-intraday-half-hour-v2"
LABEL_VERSION = "t7-next-10m-certified-market-shares-v1"
FEATURES = ("log_prior_session_volume", "prior_session_absolute_log_return",
            "log_same_clock_q20", "same_clock_observation_count",
            "minutes_since_open", "minutes_to_close", "log_known_session_volume",
            "published_minute_count", "published_to_elapsed_fraction")
EASTERN = ZoneInfo("America/New_York")


def preflight(root, cutoff=data.HARD_STOP):
    """Declarations only. No hashes, market observations or labels read here."""
    return t4_data.preflight(root, cutoff, target="t7")


def _raw_to_public(spec):
    delay = timedelta(microseconds=math.ceil(spec["publication_delay_seconds"] * 1_000_000))
    return delay + (STEP if spec["bar_label"] == "start" else timedelta(0))


def verify_delivery(root, *, cutoff=data.HARD_STOP, delivery_id):
    """Verify every consumed dependency without decoding daily rows or generating samples."""
    root = safe_child(Path(root).absolute())
    manifest, parts, _, spec, _, index, _ = t4_data._delivery(root, cutoff, target="t7")
    if data._delivery_id(manifest) != delivery_id:
        raise ValueError("frozen T7 delivery changed after registration")
    for part, path in parts:
        if part["role"] in t4_data.COLUMNS:
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != part["sha256"]:
                    raise ValueError("T7 frozen daily dependency digest mismatch: " + part["path"])
    to_public = _raw_to_public(spec)
    for item, path in index.values():
        t4_data._verify_minutes(path, item, to_public)
    current = preflight(root, cutoff)
    if not current["ready"] or current["delivery_id"] != delivery_id:
        raise ValueError("frozen T7 delivery changed during verification")
    return delivery_id


def _label(bars, limit):
    if len(bars) != HORIZON or any(b["status"] == "missing" or not b["published_at"] for b in bars):
        return None, "missing", None, "incomplete_minute_window"
    maturity = max(b["published_at"] for b in bars)
    if maturity >= limit:
        return None, "missing", None, "label_immature_at_cutoff"
    shares = sum(int(b["volume"]) for b in bars)
    status = "observed" if shares else "halt" if all(b["status"] == "halt" for b in bars) else "zero"
    shares, status = labels.volume_label(shares, status)
    return shares, status, maturity, ""


def _baseline(history, day_index, clock):
    available = [(v, at) for i, v, at in history if day_index - LOOKBACK <= i < day_index and at <= clock]
    if not available:
        return None, None, 0
    values = [v for v, _ in available]
    q20 = values[0] if len(values) == 1 else statistics.quantiles(values, n=5, method="inclusive")[0]
    return q20, max(at for _, at in available), len(available)


class _Session:
    """Index releases once to accumulate only bars already known at each clock."""

    def __init__(self, bars):
        self.bars = bars
        self.publications = sorted((b["published_at"], int(b["volume"])) for b in bars
                                   if b["status"] != "missing" and b["published_at"])
        self.known = self.volume = 0

    def advance(self, clock):
        while self.known < len(self.publications) and self.publications[self.known][0] <= clock:
            self.volume += self.publications[self.known][1]
            self.known += 1
        return self.publications[self.known - 1][0] if self.known else None


def iter_samples(root, *, cutoff=data.HARD_STOP, delivery_id, block_size=2048, scratch_db=None):
    """Emit full ordered cross sections without materializing multiple days of minute bars."""
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("positive minute block size required")
    root = safe_child(Path(root).absolute())
    manifest, parts, limit, spec, directory, index, execution = t4_data._delivery(root, cutoff, target="t7")
    if data._delivery_id(manifest) != delivery_id:
        raise ValueError("frozen T7 delivery changed after registration")
    # Standalone small-fixture calls have an explicit 1 MiB index cap. The training
    # entry point provides its private file-backed, budgeted panel connection.
    context = closing(sqlite3.connect(":memory:")) if scratch_db is None else nullcontext(scratch_db)
    with context as db:
        if scratch_db is None:
            db.execute("PRAGMA max_page_count=256")
            db.execute("PRAGMA cache_size=-1024")
        db.execute("""CREATE TABLE t7_daily(session TEXT, asset TEXT, published_at TEXT,
                   open REAL, close REAL, volume REAL, PRIMARY KEY(session,asset,published_at)) WITHOUT ROWID""")
        try:
            def store_price(asset, day, known, row):
                try:
                    db.execute("INSERT INTO t7_daily VALUES(?,?,?,?,?,?)",
                               (day, asset, known, row["open"], row["close"], row["volume"]))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("duplicate daily vintage") from exc
            sessions, members, _ = t4_data._tables(parts, spec, daily_sink=store_price)
            yield from _sample_days(db, sessions, members, manifest, limit, spec, directory, index, block_size)
        finally:
            db.execute("DROP TABLE IF EXISTS t7_daily")


def _prior_session(db, day):
    """One session's complete release history in the same order used by data._asof."""
    prior = defaultdict(list)
    for asset, known, op, close, volume in db.execute(
            "SELECT asset,published_at,open,close,volume FROM t7_daily WHERE session=? ORDER BY asset,published_at",
            (day,)):
        prior[asset, day].append(dict(published_at=known, open=op, close=close, volume=volume))
    # Free pages for the expanding window projection in this same scratch database.
    db.execute("DELETE FROM t7_daily WHERE session<=?", (day,))
    return prior


def decision_row(*, feed, history, asset, member, prior, i, day, op, cl, decision, offset, frozen,
                 feature_version=FEATURE_VERSION, label_version=LABEL_VERSION):
    """One economic sample; certified sources supply bars, their release clocks and prior daily bar."""
    clock = decision.isoformat()
    end = (decision + HORIZON * STEP).isoformat()
    known_at = feed.advance(clock)
    target_bars = feed.bars[offset:offset + HORIZON]
    y, status, maturity, label_reason = _label(target_bars, frozen)
    # Wall-clock slot is stable across DST and shortened sessions.
    hist = history[asset, decision.astimezone(EASTERN).strftime("%H:%M")]
    baseline, baseline_at, count = _baseline(hist, i, clock)
    if y is not None:
        hist.append((i, y, maturity))
    minutes_to_close = (cl - decision) // STEP
    segment = "opening" if offset == FIRST_DECISION_MINUTES else "closing" if minutes_to_close <= 30 else "middle"
    row = dict(sample_id=f"T7|{asset}|{clock}", asset=asset, decision_at=clock, session=day,
               available_at=clock, end_at=end, feature_version=feature_version, label_version=label_version,
               asset_type=member.get("asset_type") or "unknown", session_segment=segment,
               y=y, volume_status=status, label_available_at=maturity, label_missing_reason=label_reason,
               simple_baseline=baseline, baseline_available_at=baseline_at, trade_eligible=member["trade_eligible"],
               features=None, features_available_at=None, missing_reason="", target="T7",
               benchmark="historical_same_clock_q20", unit="shares", halt_minutes=sum(
                   b["status"] == "halt" for b in target_bars), stress_at_decision=None)
    if prior is None:
        row["missing_reason"] = "prior_session_daily_unavailable"
    elif baseline is None:
        row["missing_reason"] = "no_mature_same_clock_history"
    elif not feed.known:
        row["missing_reason"] = "no_published_intraday_minutes"
    else:
        daily_move = abs(math.log(prior["close"] / prior["open"]))
        row["features"] = (math.log1p(prior["volume"]), daily_move, math.log1p(baseline), count,
                           offset, minutes_to_close, math.log1p(feed.volume), feed.known,
                           feed.known / offset)
        row["features_available_at"] = max(member["published_at"], prior["published_at"], baseline_at,
                                           known_at or op.isoformat())
        row["stress_at_decision"] = daily_move >= 0.03
    return row


def _sample_days(db, sessions, members, manifest, limit, spec, directory, index, block_size):
    days = sorted(sessions)
    first, last = (days.index(manifest[k]) for k in ("first_decision", "last_decision"))
    frozen = limit + "T00:00:00+00:00"
    raw_to_public = _raw_to_public(spec)
    history, verified = defaultdict(lambda: deque(maxlen=LOOKBACK)), {}
    for i in range(max(0, first - LOOKBACK), last + 1):
        day = days[i]
        prices = _prior_session(db, days[i - 1]) if i else {}
        session = sessions[day]
        op, cl = (labels.timestamp(session[k]) for k in ("open_at", "close_at"))
        offsets = range(FIRST_DECISION_MINUTES, (cl - op) // STEP - HORIZON + 1, DECISION_STEP_MINUTES)
        grid = [(offset, op + offset * STEP) for offset in offsets]
        by_clock = defaultdict(list)
        for asset in sorted(members):
            feeds = {}
            for offset, decision in grid:
                clock = decision.isoformat()
                end = (decision + HORIZON * STEP).isoformat()
                if end >= frozen:
                    continue
                member = data._membership(members[asset], day, clock)
                if member is None:
                    continue
                quarter = member["native_quarter"]
                if quarter not in feeds:
                    key = (op.year, quarter, asset)
                    bars = t4_data._session_bars(index.get(key), directory, spec, asset, quarter, day, session,
                                                 limit, block_size, verified, raw_to_public,
                                                 halt_intervals=index[key][0].get("halt_intervals", ()) if key in index else ())
                    feeds[quarter] = _Session(bars)
                feed = feeds[quarter]
                try:
                    prior = data._asof(prices, asset, days[i - 1], clock) if i else None
                except LookupError:
                    prior = None
                row = decision_row(feed=feed, history=history, asset=asset, member=member, prior=prior,
                                   i=i, day=day, op=op, cl=cl, decision=decision, offset=offset, frozen=frozen)
                if i < first:
                    continue
                by_clock[clock].append(row)
        for clock in sorted(by_clock):
            yield from by_clock[clock]
        # Release inactive members' old slot histories as the universe changes.
        if i % LOOKBACK == 0:
            history = defaultdict(lambda: deque(maxlen=LOOKBACK),
                                  {k: v for k, v in history.items() if v and v[-1][0] > i - LOOKBACK})

