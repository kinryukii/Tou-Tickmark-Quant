"""Point-in-time industry lookup and bounded, shared T4 fold projections."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from threading import Lock
import sqlite3

import numpy as np

from . import storage, t3_history, t4_data, t4_intraday_data as inputs, t4_research
from . import t4_research_replay as replay, t4_research_sequence as sequence, t4_samples
from .data import _day, _delivery_id
from .layout import safe_child
from .labels import timestamp

SECTORS = ("unknown", *t3_history.ETFS)
SECTOR_INDEX = {name: i for i, name in enumerate(SECTORS)}
BASE_FEATURES = (*inputs.HISTORICAL_FEATURES, "log_order_to_expected_capacity",
                 *inputs.REALTIME_FEATURES[len(inputs.HISTORICAL_FEATURES):])
FEATURES = (*BASE_FEATURES, *(feature + "_missing" for feature in BASE_FEATURES[5:]),
            "zero_historical_capacity")
CHUNK = t4_research.CHUNK
UNKNOWN_NS = np.iinfo(np.int64).max
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MICROSECOND = timedelta(microseconds=1)
_PLAN_SCOPE = Lock()


def _ns(value):
    if value is None:
        return UNKNOWN_NS
    if isinstance(value, str):
        value = timestamp(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("T4 label availability requires a timezone-aware clock")
    return ((value - EPOCH) // MICROSECOND) * 1000


def _stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _metadata(db):
    return dict(db.execute("SELECT key,value FROM metadata WHERE key IN ('id','producer')"))


def _sector_source(root):
    return safe_child(root, "T3", "sector-membership.sqlite3")


def _connect(path):
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def sector_gate(root, cutoff, first=None, last=None):
    """Bind a shared T3 freeze by metadata alone, before accessing classifications."""
    root = safe_child(root)
    identity, manifest = t3_history._manifest(root, cutoff)
    source = _sector_source(root)
    source_stamp = _stamp(source)
    with closing(_connect(source)) as db:
        metadata = _metadata(db)
    mapping_id = metadata.get("id", "")
    projection_id = manifest["membership_projection"]
    if (metadata.get("producer") != "t3_sector_membership" or
            any(not isinstance(key, str) or len(key) != 64 or
                any(ch not in "0123456789abcdef" for ch in key) for key in (mapping_id, projection_id))):
        raise ValueError("Unrecognized T3 industry mapping commitment")
    if _stamp(source) != source_stamp:
        raise ValueError("T3 industry mapping changed during metadata admission")
    first = _day(first) if first is not None else None
    last = _day(last) if last is not None else None
    limit = manifest["cutoff"]
    if (first is not None and last is not None and first > last or
            any(day is not None and day >= limit for day in (first, last))):
        raise ValueError("T4 industry lookup window falls outside development admission")
    return {"t3_input": identity, "mapping_id": mapping_id, "t3_membership_projection": projection_id,
            "cutoff": limit, "first": first, "last": last, "source_stamp": source_stamp}


class SectorLookup:
    """Resolve only requested CUSIPs at their first admitted order clock."""

    def __init__(self, root, gate):
        self.source = _sector_source(safe_child(root))
        self.gate = gate
        self.db = None
        self._clock = None
        self._first_at = None
        self._sectors = {}

    def __enter__(self):
        if _stamp(self.source) != self.gate["source_stamp"]:
            raise ValueError("T4 industry mapping moved after registration")
        db = _connect(self.source)
        try:
            db.execute("BEGIN")
            if _metadata(db) != {"id": self.gate["mapping_id"], "producer": "t3_sector_membership"}:
                raise ValueError("T4 industry mapping identity changed after registration")
        except BaseException:
            db.close()
            raise
        self.db = db
        return self

    def __exit__(self, exc_type, exc, tb):
        self.db.close()
        self.db = None
        if exc_type is None and _stamp(self.source) != self.gate["source_stamp"]:
            raise ValueError("T4 industry mapping changed during the registered read")

    def prefetch(self, first_at, assets):
        if self.db is None or first_at.utcoffset() is None:
            raise ValueError("T4 industry lookup requires a read scope and explicit timezone")
        clock = first_at.astimezone(timezone.utc).isoformat(timespec="microseconds")
        day = clock[:10]
        if (day >= self.gate["cutoff"] or
                self.gate["first"] is not None and day < self.gate["first"] or
                self.gate["last"] is not None and day > self.gate["last"]):
            raise ValueError("T4 industry lookup is outside the registered decision window")
        if self._clock != clock:
            self._clock, self._first_at, self._sectors = clock, first_at, {}
        assets = sorted(set(assets).difference(self._sectors))
        for offset in range(0, len(assets), 256):
            chunk = assets[offset:offset + 256]
            params = ",".join("?" for _ in chunk)
            rows = self.db.execute(
                f"""SELECT cusip,status,benchmark FROM candidate_intervals
                    WHERE cusip IN ({params}) AND start_utc<=? AND ?<end_utc
                    ORDER BY cusip,start_utc""",
                (*chunk, clock, clock),
            )
            matches = {}
            for cusip, status, sector in rows:
                match = SECTOR_INDEX.get(sector, 0) if status == "single_sector" else 0
                matches[cusip] = 0 if cusip in matches else match
            self._sectors.update((asset, matches.get(asset, 0)) for asset in chunk)

    def __call__(self, asset, first_at):
        if self.db is None or first_at != self._first_at or asset not in self._sectors:
            self.prefetch(first_at, (asset,))
        return self._sectors[asset]


def admitted_days(root, gate, first, last):
    """Use the original T4 delivery/calendar checks for the requested window."""
    first, last = _day(first), _day(last)
    manifest, parts, cutoff, spec, *_ = t4_data._delivery(
        root, gate["cutoff"], historical_replay=gate["evidence_mode"] == "historical_bar_proxy",
    )
    if (_delivery_id(manifest) != gate["delivery_id"] or cutoff != gate["cutoff"]
            or not manifest["first_decision"] <= first <= last <= manifest["last_decision"] < cutoff):
        raise ValueError("T4 calendar falls outside its registered delivery")
    calendar, _, _ = t4_data._tables(parts, spec, include_prices=False)
    days = tuple(day for day in sorted(calendar) if first <= day <= last)
    if not days or (days[0], days[-1]) != (first, last):
        raise ValueError("T4 plan window requires admitted trading-session endpoints")
    return days


def _plans_with_capacity(original, asset, day, opened, closed, index, history, shares, execution,
                         cutoff, **kwargs):
    plans = original(asset, day, opened, closed, index, history, shares, execution, cutoff, **kwargs)
    if not plans:
        return plans
    sample = plans[0]
    raw_prefix = np.asarray(history, dtype=np.float64)
    starts = ((sample.first_at - opened) // inputs.STEP + inputs.NORMAL_DELAY
              + np.arange(len(sample.schedule)))
    if len(raw_prefix):
        cap = float(sample._rate) * (raw_prefix[:, starts + sample._window] - raw_prefix[:, starts])
        expected = np.maximum(cap.mean(axis=0), 0)
    else:
        expected = np.full(len(starts), np.nan)
    expected.flags.writeable = False
    for plan in plans:
        plan.expected_capacity = expected
    return plans


def iter_days(root, gate, first, last, share_sizes, **kwargs):
    """Keep the archived loader unchanged and attach its original causal capacity inputs."""
    generator = inputs.iter_days(root, gate, first, last, share_sizes, **kwargs)
    while True:
        # The old loader has no plan observer. Wrap only its synchronous advance.
        with _PLAN_SCOPE:
            original = inputs._plans
            inputs._plans = partial(_plans_with_capacity, original)
            try:
                result = next(generator)
            except StopIteration:
                return
            finally:
                inputs._plans = original
        yield result


def _features(plan):
    realtime = plan.realtime
    capacity = getattr(plan, "expected_capacity", np.full(len(plan.schedule), np.nan))
    supported = np.isfinite(capacity)
    positive = supported & (capacity > 0)
    ratio = np.full(len(capacity), np.nan)
    ratio[positive] = np.logaddexp(0, np.log(float(plan.quantity)) - np.log(capacity[positive]))
    ratio[supported & ~positive] = 0
    base = np.column_stack((realtime[:, :5], ratio, realtime[:, 5:]))
    missing = ~np.isfinite(base)
    if missing[:, :5].any():
        raise ValueError("T4's deterministic order features must be finite")
    base[missing] = 0
    return np.column_stack((base, missing[:, 5:], supported & ~positive)).astype(np.float32)


def _outcomes(plan, starts, cutoff):
    windows = replay._windows(plan, starts, False)
    values, lengths = replay._measure(plan, starts, False)
    limit_ns = _ns(cutoff + "T00:00:00+00:00") if cutoff is not None else UNKNOWN_NS
    maturity = np.full((len(starts), 2), UNKNOWN_NS, dtype=np.int64)
    known = np.flatnonzero(lengths > 0)
    if len(known):
        profile = plan._profile_data or inputs._profile(plan._minutes)
        releases = np.asarray([_ns(clock) for clock in profile.publication], dtype=np.int64)
        publication = np.where(
            np.arange(plan._window) < lengths[known, None], releases[windows[known]], 0,
        ).max(axis=1)
        proved = values[known, 2] == 1
        maturity[known[proved], 1] = publication[proved]
        priced = np.isfinite(values[:, 0])
        if priced.any():
            _, close_published = t4_samples._mark(plan._minutes, plan._minutes.closed)
            maturity[priced, 0] = np.maximum(maturity[priced, 1], _ns(close_published))
        late_fill = known[publication >= limit_ns]
        values[late_fill, 1] = np.nan
        values[late_fill, 2] = 0
    late_cost = maturity[:, 0] >= limit_ns
    values[late_cost, 0] = np.nan
    values[late_cost, 3] = np.nan
    return values, maturity


def pack(day, plans, sectors, *, cutoff=None):
    """Build one reusable immutable date block and retain every admitted order."""
    plans = tuple(plans)
    day = _day(day)
    cutoff = _day(cutoff) if cutoff is not None else None
    if cutoff is not None and day >= cutoff:
        raise ValueError("T4 cannot pack a development session after its cutoff")
    width = len(plans[0].schedule) if plans else 0
    rows = len(plans) * width
    starts = np.arange(width)
    first_at = plans[0].first_at if plans else None
    asset = np.asarray([item.asset for item in plans], dtype=str)
    if first_at is not None and hasattr(sectors, "prefetch"):
        sectors.prefetch(first_at, asset)
    x = np.empty((rows, len(FEATURES)), dtype=np.float32)
    side = np.empty(len(plans), dtype=np.int8)
    sector = np.empty(len(plans), dtype=np.int8)
    outcome = np.empty((len(plans), width, 4), dtype=np.float64)
    maturity = np.empty((len(plans), width, 2), dtype=np.int64)
    schedule = np.empty((len(plans), width), dtype=np.int16)
    anchors = np.empty(rows, dtype=np.int16)
    plan_seq = np.empty(len(plans), dtype=np.int32)
    tape_by_asset = {}
    for i, plan in enumerate(plans):
        if plan.day != day or plan.first_at != first_at or len(plan.schedule) != width:
            raise ValueError("T4 date projection must contain one common session and clock")
        part = slice(i * width, (i + 1) * width)
        x[part] = _features(plan)
        side[i] = t4_research.SIDES.index(plan.side)
        sector_code = sectors(plan.asset, first_at)
        if not 0 <= sector_code < len(SECTORS):
            raise ValueError("T4 industry resolver emitted an unregistered sector")
        sector[i] = sector_code
        outcome[i], maturity[i] = _outcomes(plan, starts, cutoff)
        schedule[i] = plan.schedule
        if plan.asset not in tape_by_asset:
            tape, anchor = sequence.sequence_projection(plan)
            tape_by_asset[plan.asset] = len(tape_by_asset), tape, anchor
        pos, _, anchors[part] = tape_by_asset[plan.asset]
        plan_seq[i] = pos
    minute = np.tile(starts.astype(np.int16), len(plans))
    plan_no = np.repeat(np.arange(len(plans), dtype=np.int32), width)
    waits = schedule[plan_no, np.minimum(minute + 1, width - 1)]
    now, later = outcome[plan_no, minute], outcome[plan_no, waits]
    labels = np.column_stack((now[:, 0], np.where(now[:, 2] == 1, now[:, 1], np.nan),
                              later[:, 0], np.where(later[:, 2] == 1, later[:, 1], np.nan)))
    label_maturity = np.column_stack((maturity[plan_no, minute], maturity[plan_no, waits]))
    tapes = np.asarray([state[1] for state in tape_by_asset.values()], dtype=np.float64)
    if not len(tapes):
        tapes = np.empty((0, 0, len(sequence.CHANNELS)), dtype=np.float64)
    return {
        "day": np.asarray(day),
        "first_at": np.asarray(first_at.isoformat() if first_at is not None else ""),
        "x": x, "plan": plan_no, "minute": minute, "side": side, "sector": sector,
        "asset": asset, "asset_id": np.asarray([t4_research._asset_id(a) for a in asset], dtype=np.int64),
        "qty": np.asarray([float(plan.quantity) for plan in plans], dtype=np.float64),
        "trade": np.asarray([plan.trade_eligible for plan in plans], dtype=bool),
        "capacity_group": np.asarray([plan.capacity_group for plan in plans], dtype=str),
        "anchor": anchors, "seq": tapes, "plan_seq": plan_seq, "schedule": schedule,
        "outcomes": outcome, "maturity_ns": maturity,
        "labels": labels, "label_maturity_ns": label_maturity,
    }


def training_view(block, predict_from=None, *, sequence_only=False):
    """Select mature paired targets and give each order unit mass per valid head."""
    plan = block["plan"]
    eligible = block["minute"] < block["schedule"].shape[1] - 1
    if sequence_only:
        eligible &= block["anchor"] >= 0
    rows = np.flatnonzero(eligible)
    maturity_ns = block["label_maturity_ns"][rows]
    labels = block["labels"][rows]
    cut = _ns(predict_from)
    labels[maturity_ns >= cut] = np.nan
    paired = np.isfinite(labels[:, :2]) & np.isfinite(labels[:, 2:])
    keep = paired.any(axis=1)
    rows, labels, paired = rows[keep], labels[keep], paired[keep]
    orders = plan[rows]
    counts = np.column_stack(
        [np.bincount(orders[paired[:, head]], minlength=len(block["side"])) for head in range(2)]
    )
    denominator = counts[orders]
    weights = np.divide(paired, denominator, out=np.zeros_like(paired, dtype=float), where=denominator != 0)
    return rows, labels, weights


def sequence_rows(block, rows):
    plans = block["plan"][rows]
    anchors = block["anchor"][rows]
    tape_keys = block["plan_seq"][plans]
    result = np.empty((len(rows), sequence.WINDOW, len(sequence.CHANNELS)), dtype=np.float32)
    # An NPZ reader decompresses on every indexing call; take the tape once.
    tapes = block["seq"]
    for key in np.unique(tape_keys):
        part = np.flatnonzero(tape_keys == key)
        result[part] = sequence.expand_sequence(tapes[key], anchors[part])
    return result


def batches(paths, side=None, *, feature_data=True, sequence=False, chunk_size=CHUNK, predict_from=None,
            cache=None):
    """Yield (X, path targets, head weights, sectors, asset IDs, minute tape)."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("T4 training chunk size must be a positive integer")
    if isinstance(side, str):
        side = t4_research.SIDES.index(side)
    if side not in (None, 0, 1):
        raise ValueError("Unknown T4 order side")
    for path in paths:
        if cache is None:
            with np.load(Path(path), allow_pickle=False) as block:
                view = training_view(block, predict_from, sequence_only=sequence)
                yield from _date_batches(block, view, side, feature_data, sequence, chunk_size)
        else:
            block, view = cache(path, predict_from, sequence)
            yield from _date_batches(block, view, side, feature_data, sequence, chunk_size)


def _date_batches(block, view, side, feature_data, use_sequence, chunk_size):
    rows, labels, weights = view
    plans = block["plan"]
    if side is not None:
        keep = block["side"][plans[rows]] == side
        rows, labels, weights = rows[keep], labels[keep], weights[keep]
    if not len(rows):
        return
    x = block["x"] if feature_data else None
    sectors, assets = block["sector"], block["asset_id"]
    # Lease the decompressed tape for this date, then expand only one row chunk.
    tape = ({**{name: block[name] for name in ("anchor", "seq", "plan_seq")}, "plan": plans}
            if feature_data and use_sequence else None)
    for start in range(0, len(rows), chunk_size):
        part = slice(start, start + chunk_size)
        selected = rows[part]
        order = plans[selected]
        yield (
            x[selected] if x is not None else None, labels[part], weights[part], sectors[order],
            assets[order], sequence_rows(tape, selected) if tape is not None else None,
        )

