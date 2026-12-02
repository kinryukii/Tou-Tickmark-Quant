"""Windowed, source-specific reader for the existing year/quarter/CUSIP minute parquet."""
import math
import re
from datetime import timedelta
from pathlib import Path

from .data import HARD_STOP, _day
from .labels import timestamp

STEP = timedelta(minutes=1)
FIELDS = ("ts", "session", "cusip", "quarter", "source", "open", "high", "low", "close", "volume")


def _time(value):
    return timestamp(value if isinstance(value, str) else value.isoformat())


def _quotes(path, *, source, quarter, asset, year, first, last, limit, label, block):
    import pyarrow.parquet as pq
    if not path.is_file():
        return
    parquet = pq.ParquetFile(path)
    if not set(FIELDS).issubset(parquet.schema.names):
        raise ValueError("minute partition is missing required columns")
    field = parquet.schema_arrow.field("ts")
    if getattr(field.type, "tz", None) != "UTC":
        raise ValueError("unverified source timestamp zone")
    index = parquet.schema.names.index("ts")
    offset = STEP if label == "end" else timedelta(0)
    previous = None
    for group in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(group).column(index).statistics
        if stats and stats.has_min_max:
            lo, hi = _time(stats.min), _time(stats.max)
            if hi < first + offset or lo >= last + offset:
                continue
            if min(lo.year, hi.year) != year or max(lo.year, hi.year) != year or hi >= limit:
                raise ValueError("mixed-boundary minute row group; split before reading")
        elif year >= limit.year:
            raise ValueError("cannot prove minute row group precedes earlier freeze")
        for batch in parquet.iter_batches(batch_size=block, row_groups=[group], columns=FIELDS):
            for r in batch.to_pylist():
                raw = _time(r["ts"])
                if raw.year != year or raw >= limit:
                    raise ValueError("minute payload disagrees with partition boundary")
                start = raw - offset
                if start < first or start >= last:
                    continue
                if start.second or start.microsecond or (previous is not None and start <= previous):
                    raise ValueError("unsorted, duplicate or off-grid source timestamp")
                if (r["cusip"] != asset or r["quarter"] != quarter or not str(r["source"]).strip()
                        or str(r["session"]) != start.date().isoformat()):
                    raise ValueError("minute row identity or session mismatch")
                # Publishers use different source strings; path and row source are both retained.
                vals = [float(r[k]) for k in ("open", "high", "low", "close", "volume")]
                op, hi, lo, cl, vol = vals
                if (not all(map(math.isfinite, vals)) or lo <= 0 or hi < max(op, cl)
                        or lo > min(op, cl) or vol < 0 or not vol.is_integer()):
                    raise ValueError("invalid minute OHLCV")
                previous = start
                yield start, r


def read_minutes(minute_root, *, source, quarter, asset, sessions, start, end, bar_label,
                 clock_evidence, cutoff=HARD_STOP, halt_intervals=(), publication_delay_seconds=None,
                 block_size=2048):
    """Yield one completed minute per certified RTH calendar interval in [start,end).

    sessions maps a US date to {'open_at': ISO, 'close_at': ISO}. A halt interval is
    (start ISO, end ISO, source reference). A None publication lag means unknown.
    """
    limit = _time(_day(cutoff) + "T00:00:00+00:00")
    first, last = map(_time, (start, end))
    if not first < last <= limit or cutoff > HARD_STOP or block_size <= 0:
        raise ValueError("invalid development minute window or block size")
    if first.second or first.microsecond or last.second or last.microsecond:
        raise ValueError("request complete aligned minutes")
    if source not in {"syncster", "yahoo"} or not re.fullmatch(r"\d{4}Q[1-4]", quarter) or not re.fullmatch(r"[A-Z0-9]{1,12}", asset):
        raise ValueError("invalid source or minute identity")
    if bar_label not in {"start", "end"} or not str(clock_evidence or "").strip():
        raise ValueError("verified minute label and evidence required")
    if publication_delay_seconds is not None and (not math.isfinite(publication_delay_seconds) or publication_delay_seconds < 0):
        raise ValueError("invalid observed publication delay")
    halts = []
    for a, b, evidence in halt_intervals:
        a, b = _time(a), _time(b)
        if a >= b or not evidence:
            raise ValueError("invalid halt evidence")
        halts.append((a, b, evidence))
    directory = Path(minute_root).resolve()
    by_year = {}
    for d, s in sorted(sessions.items()):
        _day(d)
        if d < first.date().isoformat() or d > last.date().isoformat():
            continue
        op, cl = map(_time, (s["open_at"], s["close_at"]))
        if op.date().isoformat() != d or cl.date().isoformat() != d or op >= cl:
            raise ValueError("invalid calendar session")
        if any(x.second or x.microsecond for x in (op, cl)):
            raise ValueError("off-grid calendar")
        if max(op, first) < min(cl, last):
            by_year.setdefault(op.year, []).append((max(op, first), min(cl, last)))
    for year, spans in by_year.items():
        path = (directory / source / f"year={year}" / quarter / (asset + ".parquet")).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("minute source outside root")
        quotes = _quotes(path, source=source, quarter=quarter, asset=asset, year=year,
                         first=spans[0][0], last=spans[-1][1], limit=limit, label=bar_label, block=block_size)
        next_record = next(quotes, None)
        for cursor, close in spans:
            while cursor < close:
                if next_record and next_record[0] < cursor:
                    raise ValueError("observed minute outside supplied calendar")
                record = None
                if next_record and next_record[0] == cursor:
                    record = next_record[1]
                    next_record = next(quotes, None)
                halt = next((e for a, b, e in halts if a <= cursor and cursor + STEP <= b), None)
                if halt and record and record["volume"] > 0:
                    raise ValueError("positive volume during verified full-minute halt")
                status = ("halt" if halt else "missing" if record is None else
                          "zero" if record["volume"] == 0 else "observed")
                end_at = cursor + STEP
                row = {k: record[k] if record else None for k in ("open", "high", "low", "close", "volume")}
                if halt:
                    row["volume"] = 0
                row.update(asset=asset, quarter=quarter, source=source, session=cursor.date().isoformat(),
                           source_label=record["source"] if record else None, status=status, halt_evidence=halt,
                           start_at=cursor.isoformat(), end_at=end_at.isoformat(),
                           published_at=(None if record is None or publication_delay_seconds is None else
                                         (end_at + timedelta(seconds=publication_delay_seconds)).isoformat()))
                yield row
                cursor = end_at
        if next_record:
            raise ValueError("unexpected quote outside supplied calendar")
