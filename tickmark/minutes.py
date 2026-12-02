"""Windowed, source-specific reader for the existing year/quarter/CUSIP minute parquet."""
import math
import re
from datetime import timedelta
from pathlib import Path

from .data import HARD_STOP, _day, _stamp
from .labels import timestamp

STEP = timedelta(minutes=1)
FIELDS = ("ts", "session", "cusip", "quarter", "source", "open", "high", "low", "close", "volume")


def _time(value):
    return timestamp(_stamp(value))


def _quotes(path, *, source, quarter, asset, year, first, last, limit, label, block):
    import pyarrow.dataset as ds
    import pyarrow.fs as fs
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
    predicate = (ds.field("ts") >= first + offset) & (ds.field("ts") < last + offset)
    format_ = ds.ParquetFileFormat()
    for group in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(group).column(index).statistics
        if stats and stats.has_min_max:
            lo, hi = _time(stats.min), _time(stats.max)
            if hi < first + offset or lo >= last + offset:
                continue
            if min(lo.year, hi.year) != year or max(lo.year, hi.year) != year or hi >= limit:
                raise ValueError("mixed-boundary minute row group; split before reading")
        else:
            raise ValueError("cannot prove minute row group boundaries without timestamp statistics")
        fragment = format_.make_fragment(str(path), filesystem=fs.LocalFileSystem(), row_groups=[group])
        batches = fragment.to_batches(batch_size=block, columns=list(FIELDS), filter=predicate, use_threads=False)
        for batch in batches:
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
                 block_size=2048, as_of=None, vintage_evidence=None):
    """Yield one completed minute per certified RTH calendar interval in [start,end).

    sessions maps a US date to {'open_at': ISO, 'close_at': ISO}. A halt interval is
    (start, end, source, notice_published_at); a 3-field legacy interval is outcome-only.
    as_of requests point-in-time features and requires a certified historical feed vintage
    and a verified publication delay. Omit as_of for realized observations/labels.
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
    delay = (None if publication_delay_seconds is None else
             timedelta(microseconds=math.ceil(publication_delay_seconds * 1_000_000)))
    knowledge = _time(as_of) if as_of is not None else None
    if knowledge is not None:
        if delay is None or not str(vintage_evidence or "").strip() or knowledge >= limit:
            raise ValueError("PIT minute input requires a development clock, verified vintage and publication delay")
        # Bound the source scan to bars that have actually finished and been published.
        last = min(last, (knowledge - delay).replace(second=0, microsecond=0))
        if last <= first:
            return
    halts = []
    for interval in halt_intervals:
        if len(interval) not in (3, 4):
            raise ValueError("invalid halt interval")
        a, b, evidence = interval[:3]
        notice_at = _time(interval[3]) if len(interval) == 4 else None
        if knowledge is not None and (notice_at is None or notice_at > knowledge):
            continue
        a, b = _time(a), _time(b)
        if a >= b or not evidence:
            raise ValueError("invalid halt evidence")
        halts.append((a, b, evidence, notice_at))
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
        named_path = directory / source / f"year={year}" / quarter / (asset + ".parquet")
        path = named_path.resolve()
        if path != named_path:
            raise ValueError("minute source resolves outside the named source/year/quarter/asset")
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
                halt = next(((e, pub) for a, b, e, pub in halts if a <= cursor and cursor + STEP <= b), None)
                if halt and record and record["volume"] > 0:
                    raise ValueError("positive volume during verified full-minute halt")
                status = ("halt" if halt else "missing" if record is None else
                          "zero" if record["volume"] == 0 else "observed")
                end_at = cursor + STEP
                row = {k: record[k] if record else None for k in ("open", "high", "low", "close", "volume")}
                if halt:
                    row["volume"] = 0
                published = end_at + delay if record is not None and delay is not None else None
                if halt:
                    notice = halt[1]
                    if notice is None or (record is not None and published is None):
                        published = None
                    else:
                        published = max(published or end_at, notice)
                row.update(asset=asset, quarter=quarter, source=source, session=cursor.date().isoformat(),
                           source_label=record["source"] if record else None, status=status, halt_evidence=halt[0] if halt else None,
                           start_at=cursor.isoformat(), end_at=end_at.isoformat(),
                           published_at=published.isoformat() if published else None)
                yield row
                cursor = end_at
        if next_record:
            raise ValueError("unexpected quote outside supplied calendar")
