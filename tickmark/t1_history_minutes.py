"""Build T1 end-of-session member factors from bounded historical one-minute snapshots."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from datetime import date, datetime, timedelta, timezone
import hashlib
import math
import os
import time
from pathlib import Path
import re

from . import data, storage
from .layout import market_data_directory, safe_child

SOURCES = ("finnhub_archive", "tiingo_consolidated", "syncster", "tiingo_iex", "yahoo")
SUPPLEMENT_SOURCES = ("finnhub_archive", "tiingo_24x5")
SUPPLEMENT_ROOT = "美股分钟线"
SOURCE_ALIAS = {"syncster_archive": "syncster"}
RULE = {"sources_first_complete": list(SOURCES), "minute_label": "UTC interval start (assumed for undocumented feeds)",
        "lag_after_complete_seconds": 60, "window": "last 30 regular-session minutes",
        "revision_basis": "historical snapshot; initial broadcast not established",
        "missing": "one complete source per eligible member and day, no fills or joining across sources"}
STEP = timedelta(minutes=1)
UTC = timezone.utc


def _clock(value):
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("T1 historical minute clocks must have a timezone")
    return parsed.astimezone(UTC)


@lru_cache(maxsize=1)
def _windows_create_file():
    import ctypes
    from ctypes import wintypes
    fn = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    fn.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                   wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    fn.restype = wintypes.HANDLE
    return fn


def _open_version(path, flags):
    # Permit an atomic replacement of the pathname, but never an in-place writer to our open file.
    if os.name != "nt":
        return os.open(path, flags)
    import ctypes
    import msvcrt
    create_file = _windows_create_file()
    for attempt in range(5):
        handle = create_file(str(path), 0x80000000, 0x0001 | 0x0004, None, 3, 0x80, None)
        if handle != ctypes.c_void_p(-1).value:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        error = ctypes.get_last_error()
        if error != 32 or attempt == 4:
            raise ctypes.WinError(error)
        time.sleep(.1 * (2 ** attempt))


def _stat_signature(stream):
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@contextmanager
def _verified_version(path, cutoff):
    # Boundary check, digest and Arrow projection all use this exact open file description.
    with open(path, "rb", opener=_open_version) as stream:
        signature = _stat_signature(stream)
        bounds = _bounds(path, cutoff, stream=stream, include_groups=True)
        stream.seek(0)
        content = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        if signature != _stat_signature(stream):
            raise ValueError("Historical minute file changed while computing its identity")
        yield stream, bounds, content, signature[2]
        if signature != _stat_signature(stream):
            raise ValueError("Historical minute file changed during its projection")


def _bounds(path, cutoff, *, stream=None, include_groups=False):
    import pyarrow.parquet as pq
    source = pq.ParquetFile(path if stream is None else stream)
    schema = source.schema_arrow
    key = "holding_cusip" if "holding_cusip" in schema.names else "cusip"
    required = {"session", "ts", "open", "close", "source", key}
    if not required.issubset(schema.names) or getattr(schema.field("ts").type, "tz", None) != "UTC":
        raise ValueError(f"Unverified historical one-minute schema: {path}")
    column = source.schema.names.index("ts")
    first = None
    last = None
    groups = []
    for index in range(source.num_row_groups):
        chunk = source.metadata.row_group(index).column(column)
        stats = chunk.statistics
        if not stats or not stats.has_min_max:
            raise ValueError(f"Missing UTC row-group bounds in {path}")
        lo = stats.min.date().isoformat()
        hi = stats.max.date().isoformat()
        if not "2019-01-01" <= lo <= hi < cutoff:
            raise ValueError(f"Split out-of-scope historical minute group before reading: {path}")
        first = lo if first is None else min(first, lo)
        last = hi if last is None else max(last, hi)
        if include_groups:
            groups.append((stats.min, stats.max))
    return first, last, key, groups


def _files(root, cutoff):
    # Paths with a calendar year and the extension's calendar-month files are physical partitions.
    years = range(2019, date.fromisoformat(cutoff).year + 1)
    native = safe_child(root, "美股分钟线")
    member_minutes = market_data_directory(root, "member_minutes")
    for year in years:
        if f"{year}-01-01" >= cutoff:
            continue
        for name in SOURCES:
            folder = safe_child(native, name, f"year={year}")
            for file in sorted(folder.glob("*/*.parquet")):
                if re.fullmatch(r"\d{4}Q[1-4]", file.parent.name) and re.fullmatch(r"[0-9A-Z*@#]{9}", file.stem):
                    yield file
        boundary = safe_child(native, "披露交界补充", str(year))
        yield from sorted(boundary.glob("*.parquet"))
        addon = safe_child(member_minutes, "tiingo_consolidated", f"year={year}")
        for path in sorted(addon.glob("*/*/last30.parquet")):
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.parents[1].name) and path.parents[1].name < cutoff:
                yield path
    extension = safe_child(root, "历史扩展")
    for directory in sorted(extension.glob("*")):
        if not re.fullmatch(r"(?:2018|2019|202[0-5])Q[1-4]", directory.name):
            continue
        for extra in ((), ("独立来源补充",)):
            folder = safe_child(directory, "美股分钟线", *extra)
            for path in sorted(folder.glob("*.parquet")):
                if re.fullmatch(r"(?:2019|202[0-5])-\d{2}", path.stem) and path.stem + "-01" < cutoff:
                    yield path


def supplements(root, cutoff):
    """Only completed, receipt-bound raw bar files are candidates for the expanded proxy."""
    files = {}
    manifests = []
    for version in (1, 2):
        parent = safe_child(root, SUPPLEMENT_ROOT, f"开发期分钟补数-2021至2025-v{version}")
        manifest = safe_child(parent, "补数验收.json")
        if not manifest.is_file():
            continue
        entry = storage.read(manifest)
        exclusive = data._day(entry["exclusive_observation_cutoff"])
        if (not entry.get("delivery_id") or exclusive > data.HARD_STOP
                or (version == 1 and entry.get("kind") != "inventory_backfill")
                or (version == 2 and entry.get("schema") != "raw-minute-inventory-supplement-v2")):
            raise ValueError(f"Unverified historical minute supplement receipt: {manifest}")
        manifests.append(manifest)
        for output in entry["outputs"]:
            relative = output["path"].replace("\\", "/")
            match = re.fullmatch(r"year=(202[1-5])/新增一分钟行情[.]parquet", relative)
            if not match or match[1] + "-01-01" >= min(cutoff, exclusive):
                continue
            path = safe_child(parent, *relative.split("/"))
            checksum = output["sha256"]
            if path in files or not re.fullmatch(r"[0-9a-f]{64}", checksum) or output["rows"] < 1:
                raise ValueError(f"Invalid historical minute supplement partition: {path}")
            first, last, _, _ = _bounds(path, min(cutoff, exclusive))
            if first is None or first[:4] != match[1] or last[:4] != match[1]:
                raise ValueError(f"Minute supplement partition does not match its receipt year: {path}")
            files[path] = checksum
    return files, manifests


def inventory(root, cutoff=data.HARD_STOP):
    root = safe_child(root)
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Historical replay extends beyond the development boundary")
    paths = []
    for path in _files(root, cutoff):
        path = safe_child(root, *path.relative_to(root).parts)
        if _bounds(path, cutoff)[0] is not None:
            paths.append(path)
    return paths


def fingerprint(root, paths, cutoff=data.HARD_STOP, *, include_files=False):
    root = safe_child(root)
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Invalid historical minute cutoff")
    digest = hashlib.sha256()
    size = 0
    per_file = {}
    for path in sorted(paths):
        path = safe_child(root, *path.relative_to(root).parts)
        relative = path.relative_to(root).as_posix()
        if relative in per_file:
            raise ValueError("Duplicate historical minute partition")
        with _verified_version(path, cutoff) as (_, bounds, content, file_bytes):
            if bounds[0] is None:
                raise ValueError("Empty historical minute partition")
            per_file[relative] = content
            digest.update(storage.encode([relative, content]) + b"\n")
            size += file_bytes
    identity = {"sha256": digest.hexdigest(), "files": len(per_file), "bytes": size}
    if include_files:
        identity["per_file_sha256"] = per_file
    return identity


def _calendar(days, calendar, members):
    by_day = {}
    for day in sorted(set(days)):
        if not members.get(day):
            continue
        opened, closed, decision = map(_clock, calendar[day])
        start = closed - 30 * STEP
        if closed.date().isoformat() != day or start < opened or start.second or start.microsecond:
            raise ValueError("Invalid T1 regular-session market calendar")
        if closed + STEP <= decision:
            by_day[day] = (start, closed)
    return by_day


def _selection(selected, windows):
    # Keep date and intraday bounds on the scan and avoid one expression or file open per member-day.
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    by_clock = defaultdict(list)
    for day in selected:
        start, stop = windows[day]
        by_clock[(start.hour * 60 + start.minute, stop.hour * 60 + stop.minute)].append(day)
    utc = ds.field("ts").cast("timestamp[ns]")
    minute = pc.hour(utc).cast("int32") * 60 + pc.minute(utc)
    expression = None
    for (start, stop), dates in by_clock.items():
        interval = ds.field("session").isin(dates) & (minute >= start) & (minute < stop)
        expression = interval if expression is None else expression | interval
    return expression


def _asset_hint(path, root):
    if path.name == "last30.parquet":
        return path.parent.name
    rel = path.relative_to(root).parts
    return path.stem if len(rel) == 5 and rel[0] == "美股分钟线" and rel[1] in SOURCES else None


def _intersecting_groups(dates, windows, group_bounds):
    starts, stops = zip(*(windows[day] for day in dates), strict=True)
    selected = []
    for group, (first, last) in enumerate(group_bounds):
        window = bisect_right(stops, first)
        if window < len(starts) and starts[window] <= last:
            selected.append(group)
    return selected


def _observe(stream, dates, windows, members, key, seen, counters, hint, row_groups, group_count, supplement):
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    expression = _selection(dates, windows)
    if hint:
        expression = expression & (ds.field(key) == hint)
    columns = [key, "session", "source", "ts", "open", "close"]
    if not row_groups:
        return
    fragment = ds.ParquetFileFormat().make_fragment(stream)
    if len(row_groups) < group_count:
        fragment = fragment.subset(row_group_ids=row_groups)
    source_order = SUPPLEMENT_SOURCES if supplement else SOURCES
    batches = fragment.to_batches(columns=columns, filter=expression, batch_size=16384,
                                  batch_readahead=0, fragment_readahead=0, use_threads=False)
    # Storage is bounded to the selected 30 bars, one source file at a time.
    groups = {}
    for batch in batches:
        if not batch.num_rows:
            continue
        tab = pa.Table.from_batches([batch])
        # Normalize time units before grouping, keeping sub-minute timestamps detectable.
        micros = pc.cast(pc.cast(tab["ts"], pa.timestamp("us", tz="UTC"), safe=True), pa.int64())
        tab = tab.set_column(tab.schema.get_field_index("ts"), "ts", micros)
        grouped = tab.group_by([key,"session","source"], use_threads=False).aggregate(
            [("ts","list"), ("open","list"), ("close","list")])
        for record in grouped.to_pylist():
            asset, day = record[key], record["session"]
            if asset not in members[day]:
                continue
            name = SOURCE_ALIAS.get(record["source"], record["source"])
            if name not in source_order:
                counters["unknown_source_groups"] += 1
                continue
            item = (day, asset, name)
            values = (record["ts_list"], record["open_list"], record["close_list"])
            if item in groups:
                for target, extra in zip(groups[item], values):
                    target.extend(extra)
            else:
                groups[item] = values
    for (day, asset, source), (times, opens, closes) in groups.items():
        if len(times) != 30:
            counters["incomplete_source_windows"] += 1
            continue
        start = int(windows[day][0].timestamp()) * 1_000_000
        sequence = sorted(range(30), key=times.__getitem__)
        if any(times[i] != start + pos * 60_000_000 for pos, i in enumerate(sequence)):
            counters["off_grid_source_windows"] += 1
            continue
        if not all(v is not None and math.isfinite(v) and v > 0 for v in (*opens, *closes)):
            counters["invalid_price_source_windows"] += 1
            continue
        rank = source_order.index(source)
        if supplement:
            # Preserve every complete native window; v1 wins a tie with v2 for the same feed.
            rank += len(SOURCES)
        current = seen.get((day, asset))
        if current is not None and current[0] <= rank:
            counters["overlapping_complete_windows"] += 1
            continue
        previous = first = opens[sequence[0]]
        variance = 0.0
        for i in sequence:
            last = closes[i]
            variance += math.log(last / previous) ** 2
            previous = last
        seen[(day, asset)] = (rank, previous/first - 1, math.sqrt(variance))


def aggregate(root, days, calendar, members, *, cutoff=data.HARD_STOP, paths=None, expected_sha256=None,
              per_file_sha256=None, supplement_sha256=None):
    """Return {(day, sector ETF or None): (mean last30 return, mean realized volatility, n)}."""
    root = safe_child(root)
    if data._day(cutoff) > data.HARD_STOP or any(day >= cutoff for day in days):
        raise ValueError("T1 replay days extend beyond the observation cutoff")
    paths = inventory(root, cutoff) if paths is None else paths
    candidate_digest = hashlib.sha256()
    scanned_digest = hashlib.sha256()
    windows = _calendar(days, calendar, members)
    dates = sorted(windows)
    seen = {}
    counters = Counter()
    supplement_sha256 = {} if supplement_sha256 is None else supplement_sha256
    relatives = [candidate.relative_to(root).as_posix() for candidate in paths]
    if len(set(relatives)) != len(relatives) or (per_file_sha256 is not None and set(relatives) != set(per_file_sha256)):
        raise ValueError("Historical minute partition inventory identity changed")
    for candidate in sorted(paths):
        relative = candidate.relative_to(root).as_posix()
        path = safe_child(root, *candidate.relative_to(root).parts)
        source_hash = supplement_sha256.get(path)
        with _verified_version(path, cutoff) as (stream, (first, last, key, groups), content, _):
            if first is None:
                raise ValueError("Empty historical minute partition")
            if per_file_sha256 is not None and content != per_file_sha256[relative]:
                raise ValueError(f"T1 historical minute input identity changed before projection: {relative}")
            if source_hash is not None and content != source_hash:
                raise ValueError(f"T1 minute supplement differs from the supplier receipt: {relative}")
            signature = storage.encode([relative, content]) + b"\n"
            candidate_digest.update(signature)
            selected = dates[bisect_left(dates, first):bisect_right(dates, last)]
            hint = _asset_hint(path, root)
            if hint:
                selected = [day for day in selected if hint in members[day]]
            if not selected:
                continue
            row_groups = _intersecting_groups(selected, windows, groups)
            _observe(stream, selected, windows, members, key, seen, counters, hint, row_groups, len(groups),
                     source_hash is not None)
            scanned_digest.update(signature)
            counters["scanned_partitions"] += 1
    if expected_sha256 and candidate_digest.hexdigest() != expected_sha256:
        raise ValueError("T1 historical minute input identity changed")
    totals = defaultdict(lambda: [0., 0., 0])
    by_source = Counter()
    for (day, asset), (rank, ret, vol) in sorted(seen.items()):
        if rank >= len(SOURCES):
            by_source["supplement:" + SUPPLEMENT_SOURCES[rank - len(SOURCES)]] += 1
        else:
            by_source[SOURCES[rank]] += 1
        sector = members[day][asset]
        for obj in (None, sector) if sector else (None,):
            agg = totals[(day,obj)]
            agg[0] += ret
            agg[1] += vol
            agg[2] += 1
    return ({k: (a/n, b/n, n) for k, (a,b,n) in totals.items()},
            {**counters, "complete_member_days":len(seen), "source_member_days":dict(by_source),
             "candidate_partitions":len(paths), "candidate_sha256":candidate_digest.hexdigest(),
             "scanned_sha256":scanned_digest.hexdigest()})
