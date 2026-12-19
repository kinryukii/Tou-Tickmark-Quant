"""Build compact, date-bounded previous-session daily inputs for the T4 historical replay.

The caller registers the study before invoking build. Native Tiingo EOD as-traded rows
and already admitted whole-session aggregates take precedence over remote gap filling.
All timestamps assigned to archival rows represent the replay convention.
"""
from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tickmark import pipeline, storage
from tickmark.data import PARTITION_NAME
from tickmark.layout import safe_child


EOD = "https://api.tiingo.com/tiingo/daily"
DOCUMENTATION = "https://www.tiingo.com/documentation/end-of-day"
LIMIT = "2026-01-01"
NY = ZoneInfo("America/New_York")
FIELDS = ("asset", "session", "published_at", "currency", "price_basis", "open", "close",
          "volume", "price_source")


def _date(text):
    return date.fromisoformat(str(text)).isoformat()


def _published(day):
    known = datetime.combine(date.fromisoformat(day), time(20), NY).astimezone(timezone.utc)
    if known.date().isoformat() >= LIMIT:
        raise ValueError("Previous daily close is outside the permitted historical knowledge window")
    return known.isoformat()


def _row(key, op, cl, vol, source):
    op, cl, vol = float(op), float(cl), float(vol)
    if not all(map(math.isfinite, (op, cl, vol))) or min(op, cl) <= 0 or vol <= 0 or not vol.is_integer():
        raise ValueError("Invalid previous-session traded daily OHLCV")
    return dict(zip(FIELDS, (*key, _published(key[1]), "USD", "as_traded", op, cl, int(vol), source)))


def _bounds(file, name, first, last):
    index = file.schema.names.index(name)
    for i in range(file.num_row_groups):
        group = file.metadata.row_group(i)
        stat = group.column(index).statistics
        if (not stat or not stat.has_min_max or stat.num_values != group.num_rows
                or not first <= _date(stat.min) <= _date(stat.max) <= last < LIMIT):
            raise ValueError("Unsafe physical daily partition bounds")


def _native(root, candidates):
    inventory = safe_child(root, "T6", "daily-sources.json")
    if not inventory.exists():
        return {}, {}
    index = storage.read(inventory)
    first, last = min(d for _, d in candidates), max(d for _, d in candidates)
    result, refs = {}, {}
    for part in index["partitions"]:
        if (not part["candidate_as_traded_rows"] or part["first"] > last or part["last"] < first
                or part["last"] >= LIMIT):
            continue
        selected = defaultdict(list)
        for asset, d in candidates:
            if part["first"] <= d <= part["last"]:
                selected[asset].append(date.fromisoformat(d))
        if not selected:
            continue
        path = safe_child(root, part["path"])
        file = pq.ParquetFile(path)
        _bounds(file, "date", part["first"], part["last"])
        conditions = [(ds.field("cusip") == a) & ds.field("date").isin(days) for a, days in selected.items()]
        while len(conditions) > 1:
            conditions = [conditions[i] | conditions[i+1] if i+1 < len(conditions) else conditions[i]
                          for i in range(0, len(conditions), 2)]
        scan = conditions[0] & (ds.field("price_basis") == "as_traded")
        columns = ["cusip", "date", "open", "close", "volume", "source"]
        if "traded_cusip" in file.schema.names:
            columns.append("traded_cusip")
        if "full_session_within_disclosure_window" in file.schema.names:
            scan = scan & (ds.field("full_session_within_disclosure_window") == True)
        actual_sha = storage.file_hash(path)
        if actual_sha != part["sha256"]:
            # A concurrently extended native file must be requalified, never copied by stale identity.
            continue
        for batch in ds.dataset(str(path), format="parquet").to_batches(columns=columns, filter=scan,
                                                                       batch_size=8192, use_threads=False):
            for r in batch.to_pylist():
                if "tiingo" not in str(r["source"]).lower() or r.get("traded_cusip") not in (None, "", r["cusip"]):
                    continue
                key = r["cusip"], _date(r["date"])
                record = _row(key, r["open"], r["close"], r["volume"], part["path"])
                if key in result and any(record[k] != result[key][k] for k in ("open", "close", "volume")):
                    raise ValueError("Conflicting native Tiingo observations")
                result[key] = record
                refs[part["path"]] = actual_sha
    return result, refs


def _part(root, path, first, last, known):
    return dict(role="prices", path=path.relative_to(root).as_posix(), first=first, last=last,
                last_knowledge_date=known, sha256=storage.file_hash(path))


def _existing(root, folder, candidates):
    parts, keys = [], set()
    for path in sorted(folder.glob("*__t4daily-v1-*.parquet")):
        safe_child(folder, path.name)
        match = PARTITION_NAME.fullmatch(path.stem)
        if not match:
            raise ValueError("Unexpected previous T4 daily filename")
        first, last, known = match.groups()
        if max(last, known) >= LIMIT:
            raise ValueError("Unsafe stored T4 price file")
        file = pq.ParquetFile(path)
        _bounds(file, "session", first, last)
        full_sha = storage.file_hash(path)
        if not path.stem.endswith(full_sha):
            raise ValueError("Stored T4 daily projection failed its content check")
        file_keys = {(r["asset"], r["session"]) for b in file.iter_batches(columns=["asset", "session"])
                     for r in b.to_pylist()}
        if not candidates.intersection(file_keys):
            continue
        if keys.intersection(file_keys):
            raise ValueError("Duplicate existing T4 price series")
        keys.update(file_keys)
        parts.append(dict(role="prices", path=path.relative_to(root).as_posix(), first=first, last=last,
                          last_knowledge_date=known, sha256=full_sha))
    return parts, keys


def _publish(root, folder, records):
    if not records:
        return None
    ordered = sorted(records, key=lambda r: (r["session"], r["asset"]))
    first, last = ordered[0]["session"], ordered[-1]["session"]
    known = max(r["published_at"][:10] for r in ordered)
    fd, raw = tempfile.mkstemp(dir=folder, prefix=".pending-price-", suffix=".parquet")
    os.close(fd)
    stage = Path(raw)
    try:
        pq.write_table(pa.Table.from_pylist(ordered), stage, compression="zstd", row_group_size=8192)
        digest = storage.file_hash(stage)
        dest = safe_child(folder, f"{first}_{last}_{known}__t4daily-v1-{digest}.parquet")
        try:
            if os.name == "nt":
                stage.rename(dest)
            else:
                os.link(stage, dest)
        except FileExistsError:
            if storage.file_hash(dest) != digest:
                raise ValueError("Concurrent T4 price publisher produced invalid content")
        return _part(root, dest, first, last, known)
    finally:
        stage.unlink(missing_ok=True)


def _identity_groups(keys, roster, sessions):
    members = defaultdict(list)
    for r in roster:
        symbol = str(r.get("ticker") or "").strip().upper()
        if re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", symbol):
            members[r["asset"]].append((r["valid_from"], r["valid_to"], symbol.replace(".", "-")))
    just = defaultdict(dict)
    for key in keys:
        asset, day = key
        matches = {sym for first, last, sym in members[asset] if first <= day <= last}
        if len(matches) == 1:
            symbol = matches.pop()
            if day in just[symbol] and just[symbol][day] != key:
                just[symbol][day] = None  # ambiguous security identifier for this ticker/session
            else:
                just[symbol][day] = key
    index = {d: i for i, d in enumerate(sorted(sessions))}
    for symbol, by_day in sorted(just.items()):
        group = {}
        for day in sorted(by_day):
            if by_day[day] is None:
                continue
            if group and index[day] != index[last_day] + 1:
                yield symbol, group
                group = {}
            group[day] = by_day[day]
            last_day = day
        if group:
            yield symbol, group


def _fetch(symbol, by_day, token):
    args = urlencode(dict(startDate=min(by_day), endDate=max(by_day), resampleFreq="daily",
                          columns="date,open,close,volume", format="json"))
    url = f"{EOD}/{quote(symbol, safe='')}/prices?{args}"
    req = Request(url, headers={"Authorization": "Token " + token, "Accept": "application/json"})
    with urlopen(req, timeout=20) as response:
        body = json.load(response)
    if not isinstance(body, list):
        raise ValueError("Invalid Tiingo EOD response")
    results = {}
    for r in body:
        d = _date(r["date"][:10])
        if d not in by_day:
            raise ValueError("Tiingo returned an observation outside the requested dates")
        if d in results:
            raise ValueError("Duplicate Tiingo EOD response")
        results[d] = _row(by_day[d], r["open"], r["close"], r["volume"], url)
    return results.values()


def build(root, sessions, candidates, derived, roster):
    """Return immutable normalized price partitions and compact counts/provenance."""
    root = safe_child(root)
    if root != pipeline.LAYOUT.data:
        raise ValueError("Real T4 prices require the configured data root")
    folder = safe_child(root, "T4", "training-input", "prices")
    folder.mkdir(parents=True, exist_ok=True)
    candidates = set(candidates)
    if not candidates or any(d not in sessions or _date(d) >= LIMIT or not a for a, d in candidates):
        raise ValueError("Invalid previous-session T4 candidate identity")
    parts, existing = _existing(root, folder, candidates)
    missing = candidates - existing
    audit = {"requested": len(candidates), "existing": len(candidates) - len(missing),
             "rule": "previous session archived raw daily, replay availability 20:00 America/New_York",
             "tiingo_documentation": DOCUMENTATION, "tiingo_endpoint": EOD + "/{ticker}/prices",
             "requests": 0, "remote_rows": 0}
    native, refs = _native(root, missing) if missing else ({}, {})
    new = list(native.values())
    missing.difference_update(native)
    audit.update(native_rows=len(new), native_sources=refs)
    for key in sorted(missing.intersection(derived)):
        op, cl, vol, source = derived[key]
        new.append(_row(key, op, cl, vol, "complete_minute_session:" + str(source)))
        missing.remove(key)
    audit["full_minute_session_rows"] = len(new) - len(native)
    if new:
        parts.append(_publish(root, folder, new))
    token = os.environ.get("TIINGO_API_TOKEN")
    status = Counter()
    if missing and token:
        buffer = []
        for symbol, days in _identity_groups(missing, roster, sessions):
            try:
                audit["requests"] += 1
                rows = list(_fetch(symbol, days, token))
            except HTTPError as exc:
                status["http_" + str(exc.code)] += 1
                if exc.code in (400, 404):
                    continue
                if exc.code in (401, 402, 403, 429) or exc.code >= 500:
                    break
                raise ValueError("Tiingo EOD request failed") from None
            except (TimeoutError, URLError, OSError):
                status["network_unavailable"] += 1
                break
            for row in rows:
                missing.discard((row["asset"], row["session"]))
            audit["remote_rows"] += len(rows)
            buffer.extend(rows)
            if len(buffer) >= 1000:
                parts.append(_publish(root, folder, buffer))
                buffer.clear()
        if buffer:
            parts.append(_publish(root, folder, buffer))
    elif missing:
        status["no_configured_credential"] += 1
    audit.update(missing_rows=len(missing), api_status=dict(status))
    return parts, audit

