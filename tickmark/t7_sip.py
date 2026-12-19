"""AlgoSeek 2020-21 NASDAQ-100 SIP extended minute bars, as distributed.

Use SIP-qualified printed volume, retain cancellations separately, and allow a
full extra minute after each bar ends before using it. Daily features are based
on the preceding RTH session under exactly the same feed semantics.
"""
import csv
import io
import math
import re
import zipfile
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from datetime import date, timezone
from pathlib import PurePosixPath

from . import t7_samples as common
from .layout import safe_child
from .minutes import STEP

FEATURE_VERSION = "t7-algoseek-sip-rth-prior-close-1min-lag-v1"
LABEL_VERSION = "t7-algoseek-sip-qualified-printed-shares-10m-v1"
MIN_DAY, LAST_DAY = "2020-01-02", "2021-12-31"
OHLC = ("FirstTradePrice", "HighTradePrice", "LowTradePrice", "LastTradePrice")
DAY_RE = re.compile(r"(?:^|/)(20\d\d)/(\d{8})\.zip$", re.I)
STOCK_RE = re.compile(r"(?:^|/)(\d{8})/[A-Z0-9]/([A-Z0-9][A-Z0-9._-]*)\.csv$", re.I)


def _entries(z):
    for item in z.infolist():
        name = item.filename
        parts = PurePosixPath(name).parts
        if (not parts or name.startswith(("/", "\\")) or ".." in parts or "\\" in name
                or ":" in name or (item.external_attr >> 16) & 0o170000 == 0o120000):
            raise ValueError("unsafe ZIP member path")
        for segment in parts:
            for stamp in re.findall(r"(?<!\d)(?:19|20)\d{6}(?!\d)", segment):
                day = date.fromisoformat(stamp).isoformat()
                if not MIN_DAY <= day <= LAST_DAY:
                    raise ValueError("SIP ZIP member outside admitted session range")
        if item.is_dir() or "__MACOSX" in parts or parts[-1] in {".DS_Store", "README.txt", "README.md"}:
            continue
        yield name, item


def _outer(z):
    out = {}
    for name, item in _entries(z):
        match = DAY_RE.search(name)
        if not match or match[1] != match[2][:4]:
            raise ValueError(f"unrecognized SIP outer member: {name}")
        day = date.fromisoformat(match[2]).isoformat()
        if day in out or not 0 < item.file_size <= 128 << 20:
            raise ValueError("duplicate or oversize SIP session ZIP")
        out[day] = item
    return out


def _inner(z, day):
    out = {}
    for name, item in _entries(z):
        match = STOCK_RE.search(name)
        if not match or date.fromisoformat(match[1]).isoformat() != day:
            raise ValueError(f"unexpected SIP ticker member in {day}: {name}")
        ticker = match[2].upper()
        if ticker in out or not 0 < item.file_size <= 8 << 20:
            raise ValueError("duplicate or oversize SIP security/session CSV")
        out[ticker] = item
    return out


def _calendar(session):
    opened, closed = (getattr(session, k).astimezone(timezone.utc) for k in ("open_at", "close_at"))
    n = (closed - opened) // STEP
    if not 0 < n <= 390 or opened.second or closed.second or opened.microsecond or closed.microsecond:
        raise ValueError("invalid certified RTH interval")
    local = opened.astimezone(common.EASTERN)
    lookup = {(local + i * STEP).strftime("%H:%M"): i for i in range(n)}
    # First availability is end of the completed minute plus the frozen extra minute.
    published = [(opened + (i + 2) * STEP).isoformat() for i in range(n)]
    return opened, closed, lookup, published


def _read_stock(handle, *, day, ticker, lookup, times, stats):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as arrow_csv
    line = handle.readline(32 << 10).decode("utf-8-sig")
    if not line.endswith("\n"):
        raise ValueError("incomplete or oversized SIP header")
    header = next(csv.reader([line]))
    required = {"Date", "TimeBarStart", "Ticker", "CancelSize", *OHLC}
    pieces = {"Volume", "FinraVolume"} <= set(header)
    if (len(header) != len(set(header)) or not required <= set(header)
            or "TotalVolume" not in header and not pieces):
        raise ValueError("unrecognized SIP minute volume or price schema")
    fields = ["Date", "Ticker", "TimeBarStart", *OHLC, "CancelSize"]
    if "TotalVolume" in header:
        fields.append("TotalVolume")
    if pieces:
        fields.extend(("Volume", "FinraVolume"))
    if "SecId" in header:
        fields.append("SecId")
    types = {k: pa.string() if k in {"Date", "Ticker", "TimeBarStart", "SecId"} else
             pa.float64() if k in OHLC else pa.int64() for k in fields}
    table = arrow_csv.read_csv(handle, read_options=arrow_csv.ReadOptions(
            column_names=header, use_threads=False, block_size=256 << 10),
            convert_options=arrow_csv.ConvertOptions(include_columns=fields, column_types=types))
    if table.num_rows > 1440 or table.num_rows == 0:
        raise ValueError("empty or oversized security minute grid")
    if not pc.all(pc.equal(table["Date"], day.replace("-", ""))).as_py() or not pc.all(pc.equal(table["Ticker"], ticker)).as_py():
        raise ValueError("SIP payload disagrees with its dated symbol member")
    if "SecId" in fields and pc.count_distinct(table["SecId"]).as_py() != 1:
        raise ValueError("ambiguous vendor security identifier within session")
    first, last = next(iter(lookup)), next(reversed(lookup))
    clock_col = table["TimeBarStart"]
    mask = pc.and_(pc.greater_equal(clock_col, first), pc.less_equal(clock_col, last))
    tab = table.filter(mask).to_pydict()
    # A missing minute has no shares observation, even when reports around it are complete.
    bars = [dict(status="missing", volume=None, published_at=None, cancel_size=None) for _ in times]
    explicit = tab.get("TotalVolume")
    seen = set()
    price_points = []
    daily_complete = True
    for k, local in enumerate(tab["TimeBarStart"]):
        if local not in lookup or local in seen:
            raise ValueError("duplicate or malformed RTH minute")
        seen.add(local)
        i = lookup[local]
        total = explicit[k] if explicit is not None else None
        parts = (tab["Volume"][k], tab["FinraVolume"][k]) if pieces else (None, None)
        cancelled = tab["CancelSize"][k]
        if any(v is not None and v < 0 for v in (total, cancelled, *parts)):
            raise ValueError("negative SIP shares")
        split = sum(parts) if all(v is not None for v in parts) else None
        if total is not None and split is not None and total != split:
            stats["explicit_vs_components_disagreements"] += 1
        volume = total if total is not None else split
        stats["cancel_shares_reported"] += cancelled or 0
        stats["cancel_size_reported_minutes"] += cancelled is not None
        if volume is None:
            bars[i]["cancel_size"] = cancelled
            daily_complete = False
            continue
        bars[i] = dict(status="observed" if volume else "zero", volume=volume,
                       cancel_size=cancelled, published_at=times[i])
        if volume:
            prices = tuple(tab[p][k] for p in OHLC)
            if (any(v is None or not math.isfinite(v) or v <= 0 for v in prices)
                    or prices[2] > min(prices[0], prices[3]) or prices[1] < max(prices[0], prices[3])):
                daily_complete = False
            else:
                price_points.append((i, *prices))
    counts = Counter(b["status"] for b in bars)
    for status, count in counts.items():
        stats["minutes_" + status] += count
    daily = None
    if daily_complete and not counts["missing"] and price_points:
        price_points.sort()
        daily = dict(open=price_points[0][1], high=max(r[2] for r in price_points),
                     low=min(r[3] for r in price_points), close=price_points[-1][4],
                     volume=sum(b["volume"] for b in bars), published_at=times[-1])
    return common._Session(bars), daily


def _frozen(delivery_id, cutoff):
    boundary = date.fromisoformat(cutoff).isoformat()
    if not delivery_id or not MIN_DAY < boundary <= "2026-01-01":
        raise ValueError("invalid SIP delivery identity or development cutoff")
    return min(boundary, "2022-01-01") + "T00:00:00+00:00"


def iter_samples(archive, roster, *, delivery_id, cutoff, scratch_db=None, coverage=None, dates=None):
    """Yield the PIT 13F panel; optional contiguous date prefix supports engineering timing."""
    frozen = _frozen(delivery_id, cutoff)
    with zipfile.ZipFile(safe_child(archive)) as outer:
        parts = _outer(outer)
        days = sorted(roster.sessions)
        if not days or set(days) != set(parts):
            raise ValueError("SIP ZIP dates differ from certified exchange calendar")
        if dates is not None:
            prefix = list(dates)
            if not prefix or prefix != days[:len(prefix)]:
                raise ValueError("SIP sample pilot must be a chronological session prefix")
            days = prefix
        yield from _sample_days(lambda day: outer.read(parts[day]), roster, enumerate(days),
                                delivery_id, frozen, coverage, query_symbols=None)


def iter_query_samples(day_reader, roster, *, active_days, delivery_id, cutoff, coverage=None, symbols=("AAPL",)):
    """Query a frozen set of tickers or a date-to-tickers mapping, subject to PIT 13F membership."""
    frozen = _frozen(delivery_id, cutoff)
    days = list(active_days)
    positions = {day: i for i, day in enumerate(sorted(roster.sessions))}
    if (not callable(day_reader) or not days or any(not isinstance(day, str) for day in days)
            or days != sorted(set(days)) or any(day not in positions or not MIN_DAY <= day < frozen[:10]
                                                for day in days)):
        raise ValueError("SIP query days must be unique chronological admitted sessions before cutoff")
    def tickers(items):
        if isinstance(items, str):
            items = (items,)
        result = tuple(items)
        if (any(not isinstance(t, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]*", t) for t in result)
                or len(result) != len(set(result))):
            raise ValueError("Invalid or duplicate SIP query symbol")
        return frozenset(result)

    if isinstance(symbols, Mapping):
        if set(symbols) != set(days):
            raise ValueError("Daily SIP symbol schedule must cover the exact active sessions")
        requested = {day: tickers(symbols[day]) for day in days}
    else:
        requested = dict.fromkeys(days, tickers(symbols))
    yield from _sample_days(day_reader, roster, ((positions[day], day) for day in days),
                            delivery_id, frozen, coverage, query_symbols=requested)


def _sample_days(day_reader, roster, selected, delivery_id, frozen, coverage, query_symbols):
    yearly, total = defaultdict(Counter), Counter()
    history = defaultdict(lambda: deque(maxlen=common.LOOKBACK))
    prior = {}
    previous_index = None
    for i, day in selected:
        if day >= frozen[:10]:
            break
        if previous_index is not None and i != previous_index + 1:
            prior = {}
        previous_index = i
        stats = Counter()
        op, cl, lookup, times = _calendar(roster.sessions[day])
        if op.astimezone(common.EASTERN).date().isoformat() != day:
            raise ValueError("session date disagrees with the approved calendar")
        offsets = range(common.FIRST_DECISION_MINUTES, len(times) - common.HORIZON + 1, common.DECISION_STEP_MINUTES)
        cohort = {off: roster.members_at(day, (op + off * STEP).isoformat()) for off in offsets}
        eligible = {ticker for members in cohort.values() for ticker in members}
        symbols = sorted(eligible)
        if query_symbols is not None:
            symbols = sorted(eligible.intersection(query_symbols[day]))
            stats["query_scheduled_sessions"] += 1
            stats["query_roster_excluded_sessions"] += int(not symbols)
        by_time = defaultdict(list)
        fresh = {}
        if symbols or query_symbols is None:
            contents = day_reader(day)
            if not isinstance(contents, bytes) or not 0 < len(contents) <= 128 << 20:
                raise ValueError("SIP day reader must return a bounded daily ZIP as bytes")
            with zipfile.ZipFile(io.BytesIO(contents)) as inner:
                index = _inner(inner, day)
                stats["source_sessions"] += 1
                stats["provider_symbol_sessions"] += len(index)
                stats["mapped_roster_symbol_sessions"] += len(symbols)
                for ticker in symbols:
                    if ticker in index:
                        stats["intersected_symbol_sessions"] += 1
                        with inner.open(index[ticker]) as feed:
                            parsed, daily = _read_stock(feed, day=day, ticker=ticker, lookup=lookup, times=times, stats=stats)
                        stats["daily_ohlcv_complete"] += daily is not None
                    else:
                        stats["absent_from_provider_symbol_sessions"] += 1
                        parsed, daily = common._Session([]), None
                    for off in offsets:
                        member = cohort[off].get(ticker)
                        if member is None:
                            continue
                        asset, decision = member["asset"], op + off * STEP
                        if member["published_at"] > decision.isoformat():
                            raise ValueError("13F release after decision")
                        if daily is not None:
                            fresh[asset] = daily
                        row = common.decision_row(feed=parsed, history=history, asset=asset, member=member,
                                prior=prior.get(asset), i=i, day=day, op=op, cl=cl, decision=decision,
                                offset=off, frozen=frozen, feature_version=FEATURE_VERSION, label_version=LABEL_VERSION)
                        target = parsed.bars[off:off + common.HORIZON]
                        cancel = [r.get("cancel_size") for r in target]
                        row.update(delivery_id=delivery_id, ticker=ticker,
                                   cancel_shares=sum(c or 0 for c in cancel) if len(cancel)==common.HORIZON and any(c is not None for c in cancel) else None,
                                   cancel_reported_minutes=sum(c is not None for c in cancel))
                        stats["decision_windows"] += 1
                        stats["label_" + row["volume_status"]] += 1
                        stats["features_" + (row["missing_reason"] or "available")] += 1
                        if row["y"] is not None and row["features"] is not None:
                            stats["fit_eligible_windows"] += 1
                        by_time[off].append(row)
            del contents
        prior = fresh
        for off in offsets:
            yield from sorted(by_time[off], key=lambda row: row["asset"])
        if i % common.LOOKBACK == 0:
            history = defaultdict(lambda: deque(maxlen=common.LOOKBACK),
                                  {k:v for k,v in history.items() if v and v[-1][0] > i-common.LOOKBACK})
        total.update(stats)
        yearly[day[:4]].update(stats)
        if coverage is not None:
            coverage.update(total)
            coverage["by_year"] = {year: dict(counts) for year, counts in yearly.items()}

