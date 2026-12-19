"""Bounded daily inputs for a T1 historical-bar replay. All rows are retrospective snapshots."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from functools import lru_cache
import math
from pathlib import Path
import sqlite3

from . import data, storage
from .layout import market_data_directory, safe_child

SYMBOLS = ("SPY", "QQQ", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
OLD = "kaggle-jacksoncrow-v2"
GAP = "kaggle-guillemservera-gap"
RECENT = "thecharttruth-fb85708d"
ADJUSTED = "tiingo-adj-open-close"


def _base(root):
    return market_data_directory(root, "etf_daily")


def _bounds(path, field):
    """Read only Parquet metadata; datetime ranges are checked before payloads are used."""
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    index = parquet.schema.names.index(field)
    groups = [parquet.metadata.row_group(i).column(index).statistics for i in range(parquet.num_row_groups)]
    if not groups or any(s is None or not s.has_min_max for s in groups):
        raise ValueError(f"Unbounded daily partition {path}")
    first = min(str(s.min)[:10] for s in groups)
    last = max(str(s.max)[:10] for s in groups)
    return data._day(first), data._day(last)


def _native(root, cutoff):
    candidates = []
    base = safe_child(root, "美股日线")
    for year in range(2021, min(int(cutoff[:4]), 2025) + 1):
        for subdir in ((), ("披露交界补充",), ("披露时刻待核行情",)):
            folder = safe_child(base, *subdir, str(year))
            for path in sorted(folder.glob("*.parquet")):
                path = safe_child(folder, path.name)
                candidates.append(path)
    for quarter in ("2019Q4", "2020Q1", "2020Q2", "2020Q3"):
        path = safe_child(root, "历史扩展", quarter, "美股日线", "日线.parquet")
        if path.is_file():
            candidates.append(path)
    records = []
    for path in candidates:
        lo, hi = _bounds(path, "date")
        if lo >= cutoff:
            continue
        if hi >= cutoff:
            raise ValueError(f"Split mixed-boundary daily source before digesting {path}")
        records.append((path, lo, hi))
    return records


def inventory(root, cutoff=data.HARD_STOP):
    limit = data._day(cutoff)
    if limit > data.HARD_STOP:
        raise ValueError("Out-of-bound T1 historical cutoff")
    base = _base(root)
    files = []
    for folder in (OLD, GAP, RECENT, ADJUSTED):
        files.append(safe_child(base, folder, "source.json"))
    for folder, column in ((OLD, "Date"), (ADJUSTED, "session")):
        for symbol in SYMBOLS:
            path = safe_child(base, folder, symbol + ".parquet")
            lo, hi = _bounds(path, column)
            if hi >= limit:
                raise ValueError("Historical ETF release must be physically split at the earlier freeze")
            files.append(path)
    gap = safe_child(base, GAP, "ohlcv.parquet")
    if _bounds(gap, "date")[1] >= limit:
        raise ValueError("Historical bridge extends past cutoff")
    recent = storage.read(safe_child(base, RECENT, "source.json"))
    if data._day(recent["last_exclusive"]) > limit:
        raise ValueError("Recent ETF release extends past cutoff")
    files.extend((gap, safe_child(base, RECENT, "ohlcv.sqlite3")))
    return files + [p for p, _, _ in _native(root, limit)]


def _batches(path, field, columns, first, last):
    import pyarrow as pa
    import pyarrow.dataset as ds
    source = ds.dataset(str(path), format="parquet")
    dtype = source.schema.field(field).type
    start, end = (date.fromisoformat(s) for s in (first, last)) if pa.types.is_date(dtype) else (first, last)
    expr = (ds.field(field) >= start) & (ds.field(field) <= end)
    for batch in source.to_batches(columns=columns, filter=expr, batch_size=4096, use_threads=False):
        yield from batch.to_pylist()


def _valid_price(op, high, low, close, volume):
    return (all(v is not None and math.isfinite(v) and v > 0 for v in (op, high, low, close))
            and low <= min(op, close) <= max(op, close) <= high
            and volume is not None and math.isfinite(volume) and volume >= 0)


def _etfs(root, days, cutoff, audit):
    base = _base(root)
    first, last = days[0], days[-1]
    allowed = set(days)
    adjusted = {}
    for symbol in SYMBOLS:
        p = safe_child(base, ADJUSTED, symbol + ".parquet")
        for r in _batches(p, "session", ["session", "adj_open", "adj_close"], first, last):
            day = r["session"].isoformat()
            if day not in allowed:
                continue
            k = symbol, day
            if k in adjusted:
                raise ValueError(f"Duplicate ETF adjusted levels: {k}")
            a, b = r["adj_open"], r["adj_close"]
            if a is not None and b is not None and min(a, b)>0 and math.isfinite(a) and math.isfinite(b):
                adjusted[k] = (a, b)
            else:
                audit["etf_invalid_adjusted"] += 1
    etf = {}
    seen = set()
    def put(symbol, day, op, high, low, close, vol, source):
        if day not in allowed:
            return
        if symbol not in SYMBOLS or not first <= day <= last < cutoff:
            raise ValueError("Out-of-scope historical ETF input")
        k = symbol, day
        if k in seen:
            raise ValueError(f"Duplicate historical ETF quote: {k}")
        seen.add(k)
        if not _valid_price(op, high, low, close, vol):
            audit["etf_invalid_ohlcv"] += 1
            return
        anchor = adjusted.pop(k, None)
        if anchor is None:
            audit["etf_unpaired_adjusted"] += 1
            return
        if vol == 0:
            audit["etf_observed_zero_volume"] += 1
        etf[k] = dict(open=op, close=close, volume=vol, tri_open=anchor[0], tri_close=anchor[1],
                      turnover_source=source)
    for symbol in SYMBOLS:
        cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        for r in _batches(safe_child(base, OLD, symbol+".parquet"), "Date", cols, first, last):
            put(symbol, r["Date"].isoformat(), *(r[c] for c in cols[1:]), OLD)
    cols = ["symbol", "date", "open", "high", "low", "close", "volume"]
    for r in _batches(safe_child(base, GAP, "ohlcv.parquet"), "date", cols, first, last):
        put(r["symbol"], r["date"].isoformat(), *(r[c] for c in cols[2:]), GAP)
    p = safe_child(base, RECENT, "ohlcv.sqlite3")
    with closing(sqlite3.connect(p.as_uri()+"?mode=ro", uri=True)) as db:
        for row in db.execute("SELECT symbol,session,open,high,low,close,volume FROM prices WHERE session BETWEEN ? AND ? AND session < ?", (first,last,cutoff)):
            put(*row, RECENT)
    audit["etf_usable_rows"] = len(etf)
    audit["etf_unpaired_or_invalid_raw"] = len(adjusted)
    return etf


def _native_year(sources, first, last, audit):
    """At most a calendar year's narrow member projection plus a two-session lookback."""
    import pyarrow.parquet as pq
    result = defaultdict(dict)
    for path, lo, hi in sources:
        if hi < first or lo > last:
            continue
        fields = pq.ParquetFile(path).schema_arrow.names
        member = "holding_cusip" if "holding_cusip" in fields else "cusip"
        cols = [member, "traded_cusip", "date", "open", "high", "low", "close", "volume",
                "divCash", "splitFactor", "source", "price_basis"]
        for r in _batches(path, "date", cols, max(first, lo), min(last, hi)):
            symbol, identity = r[member], r["traded_cusip"]
            source, basis = r["source"], r["price_basis"]
            day = str(r["date"])[:10]
            if not symbol or not identity or not source or basis not in ("as_traded", "vendor_split_adjusted"):
                audit["member_unusable_identity_source_or_basis"] += 1
                continue
            if not _valid_price(r["open"], r["high"], r["low"], r["close"], r["volume"]) or not r["volume"]:
                audit["member_invalid_or_zero_trade"] += 1
                continue
            key = symbol, day
            variants = result[key]
            ident = identity, source, basis
            quote = (r["close"], r["divCash"], r["splitFactor"])
            if ident in variants and variants[ident] != quote:
                variants[ident] = None
                audit["member_conflicting_quote"] += 1
            else:
                variants[ident] = quote
    return result


def _member_return(prior, current):
    identities = [key for key in current.keys() & prior.keys() if current[key] and prior[key]]
    if len({key[0] for key in identities}) != 1:
        return None
    for identity in sorted(identities, key=lambda k: (k[2] != "as_traded", k)):
        previous = prior[identity][0]
        price, cash, split = current[identity]
        if cash is None or not math.isfinite(cash) or cash < 0:
            continue
        if identity[2] == "as_traded":
            if split is None or not math.isfinite(split) or split <= 0:
                continue
            return split * (price+cash) / previous - 1
        if cash == 0:
            # The vendor already aligned splits. Unverified dividend units are excluded.
            return price/previous - 1
    return None


def load_daily(root, calendar, members, *, cutoff=data.HARD_STOP):
    limit = data._day(cutoff)
    days = sorted(calendar)
    if not days or limit > data.HARD_STOP or days[-1] >= limit:
        raise ValueError("Invalid T1 daily calendar or cutoff")
    audit = Counter()
    etf = _etfs(root, days, limit, audit)
    periods = defaultdict(list)
    for i in range(2, len(days)):
        if members.get(days[i]):
            periods[days[i][:4]].append(i)
    metrics = {}
    sources = _native(root, limit)
    for indices in periods.values():
        prices = _native_year(sources, days[indices[0]-2], days[indices[-1]-1], audit)
        for i in indices:
            today, current, prior = days[i], days[i-1], days[i-2]
            groups = {}
            for symbol, sector in members[today].items():
                change = _member_return(prices.get((symbol,prior),{}), prices.get((symbol,current),{}))
                if change is None or not math.isfinite(change):
                    audit["missing_member_decision_days"] += 1
                    continue
                for key in ((None, sector) if sector is not None else (None,)):
                    values = groups.setdefault(key, [0,0,0.,0.])
                    values[0] += 1
                    values[1] += change > 0
                    dx = change-values[2]
                    values[2] += dx/values[0]
                    values[3] += dx*(change-values[2])
            for key,(n,up,mean,m2) in groups.items():
                metrics[today,key] = up/n, math.sqrt(max(0., m2)/n), n
        del prices
    audit["daily_member_files_in_inventory"] = len(sources)
    return etf, metrics, dict(audit)
