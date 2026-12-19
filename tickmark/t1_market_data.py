"""Bounded historical ETF inputs for T1 market-state studies."""
from collections import Counter
from contextlib import closing
from datetime import date
import math
import sqlite3

from . import data, storage, t1_history, t1_history_panel, t2_etf_data as etf
from .layout import safe_child


SYMBOLS = ("SPY", "QQQ")
MODE = "historical_etf_market_proxy"
RULES = {
    "clock": etf.RULES["clock"],
    "returns": etf.RULES["returns"],
    "volume": etf.RULES["volume"],
    "breadth": "The same historically admitted 13F research pool for SPY and QQQ, from a frozen T1 panel.",
    "evidence": "Exploratory historical proxy only; first-published versions and executable prices are unverified.",
}


def _archive(root, cutoff):
    daily = etf.DAILY
    base = daily._base(root)
    receipts, documents = {}, {}
    for source in (daily.OLD, daily.GAP, daily.RECENT, daily.ADJUSTED):
        path = safe_child(base, source, "source.json")
        documents[source] = storage.read(path)
        receipts[source] = storage.file_hash(path)
    prices, old_volume = {}, {}
    for source, field, records in ((daily.ADJUSTED, "session", prices), (daily.OLD, "Date", old_volume)):
        for symbol in SYMBOLS:
            matches = [row for row in documents[source]["files"] if row["symbol"] == symbol]
            if len(matches) != 1:
                raise ValueError(f"Expected one {source} archive declaration for {symbol}")
            row = matches[0]
            if row["start"] >= cutoff:
                continue
            end = etf._exclusive(row["end"])
            if end > cutoff:
                raise ValueError(f"{source}/{symbol} must be physically separated at cutoff {cutoff}")
            records[symbol] = etf._file(root, safe_child(base, source, symbol + ".parquet"),
                                        row["start"], end, row.get("parquet_sha256"),
                                        field=field, symbol=symbol, rows=row["rows"])

    gap, recent = documents[daily.GAP], documents[daily.RECENT]
    recent_spans = {row["symbol"]: row for row in recent["coverage"] if row["symbol"] in SYMBOLS}
    if set(recent_spans) != set(SYMBOLS):
        raise ValueError("Recent archive lacks declared SPY or QQQ coverage")
    gap_src, recent_src = None, None
    start, end = gap["selected_start_inclusive"], gap["selected_end_exclusive"]
    if start < cutoff:
        if end > cutoff:
            raise ValueError("Bridging archive must be physically separated at the requested cutoff")
        gap_src = etf._file(root, safe_child(base, daily.GAP, gap["file"]), start, end,
                            gap["sha256"], field="date", rows=gap["rows"])
        gap_src["selected_counts"] = {symbol: gap["coverage"][symbol] for symbol in SYMBOLS}

    start = min(row["first"] for row in recent_spans.values())
    end = recent["last_exclusive"]
    if start < cutoff:
        if end > cutoff:
            raise ValueError("Recent archive must be physically separated at the requested cutoff")
        recent_src = etf._file(root, safe_child(base, daily.RECENT, recent["file"]), start, end,
                               recent["sha256"], rows=recent["rows"])
        recent_src["selected_counts"] = {symbol: recent_spans[symbol]["rows"] for symbol in SYMBOLS}
    return {"receipts": receipts, "adjusted": prices, "early_volume": old_volume,
            "bridge_volume": gap_src, "recent_volume": recent_src}


def preflight(project, config, snapshot):
    """Inspect archive and snapshot metadata without decoding observations."""
    cutoff = data._day(config["development_end_exclusive"])
    if cutoff > data.HARD_STOP:
        raise ValueError("T1 market cutoff exceeds the development boundary")
    state = {"target": "T1", "scope": "development", "cutoff": cutoff, "evidence_mode": MODE}
    try:
        if not snapshot:
            raise ValueError("Select the full frozen T1 snapshot for market breadth")
        root = safe_child(project.data)
        rules = t1_history_panel.rules_for(project, snapshot, cutoff)
        archives = _archive(root, cutoff)
        if set(archives["adjusted"]) != set(SYMBOLS):
            raise ValueError("Admitted adjusted histories for SPY and QQQ are required")
        calendar = {p.relative_to(root).as_posix(): etf._stat(p) for p in t1_history._cal_files(root, cutoff)}
        binding = {"sources": archives, "calendar": calendar, "snapshot": snapshot, "cutoff": cutoff,
                   "rules": RULES, "breadth_rules_sha256": storage.digest(rules)}
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {**state, "ready": False, "status": "waiting_for_market_archive", "missing": [str(error)]}
    bounds = {symbol: [row["start"], row["end_exclusive"]]
              for symbol, row in archives["adjusted"].items()}
    return {**state, "ready": True, "status": "market_archive_frozen", "missing": [],
            "delivery_id": storage.digest(binding), "binding": binding, "symbols": list(SYMBOLS),
            "adjusted_bounds": bounds, "breadth_snapshot": snapshot}


def _shared_volume(root, sources, hashes):
    """Scan shared files with date and symbol predicates at the source."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    bridge = sources["bridge_volume"]
    if bridge:
        path = etf._checked(root, bridge, hashes)
        parquet = ds.dataset(path, format="parquet")
        lower, upper = bridge["start"], bridge["end_exclusive"]
        if pa.types.is_date(parquet.schema.field("date").type):
            lower, upper = date.fromisoformat(lower), date.fromisoformat(upper)
        selected = (ds.field("date") >= lower) & (ds.field("date") < upper) & ds.field("symbol").isin(SYMBOLS)
        counts = Counter()
        for batch in parquet.to_batches(columns=list(etf.GAP_VOLUME), filter=selected, batch_size=4096,
                                        use_threads=False):
            for row in batch.to_pylist():
                symbol = row["symbol"]
                counts[symbol] += 1
                raw_day = row["date"]
                day = raw_day if isinstance(raw_day, str) else raw_day.isoformat()
                yield day, symbol, row["close"], row["volume"], 2
        if counts != Counter(bridge["selected_counts"]):
            raise ValueError("Bridging ETF market rows differ from the source receipt")

    recent = sources["recent_volume"]
    if recent:
        path = etf._checked(root, recent, hashes)
        counts = Counter()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            query = """SELECT session,symbol,close,volume FROM prices
                       WHERE session>=? AND session<? AND symbol IN (?, ?) ORDER BY session,symbol"""
            args = (recent["start"], recent["end_exclusive"], *SYMBOLS)
            for row in connection.execute(query, args):
                counts[row[1]] += 1
                yield (*row, 3)
        if counts != Counter(recent["selected_counts"]):
            raise ValueError("Recent ETF market rows differ from the source receipt")


def _adjusted_rows(root, source, hashes):
    for row in etf._parquet(root, source, etf.ADJUSTED, hashes):
        yield row["session"].isoformat(), row["adj_open"], row["adj_close"]


def _shared_members(project, binding, dates, symbols, decisions):
    import numpy as np

    member, _ = etf._members(project, binding, dates, symbols, decisions)
    for key in member:
        first, second = member[key].T
        if np.any(np.isfinite(first) & np.isfinite(second) & (first != second)):
            raise ValueError("The frozen SPY and QQQ research-pool statistics disagree")
        shared = np.where(np.isfinite(first), first, second)
        member[key] = np.column_stack((shared, shared))
    return member


def load(project, state):
    """Load the exact registered binding and leave missing observations empty."""
    import numpy as np

    cutoff = state["cutoff"]
    current = preflight(project, {"development_end_exclusive": cutoff}, state["breadth_snapshot"])
    if not current["ready"] or current["delivery_id"] != state["delivery_id"]:
        raise ValueError("T1 market binding was not admitted or changed after registration")
    root, binding = project.data, current["binding"]
    sources = binding["sources"]
    hashes, counts = {}, Counter()

    market = tuple(_adjusted_rows(root, sources["adjusted"]["SPY"], hashes))
    days, decisions, calendar_audit = etf._dates(project, binding, (row[0] for row in market))
    if not days or days[-1] >= cutoff:
        raise ValueError("Expected a nonempty in-bound T1 market session grid")
    dates = {day: i for i, day in enumerate(days)}
    symbols = {symbol: j for j, symbol in enumerate(SYMBOLS)}
    shape = (len(days), len(SYMBOLS))
    opened, close, raw_close, volume = [np.full(shape, np.nan) for _ in range(4)]
    source_id = np.zeros(shape, dtype=np.uint8)
    seen_volume = np.zeros(shape, dtype=bool)
    for symbol, j in symbols.items():
        rows = market if symbol == "SPY" else _adjusted_rows(root, sources["adjusted"][symbol], hashes)
        prior = ""
        for day, op, cl in rows:
            if day <= prior or day >= cutoff:
                raise ValueError("Duplicate, unordered, or post-freeze adjusted market ETF bar")
            prior = day
            i = dates.get(day)
            if i is None:
                counts["adjusted_outside_grid"] += 1
            elif all(value is not None and math.isfinite(value) and value > 0 for value in (op, cl)):
                opened[i, j], close[i, j] = op, cl
            else:
                counts["invalid_adjusted"] += 1

    early = {"early_volume": sources["early_volume"], "bridge_volume": None, "recent_volume": None}
    from itertools import chain

    for day, symbol, cl, qty, origin in chain(etf._volume_sources(root, early, hashes),
                                               _shared_volume(root, sources, hashes)):
        if day >= cutoff or symbol not in symbols:
            raise ValueError("Out-of-bound market turnover observation")
        i = dates.get(day)
        if i is None:
            counts["volume_outside_grid"] += 1
            continue
        j = symbols[symbol]
        if seen_volume[i, j]:
            raise ValueError(f"Overlapping daily market-volume archives for {symbol}")
        seen_volume[i, j] = True
        if cl is not None and math.isfinite(cl) and cl > 0:
            raw_close[i, j] = cl
        else:
            counts["invalid_reported_close"] += 1
        if qty is not None and math.isfinite(qty) and qty >= 0:
            volume[i, j] = qty
            source_id[i, j] = origin
        else:
            counts["invalid_reported_volume"] += 1

    member = _shared_members(project, binding, dates, symbols, decisions)
    for name, stat in binding["calendar"].items():
        path = safe_child(root, name)
        if etf._stat(path) != stat:
            raise ValueError("T1 market session calendar changed during observation loading")
        hashes[name] = storage.file_hash(path)
    known = np.arange(len(days)) >= calendar_audit["observed_spy_session_proxy_days"]
    coverage = {}
    for name, values in (("adjusted_close", close), ("volume", volume), ("breadth", member["breadth"])):
        counts_by_asset = {}
        for asset, j in symbols.items():
            valid = np.flatnonzero(np.isfinite(values[:, j]))
            counts_by_asset[asset] = {"sessions": int(valid.size), "first": days[valid[0]] if valid.size else None,
                                     "last": days[valid[-1]] if valid.size else None}
        coverage[name] = counts_by_asset
    audit = {**calendar_audit, **counts, "input_sha256": hashes, "coverage": coverage,
             "volume_sources": {str(key): value for key, value in etf.VOLUME_SOURCES.items()},
             "breadth_snapshot": binding["snapshot"], "rules": RULES}
    return {"days": days, "decision_at": decisions, "known_calendar": known, "symbols": SYMBOLS,
            "close": close, "adjusted_open": opened, "raw_close": raw_close, "volume": volume,
            "volume_source": source_id, "breadth": member["breadth"], "dispersion": member["dispersion"],
            "breadth_coverage": member["coverage"], "member_count": member["member_count"], "audit": audit}
