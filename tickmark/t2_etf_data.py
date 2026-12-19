"""Bounded read-only inputs for historical T2 sector-ETF observation."""
from collections import Counter
from contextlib import closing
from datetime import date, timedelta
import math
import re
import sqlite3

from . import data, storage, t1_history, t1_history_daily, t1_history_panel, t1_samples
from .layout import MARKET_DATA_LOCATIONS, market_data_directory, safe_child

SYMBOLS = tuple(symbol for symbol in t1_history_daily.SYMBOLS if symbol != "QQQ")
MODE = "historical_etf_archive_proxy"
DAILY = t1_history_daily
VOLUME_SOURCES = {1: DAILY.OLD, 2: DAILY.GAP, 3: DAILY.RECENT}
BREADTH_FIELDS = {"breadth": "research_pool_breadth", "dispersion": "research_pool_dispersion",
                  "coverage": "daily_member_coverage"}
MINUTE_FIELDS = {"return": "member_last30_return", "realized_vol": "member_last30_realized_vol",
                 "coverage": "minute_member_coverage"}
OLD_VOLUME = ("Date", "Close", "Volume")
GAP_VOLUME = ("date", "symbol", "close", "volume")
ADJUSTED = ("session", "adj_open", "adj_close")
TECH_SOURCE = "tiingo-tech-subsector-eod-v1"
TECH_REFERENCE = "XLK"
TECH_COLUMNS = (*ADJUSTED, "close", "volume", "strategy_segment")
RULES = {
    "clock": "Official calendar where covered. Earlier dates use observed SPY session labels and end-of-UTC-day ordering only.",
    "returns": "Tiingo retrospective split-and-dividend adjusted levels; returns require adjacent sessions.",
    "volume": "Original archive-reported close and share volume, with provenance for old, bridge and recent regimes; same-source window only.",
    "members": "Decision-time 13F member breadth and last-30-minute statistics from a frozen developing T1 historical panel, when available.",
    "universe": "Fixed SPY and eleven traded US sector ETF tickers. Availability starts at each ticker's first observation; "
                "earlier values are ticker history with changing holdings, without retroactive 11-sector assignment.",
    "evidence": "Historical-bar proxy; no certified first publication, executable price, real-time volume or historical vintage.",
}


def _exclusive(day):
    return (date.fromisoformat(data._day(day)) + timedelta(days=1)).isoformat()


def _stat(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def _file(root, path, lower, upper, checksum=None, *, field=None, symbol=None, rows=None):
    record = {"path": path.relative_to(root).as_posix(), "start": data._day(lower),
              "end_exclusive": data._day(upper), "stat": _stat(path)}
    if checksum is not None and not re.fullmatch("[a-f0-9]{64}", checksum):
        raise ValueError("Invalid archived ETF file fingerprint")
    if lower >= upper or not path.is_file():
        raise ValueError("Missing or empty archive partition")
    if field is not None:
        first, last = DAILY._bounds(path, field)
        if checksum is None and (first != lower or _exclusive(last) != upper):
            raise ValueError(f"Adjusted ETF bounds differ from the archived receipt: {path.name}")
        if not lower <= first <= last < upper:
            raise ValueError(f"ETF archive requires physical separation at its documented bound: {path.name}")
    return {**record, "field": field, "symbol": symbol, "rows": rows, "sha256": checksum}


def _source_plan(root, cutoff, symbols, *, returns_only=False):
    base = DAILY._base(root)
    receipts = {}
    docs = {}
    sources = (DAILY.ADJUSTED,) if returns_only else (DAILY.OLD, DAILY.GAP, DAILY.RECENT, DAILY.ADJUSTED)
    for source in sources:
        p = safe_child(base, source, "source.json")
        docs[source] = storage.read(p)
        receipts[source] = storage.file_hash(p)

    adjusted, volume = {}, {}
    for source, field in ((DAILY.ADJUSTED, "session"), (DAILY.OLD, "Date")):
        if source not in docs:
            continue
        files = {entry["symbol"]: entry for entry in docs[source]["files"]}
        if not set(symbols) <= files.keys() or len(files) != len(docs[source]["files"]):
            raise ValueError("ETF receipt has missing or duplicate symbol declarations")
        for symbol in symbols:
            r = files[symbol]
            if r["start"] >= cutoff:
                continue
            end = _exclusive(r["end"])
            if end > cutoff:
                raise ValueError(f"{source}/{symbol} archive must be separated at requested cutoff {cutoff}")
            file = _file(root, safe_child(base, source, symbol + ".parquet"), r["start"], end,
                         r.get("parquet_sha256"), field=field, symbol=symbol, rows=r["rows"])
            (adjusted if source == DAILY.ADJUSTED else volume)[symbol] = file

    if returns_only:
        return {"receipts": receipts, "adjusted": adjusted}
    gap, recent = docs[DAILY.GAP], docs[DAILY.RECENT]
    gap_file, recent_file = None, None
    if gap["selected_start_inclusive"] < cutoff:
        if gap["selected_end_exclusive"] > cutoff:
            raise ValueError("Bridging ETF volume archive must be separated at the requested cutoff")
        gap_file = _file(root, safe_child(base, DAILY.GAP, gap["file"]),
                         gap["selected_start_inclusive"], gap["selected_end_exclusive"], gap["sha256"],
                         field="date", rows=gap["rows"])
    first_recent = min(data._day(r["first"]) for r in recent["coverage"])
    if first_recent < cutoff:
        if data._day(recent["last_exclusive"]) > cutoff:
            raise ValueError("Recent ETF volume archive must be separated at the requested cutoff")
        recent_file = _file(root, safe_child(base, DAILY.RECENT, recent["file"]), first_recent,
                            recent["last_exclusive"], recent["sha256"], rows=recent["rows"])
    return {"receipts": receipts, "adjusted": adjusted, "early_volume": volume,
            "bridge_volume": gap_file, "recent_volume": recent_file}


def _tech_plan(root, cutoff, broad, calendar):
    """Bind the explicit historical-proxy cohort from its source-only release."""
    folder = market_data_directory(root, "tech_etf_daily")
    receipt = safe_child(folder, "source.json")
    archive = storage.read(receipt)
    availability = archive["historical_availability"]
    if (archive["schema"] != f"t2-{TECH_SOURCE}" or archive["target"] != "T2"
            or archive["scope"] != "development_source_archive"
            or archive["development_end_exclusive"] != cutoff
            or archive["training_admission"] is not False
            or archive["existing_technology_benchmark"] != "XLK (refer to the common T1 archives)"
            or availability["mode"] != "historical_bar_proxy"
            or availability["historical_vintage_certified"] is not False
            or availability["observed_first_publication"] is not None
            or not set(TECH_COLUMNS) <= set(archive["columns"])):
        raise ValueError("Invalid technology ETF source archive or historical-proxy scope")
    release = archive["release_id"]
    if not re.fullmatch(r"[a-f0-9]{64}", release):
        raise ValueError("Invalid technology ETF release identity")
    entries = {item["symbol"]: item for item in archive["files"]}
    symbols = tuple(archive["observation_first_pass_candidates"])
    if (len(entries) != len(archive["files"]) or len(symbols) != 10 or len(set(symbols)) != len(symbols)
            or any(re.fullmatch(r"[A-Z]{1,5}", s) is None or s in DAILY.SYMBOLS or s not in entries
                   for s in symbols)):
        raise ValueError("Invalid first-pass technology ETF cohort")
    calendar_source = archive["calendar"]
    early = calendar_source["early_proxy"]
    spy = broad["adjusted"]["SPY"]
    checksums = {item["path"]: item["sha256"] for item in calendar_source["official_calendar_partitions"]}
    same_spy = early["path"] == spy["path"]
    if not same_spy:
        legacy_parts = MARKET_DATA_LOCATIONS["etf_daily"][1]
        legacy_spy = safe_child(root, *legacy_parts, DAILY.ADJUSTED, "SPY.parquet")
        selected_spy = safe_child(root, spy["path"])
        same_spy = (early["path"] == legacy_spy.relative_to(root).as_posix()
                    and legacy_spy.is_file() and selected_spy.samefile(legacy_spy)
                    and storage.file_hash(selected_spy) == early["sha256"])
    if (not same_spy or not re.fullmatch(r"[a-f0-9]{64}", early["sha256"])
            or spy["sha256"] not in (None, early["sha256"])
            or len(checksums) != len(calendar_source["official_calendar_partitions"])
            or checksums.keys() != calendar.keys()
            or any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in checksums.values())):
        raise ValueError("Technology ETF archive differs from the admitted SPY/calendar grid")
    spy["sha256"] = early["sha256"]
    files = {}
    for symbol in symbols:
        entry = entries[symbol]
        lower, end = data._day(entry["start"]), data._day(entry["end"])
        path = safe_child(folder, f"{symbol}.parquet")
        if entry["path"] not in (path.name, path.relative_to(root).as_posix()):
            legacy_parts = MARKET_DATA_LOCATIONS["tech_etf_daily"][1]
            legacy = safe_child(root, *legacy_parts, path.name)
            if (entry["path"] != legacy.relative_to(root).as_posix() or not legacy.is_file()
                    or not path.samefile(legacy)):
                raise ValueError("Invalid technology ETF partition path")
        segments = entry["segments"]
        rows = entry["rows"]
        if (not segments or segments[0]["start"] != lower or segments[-1]["end"] != end
                or len(segments) > 252 or not re.fullmatch(r"[a-f0-9]{64}", entry["parquet_sha256"])
                or type(rows) is not int or rows < 1):
            raise ValueError("Invalid technology ETF partition metadata")
        previous = ""
        for number, segment in enumerate(segments):
            first, last = data._day(segment["start"]), data._day(segment["end"])
            if (segment["strategy_segment"] != number or not previous < first <= last <= end
                    or type(segment["rows"]) is not int or segment["rows"] < 1):
                raise ValueError("Invalid technology ETF strategy segment")
            previous = last
        if sum(segment["rows"] for segment in segments) != rows or end >= cutoff:
            raise ValueError("Technology ETF archive exceeds its declared rows or cutoff")
        files[symbol] = {**_file(root, path, lower, _exclusive(end), entry["parquet_sha256"],
                                field="session", symbol=symbol, rows=rows), "segments": segments}
    return {"source_sha256": storage.file_hash(receipt), "release_id": release, "files": files,
            "symbols": list(symbols), "reference": TECH_REFERENCE, "calendar_sha256": checksums,
            "historical_availability": availability}


def preflight(project, config, *, snapshot=None, symbols=SYMBOLS, tech_subsectors=False, returns_only=False):
    """Admit archive metadata and freeze dependencies without decoding market rows."""
    symbols = tuple(symbols)
    if returns_only and (tech_subsectors or snapshot is not None):
        raise ValueError("The returns-only admission does not use technology or member snapshots")
    if tech_subsectors and symbols != SYMBOLS:
        raise ValueError("The technology cohort is selected by its versioned source receipt")
    if not symbols or len(set(symbols)) != len(symbols) or "SPY" not in symbols or set(symbols) - set(DAILY.SYMBOLS):
        raise ValueError("Invalid symbol projection for the frozen ETF archives")
    cutoff = data._day(config["development_end_exclusive"])
    if cutoff > data.HARD_STOP:
        raise ValueError("T2 ETF observation crosses the development boundary")
    scope = {"target": "T2", "scope": "development", "cutoff": cutoff, "evidence_mode": MODE}
    if tech_subsectors:
        scope.update(tech_subsectors=True, reference=TECH_REFERENCE)
    try:
        root = safe_child(project.data)
        broad = ("SPY", TECH_REFERENCE) if tech_subsectors else symbols
        sources = _source_plan(root, cutoff, broad, returns_only=returns_only)
        if "SPY" not in sources["adjusted"]:
            raise ValueError("The market ETF has no allowed adjusted archive")
        calendar = {p.relative_to(root).as_posix(): _stat(p) for p in t1_history._cal_files(root, cutoff)}
        technology = _tech_plan(root, cutoff, sources, calendar) if tech_subsectors else None
        folder = project.path("training", "development", "t1", "historical-inputs")
        snapshots = sorted(p.name for p in folder.iterdir()
                           if re.fullmatch("[a-f0-9]{64}", p.name)) if not returns_only and folder.is_dir() else []
        if snapshot is None and len(snapshots) == 1:
            snapshot = snapshots[0]
        if snapshot is None and len(snapshots) > 1:
            raise ValueError("Select one frozen T1 breadth and minutes snapshot")
        if snapshot is not None:
            if not re.fullmatch("[a-f0-9]{64}", snapshot):
                raise ValueError("Invalid frozen T1 snapshot identity")
            t1_history_panel.rules_for(project, snapshot, cutoff)
        binding = {"sources": sources, "calendar": calendar, "snapshot": snapshot, "cutoff": cutoff, "rules": RULES}
        if technology:
            sources["early_volume"].pop("SPY", None)
            symbols = (TECH_REFERENCE, *technology["symbols"])
            rules = {**RULES, "universe": "XLK and the ten archived first-pass technology ETF candidates.",
                     "returns": RULES["returns"] + " Technology ETF returns stay within each strategy segment."}
            binding.update(technology=technology, rules=rules)
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {**scope, "ready": False, "status": "waiting_for_etf_archive", "missing": [str(error)]}
    partitions = sources["adjusted"]
    if technology:
        partitions = {TECH_REFERENCE: partitions[TECH_REFERENCE], **technology["files"]}
        scope["source_release"] = technology["release_id"]
    bounds = {k: [v["start"], v["end_exclusive"]] for k, v in partitions.items()}
    if returns_only:
        scope["returns_only"] = True
    return {**scope, "ready": True, "status": "etf_archive_frozen", "missing": [], "binding": binding,
            "delivery_id": storage.digest(binding), "symbols": list(symbols), "adjusted_bounds": bounds,
            "calendar_partitions": len(calendar), "breadth_minute_snapshot": snapshot}


def _checked(root, src, fingerprints):
    path = safe_child(root, src["path"])
    if _stat(path) != src["stat"]:
        raise ValueError(f"Registered ETF archive changed: {path.name}")
    content = storage.file_hash(path)
    if src["sha256"] is not None and content != src["sha256"]:
        raise ValueError(f"ETF archive checksum mismatch: {path.name}")
    fingerprints[src["path"]] = content
    return path


def _parquet(root, source, columns, hashes, symbols=None):
    import pyarrow.parquet as pq

    path = _checked(root, source, hashes)
    if source["rows"] is not None and pq.ParquetFile(path).metadata.num_rows != source["rows"]:
        raise ValueError(f"ETF archive row count differs from source receipt: {path.name}")
    if symbols is None:
        return DAILY._batches(path, source["field"], list(columns), source["start"],
                              (date.fromisoformat(source["end_exclusive"]) - timedelta(days=1)).isoformat())
    import pyarrow.dataset as ds

    field = ds.field(source["field"])
    bounds = ((field >= date.fromisoformat(source["start"]))
              & (field < date.fromisoformat(source["end_exclusive"])))
    scanner = ds.dataset(str(path), format="parquet").scanner(
        columns=list(columns), filter=bounds & ds.field("symbol").isin(symbols),
        batch_size=4096, use_threads=False)
    return (row for batch in scanner.to_batches() for row in batch.to_pylist())


def _volume_sources(root, sources, hashes, symbols=None):
    for symbol, src in sources["early_volume"].items():
        for row in _parquet(root, src, OLD_VOLUME, hashes):
            yield row["Date"].isoformat(), symbol, row["Close"], row["Volume"], 1
    gap = sources["bridge_volume"]
    if gap:
        for row in _parquet(root, gap, GAP_VOLUME, hashes, symbols):
            yield row["date"].isoformat(), row["symbol"], row["close"], row["volume"], 2
    recent = sources["recent_volume"]
    if recent:
        path = _checked(root, recent, hashes)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            query = "SELECT session,symbol,close,volume FROM prices WHERE session>=? AND session<? ORDER BY session,symbol"
            clocks = (recent["start"], recent["end_exclusive"])
            if symbols is not None:
                count, = connection.execute(
                    "SELECT count(*) FROM prices WHERE session>=? AND session<?", clocks
                ).fetchone()
                if count != recent["rows"]:
                    raise ValueError("Recent ETF archive row count differs from the source receipt")
                placeholders = ",".join("?" for _ in symbols)
                query = query.replace(" ORDER BY", f" AND symbol IN ({placeholders}) ORDER BY")
                for row in connection.execute(query, (*clocks, *symbols)):
                    yield (*row, 3)
                return
            count = 0
            for row in connection.execute(query, clocks):
                count += 1
                yield (*row, 3)
            if count != recent["rows"]:
                raise ValueError("Recent ETF archive row count differs from the source receipt")


def _dates(project, binding, market_dates):
    root = project.data
    cutoff = binding["cutoff"]
    paths = [safe_child(root, name) for name in binding["calendar"]]
    if technology := binding.get("technology"):
        if any(storage.file_hash(path) != technology["calendar_sha256"][path.relative_to(root).as_posix()]
               for path in paths):
            raise ValueError("Technology ETF calendar checksum mismatch")
    verified = t1_history._calendar(paths, cutoff)
    first = min(verified, default=cutoff)
    archived = set(market_dates)
    early = {day for day in archived if day < first}
    off_calendar = len(archived - early - verified.keys())
    days = tuple(sorted(early | verified.keys()))
    decisions = tuple(verified[day][2] if day in verified else day + "T23:59:59+00:00" for day in days)
    return days, decisions, {"observed_spy_session_proxy_days": len(early), "official_calendar_days": len(verified),
                             "spy_adjusted_sessions_absent_from_official_calendar": off_calendar}


def _members(project, binding, date_index, symbol_index, decision_at):
    import numpy as np

    shape = (len(date_index), len(symbol_index))
    breadth = {key: np.full(shape, np.nan) for key in (*BREADTH_FIELDS, "member_count")}
    last30 = {key: np.full(shape, np.nan) for key in MINUTE_FIELDS}
    snapshot = binding["snapshot"]
    if snapshot:
        cutoff = binding["cutoff"]
        rules = t1_history_panel.rules_for(project, snapshot, cutoff)
        state = t1_history_panel.state_for(project, snapshot, cutoff, rules)
        rows, _ = t1_history_panel.load(project, state)
        names = {name: i for i, name in enumerate(t1_samples.FEATURES)}
        for row in rows:
            clock = row["decision_at"]
            i = date_index.get(clock[:10])
            j = symbol_index.get(row["asset"])
            if i is None or j is None:
                continue
            if clock != decision_at[i]:
                raise ValueError("Frozen T1 member clock differs from the admitted ETF decision calendar")
            breadth["member_count"][i, j] = row["member_count"]
            features = row["features"]
            if features is None:
                continue
            for key, name in BREADTH_FIELDS.items():
                breadth[key][i, j] = features[names[name]]
            for key, name in MINUTE_FIELDS.items():
                last30[key][i, j] = features[names[name]]
    return breadth, last30


def _tech_rows(root, source, hashes):
    counts = Counter()
    previous = ""
    for row in _parquet(root, source, TECH_COLUMNS, hashes):
        day = row["session"].isoformat()
        segment = row["strategy_segment"]
        if (type(segment) is not int or not 0 <= segment < len(source["segments"])
                or not previous < day < source["end_exclusive"]):
            raise ValueError("Invalid or unordered technology ETF strategy segment")
        declared = source["segments"][segment]
        if not declared["start"] <= day <= declared["end"]:
            raise ValueError("Technology ETF row lies outside its declared strategy segment")
        counts[segment] += 1
        previous = day
        yield day, row
    if any(counts[segment["strategy_segment"]] != segment["rows"] for segment in source["segments"]):
        raise ValueError("Technology ETF strategy segment count differs from its source receipt")


def close_returns(close):
    """Adjacent-session total returns. Gaps never bridge or turn into flat days."""
    import numpy as np

    results = np.full(close.shape, np.nan)
    valid = (close[1:] > 0) & (close[:-1] > 0)
    np.divide(close[1:], close[:-1], out=results[1:], where=valid)
    results[1:] -= 1
    return results


def load(project, state, *, returns_only=False):
    """Load admitted ETF prices, with optional volume and member context."""
    import numpy as np

    cutoff = state["cutoff"]
    tech_subsectors = state.get("tech_subsectors", False)
    projected = state.get("returns_only", False)
    if (returns_only and tech_subsectors) or (projected and not returns_only):
        raise ValueError("The returns-only projection is defined for the SPY sector cohort")
    current = preflight(project, {"development_end_exclusive": cutoff},
                        snapshot=state["breadth_minute_snapshot"],
                        symbols=SYMBOLS if tech_subsectors else state["symbols"], tech_subsectors=tech_subsectors,
                        returns_only=projected)
    if not current["ready"] or current["delivery_id"] != state["delivery_id"]:
        raise ValueError("ETF archive binding was not admitted or changed after registration")
    binding = current["binding"]
    root = project.data
    sources = binding["sources"]
    hashes = {}
    counters = Counter()

    def adjusted_rows(symbol):
        for r in _parquet(root, sources["adjusted"][symbol], ADJUSTED, hashes):
            yield r["session"].isoformat(), r["adj_open"], r["adj_close"]

    market = list(adjusted_rows("SPY"))
    sessions, decisions, calendar_counts = _dates(project, binding, (r[0] for r in market))
    dates = {d: i for i, d in enumerate(sessions)}
    selected = tuple(current["symbols"])
    symbols = {s: i for i, s in enumerate(selected)}
    shape = (len(dates), len(symbols))
    op, close = [np.full(shape, np.nan) for _ in range(2)]
    for symbol in sources["adjusted"]:
        if symbol not in symbols:
            continue
        j = symbols[symbol]
        previous = ""
        for day, open_, close_ in market if symbol == "SPY" else adjusted_rows(symbol):
            if day <= previous or day >= cutoff:
                raise ValueError("Duplicate, unordered, or post-freeze daily ETF bar")
            previous = day
            i = dates.get(day)
            if i is None:
                counters["adjusted_outside_grid"] += 1
            elif all(v is not None and math.isfinite(v) and v > 0 for v in (open_, close_)):
                op[i, j], close[i, j] = open_, close_
            else:
                counters["invalid_adjusted"] += 1
    result = {"sessions": sessions, "symbols": selected, "adjusted_open": op,
              "adjusted_close": close, "decision_at": decisions}
    if returns_only:
        coverage = {s: int(np.count_nonzero(np.isfinite(close[:, j]))) for s, j in symbols.items()}
        audit = {**calendar_counts, **counters, "input_sha256": hashes,
                 "coverage": {"adjusted_close": coverage}, "rules": binding["rules"]}
        return {**result, "returns": close_returns(close), "audit": audit}

    raw_close, volume = [np.full(shape, np.nan) for _ in range(2)]
    source_ids = np.zeros(shape, dtype=np.uint8)
    projection = (TECH_REFERENCE,) if tech_subsectors else selected if selected != SYMBOLS else None
    for day, symbol, reported_close, value, key in _volume_sources(root, sources, hashes, projection):
        i, j = dates.get(day), symbols.get(symbol)
        if i is None or j is None:
            continue
        if source_ids[i, j]:
            raise ValueError(f"Overlapping ETF daily volume archives: {symbol}")
        if reported_close is not None and math.isfinite(reported_close) and reported_close > 0:
            raw_close[i, j] = reported_close
        else:
            counters["invalid_reported_close"] += 1
        if value is None or not math.isfinite(value) or value < 0:
            counters["invalid_reported_volume"] += 1
            continue
        volume[i, j] = value
        source_ids[i, j] = key
    volume_sources = VOLUME_SOURCES.copy()
    technology = binding.get("technology")
    if technology:
        segments = np.full(shape, -1, dtype=np.int16)
        for symbol, partition in technology["files"].items():
            j = symbols[symbol]
            for day, row in _tech_rows(root, partition, hashes):
                if day not in dates:
                    counters["adjusted_outside_grid"] += 1
                    continue
                i = dates[day]
                segment = row["strategy_segment"]
                segments[i, j] = segment
                adjusted_open, adjusted_close = row["adj_open"], row["adj_close"]
                if all(v is not None and math.isfinite(v) and v > 0 for v in (adjusted_open, adjusted_close)):
                    op[i, j], close[i, j] = adjusted_open, adjusted_close
                else:
                    counters["invalid_adjusted"] += 1
                if row["close"] is not None and math.isfinite(row["close"]) and row["close"] > 0:
                    raw_close[i, j] = row["close"]
                else:
                    counters["invalid_reported_close"] += 1
                if row["volume"] is not None and row["volume"] >= 0:
                    volume[i, j] = row["volume"]
                    source_ids[i, j] = segment + 4
                    volume_sources[segment + 4] = f"{TECH_SOURCE}/strategy-segment-{segment}"
                else:
                    counters["invalid_reported_volume"] += 1
    returns = close_returns(close)
    if technology:
        returns[1:] = np.where(segments[:-1] == segments[1:], returns[1:], np.nan)
    breadth, last30 = _members(project, binding, dates, symbols, decisions)
    metrics = {"adjusted_close": close, "reported_close": raw_close, "reported_volume": volume,
               "breadth": breadth["breadth"],
               "last30": last30["return"]}
    coverage = {key: {s: int(np.count_nonzero(np.isfinite(values[:, j]))) for s, j in symbols.items()}
                for key, values in metrics.items()}
    audit = {**calendar_counts, **counters, "input_sha256": hashes, "coverage": coverage,
             "volume_sources": {str(k): v for k, v in volume_sources.items()}, "rules": binding["rules"]}
    result.update(returns=returns, raw_close=raw_close, volume=volume, volume_source=source_ids,
                  breadth=breadth, last30=last30, audit=audit)
    if technology:
        result.update(reference=TECH_REFERENCE)
        audit["technology_release_id"] = technology["release_id"]
    return result

