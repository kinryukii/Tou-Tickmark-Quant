"""Point-in-time 13F membership and security identity for the 2020–21 SIP study."""
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
import hashlib
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from . import storage
from .layout import safe_child


YEARS = {2020: ("2020-01-02", "2020-12-31"), 2021: ("2021-01-04", "2021-12-31")}
QUARTERS = ("2019Q3", "2019Q4", "2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2", "2021Q3")
ROSTER_DIR = "13F名单"
SEGMENT_DIR = "历史申报依据"
DAILY_DIR = "美股日线"
NY = ZoneInfo("America/New_York")
ROSTER_FIELDS = ("quarter", "rank", "cusip", "ticker", "security_type", "public_date", "start", "end",
                 "source_accessions", "traded_cusip_at_entry", "ticker_at_entry_source")
SEGMENT_FIELDS = ("quarter", "holding_cusip", "start", "end", "traded_cusip", "traded_ticker", "transition_source")
DAILY_FIELDS = ("quarter", "date", "cusip", "traded_cusip", "traded_ticker", "full_session_within_disclosure_window")
SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.\-/]{0,15}\Z")
CUSIP = re.compile(r"[A-Z0-9*@#]{9}\Z")


def _day(value):
    return date.fromisoformat(str(value)).isoformat()


def _time(value):
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        raise ValueError("Session and decision timestamps require offsets")
    return dt.astimezone(timezone.utc)


def _range(start, end):
    start, end = _day(start), _day(end)
    if not YEARS[2020][0] <= start <= end <= YEARS[2021][1]:
        raise ValueError("T7 roster request exceeds registered SIP range")
    return start, end


def _paths(root, start, end):
    for yr, (lo, hi) in YEARS.items():
        if lo <= end and hi >= start:
            yield "calendar", str(yr), safe_child(root, "training-input", "calendar", f"{lo}_{hi}_{hi}.csv")
    for q in QUARTERS:
        yr = int(q[:4]) + (q[-1] == "4")
        if yr > int(end[:4]) or yr < int(start[:4]) - 1:
            continue
        yield "roster", q, safe_child(root, ROSTER_DIR, str(yr), q + ".csv")
        if q <= "2020Q3":
            yield "segments", q, safe_child(root, ROSTER_DIR, SEGMENT_DIR, q, "security_segments.csv")
        else:
            yield "daily_identity", q, safe_child(root, DAILY_DIR, "2021", q + ".parquet")


def physical_inputs(root, start=YEARS[2020][0], end=YEARS[2021][1]):
    """List candidate paths from dated layout alone; input_identity verifies selected fields."""
    return tuple(p for _, _, p in _paths(root, *_range(start, end)))


def _daily(path, start, end):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        names = file.schema.names
        if not set(DAILY_FIELDS) <= set(names):
            return "missing_identity_schema", ()
        pos = names.index("date")
        for g in range(file.num_row_groups):
            meta = file.metadata.row_group(g).column(pos).statistics
            if (meta is None or not meta.has_min_max or meta.null_count != 0
                    or not YEARS[2021][0] <= _day(meta.min) <= _day(meta.max) <= YEARS[2021][1]):
                return "unproven_physical_date_bounds", ()
    lower, upper = date.fromisoformat(start), date.fromisoformat(end)
    scan = ds.dataset(path, format="parquet").scanner(columns=list(DAILY_FIELDS), batch_size=2048,
                    filter=(ds.field("date") >= lower) & (ds.field("date") <= upper), use_threads=False)
    def records():
        for batch in scan.to_batches():
            for row in batch.to_pylist():
                row["date"] = _day(row["date"])
                yield row
    return "admitted_identity_projection", records()


def _csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        source = csv.DictReader(handle)
        if not set(fields) <= set(source.fieldnames or ()):
            raise ValueError(f"Missing T7 roster schema in {path.name}")
        for row in source:
            yield {k: row[k] for k in fields}


def _read(role, q, path, start, end):
    fields = {"calendar": ("session", "open_at", "close_at"), "roster": ROSTER_FIELDS,
              "segments": SEGMENT_FIELDS, "daily_identity": DAILY_FIELDS}[role]
    if not path.is_file():
        return fields, "missing_input", ()
    if role == "daily_identity":
        mode, rows = _daily(path, start, end)
        return fields, mode, rows
    def records():
        for row in _csv(path, fields):
            if role == "calendar":
                day = _day(row["session"])
                if not YEARS[int(q)][0] <= day <= YEARS[int(q)][1]:
                    raise ValueError("Calendar row outside its physical year")
                if start <= day <= end:
                    yield row
                continue
            lo, hi = _day(row["start"]), _day(row["end"])
            if row["quarter"] != q or lo > hi:
                raise ValueError("Foreign quarter or inconsistent membership interval")
            if hi < start or (role == "segments" and lo > end):
                continue
            if role == "roster":
                pub = _day(row["public_date"])
                public_year = int(q[:4]) + (q[-1] == "4")
                if int(pub[:4]) != public_year:
                    raise ValueError("13F public date outside the declared publication year")
                if pub > end:
                    continue
            # Eligibility through a date after this study is irrelevant to its identity.
            row["end"] = min(hi, end)
            yield row
    return fields, "admitted_projection", records()


def _sources(root, start, end):
    for role, q, path in _paths(root, start, end):
        fields, mode, rows = _read(role, q, path, start, end)
        yield role, q, path, fields, mode, rows


def input_identity(root, start=YEARS[2020][0], end=YEARS[2021][1]):
    """Hash exactly the bounded fields consumed; preserve missing/unsafe partition identities."""
    root = safe_child(root)
    start, end = _range(start, end)
    out = {}
    for role, q, path, fields, mode, rows in _sources(root, start, end):
        digest = hashlib.sha256()
        count = 0
        for row in rows:
            digest.update(storage.encode([row[k] for k in fields]) + b"\n")
            count += 1
        out[path.relative_to(root).as_posix()] = {"role": role, "partition": q, "status": mode,
                    "fields": list(fields), "range": [start, end], "rows": count, "sha256": digest.hexdigest()}
    return out


@dataclass
class Session:
    open_at: datetime
    close_at: datetime
    assets: dict = field(default_factory=dict)
    unmapped: dict = field(default_factory=dict)
    exclusion: str = ""


@dataclass
class Roster:
    sessions: dict
    evidence: dict

    def members_at(self, day, decision_iso):
        day = _day(day)
        session = self.sessions.get(day)
        decision = _time(decision_iso)
        if session is None or not session.open_at <= decision <= session.close_at:
            return {}
        return session.assets


def _member(row):
    cusip, rank = row["cusip"], int(row["rank"])
    if not CUSIP.fullmatch(cusip) or not 1 <= rank <= 300 or not row["source_accessions"]:
        raise ValueError("Unproven 13F membership identity, rank or filing")
    last_public = datetime.combine(date.fromisoformat(row["public_date"]), time.max, NY).astimezone(timezone.utc)
    return {"asset": cusip, "published_at": last_public.isoformat(), "asset_type": row["security_type"] or "unknown",
            "rank": rank, "quarter": row["quarter"], "trade_eligible": True}


def load(root, start=YEARS[2020][0], end=YEARS[2021][1]):
    """Load after trial registration. No price, volume or corporate-action observation is projected."""
    root = safe_child(root)
    start, end = _range(start, end)
    sessions, rosters = {}, defaultdict(dict)
    segments, daily = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    problems = {}
    for role, q, path, _, mode, rows in _sources(root, start, end):
        if not mode.startswith("admitted"):
            problems[path.relative_to(root).as_posix()] = mode
        for row in rows:
            if role == "calendar":
                op, close = _time(row["open_at"]), _time(row["close_at"])
                if row["session"] in sessions or op >= close or op.astimezone(NY).date().isoformat() != row["session"]:
                    raise ValueError("Ambiguous regular session")
                sessions[row["session"]] = Session(op, close)
            elif role == "roster":
                asset = row["cusip"]
                if asset in rosters[q]:
                    raise ValueError("Duplicate quarterly 13F security")
                rosters[q][asset] = row, _member(row)
            elif role == "segments":
                segments[q][row["holding_cusip"]].append(row)
            else:
                if row["quarter"] != q:
                    raise ValueError("Foreign quarter in daily identity projection")
                group = daily[q]
                key = row["date"], row["cusip"]
                if key in group:
                    raise ValueError("Duplicate dated security mapping")
                group[key] = (row["traded_ticker"], row["traded_cusip"], row["full_session_within_disclosure_window"])
    windows = {}
    public_days = set()
    for q, entries in rosters.items():
        bounds = {(r["public_date"], r["start"], r["end"]) for r, _ in entries.values()}
        if len(bounds) != 1 or len({m["rank"] for _, m in entries.values()}) != len(entries):
            raise ValueError("Inconsistent quarter bounds or duplicate rank")
        windows[q] = bounds.pop()
        public_days.add(windows[q][0])
    counts = Counter()
    for day, session in sorted(sessions.items()):
        active = [q for q, (pub, lo, hi) in windows.items() if pub < day and lo <= day <= hi]
        if len(active) > 1:
            raise ValueError("Overlapping published 13F quarters")
        if day in public_days or not active:
            session.exclusion = "disclosure_boundary" if day in public_days else "no_public_roster"
            counts[session.exclusion + "_sessions"] += 1
            continue
        q = active[0]
        claims = defaultdict(list)
        for asset, (r, member) in rosters[q].items():
            if q <= "2020Q3":
                valid = [s for s in segments[q][asset] if s["start"] <= day <= s["end"]]
                if len(valid) != 1:
                    session.unmapped[asset] = "missing_or_overlapping_security_interval"
                    continue
                s = valid[0]
                ticker, traded = s["traded_ticker"], s["traded_cusip"]
                corroborated = bool(s["transition_source"])
            else:
                ticker, traded, complete = daily[q].get((day, asset), (None, None, False))
                if complete is not True:
                    session.unmapped[asset] = "missing_or_boundary_daily_identity"
                    continue
                corroborated = False
            entry, proof = r["traded_cusip_at_entry"], r["ticker_at_entry_source"]
            if not SYMBOL.fullmatch(str(ticker or "")) or not CUSIP.fullmatch(str(traded or "")):
                session.unmapped[asset] = "missing_or_nonexact_symbol"
            elif traded != asset and not (corroborated or (traded == entry and proof)):
                session.unmapped[asset] = "unverified_cusip_transition"
            else:
                claims[ticker].append(member)
        for ticker, owners in claims.items():
            if len(owners) == 1:
                session.assets[ticker] = owners[0]
            else:
                for member in owners:
                    session.unmapped[member["asset"]] = "ambiguous_same_symbol"
        counts["candidate_asset_sessions"] += len(rosters[q])
        counts["resolved_asset_sessions"] += len(session.assets)
        counts.update(session.unmapped.values())
    evidence = {"source": "published quarter Top 300 with prior disclosure and exact dated traded identity",
                "public_clock": "end of filing date New York; entire new disclosure day omitted",
                "range": [start, end], "quarters": {q: len(m) for q, m in sorted(rosters.items())},
                "regular_sessions": len(sessions), "coverage": dict(counts), "partition_problems": problems}
    return Roster(sessions, evidence)

