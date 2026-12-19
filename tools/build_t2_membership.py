"""Build T2's disclosed sector ETF holdings proxy from historical shared sources."""
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, time, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import tempfile
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.csv as arrowcsv
import pyarrow.parquet as pq

from tickmark import data, storage
from tickmark.layout import safe_child
from tickmark.pipeline import LAYOUT

FIRST_YEAR, LAST_YEAR = 2019, 2025
END = date(2025, 12, 31)
NY = ZoneInfo("America/New_York")
# A quarterly report is usable only after publication, for at most two quarters from
# its observation. Missing releases cannot leave positions current indefinitely.
MAX_REPORT_AGE = 183
MAX_ROSTER_AGE = 150
FALLBACKS = {
    "XLK": "0001752724-23-046947",
    "XLE": "0001752724-23-046846",
}


def fund_reports(root, hierarchy):
    database = safe_child(root, "T3", "sector-etf-holdings.sqlite3")
    reports = {}
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        # The producer is active. A quarter is visible only once committed as complete.
        query = """SELECT f.accession,ticker,report_date,published_at,source_url,member_count,
                          unresolved_equity_count
                   FROM fund_filings f JOIN quarter_status q ON q.quarter=f.source_quarter
                   WHERE q.status='complete' AND f.report_date<'2026-01-01'
                     AND f.published_at<'2026-01-01' AND q.quarter<'2026'
                   ORDER BY f.accession"""
        for acc, fund, reported, known, url, count, missing in db.execute(query):
            if fund not in hierarchy:
                continue
            members = {r[0] for r in db.execute("SELECT cusip FROM fund_members WHERE accession=?", (acc,))}
            if len(members) != count:
                # The shared catalog may reference the two pre-existing T2 CSVs.
                if not any(acc == value for value in FALLBACKS.values()) or members:
                    raise ValueError("Incomplete member payload for " + acc)
                continue
            reports[acc] = (fund, reported, data._stamp(known), members, missing, url)
    for fund, acc in FALLBACKS.items():
        path = safe_child(root, "T2补充", fund + "_EDGAR_2022Q4_持仓标识.csv")
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        pairs = {(r["fund"], r["as_of"], data._stamp(r["available_from"])) for r in rows}
        if len(pairs) != 1 or next(iter(pairs))[:2] != (fund, "2022-12-31"):
            raise ValueError("Unexpected historical T2 snapshot contract")
        members = {r["cusip"] for r in rows if r["cusip"]}
        if acc in reports:
            if reports[acc][3] != members:
                raise ValueError("Conflicting CUSIPs for " + acc)
            continue
        _, reported, known = pairs.pop()
        url = "https://www.sec.gov/Archives/edgar/data/1064641/" + acc.replace("-", "") + "/" + acc + "-index.htm"
        reports[acc] = (fund, reported, known, members, len(rows) - len(members), url)
    result = []
    for acc, (fund, observed, known, members, missing, url) in sorted(reports.items()):
        if observed >= known[:10] or not members or any(len(asset) != 9 or asset == "000000000" for asset in members):
            raise ValueError("Invalid historical report " + acc)
        result.append(dict(accession=acc, fund=fund, as_of=observed, known=known, ids=members,
                           unresolved=missing, source=url,
                           expires=(date.fromisoformat(observed) + timedelta(days=MAX_REPORT_AGE)).isoformat()))
    return sorted(result, key=lambda r: (r["known"], r["as_of"], r["accession"]))


def rosters(root):
    result = []
    refs = []
    # Q3 of the previous year is the published roster at the first January decision.
    for year in range(FIRST_YEAR - 1, LAST_YEAR + 1):
        quarters = [str(year - 1) + "Q4", *(str(year) + "Q" + str(q) for q in (1, 2, 3))]
        for quarter in quarters[-1:] if year < FIRST_YEAR else quarters:
            p = safe_child(root, "13F名单", str(year), quarter + ".csv")
            if not p.is_file():
                raise ValueError("Missing bounded 13F quarter " + quarter)
            fields = ["quarter", "cusip", "rank", "public_date", "start",
                      "traded_cusip_at_entry", "source_accessions"]
            # The final quarter can extend into the sealed year. Only its pre-cutoff
            # publication and activation fields may enter the development projection.
            if quarter != "2025Q3":
                fields.append("end")
            options = arrowcsv.ConvertOptions(include_columns=fields, column_types={k: pa.string() for k in fields})
            rows = arrowcsv.read_csv(p, convert_options=options).to_pylist()
            dates = {(r["public_date"], r["start"]) for r in rows}
            if len(dates) != 1 or {r["quarter"] for r in rows} != {quarter}:
                raise ValueError("Invalid roster dates or reporting quarter " + quarter)
            public, start = dates.pop()
            if int(public[:4]) != year or start < public or start > END.isoformat():
                raise ValueError("Out-of-scope 13F date")
            known = datetime.combine(date.fromisoformat(public) + timedelta(days=1), time.min, NY).astimezone(timezone.utc).isoformat()
            assets = {}
            digest_rows = []
            for r in rows:
                key, rank = r["cusip"], int(r["rank"])
                stop = r.get("end", END.isoformat())
                if stop < start or stop > END.isoformat() or not r["source_accessions"] or key in assets or not 1 <= rank <= 300:
                    raise ValueError("Unproven 13F identity or interval: " + quarter)
                # No ticker bridge or silent substitution when two instruments differ.
                assets[key] = (rank, key == r["traded_cusip_at_entry"], stop)
                digest_rows.append([key, rank, r["traded_cusip_at_entry"], stop, r["source_accessions"]])
            result.append(dict(quarter=quarter, known=known, start=start, assets=assets,
                               expires=(date.fromisoformat(public) + timedelta(days=MAX_ROSTER_AGE)).isoformat()))
            refs.append(dict(quarter=quarter, file=p.relative_to(root).as_posix(), published_date=public,
                             activated=start, rows=len(assets), projection_sha256=storage.digest(digest_rows)))
    return result, refs


def calendars(root):
    base = safe_child(root, "training-input", "calendar")
    sessions = {}
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for p in sorted(base.glob(str(year) + "-*.csv")):
            m = data.PARTITION_NAME.fullmatch(p.stem)
            if not m or any(s[:4] != str(year) for s in m.groups()):
                raise ValueError("Unbounded calendar: " + p.name)
            with safe_child(base, p.name).open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    session, clock = row["session"], data._stamp(row["decision_at"])
                    if session in sessions or session[:4] != str(year) or clock[:10] != session:
                        raise ValueError("Invalid calendar version")
                    sessions[session] = clock
    return sorted(sessions.items())


def project(root):
    hierarchy = storage.read(safe_child(root, "t2-sector-hierarchy-v1.json"))
    official = set(hierarchy["sectors"])
    reports = fund_reports(root, official)
    rosters_by_date, roster_refs = rosters(root)
    sessions = calendars(root)
    current, live, parts, coverage = {}, {}, defaultdict(list), {}
    i = 0
    for day, clock in sessions:
        yr = day[:4]
        if clock < max(data._stamp(hierarchy["published_at"]), data._stamp(hierarchy["effective_at"])):
            continue
        stats = coverage.setdefault(yr, dict(counts=Counter(), sectors=Counter(), fund_count_by_session=Counter()))
        counts = stats["counts"]
        counts["sessions"] += 1
        while i < len(reports) and reports[i]["known"] <= clock:
            event = reports[i]
            old = current.get(event["fund"])
            if old is None or event["as_of"] > old["as_of"] or (event["as_of"] == old["as_of"] and event["known"] > old["known"]):
                current[event["fund"]] = event
            elif event["as_of"] == old["as_of"] and event["known"] == old["known"] and event["ids"] != old["ids"]:
                raise ValueError("Conflicting simultaneous fund filings: " + event["accession"])
            i += 1
        eligible = [s for s in rosters_by_date if s["known"] <= clock and s["start"] <= day]
        pool = eligible[-1] if eligible and eligible[-1]["expires"] >= day else None
        fresh = [r for r in current.values() if r["expires"] >= day]
        sectors = defaultdict(list)
        for report in fresh:
            for key in report["ids"]:
                sectors[key].append(report)
        stats["fund_count_by_session"][str(len(fresh))] += 1
        proposed = {}
        if pool:
            for key, (rank, stable, end) in pool["assets"].items():
                if day > end:
                    continue
                counts["pool_asset_sessions"] += 1
                matches = sectors[key]
                if not stable:
                    counts["unverified_entry_identity"] += 1
                elif not matches:
                    counts["no_observed_match"] += 1
                elif len(matches) > 1:
                    counts["conflicting_funds"] += 1
                else:
                    r = matches[0]
                    counts["matched_asset_sessions"] += 1
                    stats["sectors"][r["fund"]] += 1
                    # Only ex ante limits are put in the original version. A later
                    # public source change creates a timestamped superseding version.
                    cap = min(r["expires"], pool["expires"], yr + "-12-31")
                    proposed[key] = (r["fund"], rank, pool["quarter"], r["accession"], cap)
        for key in sorted(live.keys() | proposed.keys()):
            previous = live.get(key)
            nxt = proposed.get(key)
            if previous and previous[0] == nxt:
                continue
            if previous:
                prior, original = live.pop(key)
                if day <= original["valid_to"]:
                    revised_end = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
                    if revised_end < original["valid_from"]:
                        raise ValueError("Attempted retroactive removal")
                    parts[original["valid_from"][:4]].append({**original, "published_at": clock, "valid_to": revised_end})
                    counts["public_revisions"] += 1
                if nxt is None:
                    counts["exits"] += 1
            if nxt:
                fund, rank, q, acc, cap = nxt
                row = dict(asset=key, membership_id=key + "|" + day, valid_from=day, valid_to=cap,
                           published_at=clock, rank=rank, sector=hierarchy["sectors"][fund].get("fund_sector", fund),
                           benchmark=fund, trade_eligible=False, currency="USD",
                           source=f"reported_ETF_holding_proxy|13F:{q}|NPORT:{acc}",
                           native_quarter="", native_release_at="")
                parts[yr].append(row)
                live[key] = (nxt, row)
                counts["entries" if not previous else "updates"] += 1
    report_refs = [{**{k: r[k] for k in ("accession", "fund", "as_of", "known", "source", "unresolved")},
                    "valid_cusips": len(r["ids"]), "cusip_digest": storage.digest(sorted(r["ids"]))} for r in reports]
    return parts, dict(schema=1, cutoff_exclusive=data.HARD_STOP, proxy="latest_public_sector_ETF_holdings",
                       max_age_days_from_fund_report=MAX_REPORT_AGE, max_age_days_from_13f_publication=MAX_ROSTER_AGE,
                       coverage=coverage, fund_reports=report_refs, roster_sources=roster_refs,
                       source_db="T3/sector-etf-holdings.sqlite3", code_sha256=storage.file_hash(Path(__file__)))


def build():
    root = LAYOUT.data
    parts, receipt = project(root)
    target = safe_child(root, "T2")
    base = safe_child(target, "training-input", "universe")
    base.mkdir(parents=True, exist_ok=True)
    manifest = safe_child(target, data.MANIFEST)
    receipt_path = safe_child(target, "universe-proxy-v1.json")
    previous = storage.read(receipt_path) if receipt_path.exists() else {}
    owned = {p["path"]: p["sha256"] for p in previous.get("partitions", [])}
    outputs = []
    for year, rows in sorted(parts.items()):
        name = f"{year}-01-01_{year}-12-31_{year}-12-31.parquet"
        path = safe_child(base, name)
        if any(r["valid_from"][:4] != year or r["valid_to"][:4] != year or r["published_at"][:4] != year for r in rows):
            raise ValueError("Cross-year partition")
        table = pa.Table.from_pylist(rows).select(data.COLUMNS["universe"])
        with tempfile.NamedTemporaryFile(dir=base, prefix=".partial-", delete=False) as f:
            stage = Path(f.name)
        try:
            pq.write_table(table, stage, compression="zstd")
            digest = storage.file_hash(stage)
            existing = storage.file_hash(path) if path.exists() else None
            if existing != digest:
                if existing is not None and owned.get(path.relative_to(target).as_posix()) != existing:
                    raise ValueError("Refusing to replace an unowned or changed data partition: " + name)
                if manifest.exists():
                    raise ValueError("A published T2 delivery is frozen; a new source release is required")
                os.replace(stage, path)
            outputs.append(dict(path=path.relative_to(target).as_posix(), sha256=digest, rows=table.num_rows))
        finally:
            stage.unlink(missing_ok=True)
    if set(owned) - {p["path"] for p in outputs}:
        raise ValueError("A previously admitted source year disappeared")
    receipt["partitions"] = outputs
    if not receipt_path.exists() or storage.read(receipt_path) != receipt:
        if manifest.exists():
            raise ValueError("Cannot revise evidence of a frozen T2 delivery")
        storage.atomic_write(receipt_path, receipt)
    print("filings", len(receipt["fund_reports"]), "partitions", len(outputs), "versions", sum(x["rows"] for x in outputs))
    print("asset_sessions", sum(s["counts"]["matched_asset_sessions"] for s in receipt["coverage"].values()))


if __name__ == "__main__":
    build()
