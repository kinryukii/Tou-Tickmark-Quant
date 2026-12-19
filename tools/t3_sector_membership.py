"""Map admitted 13F rosters to the last public, complete portfolio filing of each sector ETF."""
import argparse
import csv
import json
import os
import re
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo

from tickmark import data, storage
from tickmark.layout import Layout, safe_child

NY = ZoneInfo("America/New_York")
PAIRS = {"XLB": "VAW", "XLC": "VOX", "XLE": "VDE", "XLF": "VFH", "XLI": "VIS",
         "XLK": "VGT", "XLP": "VDC", "XLRE": "VNQ", "XLU": "VPU", "XLV": "VHT", "XLY": "VCR"}
SECTOR = {etf: spdr for spdr, vanguard in PAIRS.items() for etf in (spdr, vanguard)}
SOURCE = "sector-etf-holdings.sqlite3"
OUTPUT = "sector-membership.sqlite3"


def utc(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("A public timestamp needs an offset")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def local_time(day, hour=0, minute=0):
    return utc(datetime.combine(date.fromisoformat(day), time(hour,minute), NY).isoformat())


def cusip_ok(value):
    if not re.fullmatch(r"[A-Z0-9*@#]{8}[0-9]", value):
        return False
    symbols = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ*@#"
    total = 0
    for i, c in enumerate(value[:8]):
        n = symbols.index(c) * (1 + i % 2)
        total += n // 10 + n % 10
    return (total + int(value[-1])) % 10 == 0


def quarter(day):
    d = date.fromisoformat(day[:10])
    return f"{d.year}Q{(d.month-1)//3+1}"


def prefix_rows(path, tail_fields=(), *, end_quarter="2025Q3"):
    """These metadata indexes are append-ordered. Inspect the key before reading the rest of a row."""
    with path.open("rb", buffering=0) as stream:
        header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        previous = ""
        while key := stream.read(6).decode("ascii"):
            if not re.fullmatch(r"[0-9]{4}Q[1-4]", key) or key <= previous:
                raise ValueError("Unordered or invalid quarterly metadata key")
            if key > end_quarter:
                break
            # 2025Q3's native roster carries a 2026 validity endpoint and later identity fields.
            if key > "2025Q2":
                if key == "2025Q3" and tail_fields:
                    # Read only selected scalar controls; never deserialize the mixed-period fields.
                    selected = {"quarter":key}
                    if stream.read(1) != b",":
                        raise ValueError("Malformed quarter index")
                    for field in header[1:]:
                        keep = field in tail_fields
                        value = bytearray()
                        while (char := stream.read(1)) not in (b",",b"\n",b"\r",b""):
                            if keep:
                                value.extend(char)
                        if keep:
                            selected[field] = value.decode("ascii")
                        if set(tail_fields) <= selected.keys():
                            break
                        if char != b",":
                            raise ValueError("Missing selected 13F control field")
                    yield key, selected
                break
            previous = key
            values = next(csv.reader([key + stream.readline().decode("utf-8")], strict=True))
            yield key, dict(zip(header, values, strict=True))


def projected_roster_rows(root, meta, cutoff):
    """Use only the first effective session's rank, filing CUSIP and votes from a bounded archive."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    q, day = meta["quarter"], meta["first_session"]
    path = safe_child(root, "美股日线", day[:4], q + ".parquet")
    parquet = pq.ParquetFile(path)
    bounds = []
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        for field in ("date","quarter"):
            stats = group.column(parquet.schema.names.index(field)).statistics
            if not stats or not stats.has_min_max or stats.num_values != group.num_rows:
                raise ValueError("Cannot prove the native 13F projection's physical bounds")
            if field == "quarter" and not stats.min == stats.max == q:
                raise ValueError("Mixed 13F quarters in projection")
            if field == "date":
                lo, hi = str(stats.min)[:10], str(stats.max)[:10]
                if not day <= lo <= hi < cutoff:
                    raise ValueError("Mixed observation boundary in 13F projection")
                bounds.append((lo,hi))
    if not bounds or min(lo for lo,_ in bounds) != day or max(hi for _,hi in bounds) != "2025-12-31":
        raise ValueError("Incomplete physically certified projection window")
    key = pa.scalar(day).cast(parquet.schema_arrow.field("date").type)
    selected = ds.dataset(path,format="parquet").to_table(columns=["rank","cusip","votes"],
                                                         filter=ds.field("date")==key)
    return selected.to_pylist(), path, bounds


def roster_votes(rows, meta):
    """Validate complete rank/ballot controls before linking published CUSIP votes."""
    n = int(meta["stocks"])
    assets, votes = {}, {}
    for row in rows:
        asset = row["cusip"].strip().upper()
        rank, ballots = int(row["rank"]), int(row["votes"])
        if not cusip_ok(asset) or asset in assets or rank in votes or not 1 <= ballots <= 19:
            raise ValueError("Ambiguous 13F candidate, rank or vote count")
        assets[asset], votes[rank] = rank, ballots
    if sorted(votes) != list(range(1, n + 1)) or any(votes[r] < votes[r + 1] for r in range(1, n)):
        raise ValueError("Published roster is incomplete or inconsistent with vote ranking")
    checks = ((100, "votes_rank_100"), (150, "votes_rank_150"),
              (200, "votes_rank_200"), (n, "marginal_votes"))
    if any(votes[rank] != int(meta[name]) for rank, name in checks):
        raise ValueError("Published votes disagree with independent 13F index")
    return assets, votes


def projected_roster(root, meta, release, cutoff):
    q, day = meta["quarter"], meta["first_session"]
    rows, path, bounds = projected_roster_rows(root, meta, cutoff)
    assets, _ = roster_votes(rows, meta)
    published = utc(release["conservative_available_from_et"])
    start = local_time(day,9,30)
    if release["public_date"] != meta["public_date"] or published > start:
        raise ValueError("Projected roster predates its proven release")
    projection_hash = storage.digest({"source":str(path.relative_to(root)),"row_groups":bounds,
                                      "partition_sha256":storage.file_hash(path),"meta":meta,"release":release})
    return q,start,utc(cutoff+"T00:00:00Z"),published,assets,projection_hash


def load_rosters(root, cutoff):
    base = safe_child(root, "13F名单")
    end_projection = cutoff == data.HARD_STOP
    clock_fields = ("public_date","conservative_available_from_et") if end_projection else ()
    releases = dict(prefix_rows(safe_child(base, "逐季公开时点与换仓边界.csv"), clock_fields))
    rosters, excluded = [], {"2025Q3": "native validity and identity fields cross 2026",
                             "before_2013Q2": "separate early holdings product lacks this native validity contract"}
    fields = ("public_date","first_session","stocks","votes_rank_100","votes_rank_150",
              "votes_rank_200","marginal_votes") if end_projection else ()
    for q, meta in prefix_rows(safe_child(base, "季度索引.csv"),fields):
        if q == "2025Q3":
            rosters.append(projected_roster(root,meta,releases[q],cutoff))
            del excluded[q]
            continue
        if max(meta["last_session"], meta["public_date"]) >= cutoff:
            excluded[q] = "physical roster crosses requested cutoff"
            continue
        if not (q >= "2013Q2" and meta["public_date"] <= meta["first_session"] <= meta["last_session"]):
            raise ValueError("Inconsistent quarterly validity metadata")
        if q in releases:
            release = releases[q]
        else:
            receipt = safe_child(base, "历史申报依据", q, "名册核验回执.json")
            if not receipt.is_file():
                excluded[q] = "no contemporaneous roster release receipt"
                continue
            release = storage.read(receipt)
            if release.get("status") != "verified" or any(
                    str(release[k]) != meta[k] for k in ("quarter","public_date","first_session","last_session")):
                raise ValueError("Quarter verification receipt conflicts with index: " + q)
        published = utc(release["conservative_available_from_et"])
        start = local_time(meta["first_session"], 9, 30)
        if published > start:
            excluded[q] = "regular-session entry predates proven release"
            continue
        end = local_time((date.fromisoformat(meta["last_session"]) + timedelta(days=1)).isoformat())
        path = safe_child(base, meta["public_date"][:4], q + ".csv")
        assets = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                if (r["quarter"] != q or r["public_date"] != meta["public_date"] or
                        r["start"] != meta["first_session"] or r["end"] != meta["last_session"]):
                    raise ValueError("Native candidate dates disagree with attested partition: " + q)
                a, rank = r["cusip"].strip().upper(), int(r["rank"])
                if not a or a in assets or rank <= 0:
                    raise ValueError("Duplicate or unidentified 13F candidate")
                assets[a] = rank
        if len(assets) != int(meta["stocks"]) or len(set(assets.values())) != len(assets):
            raise ValueError("Incomplete 13F candidate roster: " + q)
        rosters.append((q,start,end,published,assets,storage.file_hash(path)))
    return rosters, excluded


def portfolio(root, cutoff):
    """Take a consistent SQL snapshot. Only bounded filings may join to otherwise undated members."""
    path = safe_child(root, "T3", SOURCE)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        filings = [dict(r) for r in db.execute("""SELECT * FROM fund_filings
                   WHERE report_date<? AND filed_date<? AND substr(published_at,1,10)<?
                   ORDER BY published_at,accession""", (cutoff,)*3) if r["ticker"] in SECTOR]
        complete = {r[0] for r in db.execute("SELECT quarter FROM quarter_status "
                    "WHERE status='complete' AND quarter<=?", (quarter((date.fromisoformat(cutoff)
                    - timedelta(days=1)).isoformat()),))}
        for f in filings:
            accession = f["accession"]
            f["published_at"] = utc(f["published_at"])
            if not (f["report_date"] <= f["filed_date"] < cutoff and
                    f["report_date"] <= f["published_at"][:10] < cutoff and f["publication_basis"]):
                raise ValueError("Invalid official fund release")
            members = {r[0] for r in db.execute("SELECT cusip FROM fund_members WHERE accession=?", (accession,))}
            refs = list(db.execute("SELECT relative_path,sha256 FROM external_member_sources WHERE accession=?",
                                   (accession,)))
            f["external_evidence"] = [(r[0],r[1]) for r in refs]
            for ref in refs:
                expected = f"T2补充/{f['ticker']}_EDGAR_{quarter(f['report_date'])}_持仓标识.csv"
                if (ref[0].replace("\\","/") != expected or f["ticker"] not in PAIRS
                        or f["filed_date"] < f["report_date"] or f["published_at"][:10] >= cutoff):
                    raise ValueError("Undeclared or unbounded external membership source")
                original = safe_child(root, expected)
                if storage.file_hash(original) != ref[1]:
                    raise ValueError("External membership source changed")
                with original.open(encoding="utf-8-sig", newline="") as stream:
                    for r in csv.DictReader(stream):
                        if (r["fund"] != f["ticker"] or r["as_of"] != f["report_date"]
                                or utc(r["available_from"]) != f["published_at"]):
                            raise ValueError("Historical external holding does not match the bound filing")
                        if cusip_ok(r["cusip"]):
                            members.add(r["cusip"])
            if not all(map(cusip_ok, members)) or len(members) != f["member_count"]:
                raise ValueError("Incomplete verified fund snapshot: " + accession)
            f["members"] = members
    return filings, complete


def latest(active, filing):
    """Reject stale periods; equally timed incompatible replacements remain visibly ambiguous."""
    ticker = filing["ticker"]
    versions = active.get(ticker, [])
    key = (filing["report_date"],filing["published_at"])
    old = (versions[0]["report_date"],versions[0]["published_at"]) if versions else None
    if old is None or key > old:
        active[ticker] = [filing]
    elif key == old:
        versions.append(filing)


def coverage(active, completed, clock):
    ticker_members = defaultdict(set)
    missing, ambiguous, unresolved, gaps = [], [], [], []
    accessions = {}
    current = quarter(datetime.fromisoformat(clock).astimezone(NY).date().isoformat())
    for ticker, versions in sorted(active.items()):
        f = versions[0]
        accessions[ticker] = sorted(r["accession"] for r in versions)
        if any(r["members"] != f["members"] or r["series_id"] != f["series_id"] for r in versions):
            ambiguous.append(ticker)
            continue
        if any(r["unresolved_equity_count"] for r in versions):
            unresolved.append(ticker)
        # A public older filing stays identified even if acquisition skipped intervening SEC quarters.
        a, b = f["source_quarter"], current
        if any(f"{year}Q{part}" not in completed for year in range(int(a[:4]),int(b[:4])+1)
               for part in range(1,5) if a <= f"{year}Q{part}" <= b):
            gaps.append(ticker)
        for asset in f["members"]:
            ticker_members[asset].add(ticker)
    for spdr, alternative in PAIRS.items():
        if not any(t in active and t not in ambiguous for t in (spdr,alternative)):
            missing.append(spdr)
    return ticker_members, (accessions,sorted(missing),ambiguous,unresolved,gaps)


def classify(asset, members):
    if not cusip_ok(asset):
        return "invalid_13f_cusip", "", ""
    hits = sorted(members.get(asset, ()))
    sectors = {SECTOR[t] for t in hits}
    if not hits:
        return "unclassified", "", ""
    if len(sectors) > 1:
        return "cross_sector_conflict", "", ",".join(hits)
    primary = next(iter(sectors))
    return "single_sector", primary if primary in hits else hits[0], ",".join(hits)


def write_mapping(db, rosters, filings, complete):
    db.executescript("""
        CREATE TABLE rosters(quarter TEXT PRIMARY KEY,start_utc,end_utc,known_utc,eligible_rows,source_sha256);
        CREATE TABLE candidate_intervals(quarter,cusip,rank,start_utc,end_utc,status,benchmark,matched_funds,
            PRIMARY KEY(quarter,cusip,start_utc)) WITHOUT ROWID;
        CREATE INDEX candidate_clock ON candidate_intervals(cusip,start_utc,end_utc);
        CREATE TABLE fund_coverage(start_utc PRIMARY KEY,end_utc,active_accessions,missing_sectors,
            ambiguous_funds,unresolved_funds,unverified_archive_funds) WITHOUT ROWID;
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
    """)
    events = defaultdict(list)
    for filing in filings:
        events[filing["published_at"]].append(filing)
    if not rosters:
        raise ValueError("No physically admitted 13F rosters")
    first, last = rosters[0][1], max(r[2] for r in rosters)
    for year in range(int(first[:4]), int(last[:4])+1):
        for month in (1,4,7,10):
            t = local_time(f"{year}-{month:02}-01")
            if first <= t <= last:
                events[t]
    for q, start, end, published, assets, sha in rosters:
        db.execute("INSERT INTO rosters VALUES(?,?,?,?,?,?)", (q,start,end,published,len(assets),sha))
        events[start]
        events[end]
    timeline = sorted(set(t for t in events if t <= last) | {first,last})
    active = {}
    current = {}
    rosters_at = {start:(q,assets) for q,start,end,pub,assets,sha in rosters}
    ends = {q:end for q,start,end,pub,assets,sha in rosters}
    covered, old_coverage = None, None
    q, assets = None, {}
    def flush(entry, until):
        old_q, a, rank, since, state = entry
        db.execute("INSERT INTO candidate_intervals VALUES(?,?,?,?,?,?,?,?)",
                   (old_q,a,rank,since,until,*state))
    for t in timeline:
        for filing in events[t]:
            latest(active, filing)
        if t < first:
            continue
        if q and t >= ends[q]:
            q, assets = None, {}
        if t in rosters_at:
            q, assets = rosters_at[t]
        by_asset, cert = coverage(active, complete, t)
        if cert != old_coverage or t == last:
            if old_coverage is not None:
                db.execute("INSERT INTO fund_coverage VALUES(?,?,?,?,?,?,?)", (covered,t,*(
                    json.dumps(v,sort_keys=True,separators=(",",":")) for v in old_coverage)))
            covered, old_coverage = t, cert
        for a in current.keys() - assets.keys():
            flush(current.pop(a),t)
        for a, rank in assets.items():
            state = classify(a, by_asset)
            prior = current.get(a)
            if prior is None or prior[0] != q or prior[-1] != state:
                if prior:
                    flush(prior,t)
                current[a] = q,a,rank,t,state
    if current:
        raise ValueError("Unclosed roster interval")
    rows = db.execute("""SELECT count(*),sum(matched),sum(conflict),sum(invalid) FROM
        (SELECT quarter,cusip,max(status='single_sector') AS matched,
        max(status='cross_sector_conflict') AS conflict,max(status='invalid_13f_cusip') AS invalid
        FROM candidate_intervals GROUP BY quarter,cusip)""").fetchone()
    supported = db.execute("""SELECT count(*) FROM (SELECT DISTINCT c.quarter,c.cusip
            FROM candidate_intervals c JOIN fund_coverage f ON c.start_utc<f.end_utc AND f.start_utc<c.end_utc
            WHERE c.status='single_sector' AND f.missing_sectors='[]' AND f.ambiguous_funds='[]'
            AND f.unverified_archive_funds='[]')""").fetchone()[0]
    return dict(quarters=len(rosters),roster_security_quarters=rows[0],ever_single_sector=rows[1],
                ever_single_with_all_sector_archives=supported,never_single_sector=rows[0]-rows[1],
                ever_conflict=rows[2],invalid_cusip_security_quarters=rows[3],
                candidate_intervals=db.execute("SELECT count(*) FROM candidate_intervals").fetchone()[0],
                coverage_intervals=db.execute("SELECT count(*) FROM fund_coverage").fetchone()[0],
                first_utc=first,end_utc_exclusive=last,holdings_filings=len(filings),
                sector_funds=sorted({r["ticker"] for r in filings}),archive_quarters=sorted(complete))


def asof(db, instant):
    clock = utc(instant)
    if clock[:10] >= data.HARD_STOP:
        raise ValueError("Development mapping cannot query the protected window")
    return db.execute("""SELECT c.*,f.active_accessions,f.missing_sectors,f.ambiguous_funds,
        f.unresolved_funds,f.unverified_archive_funds FROM candidate_intervals c JOIN fund_coverage f
        ON f.start_utc<=? AND ?<f.end_utc WHERE c.start_utc<=? AND ?<c.end_utc ORDER BY c.rank""",
        (clock,)*4)


def build(root, *, publish=False, cutoff=data.HARD_STOP):
    root = safe_child(root)
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Protected data cutoff exceeded")
    rosters, excluded = load_rosters(root,cutoff)
    filings, complete = portfolio(root,cutoff)
    identity = storage.digest({"implementation":storage.file_hash(__file__),"cutoff":cutoff,
        "rosters":[[q,s,e,p,h] for q,s,e,p,rows,h in rosters],"archives":sorted(complete),
        "holdings":[{**f,"members":sorted(f["members"])} for f in filings]})
    destination = safe_child(root,"T3",OUTPUT)
    if publish and destination.is_file():
        with closing(sqlite3.connect(destination.as_uri()+"?mode=ro",uri=True)) as previous:
            metadata = dict(previous.execute("SELECT key,value FROM metadata"))
            if metadata.get("producer") != "t3_sector_membership":
                raise ValueError("Destination belongs to a different producer")
            if metadata["id"] == identity:
                return json.loads(metadata["summary"])
    temp = None
    if publish:
        fd,temp = tempfile.mkstemp(prefix=".sector-membership-",suffix=".sqlite3",dir=destination.parent)
        os.close(fd)
    try:
        with closing(sqlite3.connect(temp or ":memory:")) as db:
            summary = write_mapping(db,rosters,filings,complete)
            summary.update(source_id=identity,excluded_rosters=excluded)
            if any(r[0] == "2025Q3" for r in rosters):
                summary["2025Q3_roster_basis"] = ("美股日线/2025/2025Q3.parquet: first declared effective "
                    "session, rank/cusip/votes only, complete ranks and vote checkpoints verified against "
                    "13F名单/季度索引.csv; reception time from 13F名单/逐季公开时点与换仓边界.csv")
            db.executemany("INSERT INTO metadata VALUES(?,?)",[
                ("producer","t3_sector_membership"),("id",identity),("summary",json.dumps(summary)),
                ("holding_source","T3/"+SOURCE),("external_sources",json.dumps({f["accession"]:f["external_evidence"]
                  for f in filings if f["external_evidence"]},ensure_ascii=False))])
            db.commit()
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Sector membership integrity check failed")
        if temp:
            os.replace(temp,destination)
        return summary
    finally:
        if temp:
            Path(temp).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="publish the derived SQLite mapping in DATA/T3")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    layout = Layout.from_config(source,storage.read(source/"config"/"project.json"))
    print(json.dumps(build(layout.data, publish=args.publish),ensure_ascii=False))

