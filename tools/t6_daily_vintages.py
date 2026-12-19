"""Collect date-bounded Dolt OHLCV revisions for the T6 dual-frequency data delivery."""
import concurrent.futures
import csv
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq

from tickmark import storage
from tickmark.layout import safe_child
from tickmark.pipeline import LAYOUT

BASE = safe_child(LAYOUT.data)
OUT = safe_child(BASE, "T6", "daily-vintage-v1")
START = "2025-03-03"
STOP = "2025-12-31"
ETFS = "XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY".split()


def _verified_stocks():
    idx = storage.read(safe_child(BASE, "T6", "minute-source-index-v1.json"))
    assets = {Path(r["path"]).stem for r in idx["local_candidates"]}
    pairs = set()
    for quarter in ("2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3"):
        file = pq.ParquetFile(safe_child(BASE, "美股日线", "2025", quarter + ".parquet"))
        pos = file.schema.names.index("date")
        for i in range(file.num_row_groups):
            s = file.metadata.row_group(i).column(pos).statistics
            if not s or not s.has_min_max or min(str(s.min)[:4],str(s.max)[:4])!="2025" or max(str(s.min)[:4],str(s.max)[:4])!="2025":
                raise ValueError("Unproven physical development dates")
        for batch in file.iter_batches(columns=["cusip","traded_ticker","traded_cusip"]):
            for r in batch.to_pylist():
                ticker = r["traded_ticker"]
                if r["cusip"] in assets and r["cusip"] == r["traded_cusip"] and re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,11}", ticker):
                    pairs.add((r["cusip"], ticker))
    return sorted(pairs)


def _rows(sql):
    url = "https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master?" + urllib.parse.urlencode({"q":sql})
    req=urllib.request.Request(url,headers={"User-Agent":"Tou Tickmark Quant historical research","Accept":"application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req,timeout=35) as response:
                payload=json.load(response)
            if str(payload.get("query_execution_status")).lower()!="success":
                raise ValueError(str(payload.get("query_execution_message","Dolt query failed"))[:300])
            return payload["rows"]
        except (OSError, TimeoutError):
            if attempt==3: raise
            time.sleep(1+attempt)


def _inputs():
    path = safe_child(BASE,"training-input","calendar","2025-01-02_2025-12-31_2025-12-31.csv")
    with path.open(encoding="utf-8-sig",newline="") as stream:
        days=[r["session"] for r in csv.DictReader(stream) if r["session"]>=START]
    assert max(days)==STOP
    index=storage.read(safe_child(BASE,"T6","dolt-daily-vintages.json"))
    revisions=sorted((t,h) for t,h in index["rows"] if START<=t[:10]<=STOP and re.fullmatch(r"[0-9a-v]{32}",h))
    # Select one publisher version per week; reserve the previous five sessions for revisions.
    weeks={}
    for d in days:
        y,w,_=date.fromisoformat(d).isocalendar()
        weeks.setdefault((y,w),[]).append(d)
    jobs=[]
    for group in weeks.values():
        end=group[-1]
        nextdate=(date.fromisoformat(end)+timedelta(days=1)).isoformat()
        candidates=[(t,h) for t,h in revisions if t[:10]>=nextdate]
        if candidates:
            t,h=candidates[0]
        else:
            t,h=revisions[-1]
        # Worst-case timezone for a publisher date with unspecified zone is UTC-12.
        known=(datetime.fromisoformat(t).replace(tzinfo=timezone.utc)+timedelta(hours=12)).isoformat()
        if known[:10]>= "2026-01-01":
            suitable=[(ts,hh) for ts,hh in revisions if (datetime.fromisoformat(ts)+timedelta(hours=12)).date().year==2025]
            t,h=suitable[-1]
            known=(datetime.fromisoformat(t).replace(tzinfo=timezone.utc)+timedelta(hours=12)).isoformat()
        wanted=days[max(0,days.index(group[0])-5):days.index(end)+1]
        # Exclude sessions that might not yet have closed at a publisher timestamp.
        wanted=[d for d in wanted if d < t[:10]]
        if wanted: jobs.append((h,known,t,wanted))
    return jobs


def collect(expanded=False):
    pairs = _verified_stocks()
    if expanded:
        # Derive the same requested identifiers from the local verified stock index.
        required = ('AAPL', 'MSFT', 'NVDA')
        matches = {(asset, ticker) for asset, ticker in pairs if ticker in required}
        pairs = sorted(matches, key=lambda pair: required.index(pair[1]))
        if storage.digest(pairs) != '331c000b598e88b4b9dfcdaf59a09b1dbe24b69c0477cfdb23834aa4fcac9d92':
            raise ValueError("Verified T6 large-cap identities missing or inconsistent")
    OUT.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(safe_child(OUT,"source-staging.sqlite3"), timeout=90)
    db.executescript("""CREATE TABLE IF NOT EXISTS quotes(revision TEXT,known_at TEXT,session TEXT,symbol TEXT,
    open REAL,high REAL,low REAL,close REAL,volume INTEGER,PRIMARY KEY(revision,session,symbol)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY,proof TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS identity(asset TEXT,symbol TEXT,PRIMARY KEY(asset,symbol)) WITHOUT ROWID;""")
    db.executemany("insert or ignore into identity values(?,?)",pairs)
    db.commit()
    symbols=sorted({t for _,t in pairs}.union([] if expanded else ETFS))
    symbols += ["HEI-A","HEI/A"] if "HEI.A" in symbols else []
    quoted=",".join("'"+s+"'" for s in symbols)
    jobs=_inputs()
    lookup={}
    for rev,known,t,days in jobs:
        key=storage.digest([rev,days,symbols])
        if not db.execute("select 1 from batches where id=?",(key,)).fetchone():
            lookup[key]=(rev,known,t,days)
    def get(item):
        key,(rev,known,t,days)=item
        ds=",".join("'"+x+"'" for x in days)
        sql=f"SELECT date,act_symbol,open,high,low,close,volume FROM ohlcv AS OF '{rev}' WHERE date IN ({ds}) AND act_symbol IN ({quoted})"
        values=[]
        for row in _rows(sql):
            d,s=row["date"],row["act_symbol"]
            if d not in days or s not in symbols or not d<=STOP or known[:10]>= "2026-01-01":
                raise ValueError("Dolt response crosses the request boundary")
            if any(row[x] is None for x in ("open","high","low","close","volume")): continue
            values.append((rev,known,d,s,*[float(row[x]) for x in ("open","high","low","close")],int(row["volume"])))
        proof=json.dumps({"publisher_timestamp":t,"requested_sessions":days,"symbols":symbols,"row_count":len(values)},separators=(",",":"))
        return key,values,proof
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs=[pool.submit(get,j) for j in lookup.items()]
        for n,future in enumerate(concurrent.futures.as_completed(futs),1):
            key,values,proof=future.result()
            with db:
                db.executemany("insert or ignore into quotes values(?,?,?,?,?,?,?,?,?)",values)
                db.execute("insert or ignore into batches values(?,?)",(key,proof))
            if n==1 or n%10==0: print("weekly revisions",n,"of",len(futs),"rows",db.execute("select count(*) from quotes").fetchone()[0],flush=True)
    print("collected",db.execute("select count(distinct revision),count(*),count(distinct symbol),count(distinct session) from quotes").fetchone(),flush=True)
    db.close()


if __name__=="__main__":
    import sys
    collect(expanded="--large-cap" in sys.argv[1:])