"""Freeze the pre-registered T4 archived-Finnhub replay using local development inputs."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tickmark import pipeline, storage
from tickmark.layout import safe_child
from tickmark.t4_data import _calendar_digest
from tickmark.minutes import FIELDS

SOURCE = "finnhub_archive"
NATIVE = "美股分钟线"
NORMALIZED = "T4/normalized-minutes"
FIRST_Q, LAST_Q = "2019Q4", "2025Q2"
CUTOFF = "2026-01-01"
ET = ZoneInfo("America/New_York")


def bounds(parent, regex):
    return sorted(p for p in parent.glob("*.parquet") if re.fullmatch(regex, p.stem))


def add_file(parts, root, role, path, first, last):
    parts.append(dict(role=role, path=path.relative_to(root).as_posix(), first=first, last=last,
                      last_knowledge_date=last, sha256=storage.file_hash(path)))


def calendar(root):
    sessions, parts = {}, []
    for year in range(2019, 2026):
        for path in sorted(safe_child(root, "training-input", "calendar").glob(f"{year}-*.csv")):
            match=re.fullmatch(r"(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)",path.stem)
            if not match or match[2] >= CUTOFF or match[3] >= CUTOFF:
                raise ValueError("Unbounded exchange calendar")
            with path.open(encoding="utf-8-sig",newline="") as stream:
                for row in csv.DictReader(stream):
                    d=row["session"]
                    if not match[1]<=d<=match[2] or d in sessions: raise ValueError("Calendar date bounds")
                    sessions[d]=row
            add_file(parts,root,"calendar",path,match[1],match[2])
    return sessions, parts


def rosters(root, sessions, parts):
    result, refs, seen = [], [], set()
    days=sorted(sessions)
    for year in range(2020,2026):
        for path in sorted(safe_child(root,"13F名单",str(year)).glob("*.csv")):
            q=path.stem
            if not re.fullmatch(r"20\d\dQ[1-4]",q) or not FIRST_Q <= q <= LAST_Q:
                continue
            # The bounded publication-year roll files through 2025Q2 are shared with the
            # development data inventory. The 2025Q3 file extends past the cutoff.
            ref=path.relative_to(root).as_posix()
            with path.open(encoding="utf-8-sig",newline="") as stream:
                for row in csv.DictReader(stream):
                    a=row["cusip"].upper().strip()
                    if int(row["rank"])>200:continue
                    if (row["quarter"]!=q or (q,a) in seen or not re.fullmatch(r"[A-Z0-9]{9}",a)
                            or not row["public_date"] < CUTOFF or not row["start"]<=row["end"]<CUTOFF):
                        raise ValueError("Invalid bounded 13F identity or validity: "+q)
                    seen.add((q,a))
                    pub=row["public_date"]
                    start=max(row["start"],next(d for d in days if d > pub))
                    if start>row["end"]: continue
                    # Calendar-date-only publication is usable starting the following session.
                    known=datetime.fromisoformat(pub+"T23:59:59").replace(tzinfo=ET).astimezone(timezone.utc).isoformat()
                    result.append(dict(asset=a,native_quarter=q,membership_id=q+"|"+a,
                                valid_from=start,valid_to=row["end"],published_at=known,currency="USD",
                                trade_eligible=int(row["rank"])<=150,source=ref,asset_type=row.get("security_type"),
                                rank=int(row["rank"]),votes=int(row["votes"]),ticker=row.get("ticker") or row.get("ticker_at_quarter_end")))
            refs.append({"path":ref,"sha256":storage.file_hash(path)})
    if not result: raise ValueError("No eligible published 13F members")
    first=min(r["valid_from"] for r in result); last=max(r["valid_to"] for r in result)
    folder=safe_child(root,"T4","training-input","universe");folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{first}_{last}_{last}__{storage.digest(refs)[:16]}.parquet"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=folder,suffix=".partial",delete=False) as f: tmp=Path(f.name)
        try:
            pq.write_table(pa.Table.from_pylist(result),tmp,compression="zstd")
            tmp.rename(path)
        finally: tmp.unlink(missing_ok=True)
    add_file(parts,root,"universe",path,first,last)
    return result, refs


def file_bounds(p, month=None):
    names=p.schema.names
    if "ts" not in names or getattr(p.schema_arrow.field("ts").type,"tz",None)!="UTC":
        raise ValueError("No UTC exchange clock")
    low,high="9999",""
    for group in range(p.num_row_groups):
        g=p.metadata.row_group(group)
        for col in ("ts","session"):
            stat=g.column(names.index(col)).statistics
            if stat is None or not stat.has_min_max or stat.num_values!=g.num_rows:
                raise ValueError("Cannot prove physical group date boundaries")
            lo,hi=str(stat.min)[:10],str(stat.max)[:10]
            if hi>=CUTOFF or lo>hi or (month and (lo[:7]!=month or hi[:7]!=month)):
                raise ValueError("Unbounded minute object")
            low, high = min(low,lo), max(high,hi)
    if not high: raise ValueError("Empty minute object")
    return low,high


def historical(root, bykey):
    from contextlib import ExitStack
    out={}
    lineage=[]
    for q in sorted({q for q,a in bykey if q < "2020Q4"}):
        folder=safe_child(root,"历史扩展",q,"美股分钟线")
        files=bounds(folder,r"(2019|2020|2021)-\d\d")
        if not files: continue
        # Aggregate only dated source objects; existing normalised artifacts remain
        # immutable. Metadata-backed grouping prevents loading the entire archive.
        objects=[]
        for f in files:
            p=pq.ParquetFile(f)
            lo,hi=file_bounds(p,f.stem)
            source_col=p.schema.names.index("source")
            if any((s:=p.metadata.row_group(i).column(source_col).statistics) is None
                   or not s.has_min_max or s.min!=SOURCE or s.max!=SOURCE for i in range(p.num_row_groups)):
                continue
            objects.append((f,storage.file_hash(f),lo,hi))
        if not objects:continue
        lineage.extend({"path":f.relative_to(root).as_posix(),"sha256":h,"first":lo,"last":hi} for f,h,lo,hi in objects)
        target=safe_child(root,NORMALIZED,SOURCE)
        for yr in sorted({f.stem[:4] for f,_,_,_ in objects}):
            selected=[o for o in objects if o[0].stem[:4]==yr]
            dest=target/f"year={yr}"/q;dest.parent.mkdir(parents=True,exist_ok=True)
            stamp=storage.digest({"objects":[(f.name,h) for f,h,_,_ in selected],"top":sorted(a for rq,a in bykey if rq==q)})
            def build(tmp):
                with ExitStack() as stack:
                    writers={}
                    for f,h,_,_ in selected:
                        pf=pq.ParquetFile(f)
                        raw=pf.schema.names
                        ix=raw.index("holding_cusip")
                        names=["holding_cusip" if k=="cusip" else k for k in FIELDS]
                        for i in range(pf.num_row_groups):
                            st=pf.metadata.row_group(i).column(ix).statistics
                            if not st or not st.has_min_max: raise ValueError("Missing asset index")
                            if st.min==st.max and (q,str(st.min)) not in bykey: continue
                            block=pf.read_row_group(i,columns=names+["traded_cusip"],use_threads=False)
                            block=block.filter(pc.equal(block["holding_cusip"],block["traded_cusip"]))
                            block=block.select(names).rename_columns(list(FIELDS))
                            for a in block["cusip"].unique().to_pylist():
                                if (q,a) not in bykey:continue
                                b=block if st.min==st.max else block.filter(pc.equal(block["cusip"],a))
                                # A known security conversion cannot be treated as a fill in
                                # the old security; the shared holding ID is the member key.
                                if a not in writers:
                                    writer=pq.ParquetWriter(tmp/(a+".parquet"),b.schema,compression="zstd")
                                    stack.callback(writer.close);writers[a]=writer
                                writers[a].write_table(b.sort_by("ts"),row_group_size=2048)
                        if storage.file_hash(f)!=h: raise ValueError("Historical source changed during conversion")
                storage.write(tmp/"manifest.json",{"id":stamp})
            storage.publish(dest,build)
            if storage.read(dest/"manifest.json")!={"id":stamp}:
                raise ValueError("Archived historical month set changed; preserve previous T4 publication")
            for f in bounds(dest,r"[A-Z0-9]{9}"):
                out[int(yr),q,f.stem]=(f,NORMALIZED)
    return out,lineage


def source_files(root, bykey):
    files,origins=historical(root,bykey)
    for year in range(2021,2026):
        folder=safe_child(root,NATIVE,SOURCE,f"year={year}")
        for q in sorted({q for q,a in bykey if q>="2020Q4"}):
            for f in sorted((folder/q).glob("*.parquet")):
                a=f.stem
                if (q,a) not in bykey: continue
                key=(year,q,a)
                if key in files: raise ValueError("Duplicate physical security source")
                files[key]=(f,NATIVE)
    return files,origins


def scan_minutes(files, root, bykey, sessions):
    dates=sorted(sessions)
    prior=dict(zip(dates[1:],dates))
    starts={d:pd.Timestamp(v["open_at"]) for d,v in sessions.items()}
    ends={d:pd.Timestamp(v["close_at"]) for d,v in sessions.items()}
    derived,candidates,parts={},set(),[]
    active=set()
    totals=Counter()
    for (year,q,a),(path,route) in sorted(files.items()):
        path=safe_child(root,path.relative_to(root))
        p=pq.ParquetFile(path)
        lo,hi=file_bounds(p)
        if lo[:4]!=str(year) or hi[:4]!=str(year):raise ValueError("Minute year mismatch")
        record=dict(year=year,quarter=q,asset=a,first=lo,last=hi,last_knowledge_date=hi,sha256=storage.file_hash(path))
        if route!=NATIVE:record["minute_root"]=route
        parts.append(record)
        frame=p.read(columns=["ts","session","open","high","low","close","volume"],use_threads=False).to_pandas()
        member=bykey[q,a]
        for day,g in frame.groupby("session",sort=False):
            day=str(day)[:10]
            if day not in starts:continue
            op,cl=starts[day],ends[day]
            x=g[(g.ts>=op)&(g.ts<cl)]
            if x.empty:continue
            if member["valid_from"]<=day<=member["valid_to"] and day in prior:
                active.add((a,day));candidates.add((a,prior[day]))
            duration=int((cl-op).total_seconds()//60)
            if len(x)!=duration: continue
            ticks=x.ts.astype("datetime64[ns, UTC]").astype('int64').to_numpy()
            if ticks[0]!=op.value or not np.all(np.diff(ticks)==60_000_000_000):continue
            o,h,l,c,v=(x[k].to_numpy(dtype=np.float64) for k in ("open","high","low","close","volume"))
            if (not all(np.isfinite(z).all() for z in (o,h,l,c,v)) or (l<=0).any()
                    or (l>np.minimum(o,c)).any() or (h<np.maximum(o,c)).any()
                    or (v<0).any() or (np.floor(v)!=v).any()):continue
            vol=int(v.sum())
            if not vol or v[0]<=0 or v[-1]<=0:continue
            value=(float(o[0]),float(c[-1]),vol,path.relative_to(root).as_posix())
            if (a,day) in derived and derived[a,day][:3]!=value[:3]:raise ValueError("Conflicting full daily bars")
            derived[a,day]=value
        totals["minute_files"]+=1
        if totals["minute_files"]%150==0: print(json.dumps({"scanned_files":len(parts),"active_sessions":len(active),"full_daily":len(derived)}),flush=True)
    return parts,candidates,derived,active


def publish_frozen(path, value):
    """Publish once; concurrent builders may only share identical immutable contents."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        temp = Path(stream.name)
    try:
        storage.write(temp, value)
        try:
            if os.name == "nt":
                temp.rename(path)
            else:
                os.link(temp, path)
        except FileExistsError:
            if temp.read_bytes() != path.read_bytes():
                raise ValueError("A different T4 delivery is already published")
    finally:
        temp.unlink(missing_ok=True)


def build(protocol):
    root=pipeline.LAYOUT.data
    p=pipeline.LAYOUT.path("training","development","t4","protocols",protocol,"protocol.json")
    design=storage.read(p)
    if storage.digest(design)!=protocol or design["target"]!="T4" or design["cutoff_exclusive"]!=CUTOFF:
        raise ValueError("Registered development protocol mismatch")
    side=safe_child(root,"T4")
    manifest_path=safe_child(side,"tickmark-historical-bar-replay-v1.json")
    if manifest_path.exists():
        from tickmark.t4_data import preflight
        existing=storage.read(manifest_path)
        state=preflight(root,CUTOFF,historical_replay=True)
        if not state["ready"] or existing["t4"].get("preregistered_protocol")!=protocol:
            raise ValueError("Existing T4 delivery is incompatible; preserve its version")
        print(json.dumps({"status":"reused_frozen_delivery","delivery_id":state["delivery_id"]}),flush=True)
        return
    sessions,parts=calendar(root)
    roster,refs=rosters(root,sessions,parts)
    bykey={(r["native_quarter"],r["asset"]):r for r in roster}
    files,origins=source_files(root,bykey)
    print(json.dumps({"eligible_files":len(files),"memberships":len(roster),"historical_objects":len(origins)}),flush=True)
    minute_parts,candidates,derived,active=scan_minutes(files,root,bykey,sessions)
    if len({d for a,d in active})<=30: raise ValueError("Too few decision dates")
    from tools.t4_replay_prices import build as make_prices
    price_parts,price_audit=make_prices(root,sessions,candidates,derived,roster)
    if not price_parts:raise ValueError("No prior day inputs")
    parts.extend(price_parts)
    profile="T4/sources.json; T3/minute-source-evidence.json; https://finnhub.io/static/swagger.json; https://huggingface.co/datasets/ggaddam/OHLCV-1m"
    rules={"minute_timestamp":"Provider mirror UTC minute-start candle. RTH windows only. "+profile,
           "minute_delay":"Replay assumes bar-end plus 60 seconds. Historical live dissemination was not measured.",
           "minute_revisions":"Historical snapshot; initial-release values and late revisions are unobserved.",
           "daily_availability":"Previous exchange session only, after 20:00 America/New_York on its date or a later evidenced availability.",
           "daily_revisions":"Source historical replay; subsequent revisions not recoverable for unaudited bars.",
           "price_scale":"Finnhub equity intraday documented unadjusted; mirror mapping is a historical proxy. Prior-day raw as_traded or complete same-source RTH aggregate.",
           "volume_scope":"Archive volume in reported shares; consolidated venue coverage and actual fills unverified."}
    spec=dict(version="t4-finnhub-historical-bar-v1",source=SOURCE,source_labels=[SOURCE],
              evidence_mode="historical_bar_proxy",historical_rules=rules,daily_price_bases=["as_traded"],
              preregistered_protocol=protocol,minute_root=NATIVE,bar_label="start",publication_delay_seconds=60,
              evidence={"complete_exchange_calendar":"Shared frozen exchange-calendar partitions with SHA256 verified at materialization.",
                        "pit_13f_identity_membership":"Dated 13F roster, conservative end-of-publication-date eligibility plus next regular session, by historical CUSIP and rank. See T4/replay-input-sources.json."},
              session_dates_sha256=_calendar_digest(sorted(sessions)),execution=design["execution"],minute_parts=minute_parts)
    days=sorted({d for a,d in active})
    roster_first = min(r["valid_from"] for r in roster)
    roster_last = max(r["valid_to"] for r in roster)
    bounds_days = sorted(d for d in sessions if roster_first <= d <= roster_last)
    manifest=dict(schema=1,kind="real",version=spec["version"],exclusive_cutoff=CUTOFF,first_decision=bounds_days[0],
                  last_decision=bounds_days[-1],partitions=parts,t4=spec)
    audit=dict(protocol=protocol,history_sources=origins,rosters=refs,price_audit=price_audit,
               coverage=dict(roster_rows=len(roster),assets=len({a for q,a in bykey}),minute_assets=len({a for _,q,a in files}),
                             minute_files=len(files),observed_asset_sessions=len(active),candidate_prior_days=len(candidates),
                             complete_minute_daily_candidates=len(derived),observed_day_count=len(days),first=days[0],last=days[-1]),
               exclusions=["2025Q3 roster extends across cutoff", "unnormalized or different minute price/venue basis; different provider",
                           "previous day requires as-traded daily or complete same-feed session; all missing members retained in walk-forward roster"])
    publish_frozen(safe_child(side,"replay-input-sources.json"),audit)
    publish_frozen(manifest_path,manifest)
    print(json.dumps(audit["coverage"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--protocol",required=True)
    build(parser.parse_args().protocol)

