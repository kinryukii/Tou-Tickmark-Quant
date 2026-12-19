"""Derive development-only source requests from admitted memberships, without downloading anything."""
import argparse
import csv
from collections import Counter, defaultdict
import json

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import data, pipeline, storage, study, t3_sector_plan as plan, t3_sector_supply as supply, t3_history
from tickmark.layout import safe_child
from tickmark.resources import JobMeter

NAME="sector-source-requests-v1"


def merge(requests):
    """Union inclusive session intervals. Never infer missing prices."""
    spans=[]
    for a,b in sorted(requests):
        if b<a:
            raise ValueError("Reversed interval")
        if spans and spans[-1][1]+1>=a:
            spans[-1]=(spans[-1][0],max(spans[-1][1],b))
        else:
            spans.append((a,b))
    return spans


def requests(days,rows,first,last):
    positions={d:i for i,d in enumerate(days)}
    need=defaultdict(list)
    for r in rows:
        sector=r["benchmark"]
        if sector not in plan.ACTIVE or r["rank"]>plan.direction.TRAIN_RANK:
            continue
        left=max(first,r["valid_from"])
        right=min(last,r["valid_to"])
        if right<left:
            continue
        a,b=positions[left],positions[right]
        horizon=b+5
        if horizon>=len(days):
            raise ValueError("Label would pass the final calendar session")
        for asset,lag,role in ((r["asset"],20 if sector==plan.SHORT else 120,"equity"),
                               (sector,20,"industry_etf")):
            need[role,asset].append((max(0,a-lag),horizon))
    for (role,asset),ranges in sorted(need.items()):
        for a,b in merge(ranges):
            yield dict(role=role,asset_id=asset,first=days[a],last=days[b],sessions=b-a+1)


def t4_check(root,calendar,limit):
    """T4's normalized daily quotes are a candidate source, never assume an earlier release."""
    reason=Counter()
    bound=[]
    fields=("session","published_at")
    for p in sorted(safe_child(root,"T4","training-input","prices").glob("*.parquet")):
        m=data.PARTITION_NAME.fullmatch(p.stem)
        if not m or max(m.groups())>=limit:
            continue
        p=safe_child(root,p.relative_to(root))
        pf=pq.ParquetFile(p)
        for col in fields:
            for i in range(pf.num_row_groups):
                st=pf.metadata.row_group(i).column(pf.schema.names.index(col)).statistics
                if not st or not st.has_min_max or str(st.max)[:10]>=limit:
                    raise ValueError("Unbounded T4 source clock")
        bound.append(dict(file=p.relative_to(root).as_posix(),sha256=storage.file_hash(p),
                          columns=pf.schema.names))
        for batch in pf.iter_batches(columns=list(fields),use_threads=False):
            for r in batch.to_pylist():
                d=str(r["session"])[:10]
                t=data._stamp(r["published_at"])
                if d not in calendar or t<calendar[d][1]:
                    raise ValueError("Unreconciled T4 session or publication")
                reason["rows"]+=1
                reason["by_close_plus_five"]+=int(t<=calendar[d][2])
    return dict(sources=bound,clocks=reason,accepted_for_T3=0)


def dates(root,limit):
    _,source=t3_history._manifest(root,limit)
    calendar={}
    for name,sha in source["calendar"]:
        f=safe_child(root,name)
        if storage.file_hash(f)!=sha:
            raise ValueError("Changed approved calendar")
        with f.open(encoding="utf-8-sig",newline="") as stream:
            for r in csv.DictReader(stream):
                d=data._day(r["session"])
                if d>=limit:
                    raise ValueError("Unapproved calendar")
                data._insert(calendar,d,tuple(data._stamp(r[k]) for k in ("open_at","close_at","decision_at")))
    return calendar


def run(layout,delivery):
    if len(delivery)!=64 or set(delivery)-set("0123456789abcdef"):
        raise ValueError("Supply identity required")
    root=layout.data
    meter=JobMeter()
    d=layout.path("results","development","t3",supply.PROTOCOL,delivery)
    info=storage.read(safe_child(d,"evidence.json"))
    if info["id"]!=delivery or info["protocol"]["cutoff"]!=data.HARD_STOP:
        raise ValueError("Invalid supply scope")
    item=info["normalized_universe"]
    path=safe_child(root,item["path"])
    match=data.PARTITION_NAME.fullmatch(path.stem)
    if not match or max(match.groups())>=data.HARD_STOP:
        raise ValueError("Mixed membership")
    spec={"protocol":{"target":"T3","phase":"source_coverage_only","name":NAME,
          "period_end_exclusive":data.HARD_STOP,"roster":plan.ACTIVE,"equity_window":120,
          "short_window":20,"benchmark_window":20,"horizon":5,"market_request":False},
          "evidence":storage.file_hash(d/"evidence.json"),"release":t3_history.identity(root),
          "universe":item["sha256"],"code":storage.file_hash(__file__)}
    with study.track(layout.scope("training","development"),"fit",spec) as trial:
        calendar=dates(root,data.HARD_STOP)
        t4=t4_check(root,calendar,data.HARD_STOP)
        records=data._rows(path,dict(role="universe",path=item["path"],sha256=item["sha256"]))
        intervals=list(requests(sorted(calendar),records,info["industry"]["first"],info["industry"]["last_decision"]))
        counts={}
        for role in ("equity","industry_etf"):
            rows=[r for r in intervals if r["role"]==role]
            counts[role]=dict(identities=len({r["asset_id"] for r in rows}),ranges=len(rows),
                              security_sessions=sum(r["sessions"] for r in rows))
        required=dict(t4=t4,coverage=counts,source=delivery,
          clock="actual first release of each complete version, require session close <= published_at <= decision_at for same-day features",
          revisions="keep later releases with their original clocks, never overwrite history",
          schema=data.COLUMNS["prices"],evidence=data.CERTIFICATES,
          currency="USD",price_basis="as_traded",preflight=data.preflight(root),
          industry_unresolved=info["files"]["unresolved.parquet"],
          history_short_or_missing=info["files"]["continuity.parquet"],
          interpretation="prioritized scope only; no order, no source request sent, no imputation or strict admission")
        out=layout.path("results","development","t3",NAME,storage.digest([spec,required]))
        def write(folder):
            table=pa.Table.from_pylist(intervals)
            pq.write_table(table,folder/"sessions.parquet",compression="zstd")
            storage.write(folder/"requirements.json",dict(required,digest=storage.file_hash(folder/"sessions.parquet")))
        fresh=storage.publish(out,write)
        read=storage.read(out/"requirements.json")
        if read.pop("digest")!=storage.file_hash(out/"sessions.parquet") or storage.digest(read)!=storage.digest(required):
            raise ValueError("Changed request receipt")
        if pq.read_table(out/"sessions.parquet",use_threads=False).to_pylist()!=intervals:
            raise ValueError("Failed request round trip")
        trial.result=dict(new_fits=0,fresh=fresh,output=str(out),counts=counts,t4=t4["clocks"],
                          resource=meter.snapshot(),trial=trial.key)
        print(json.dumps(trial.result),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delivery",required=True)
    args=ap.parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Development cutoff mismatch")
    run(pipeline.LAYOUT,args.delivery)
