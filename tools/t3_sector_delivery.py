"""Prepare verifiable development sector partitions. Does not freeze a strict manifest."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import (data, pipeline, storage, study, t3_expanded_input as extension,
                      t3_sector_plan as plan, t3_sector_supply as supply, t3_history)
from tickmark.layout import safe_child
from tickmark.resources import JobMeter


def task(root):
    cutoff=data.HARD_STOP
    folder=safe_child(root,"T6","daily-vintage-v1")
    sources=[*supply.source_files(root),safe_child(folder,"manifest.json"),
             safe_child(root,"T3","daily-publication-evidence.json")]
    return dict(protocol={"target":"T3","phase":"supply_checks_only","design":supply.PROTOCOL,
                          "cutoff":cutoff,"train_rank":plan.direction.TRAIN_RANK,
                          "trade_rank":plan.direction.TRADE_RANK,"no_training":True,
                          "clock":"immutable release checked separately from completed bar projection"},
                files={p.relative_to(root).as_posix():storage.file_hash(p) for p in sources},
                history=extension.inventory(root,cutoff),
                code=[storage.file_hash(s) for s in (__file__,supply.__file__,supply.disclosed.__file__,
                      data.__file__,t3_history.__file__,extension.__file__)])


def publish_membership(root,rows,cutoff):
    """Publish just the identified, clock-checked USD 13F intervals. Never replace any delivery."""
    path=safe_child(root,"training-input","universe")
    first=min(r["valid_from"] for r in rows)
    end=max(r["valid_to"] for r in rows)
    known=max(r["published_at"][:10] for r in rows)
    file=safe_child(path,f"{first}_{end}_{known}__T3-PIT.parquet")
    if max(end,known)>=cutoff:
        raise ValueError("Universe crosses the development cutoff")
    if safe_child(root,data.MANIFEST).exists() and not file.exists():
        raise ValueError("A frozen delivery cannot be changed")
    if any(p!=file for p in path.glob("*") if p.suffix in (".csv",".parquet")):
        raise ValueError("Unexpected universe partition in shared delivery")
    table=pa.Table.from_pylist(rows)
    if not file.exists():
        path.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=path,prefix=".pending-") as directory:
            temp=Path(directory)/file.name
            pq.write_table(table,temp,compression="zstd")
            if not pq.read_table(temp,use_threads=False).equals(table):
                raise ValueError("Membership round trip failed")
            temp.rename(file)
    if not pq.read_table(file,use_threads=False).equals(table):
        raise ValueError("Refusing to replace a different universe partition")
    check=defaultdict(list)
    for r in data._rows(file,dict(role="universe",path=file.name,sha256=storage.file_hash(file))):
        check[r["asset"]].append(r)
    for a,records in check.items():
        for r in records:
            if any(data._membership(records,d,d+"T23:59:59+00:00")!=r for d in (r["valid_from"],r["valid_to"])):
                raise ValueError("Intervals do not round-trip through the existing T3 reader")
    return {"path":file.relative_to(root).as_posix(),"sha256":storage.file_hash(file),
            "rows":len(rows),"assets":len(check),"first":first,"last":end,"last_knowledge_date":known}


def gap_scan(loaded,rows,overlay):
    """Record missing prices and the exact starts of short continuous windows, never fill."""
    meta,_,sessions,_,prices=loaded
    by_sector=defaultdict(Counter)
    gaps=defaultdict(Counter)
    for rec in rows:
        b=rec["benchmark"]
        if b not in plan.ACTIVE:
            continue
        a=rec["asset"]
        lookback=20 if b==plan.SHORT else 60
        c=by_sector[b]
        start=prices.index[rec["valid_from"]]
        end=prices.index[min(meta["last_decision"],rec["valid_to"])]
        for i in range(start,end+1):
            d=prices.days[i]
            row=prices.get((a,d),({},))[0]
            peer=prices.get((b,d),({},))[0]
            new=overlay.get((b,d),({},))[0] if b=="XLK" else peer
            c["rows"]+=1
            stock_ok=i>=lookback and row and row["tri_segment_start"]<=prices.days[i-lookback]
            old_ok=i>=20 and peer and peer["tri_segment_start"]<=prices.days[i-20]
            new_ok=i>=20 and new and new["tri_segment_start"]<=prices.days[i-20]
            for ident,bar,w,is_ok,kind in ((a,row,lookback,stock_ok,"stock"),(b,new,20,new_ok,"peer")):
                if is_ok:
                    continue
                reason=kind+("_short_segment" if bar else "_missing_bar")
                c[reason]+=1
                reset=bar.get("tri_segment_start",d)
                g=gaps[ident,b,w,reason,reset]
                g["decision_rows"]+=1
                g["first_needed"]=min(g.get("first_needed",d),prices.days[max(i-w,0)])
                g["last_affected"]=max(g.get("last_affected",d),d)
                g["trade_rows"]+=int(rec["trade_eligible"])
            c["old_joint_history"]+=int(bool(stock_ok and old_ok))
            c["new_joint_history"]+=int(bool(stock_ok and new_ok))
            c["restored_joint_history"]+=int(bool(stock_ok and new_ok and not old_ok))
            c["lost_joint_history"]+=int(bool(stock_ok and old_ok and not new_ok))
    return by_sector,[dict(asset=k[0],benchmark=k[1],lag=k[2],reason=k[3],boundary=k[4],**v)
                      for k,v in sorted(gaps.items(),key=lambda x:-x[1]["trade_rows"])]


def build(root,spec,folder):
    limit=spec["protocol"]["cutoff"]
    loaded,receipt=extension.load(root,limit,expected_inventory=spec["history"],include_unclassified=True)
    meta,limit,sessions,members,prices=loaded
    technology,proof=supply.raw_technology(root,sessions,limit)
    strict=supply.strict_evidence(root,sessions,limit)
    print("validated prices",proof["sessions"],strict["vintage"],flush=True)
    selected,unresolved,industry=supply.disclosed_universe(
        root,loaded,plan.direction.TRAIN_RANK,plan.direction.TRADE_RANK)
    new=supply.HistoricalOverlay(prices,technology,proof["first"])
    coverage,gaps=gap_scan(loaded,selected,new)
    print("cross-checked membership",industry["counts"],"lag support",coverage["XLK"],flush=True)
    if task(root)!=spec:
        raise ValueError("Source identity changed during projection")
    known=publish_membership(root,selected,limit)
    # These are data-quality queues, not a second authority for industry or price history.
    pq.write_table(pa.Table.from_pylist(unresolved),folder/"unresolved.parquet",compression="zstd")
    pq.write_table(pa.Table.from_pylist(gaps),folder/"continuity.parquet",compression="zstd")
    sums={name:storage.file_hash(folder/name) for name in ("unresolved.parquet","continuity.parquet")}
    scope=dict(version=meta["version"],id=storage.digest(spec),protocol=spec["protocol"],files=sums,
               industry=industry,normalized_universe=known,strict=strict,technology=proof,coverage=coverage,
               new_historical_version=storage.digest({"prior":meta["version"],"raw_sector":proof,
                   "overlay":storage.file_hash(supply.__file__)}),
               queue_rows=len(gaps),strict_manifest_created=False,prior_unchanged=True)
    storage.write(folder/"evidence.json",scope)


def deliver(layout,meter):
    root=layout.data
    spec=task(root)
    key=storage.digest(spec)
    dest=layout.path("results","development","t3",supply.PROTOCOL,key)
    with study.track(layout.scope("training","development"),"fit",spec) as trial:
        print("registered",trial.key,trial.attempt,key,flush=True)
        fresh=storage.publish(dest,lambda folder:build(root,spec,folder))
        proof=storage.read(safe_child(dest,"evidence.json"))
        known=proof["normalized_universe"]
        if (proof["id"]!=key or storage.file_hash(safe_child(root,known["path"]))!=known["sha256"]
                or any(storage.file_hash(safe_child(dest,k))!=v for k,v in proof["files"].items())):
            raise ValueError("Sector supply evidence changed")
        trial.result=dict(new_fits=0,artifact=str(dest),fresh=fresh,sha256=storage.file_hash(dest/"evidence.json"),
                          universe=known["rows"],resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return proof


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Development scope mismatch")
    deliver(pipeline.LAYOUT,JobMeter())
