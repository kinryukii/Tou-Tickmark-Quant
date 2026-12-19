"""Fill missing T7 opening bars from pinned, development-only Finnhub archive blocks.

No execution admission. A survey is frozen before reading the archive, and each
published observation is restricted to a hole in the parent execution tape.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import argparse
import json
import re
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import data, pipeline, storage, study, t5_v4_inputs as inputs
from .layout import safe_child
from tools import t3_fund_minutes as remote, t3_fund_blocks as blocks, t3_fund_edges as edges

TARGET = "t7-archived-opening-repair-v1"
STOP = data.HARD_STOP


def _root(p, key):
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid T7 opening source")
    return safe_child(p.data,"T7","opening-source",key)


def _design(p, parent):
    if not re.fullmatch("[a-f0-9]{64}",parent):
        raise ValueError("Invalid parent input identity")
    root = p.path("training","development","t7_position","theory",parent)
    plan = storage.read(root/"protocol.json")
    release = root/"release"/"receipt.json"
    if (storage.digest(plan)!=parent or plan["target"]!="T7" or plan["scope"]!="development"
            or plan["cutoff"]!=STOP or not plan["repair"] or plan["price_source"]["execution_admission"]
            or not "2021-01-01" <= plan["price_source"]["start_day"] <= plan["price_source"]["last_day"] < STOP):
        raise ValueError("Opening repair needs a bounded historical T7 account")
    return dict(target="T7", stage=TARGET, scope="development", fit=False, cutoff=STOP, formal_test=False,
                parent=parent, daily=plan["price_source"]["daily"], receipt_sha256=storage.file_hash(release),
                provider=blocks.location(p, False), paired_execution_eligible=False, execution_admission=False,
                purpose="All missing 1-minute bars at original USD opens inside full native CUSIP membership",
                columns=["open","high","low","close","volume"], original_publication_verified=False,
                rule="Exact native traded symbol + UTC open, unique bar, no daily volume or intraday substitution",
                code=[storage.file_hash(f) for f in (__file__,remote.__file__,blocks.__file__,edges.__file__)])


def _requests(p, design):
    path = p.path("training","development","t7_position","theory",design["parent"],"release","receipt.json")
    rec = storage.read(path)
    if (storage.file_hash(path)!=design["receipt_sha256"] or rec["input_id"]!=design["parent"]
            or not "2021-01-01"<=rec["first_decision"]<=rec["end_at"]<STOP):
        raise ValueError("Opening parent changed")
    folder = p.path("results","development","execution_inputs",rec["execution_inputs"])
    admission = pipeline._position_execution_admission(folder,"development",folder.name,STOP)
    if admission["cutoff"]!=STOP or admission.get("execution_admission") is not False:
        raise ValueError("Expected a historical input")
    missing = {}
    with safe_child(folder,"tape.jsonl").open("rb") as file:
        for line in file:
            row = json.loads(line)
            if row["kind"]!="open" or row["price"] is None or row.get("carry_only") or row["volume"] is not None:
                continue
            if not rec["first_decision"] < row["at"] <= rec["end_at"] or row["price_basis"]!="as_traded":
                raise ValueError("Unexpected quote or date")
            missing[row["asset"],row["at"][:10]] = row["at"]
    native = inputs.protocol(p.data,"historical-daily",design["daily"])
    if native["policy"]["cutoff_exclusive"]!=STOP:
        raise ValueError("Unbounded T7 identity source")
    owners, targets = defaultdict(set), {}
    cols = ["date","cusip","traded_cusip","traded_ticker","full_session_within_disclosure_window"]
    for part in native["parts"]:
        if part["kind"]!="native":
            continue
        f = safe_child(p.data,*Path(part["path"]).parts)
        bounds = part["first"],part["last"]
        if not bounds[0]<=bounds[1]<STOP or inputs._bounds(f,"date")!=bounds or storage.file_hash(f)!=part["sha256"]:
            raise ValueError("Changed T7 native partition")
        for b in pq.ParquetFile(f).iter_batches(columns=cols,batch_size=4096,use_threads=False):
            for dt,a,tid,ticker,full in zip(*(c.to_pylist() for c in b.columns)):
                if not full or not ticker:
                    continue
                day = str(dt)[:10]
                owners[day,ticker].add(tid)
                if a==tid and (a,day) in missing and re.fullmatch("[A-Z]{1,6}",ticker):
                    if targets.setdefault((a,day), ticker)!=ticker:
                        raise ValueError("Ambiguous traded ticker")
    out = defaultdict(list)
    for (a,d),ticker in sorted(targets.items()):
        if owners[d,ticker]=={a}:
            out[d[:7]].append([missing[a,d],ticker,a])
    return dict(out)


def _tasks(p, design, reg):
    path = safe_child(reg,"windows.json")
    if not path.exists():
        targets = _requests(p,design)
        storage.atomic_write(path,dict(windows=targets, identity=storage.digest(targets)))
    data = storage.read(path)
    if storage.digest(data["windows"])!=data["identity"]:
        raise ValueError("Changed requested opening stamps")
    return data["windows"]


def _download(tmp, design, month, targets):
    if not re.fullmatch(r"202[1-5]-(0[1-9]|1[0-2])", month):
        raise ValueError("Unexpected month")
    lookup = {(datetime.fromisoformat(at),s):a for at,s,a in targets}
    if len(lookup)!=len(targets) or not all(at[:7]==month and at<STOP for at,_,_ in targets):
        raise ValueError("Ambiguous or out-of-range requested stamps")
    src = remote.Remote(design["provider"]+month+".parquet")
    observed = defaultdict(list)
    try:
        if not src.admit or not all(edges.eligible(month,lo,hi) for lo,hi in src.admit.values()):
            raise ValueError("Unbounded UTC month partition")
        symbols = pa.array(sorted({s for _,s in lookup}),type=pa.string())
        stamps = pa.array(sorted({dt for dt,_ in lookup}),type=src.pq.schema_arrow.field(src.time).type)
        for i in sorted(src.admit):
            ticks = src.scan(i,[src.ticker])[src.ticker]
            ids = pc.indices_nonzero(pc.is_in(ticks,value_set=symbols))
            if not len(ids):
                continue
            times = src.scan(i,[src.time])[src.time]
            ids = pc.filter(ids,pc.is_in(pc.take(times,ids),value_set=stamps))
            keys = [(idx,dt,s) for idx,dt,s in zip(ids.to_pylist(),pc.take(times,ids).to_pylist(),
                     pc.take(ticks,ids).to_pylist()) if (dt,s) in lookup]
            if not keys:
                continue
            bars = src.scan(i,design["columns"]).take(pa.array([k[0] for k in keys])).to_pylist()
            for (_,dt,s),row in zip(keys,bars):
                observed[dt.isoformat(),lookup[dt,s]].append([row[k] for k in design["columns"]])
    finally:
        src.session.close()
    values = [[at,a,rows[0]] for (at,a),rows in sorted(observed.items()) if len(rows)==1]
    storage.write(tmp/"bars.json",dict(values=values,duplicate=sum(len(rows)>1 for rows in observed.values()),
                  source=src.proof(),design=storage.digest(design),windows=storage.digest(targets),month=month))


def _manifest(p, design, windows, root, months):
    parts = {}
    for m in months:
        path = safe_child(root,m,"bars.json")
        if not path.exists():
            continue
        item = storage.read(path)
        if (item["design"]!=storage.digest(design) or item["month"]!=m or
                item["windows"]!=storage.digest(windows[m]) or item["source"]["url"]!=design["provider"]+m+".parquet"):
            raise ValueError("Historical opening commitment mismatch")
        parts[m]=dict(sha256=storage.file_hash(path), rows=len(item["values"]), bytes=item["source"]["received"])
    return dict(protocol=storage.digest(design),parts=parts)


def acquire(p,parent,first=None):
    start = time.monotonic()
    design = _design(p,parent)
    key = storage.digest(design)
    reg = p.path("training","development","t7","protocols",key)
    root = _root(p,key)
    storage.publish(reg,lambda tmp:storage.write(tmp/"protocol.json",design))
    if storage.read(reg/"protocol.json")!=design:
        raise ValueError("T7 protocol changed")
    with study.track(p.scope("training","development"),"fit",dict(protocol=design,sample=first)) as tr:
        windows = _tasks(p,design,reg)
        months = [first] if first else sorted(windows,key=lambda m:(-len(windows[m]),m))
        print("design",key,"attempt",tr.attempt,"months",len(months),"windows",sum(map(len,windows.values())),flush=True)
        def process(m):
            try:
                target = safe_child(root,m)
                storage.publish(target,lambda tmp:_download(tmp,design,m,windows[m]))
                return m,None
            except (OSError,ValueError,KeyError,TypeError) as exc:
                return m,type(exc).__name__+" "+str(exc)[:70] if isinstance(exc,(KeyError,ValueError)) else type(exc).__name__
        errors = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i,(month,err) in enumerate(pool.map(process,months),1):
                if err:
                    errors[month]=err
                if i%8==0:
                    print("processed",i,"missing",len(errors),"seconds",round(time.monotonic()-start),flush=True)
        manifest = _manifest(p,design,windows,root,months)
        if not manifest["parts"]:
            raise ValueError("No valid monthly partition: "+str(errors)[:240])
        release = storage.digest(manifest)
        storage.publish(safe_child(root,"releases",release),lambda tmp:storage.write(tmp/"manifest.json",manifest))
        tr.result = dict(source=key+"/"+release,fit_count=0,errors=errors,seconds=round(time.monotonic()-start,2),
                         received=sum(v["bytes"] for v in manifest["parts"].values()),
                         rows=sum(v["rows"] for v in manifest["parts"].values()))
        print(tr.result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",required=True)
    parser.add_argument("--sample",choices=[f"202{y}-{m:02}" for y in range(1,6) for m in range(1,13)])
    args=parser.parse_args()
    acquire(pipeline.LAYOUT,args.parent,args.sample)
