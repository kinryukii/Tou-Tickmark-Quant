"""One-pass regular-session minute projections shared by the three experiments."""
from collections import Counter,defaultdict
import re
from time import perf_counter
import numpy as np
import pyarrow.parquet as pq

from . import storage, t4_minute_index as minute
from .t6_bar_protocol import END,require,root,keyed,check,seal,safe_child

STREAM=("base","xlk_open30","other_open30")


def schedule(spec,x,idx):
    meta=storage.read(keyed("results","panel",spec["panel"])/"index.json")
    days=meta["days"];assets=meta["assets"]
    require(idx.meta["id"]==spec["source"]["id"] and idx.meta["cutoff"]==END,"Wrong input tape")
    wanted={(days[int(x["day"][i])+1],assets[x["asset_id"][i]]):int(i)
            for i in np.flatnonzero(np.isfinite(x["next_gap"]))}
    require(len(wanted)==int(np.isfinite(x["next_gap"]).sum()),"Repeated target session")
    early=min(wanted)[0][:7]
    chosen={}
    overlap=0
    for part in sorted(idx.meta["files"]):
        if not part.startswith("months/"):
            continue
        require(re.fullmatch(r"months/20[0-9]{2}-[01][0-9][.]parquet",part)
                and part[7:14]<END[:7],"Bad archive month")
        if part[7:14]<early:
            continue
        pf=pq.ParquetFile(idx._part(part))
        for r in pf.read(use_threads=False).to_pylist():
            s=r["session"]
            require(s[:7]==part[7:14] and s<END,"Session outside release")
            i=wanted.get((s,r["asset"]))
            if i is None:
                continue
            # n, first, tape bitmap and outcomes are never source-selection inputs.
            order=(STREAM.index(r["stream"]),r["vendor"],r["source_id"])
            if i in chosen:
                overlap+=1
                if chosen[i][0]<=order:
                    continue
            chosen[i]=(order,r)
    by_id=defaultdict(list)
    for i,(_,r) in sorted(chosen.items()):
        by_id[r["source_id"]].append((i,r))
    # Bind whole physical source to its first required month. This prevents multi-month
    # sources being opened, hashed and decompressed from scratch for each month.
    jobs=defaultdict(dict)
    for fid,items in sorted(by_id.items()):
        month=items[0][1]["session"][:7]
        jobs[month][fid]=items
    info=dict(requested=len(wanted),matched=len(chosen),duplicates=overlap,sources=len(by_id),
              months=len(jobs),bytes=sum(idx.files[str(k)][6][0] for k in by_id))
    require(info["matched"]>0,"No overlapping minutes")
    return dict(jobs),info


def empty(n):
    def missing(*shape):
        return np.full((n,*shape),np.nan)
    return dict(now=missing(),at11=missing(),at31=missing(),release=np.full((n,2),-2,np.int16),
                paid=missing(2),whole=np.zeros(n,bool),offset0=missing(),close=missing(),
                count=np.zeros(n,np.int16),stream=np.full(n,-1,np.int8),vendor=np.full(n,-1,np.int8),
                source=np.full(n,-1,np.int32),length=np.zeros(n,np.int16))


def compact(b,j,prices,gap,limits):
    """A pre-authorized limit is active at each opening after bar 0. No intrabar fills."""
    require(len(prices) in (210,390) and gap>-1,"Invalid session")
    # Clear an existing row too, so partial tapes or expired orders never inherit an old fill.
    for field in ("now","at11","at31","paid","close","offset0"):
        b[field][j]=np.nan
    b["release"][j]=-2
    op=prices[:,0]
    ok=np.isfinite(prices).all(1)&(prices[:,:4]>0).all(1)&(prices[:,4]>0)
    b["length"][j]=len(prices)
    b["count"][j]=ok.sum()
    b["whole"][j]=ok.all()
    if not ok[0]:
        return
    b["offset0"][j]=op[0]
    scale=(1.+gap)/op[0]
    if ok[1]:
        b["now"][j]=op[1]*scale
    if ok[-1]:
        b["close"][j]=prices[-1,3]*scale
    if not b["whole"][j]:
        return
    b["at11"][j],b["at31"][j]=op[11]*scale,op[31]*scale
    for col,(u,h) in enumerate(limits):
        require(np.isfinite(u) and np.isfinite(h) and 0<=h<=u,"Invalid order cap")
        if gap<=u:
            minute_at=1
        else:
            hit=op[1:]*scale<=1.+h
            minute_at=int(hit.argmax())+1 if hit.any() else -1
        b["release"][j,col]=minute_at
        if minute_at>0:
            b["paid"][j,col]=op[minute_at]*scale


def signature(key,month,job):
    return storage.digest([key,month,[[fid,[p for p,_ in items]] for fid,items in sorted(job.items())]])


def target(key,month):
    require(re.fullmatch(r"20[0-9]{2}-[01][0-9]",month) and month<END[:7],"Invalid cache partition")
    return safe_child(root("results","bars",key),month)


def build_month(key,month,job,idx,x,trial):
    # No parallel price histories are saved. Only the exact simulated fills/marks and identifiers.
    n=sum(len(z) for z in job.values())
    sig=signature(key,month,job)
    dest=target(key,month)
    def produce(tmp):
        tick=perf_counter()
        b=empty(n);rows=np.empty(n,np.int32)
        j=0
        for fid,items in sorted(job.items()):
            record=idx.files[str(fid)]
            require(record[1]<=record[2]<END,"Future source file")
            batches=defaultdict(list)
            if len({r["row"] for _,r in items})==len(items):
                batches[0]=items
            else:
                for p,r in items:
                    batches[r["session"][:7],r["stream"]].append((p,r))
            for block in batches.values():
                tape=minute._source(fid,record,[r for _,r in block],idx.hours)
                for (p,r),(ordinal,raw) in zip(block,tape,strict=True):
                    require(ordinal==r["ordinal"] and raw["source_id"]==fid,"Mismatched reconstruction")
                    values=np.frombuffer(raw["tape"],"<f8").reshape(-1,5)
                    rows[j]=p
                    b["source"][j]=fid
                    b["vendor"][j]=r["vendor"]
                    b["stream"][j]=STREAM.index(r["stream"])
                    compact(b,j,values,x["next_gap"][p],(x["line_E"][p,1:],x["line_D"][p,1:]))
                    j+=1
        require(j==n and len(np.unique(rows))==j,"Non-unique observation")
        np.savez_compressed(tmp/"fills.npz",row=rows,**b)
        seal(tmp,dict(key=key,month=month,signature=sig,n=n,sources=len(job),trial=trial,
                      complete=int(b["whole"].sum()),time=perf_counter()-tick))
    new=storage.publish(dest,produce)
    rec=check(dest,key=key,signature=sig,n=n)
    return rec,new


def merge(key,manifest,x):
    n=len(x["row"])
    bars=empty(n)
    seen=np.zeros(n,bool)
    for month,ref in sorted(manifest["parts"].items()):
        folder=target(key,month)
        require(check(folder,key=key,month=month)["digest"]==ref,"Modified bar partition")
        with np.load(folder/"fills.npz",allow_pickle=False) as z:
            rows=z["row"]
            require(not seen[rows].any() and len(np.unique(rows))==len(rows),"Duplicate fills")
            seen[rows]=True
            for k in bars:
                bars[k][rows]=z[k]
    require(int(seen.sum())==manifest["inventory"]["matched"] and
            not (seen&~np.isfinite(x["next_gap"])).any(),"Forecast alignment changed")
    return bars
