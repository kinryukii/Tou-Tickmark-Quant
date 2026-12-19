"""Prepare and verify T6 matched bar paths. No serving or quote replay changes."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from time import perf_counter
import argparse
import shutil
import numpy as np
from threadpoolctl import threadpool_limits
from . import storage,study,t6_bar_daily as daily,t6_bar_tape as tape,t6_bar_rules as rules
from .resources import JobMeter
from .t6_bar_protocol import (SCOPE,END,POLICY,require,check,seal,root,design,modules,resolve)


def register(parent):
    spec=design(parent)
    key=storage.digest(spec)
    folder=root("training","runs",key)
    with study.track(SCOPE,"fit",dict(spec,operation="freeze rules only, reuse OOF, no refitting")) as ev:
        def freeze(tmp):
            storage.write(tmp/"spec.json",spec)
            seal(tmp,dict(key=key,trial=ev.key))
        fresh=storage.publish(folder/"design",freeze)
        rec=check(folder/"design",key=key)
        require(storage.digest(storage.read(folder/"design/spec.json"))==key,"Protocol collision")
        ev.result=dict(key=key,digest=rec["digest"],new=fresh,new_models=0)
    return key,ev.result


def gather(parent,pilot=False,max_workers=2):
    meter=JobMeter()
    key,locked=register(parent)
    spec,train=resolve(key)
    print("identity",key,"design",locked["new"],flush=True)
    folder=root("results","paths",key)
    build=dict(protocol_id=storage.digest(POLICY),fit_identity=dict(key=key,receipt=locked["digest"]),
               operation="pilot" if pilot else "paths",runner=modules("runner"))
    with study.track(SCOPE,"evaluation",build) as ev:
        stats=meter.snapshot()
        if not (folder/"daily").is_dir():
            require(shutil.disk_usage(train).free>=1_000_000_000,"Not enough room")
            require(stats["system_available_physical_bytes"]>900_000_000,"Insufficient free memory")
        new=storage.publish(folder/"daily",lambda tmp:daily.project(tmp,spec))
        x,stamp=daily.inputs(folder/"daily",key)
        print("daily",stamp["fields"]["stats"],"new",new,"seconds",meter.snapshot()["elapsed_s"],flush=True)
        if (folder/"complete").is_dir() and not pilot:
            check(folder/"complete",key=key)
            manifest=storage.read(folder/"complete/manifest.json")
            require(manifest["daily"]==stamp["digest"],"Changed dependencies")
            tape.merge(key,manifest,x)
            ev.result=dict(key=key,new_daily=new,new_parts=0,new_paths=False,new_models=0,
                           resources=meter.snapshot())
            print("reused",ev.result,flush=True)
            return key
        idx=tape.minute.MinuteIndex()
        jobs,inventory=tape.schedule(spec,x,idx)
        first=max(jobs,key=lambda m:(sum(len(a) for a in jobs[m].values()),m))
        print("batches",inventory,"pilot",first,flush=True)
        def part(month):
            r,fresh=tape.build_month(key,month,jobs[month],idx,x,ev.key)
            return month,r,fresh
        def probe(tmp):
            before=meter.snapshot()
            _,r,made=part(first)
            after=meter.snapshot()
            profile=dict(key=key,month=first,first=r["digest"],n=r["fields"]["n"],made=made,
                         seconds=r["fields"]["time"],before=before,after=after,inventory=inventory)
            storage.write(tmp/"profile.json",profile)
            seal(tmp,dict(key=key,trial=ev.key))
        measured=storage.publish(train/"measurement",probe)
        check(train/"measurement",key=key)
        report=storage.read(train/"measurement/profile.json")
        require(report["month"]==first and report["inventory"]==inventory,"Inventory changed")
        _,r,_=part(first)
        require(report["first"]==r["digest"],"Pilot missing")
        print("pilot",r["fields"]["n"],"rows","seconds",round(report["seconds"],2),
              "peak MiB",report["after"]["process_peak_working_set_bytes"]//1048576,
              "available MiB",meter.snapshot()["system_available_physical_bytes"]//1048576,flush=True)
        if pilot:
            ev.result=dict(key=key,new_daily=new,measurement=measured,resources=meter.snapshot())
            return key
        headroom=meter.snapshot()["system_available_physical_bytes"]
        budget=max(report["after"]["process_peak_working_set_bytes"],384*1048576)
        workers=max(1,min(2,max_workers,(headroom-1100_000_000)//budget))
        print("workers",workers,flush=True)
        recs={first:r["digest"]};added=0
        next_update=perf_counter()+25
        todo=iter(sorted((m for m in jobs if m!=first),key=lambda m:-sum(len(a) for a in jobs[m].values())))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending=set()
            while True:
                avail=meter.snapshot()["system_available_physical_bytes"]
                limit=workers if avail>=1_100_000_000 else 1
                while len(pending)<limit:
                    m=next(todo,None)
                    if m is None:
                        break
                    pending.add(pool.submit(part,m))
                if not pending:
                    break
                f=next(as_completed(pending))
                pending.remove(f)
                month,record,created=f.result()
                recs[month]=record["digest"];added+=int(created)
                if perf_counter()>=next_update:
                    snap=meter.snapshot()
                    print("batches",len(recs),"/",len(jobs),"time",snap["elapsed_s"],
                          "peak MiB",snap["process_peak_working_set_bytes"]//1048576,flush=True)
                    next_update=perf_counter()+25
        require(set(recs)==set(jobs),"Incomplete tape")
        manifest=dict(key=key,parent=parent,cutoff=END,formal=False,daily=stamp["digest"],
                      inventory=inventory,parts=recs)
        bars=tape.merge(key,manifest,x)
        st=rules.stop(x,bars)
        bu=rules.buy(x,bars)
        group=rules.align(x,bars)
        reset=rules.recover(x,bars,group["idx"][group["eligible"]])
        cover=dict(stop=int(st["eligible"].sum()),buy=int(bu["eligible"].sum()),
                   episodes=len(group["origin"]),post=int(group["eligible"].sum()),joint=int(reset["common"].sum()))
        def publish(tmp):
            storage.write(tmp/"manifest.json",manifest)
            storage.write(tmp/"receipt.json",dict(resources=meter.snapshot(),attempt=ev.attempt,
                          added=added,concurrency=workers,coverage=cover,runner=build["runner"],
                          tape_bytes=storage.tree_bytes(root("results","bars",key)),
                          daily_bytes=storage.tree_bytes(folder/"daily")))
            seal(tmp,dict(key=key,manifest=storage.digest(manifest),trial=ev.key))
        fresh=storage.publish(folder/"complete",publish)
        r=check(folder/"complete",key=key,manifest=storage.digest(manifest))
        ev.result=dict(key=key,new_daily=new,new_parts=added,new_paths=fresh,receipt=r["digest"],
                       coverage=cover,resources=meter.snapshot())
        print("complete",ev.result,flush=True)
    return key


def ready(key):
    spec,train=resolve(key)
    folder=root("results","paths",key)
    final=check(folder/"complete",key=key)
    manifest=storage.read(folder/"complete/manifest.json")
    require(manifest["cutoff"]==END and not manifest["formal"] and manifest["key"]==key and
            final["fields"]["manifest"]==storage.digest(manifest) and manifest["parent"]==spec["parent"],
            "Historical replay changed")
    return manifest,final["digest"]


def load(key,manifest):
    x,r=daily.inputs(root("results","paths",key)/"daily",key)
    require(manifest["daily"]==r["digest"],"Broken forecast alignment")
    return x,tape.merge(key,manifest,x)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["pilot","run"])
    cli.add_argument("parent")
    cli.add_argument("--workers",type=int,default=2)
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        gather(args.parent,args.action=="pilot",args.workers)
