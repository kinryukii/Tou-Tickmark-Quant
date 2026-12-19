"""Serial admission, bounded CPU workers and immutable local T6 checkpoints.

    python -B -m tickmark.t6_a2_local_train pilot CONTEXT
    python -B -m tickmark.t6_a2_local_train run CONTEXT --workers 3
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import os
from types import SimpleNamespace
import shutil
from time import perf_counter
import traceback
import multiprocessing
import numpy as np

from . import t6_a2_local_bank as bank, t6_a2_local_models as lm, storage, study
from .t6_a2_local_plan import SCOPE, END, LAYOUT, require, seal, check, parent_path
from .resources import JobMeter
from .layout import safe_child
from threadpoolctl import threadpool_limits

STATE=None


def payload(inputs):
    # The largest table stays a read-only memory map, not one private copy per worker.
    shared={k:v for k,v in vars(inputs).items() if k not in ("p",)}
    panel={k:v for k,v in vars(inputs.p).items() if k not in ("x","ok","cols","freq","scale","sector")}
    return shared,panel


def initialize(shared,panel,run,pilots):
    global STATE
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    lm.fit.light()
    guard=threadpool_limits(limits=1)
    data=object.__new__(lm.Inputs)
    vars(data).update(shared)
    data.p=SimpleNamespace(**panel)
    f=parent_path("results","panel",data.p.key)/"features.npy"
    data.p.x=np.load(f,mmap_mode="r",allow_pickle=False)
    STATE=(data,run,pilots,guard)


def work(k):
    data,run,pilots,_=STATE
    try:
        return bank.run_one(data,run,k,k in pilots)
    except Exception as exc:
        return dict(name=k,error=type(exc).__name__,trace=traceback.format_exc(limit=10)[-2200:])


def parallel(queue,workers,inputs,key,pilots,meter):
    args=(*payload(inputs),key,pilots)
    if workers==1:
        initialize(*args)
        for name in queue:
            yield work(name)
        return
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize,initargs=args) as pool:
        pending={}
        todo=iter(queue)
        empty=False
        while pending or not empty:
            snap=meter.snapshot()
            available=snap["system_available_physical_bytes"]
            # Never emit a whole queue of large groups before resource feedback.
            limit=workers if available>=1100_000_000 else 1
            while not empty and len(pending)<limit:
                task=next(todo,None)
                if task is None:
                    empty=True
                    break
                pending[pool.submit(work,task)]=task
            if not pending:
                continue
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for fut in done:
                job=pending.pop(fut)
                result=fut.result()
                require(result["name"]==job,"Wrong completed unit")
                yield result


def run(spec,args,meter,trial):
    key=storage.digest(spec)
    tr,rs=bank.locations(key)
    print("run",key,flush=True)
    def publish(tmp):
        storage.write(tmp/"spec.json",spec)
        seal(tmp,dict(key=key))
    storage.publish(tr/"design",publish)
    check(tr/"design",key=key)
    require(storage.digest(storage.read(tr/"design/spec.json"))==key,"Design mismatch")
    data=lm.Inputs(spec["context"])
    require(data.digest==spec["content"],"Changed membership context")
    pilots=bank.pilots(data)
    if args.action=="pilot":
        rec,new=bank.profile(data,key,meter)
        return dict(run=key,profile=rec["digest"],new=new,resources=meter.snapshot())
    rec=check(tr/"measurement",key=key)
    prof=storage.read(tr/"measurement/profile.json")
    require(set(prof)==pilots,"Wrong pilot population")
    for k in pilots:
        seal_p=check(tr/"pilot"/k,id=storage.digest(bank.identity(key,lm.Unit(data,k),"pilot")))
        require(seal_p["digest"]==prof[k]["receipt"],"Changed pilot unit")
    budget=rec["fields"]["resources"]["process_peak_working_set_bytes"]
    snap=meter.snapshot()
    free=snap["system_available_physical_bytes"]
    require(shutil.disk_usage(tr).free>3_000_000_000,"Insufficient run space")
    require(free>600_000_000,"RAM too low for a single worker")
    workers=max(1,min(args.workers,4,(free-1100_000_000)//max(350_000_000,budget)))
    if (tr/"complete").is_dir():
        workers=1
    queue=sorted(data.units,key=lambda k:(-data.groups[k]["rows"],k))
    print("units",len(queue),"workers",workers,"available MiB",free//1048576,
          "pilot peak MiB",budget//1048576,flush=True)
    results={}
    errors=[]
    total=Counter()
    additions=Counter()
    by_level=Counter()
    spent=Counter()
    started=perf_counter()
    next_update=started+30
    for k,unit in enumerate(parallel(queue,workers,data,key,pilots,meter),1):
        name=unit["name"]
        level=name.split("_",1)[0]
        if "error" in unit:
            errors.append(unit)
            print("error",name,unit["trace"][-350:],flush=True)
        else:
            results[name]=unit["record"]
            total.update(unit["counts"])
            additions.update(unit["added"])
            by_level[level]+=1
            spent[level]+=unit["seconds"]
        tick=perf_counter()
        if k==1 or tick>=next_update or k==len(queue):
            perf=meter.snapshot()
            print("completed",k,"of",len(queue),"elapsed",round(tick-started,1),
                  "ok",dict(by_level),"failed",len(errors),"job_peak_MiB",
                  perf.get("job_peak_commit_bytes",0)//1048576,
                  "free_MiB",perf["system_available_physical_bytes"]//1048576,flush=True)
            next_update=tick+35
    run_log=dict(key=key,workers=workers,runner=storage.file_hash(__file__),attempt=trial.attempt,
                 added=dict(additions),new_fits=dict(total),resources=meter.snapshot(),
                 wall_seconds=perf_counter()-started,worker_seconds=dict(spent),errors=errors,
                 completed=dict(by_level),training_bytes=storage.tree_bytes(tr),oof_bytes=storage.tree_bytes(rs))
    if errors:
        storage.atomic_write(tr/"failures"/(str(trial.attempt)+".json"),run_log)
        raise RuntimeError("Incomplete local units "+str([r["name"] for r in errors][:10]))
    require(len(results)==len(data.units),"Incomplete membership map")
    manifest=dict(key=key,context=spec["context"],parent=spec["parent"],groups=results,
                  pilot=rec["digest"],forecast_columns=dict(q=lm.Q,p=lm.P),cutoff=END,formal=False,
                  exposed=True,empty_cusips=len(data.groups)-len(data.units))
    def finish(tmp):
        storage.write(tmp/"manifest.json",manifest)
        storage.write(tmp/"first_run.json",run_log)
        seal(tmp,dict(key=key,manifest=storage.digest(manifest)))
    storage.publish(safe_child(tr,"complete"),finish)
    check(tr/"complete",key=key,manifest=storage.digest(manifest))
    return run_log


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["pilot","run"])
    parser.add_argument("context")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    meter=JobMeter()
    with threadpool_limits(limits=1):
        spec=bank.specification(args.context)
        with study.track(SCOPE,"fit",dict(spec,action=args.action)) as trial:
            trial.result=run(spec,args,meter,trial)
            print("receipt",trial.result,flush=True)


if __name__=="__main__":
    main()
