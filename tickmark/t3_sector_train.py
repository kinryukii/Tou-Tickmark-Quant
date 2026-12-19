"""Registered expanding-window industry fits. Historical development only."""
import argparse
import json
import platform
import shutil
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from threadpoolctl import threadpool_limits

from . import (data, storage, study, t3_sector_estimators as models,
               t3_sector_inputs as inputs, t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter


def experiment(layout,reference):
    source=inputs.identity(layout,reference)
    dest=layout.path("results","development","t3",plan.NAME,"inputs",storage.digest(source))
    meta=inputs.verified(dest,source)
    spec={"protocol":plan.RULES,"source":storage.digest(source),"panel":meta["sha256"],
          "data":meta["version"], "fixed":reference,
          "code":[storage.file_hash(m) for m in (plan.__file__,models.__file__,__file__)],
          "libraries":[platform.python_version(),np.__version__,sklearn.__version__,joblib.__version__,pa.__version__]}
    key=storage.digest({"stage":"fit","spec":spec})
    roots={r:layout.path(r,"development","t3",plan.NAME,key) for r in ("results","training")}
    return key,spec,dest,meta,roots


def checked(folder,file,key,origin):
    ref=storage.read(safe_child(folder,"receipt.json"))
    f=safe_child(folder,file)
    if (ref["fit"]!=key or ref["origin"]!=origin or ref["sha256"]!=storage.file_hash(f)
            or ref["bytes"]!=f.stat().st_size):
        raise ValueError("Incompatible or damaged development checkpoint")
    return ref


def forecasts(panel,start,ids,scores,key):
    ii=pa.array(ids,type=pa.int64())
    result=panel.table.select(["sample_id","asset","benchmark","decision_at","feature_at",
                               "available_at","end_at","rank"]).take(ii).append_column("panel_row",ii)
    short=panel.sector[ids]==panel.code[plan.SHORT]
    for arm,y in scores.items():
        invalid=~np.isfinite(y)
        reason=np.full(len(ids),None,object)
        long=arm in ("H8","H34","H32")
        eligible=panel.joint[ids] if long else panel.valid[ids]
        reason[invalid]="fit_support"
        reason[invalid & ~eligible]="missing_long_window" if long else "missing_features"
        if arm!="J":
            reason[short]="short_model_only"
        result=result.append_column(arm,pa.array(y,mask=invalid,type=pa.float64()))
        result=result.append_column(arm+"_reason",pa.array(reason,type=pa.string()))
    return result.replace_schema_metadata({"data":panel.version,"unit":"decimal_excess_return",
        "fit":key,"origin":panel.origin(start),"identity":"panel_row+sample_id on shared input",
        "arms":storage.encode({s:plan.arms(s) for s in plan.ACTIVE})})


def checkpoint(panel,start,roots,key,verify=False):
    terminal=start==len(panel.days)
    tag="terminal" if terminal else panel.days[start]
    origin=panel.origin(start)
    dest=safe_child(roots["training"],tag)
    oof=safe_child(roots["results"],tag)
    new=0
    saved={}
    def build(folder):
        nonlocal new
        state=panel.train(start)
        pred=panel.predictions(start,state)
        f=folder/"fit.joblib"
        joblib.dump(state,f,compress=1)
        restored=joblib.load(f)
        ids,scores=panel.predictions(start,restored)
        if (not np.array_equal(ids,pred[0]) or any(not np.allclose(v,pred[1][a],rtol=0,atol=1e-12,equal_nan=True)
                                                     for a,v in scores.items())):
            raise ValueError("Failed prediction reload check")
        saved["pred"]=pred
        report={k:{"rows":v["support_rows"],"last_maturity":v["latest_maturity"],
                   "models":len(v["models"]),"width":len(v["columns"])} for k,v in state["estimators"].items()}
        new=sum(row["models"] for row in report.values())
        ref=dict(fit=key,origin=origin,sha256=storage.file_hash(f),bytes=f.stat().st_size,models=report,
                 stats=state["stats"],reload_atol=1e-12,terminal=terminal,regressors=new,
                 bindings={s+"/"+arm:binding[0] for (s,arm),binding in state["bindings"].items()})
        storage.write(folder/"receipt.json",ref)
    if not verify:
        storage.publish(dest,build)
    fit=checked(dest,"fit.joblib",key,origin)
    if any(v["last_maturity"]>=origin for v in fit["models"].values()):
        raise ValueError("Unmatured fold")
    record={"window":tag,"fit_receipt":storage.file_hash(dest/"receipt.json"),"regressors":fit["regressors"]}
    created=0
    if not terminal:
        def write_oof(folder):
            pred=saved.get("pred")
            if pred is None:
                state=joblib.load(dest/"fit.joblib")
                pred=panel.predictions(start,state)
            ids,scores=pred
            file=folder/"oof.parquet"
            table=forecasts(panel,start,ids,scores,key)
            pq.write_table(table,file,compression="zstd")
            storage.write(folder/"receipt.json",dict(fit=key,origin=origin,sha256=storage.file_hash(file),
                bytes=file.stat().st_size,rows=len(ids),fit_receipt=record["fit_receipt"],
                valid={a:int(np.isfinite(v).sum()) for a,v in scores.items()}))
        if not verify:
            created=int(storage.publish(oof,write_oof))
        ref=checked(oof,"oof.parquet",key,origin)
        expected=int((panel.trade & (panel.day>=start) & (panel.day<start+plan.BLOCK)).sum())
        if ref["fit_receipt"]!=record["fit_receipt"] or ref["rows"]!=expected:
            raise ValueError("Mismatch of score and training fold")
        record.update(oof_receipt=storage.file_hash(oof/"receipt.json"),rows=expected)
    return record,new,created


def verified_manifest(roots,key):
    folder=safe_child(roots["training"],"summary")
    value=storage.read(safe_child(folder,"fit.json"))
    identity=storage.digest(value)
    if value["fit"]!=key or storage.read(safe_child(folder,"identity.json"))!={"digest":identity}:
        raise ValueError("Incomplete fit")
    return value


def run(layout,reference,meter,verify=False):
    return run_experiment(layout,experiment(layout,reference),meter,verify)


def run_experiment(layout,registered,meter,verify=False):
    key,spec,dest,meta,roots=registered
    if (spec["protocol"]["target"]!="T3" or spec["protocol"]["cutoff_exclusive"]!=data.HARD_STOP
            or spec["panel"]!=meta["sha256"] or spec["data"]!=meta["version"]
            or storage.file_hash(safe_child(dest,"panel.parquet"))!=spec["panel"]):
        raise ValueError("Inconsistent registered sector panel")
    with study.track(layout.scope("training","development"),"fit",spec) as trial, threadpool_limits(limits=1):
        if trial.key!=key:
            raise ValueError("Registration identity mismatch")
        print("registered",key,trial.attempt,trial.classification,flush=True)
        table=pq.read_table(dest/"panel.parquet",use_threads=False)
        panel=models.Panel(table,meta)
        panel.version=meta["version"]
        stages=[*panel.starts,len(panel.days)]
        folds={}
        new_models=new_predictions=0
        # Exercise the most data-intensive outer fit once, keep it, then visit the rest in order.
        for i,start in enumerate([panel.starts[-1],*panel.starts[:-1],len(panel.days)]):
            record,n,p=checkpoint(panel,start,roots,key,verify)
            folds[start]=record
            new_models+=n
            new_predictions+=p
            if not i and n:
                sample=meter.snapshot()
                peak=sample["job_peak_commit_bytes"] or sample["process_peak_working_set_bytes"]
                free=shutil.disk_usage(roots["training"]).free
                estimate=sum(storage.tree_bytes(safe_child(f,record["window"])) for f in roots.values())*len(stages)
                probe=dict(measure=sample,threads=1,concurrent_folds=1,estimated_bytes=estimate,disk_free=free,
                           projected_seconds=sample["elapsed_s"]*len(stages),window=record["window"])
                storage.publish(safe_child(roots["training"],"probe"),lambda f:storage.write(f/"budget.json",probe))
                print("probe",json.dumps(probe),flush=True)
                if sample["system_available_physical_bytes"]<peak or free<2*estimate:
                    raise RuntimeError("Insufficient memory or storage for serial folds")
            if not verify and ((i+1)%5==0 or i+1==len(stages)):
                print("progress",i+1,len(stages),new_models,new_predictions,meter.snapshot()["elapsed_s"],flush=True)
        manifest={"fit":key,"input":spec["source"],"version":meta["version"],"spec":spec,
                  "folds":[folds[s] for s in stages],"rows":sum(r.get("rows",0) for r in folds.values()),
                  "regressors":sum(r["regressors"] for r in folds.values())}
        def finish(folder):
            storage.write(folder/"fit.json",manifest)
            storage.write(folder/"identity.json",{"digest":storage.digest(manifest)})
        if not verify:
            storage.publish(safe_child(roots["training"],"summary"),finish)
        if storage.digest(verified_manifest(roots,key))!=storage.digest(manifest):
            raise ValueError("Mismatch of manifest and checkpoints")
        trial.result={"fit":key,"manifest":storage.digest(manifest),"input":spec["source"],"rows":manifest["rows"],
            "outer_folds":len(panel.starts),"regressors":manifest["regressors"],"new_fits":new_models,
            "new_oof":new_predictions,"bytes":{r:storage.tree_bytes(f) for r,f in roots.items()},
            "resources":meter.snapshot()}
        print(json.dumps(trial.result),flush=True)
        return trial.result


if __name__=="__main__":
    from . import pipeline
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Development cutoff mismatch")
    run(pipeline.LAYOUT,args.reference,JobMeter(),args.verify)
