"""Repeat only affected technology fits after admission of continuous ETF history."""
import argparse
import json
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (data, storage, study, t3_sector_plan as plan, t3_sector_inputs as inputs,
               t3_sector_estimators as models, t3_sector_train as training, t3_sector_supply as supply)
from .layout import safe_child
from .resources import JobMeter

SECTOR="XLK"
NAME="sector-continuity-v1"


def identity(layout,reference,delivery):
    if len(delivery)!=64 or set(delivery)-set("0123456789abcdef"):
        raise ValueError("A development supply receipt is required")
    original,prior,folder,meta,_=training.experiment(layout,reference)
    path=layout.path("results","development","t3",supply.PROTOCOL,delivery,"evidence.json")
    proof=storage.read(path)
    if (proof["id"]!=delivery or proof["version"]!=meta["version"]
            or proof["protocol"]["cutoff"]!=data.HARD_STOP or not proof["prior_unchanged"]
            or proof["technology"]["clock"]!="historical_completed_bar_only"):
        raise ValueError("Different source scope")
    study_spec=dict(protocol={**plan.RULES,"design":NAME,"changed_industry":SECTOR,
                        "comparison":"new ETF vs earlier ETF; reuse unchanged sector fits, local equal EN8+Tree8, RS20, frozen AB overlap only",
                        "promotion":False},parent=original,prior=prior,
                    code=[storage.file_hash(s) for s in (__file__,supply.__file__)],
                    evidence=storage.file_hash(path),delivery=delivery,data=proof["new_historical_version"])
    key=storage.digest({"stage":"fit","spec":study_spec})
    dirs={r:layout.path(r,"development","t3",NAME,key) for r in ("training","results")}
    return key,study_spec,folder,meta,proof,dirs


def project(layout,original,meta,proof,dest):
    loaded,_=inputs.extension.load(layout.data,data.HARD_STOP,
              expected_inventory=meta["daily"]["input_inventory"],include_unclassified=True)
    manifest,cutoff,sessions,roster,prices=loaded
    raw,receipt=supply.raw_technology(layout.data,sessions,cutoff)
    version=storage.digest({"prior":manifest["version"],"raw_sector":receipt,
                            "overlay":storage.file_hash(supply.__file__)})
    if proof["technology"]!=receipt or proof["new_historical_version"]!=version:
        raise ValueError("Source changed since supply checks")
    corrected=supply.HistoricalOverlay(prices,raw,receipt["first"])
    # Retain all disclosed technology peers, including those outside the training ranks.
    # Other industries cannot enter this industry's trailing peer features.
    members={a:[r for r in records if r["benchmark"]==SECTOR] for a,records in roster.items()}
    change=(dict(manifest,version=version),cutoff,sessions,{a:r for a,r in members.items() if r},corrected)
    prior={r["sample_id"]:r for r in original.filter(pc.equal(original["benchmark"],SECTOR)).to_pylist()}
    records=[]
    for row in inputs.paths.iter_rows(change):
        if row["rank"]>plan.direction.TRAIN_RANK:
            continue
        old=prior.pop(row["sample_id"])
        if (not row["decision_at"]<row["available_at"]<row["end_at"]<cutoff
            or (row["y"] is not None and not row["end_at"]<=row["label_available_at"]<cutoff)
            or row["benchmark"]!=SECTOR or any(row[k]!=old[k] for k in
            ("rank","asset","decision_at","available_at","end_at","own_return","own_label_available_at"))):
            raise ValueError("Non-sector fields changed in an ETF-only repair")
        extra,adapted,why=inputs.extend(row,corrected)
        x=row["enhanced_features"]
        result={k:row[k] for k in (*inputs.FIELDS,"rank","trade_eligible","y","own_return")}
        result.update(rs20=row["strength20"],fixed=old["fixed"],extra=extra if adapted is None else [],
                      enhanced=list(x) if x is not None else None,adapted=adapted,adapted_reason=why,feature_at=row["decision_at"] if x is not None else None)
        if row["decision_at"][:10]<receipt["first"]:
            # A pre-change decision can have a five-session label ending after the change.
            horizon={"label_missing_reason","label_available_at","y"} if row["end_at"][:10]>=receipt["first"] else set()
            mismatch=[k for k in old if k not in horizon and old[k]!=result[k]]
            if mismatch:
                raise ValueError("Prior outcome or feature changed "+row["decision_at"][:10]+" "+",".join(mismatch))
        records.append(result)
    if prior:
        raise ValueError("Incomplete repaired technology roster")
    file=dest/"patch.parquet"
    pq.write_table(pa.Table.from_pylist(records,schema=inputs.SCHEMA),file,compression="zstd")
    counts={k:sum(r[k] is not None for r in records) for k in ("enhanced","adapted","rs20","fixed")}
    counts.update({k+"_mature":sum(r[k] is not None and r["y"] is not None for r in records)
                   for k in ("enhanced","adapted","rs20","fixed")})
    storage.write(dest/"receipt.json",dict(sha256=storage.file_hash(file),rows=len(records),
                  version=version,counts=counts,prior=meta["sha256"]))


def combine(directory,original,meta,proof):
    file=safe_child(directory,"patch.parquet")
    rec=storage.read(safe_child(directory,"receipt.json"))
    if (rec["prior"]!=meta["sha256"] or rec["version"]!=proof["new_historical_version"]
        or storage.file_hash(file)!=rec["sha256"]):
        raise ValueError("Unbound patched panel")
    patch=pq.read_table(file,use_threads=False)
    ids=pc.equal(original["benchmark"],SECTOR).to_numpy()
    if not original.filter(pa.array(ids))["sample_id"].equals(patch["sample_id"]):
        raise ValueError("Reordered development panel")
    order=np.arange(len(original))
    order[ids]=np.arange(len(patch))+len(original)
    table=pa.concat_tables([original,patch]).take(pa.array(order))
    return table,rec


class TechnologyPanel(models.Panel):
    def train(self,start):
        code=self.code
        try:
            self.code={SECTOR:code[SECTOR]}
            return super().train(start)
        finally:
            self.code=code


def run(layout,reference,delivery,meter):
    key,spec,folder,meta,proof,dirs=identity(layout,reference,delivery)
    with study.track(layout.scope("training","development"),"fit",spec) as trial,threadpool_limits(limits=1):
        print("registered",trial.key,trial.attempt,trial.classification,flush=True)
        if key!=trial.key:
            raise ValueError("Registration mismatch")
        original=pq.read_table(folder/"panel.parquet",use_threads=False)
        dest=safe_child(dirs["results"],"input")
        fresh=storage.publish(dest,lambda d:project(layout,original,meta,proof,d))
        table,rec=combine(dest,original,meta,proof)
        print("technology input",rec["counts"],flush=True)
        panel=TechnologyPanel(table,meta)
        panel.version=spec["data"]
        # Preserve the six-sector base-only P control. Only technology scores/weights change here.
        panel.trade &= panel.sector==panel.code[SECTOR]
        order=[panel.starts[-1],*panel.starts[:-1],len(panel.days)]
        folds={}
        new=outs=0
        tic=time.perf_counter()
        for i,start in enumerate(order):
            r,n,p=training.checkpoint(panel,start,dirs,key)
            folds[start]=r
            new+=n
            outs+=p
            if i==0 and n:
                resources=meter.snapshot()
                estimated=sum(storage.tree_bytes(safe_child(root,r["window"])) for root in dirs.values())*len(order)
                free=shutil.disk_usage(dirs["training"]).free
                check={"measured":resources,"disk_free":free,"estimated_bytes":estimated,
                       "projected_fit_seconds":(time.perf_counter()-tic)*len(order),"folds_in_parallel":1}
                print("probe",json.dumps(check),flush=True)
                storage.publish(safe_child(dirs["training"],"probe"),lambda d:storage.write(d/"budget.json",check))
                if (resources["system_available_physical_bytes"]<resources["job_peak_commit_bytes"]
                    or free<2*estimated):
                    raise RuntimeError("Cannot scale the technology recheck safely")
            if (i+1)%10==0:
                print("progress",i+1,len(order),new,outs,flush=True)
        manifest=dict(fit=key,version=spec["data"],folds=[folds[k] for k in sorted(folds)],
                      patch=rec["sha256"],spec=spec,rows=sum(r.get("rows",0) for r in folds.values()),
                      regressors=sum(r["regressors"] for r in folds.values()))
        def publish(d):
            storage.write(d/"fit.json",manifest)
            storage.write(d/"identity.json",{"digest":storage.digest(manifest)})
        storage.publish(safe_child(dirs["training"],"summary"),publish)
        if storage.digest(training.verified_manifest(dirs,key))!=storage.digest(manifest):
            raise ValueError("Summary changed")
        trial.result=dict(fit=key,input=rec["sha256"],manifest=storage.digest(manifest),new_input=fresh,
            new_fits=new,new_oof=outs,rows=manifest["rows"],regressors=manifest["regressors"],
            bytes={k:storage.tree_bytes(f) for k,f in dirs.items()},resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


if __name__=="__main__":
    from . import pipeline
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",required=True)
    p.add_argument("--delivery",required=True)
    args=p.parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Incompatible cutoff")
    run(pipeline.LAYOUT,args.reference,args.delivery,JobMeter())
