"""Check signed drawdowns and A2 column order against the T3 magnitude convention.

Only the 32-column HGB is fit here. Immutable H8 / H34 / magnitude predictions are reused.
This is an explanatory check after exposure, not an additional candidate.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (data, storage, study, t3_sector_train as training, t3_sector_estimators as models,
               t3_sector_continuity as repair, t3_sector_plan as plan, t3_sector_compare as compare,
               t3_rff_evaluation as evaluation)
from .layout import safe_child
from .resources import JobMeter

NAME="sector-a2-order-check-v1"
SEQUENCE=(*range(21),21,24,22,25,23,26,*range(27,32))
ORIGINAL=(*(f"ret_{n}d" for n in (1,3,5,10,20,40,60,120)),
          *(f"price_vs_ma{n}" for n in (10,20,50,120)),
          "ma10_vs_ma20","ma20_vs_ma50","ma50_vs_ma120",
          *(f"realized_vol_{n}d" for n in (5,10,20,60)),"downside_vol_20d","upside_vol_20d",
          "distance_from_high_20d","distance_from_high_60d","distance_from_low_20d","distance_from_low_60d",
          "max_drawdown_20d","max_drawdown_60d","avg_volume_20d","avg_volume_60d","volume_ratio_5d_20d",
          "volume_ratio_20d_60d","avg_dollar_volume_20d")
NAMES=tuple(plan.ADAPTED[i] if j not in (25,26) else "signed_"+plan.ADAPTED[i] for j,i in enumerate(SEQUENCE))
RULE=dict(target="T3",design=NAME,cutoff_exclusive=data.HARD_STOP,scope="exposed_development_diagnostic",
          intended="A2 column order and nonpositive drawdowns; same segment TRI and volume ratios as T3",
          original=ORIGINAL,columns=NAMES,replacements=[28,29,32],sequence=SEQUENCE,
          train_on="same sector, H8 H34 H32 admitted dates and rows",cost=plan.ROUND_TRIP_BPS,
          attribution="A2 order minus prior magnitude; A2 order vs H8 / H34 on identical support",
          intervals="one-sided block bootstrap Bonferroni across 6 x 2, no selection",
          model=plan.PARAMS["hist"],only_score="H32",promotion=False)


def contract(path):
    if path.name!="a2_r1_feature_equation_contract.json" or path.stat().st_size>524288:
        raise ValueError("Use the frozen feature equations only")
    c=json.loads(path.read_text(encoding="utf-8-sig"))
    if (c["contract_id"]!="A2_R1_FEATURE_EQUATION_CONTRACT_R1" or tuple(c["feature_order"])!=ORIGINAL
        or c["max_required_observations"]!=121 or c["ambiguous_feature_count"]!=0
        or any(v["feature_name"]!=name or v["cross_sectional_transform"]!="NONE_RAW_STOCK_STATE_VALUE"
               for name,v in zip(ORIGINAL,c["features"],strict=True))
        or any("SIGNED_LE_ZERO" not in c["features"][k]["exact_equation"] for k in (25,26))):
        raise ValueError("Different legacy equations")
    return storage.file_hash(path)


def aligned(x):
    arr=x[:,SEQUENCE].copy()
    arr[:,25:27]*=-1
    if np.any(arr[:,25:27]>0):
        raise ValueError("Expected a drawdown magnitude on input")
    return arr


class AlignedPanel(models.Panel):
    def train(self,start):
        mask=self.fit_mask(start) & self.joint
        fits,bindings,stats={},{},{}
        for s in plan.PRIMARY:
            ids=np.flatnonzero(mask & (self.sector==self.code[s]))
            key=s+"/long"
            info,ok=models.support(self.day[ids])
            stats[key]=dict(info,admitted=ok)
            if not ok:
                continue
            w=models.weights(self.day[ids],self.sector[ids])
            obj=models.fit("hist",NAMES,self.x["bridge"][ids],self.y[ids],w)
            obj.update(support_rows=len(ids),latest_maturity=str(max(self.maturity[ids])))
            stats[key].update(last_maturity=obj["latest_maturity"])
            fits[key]=obj
            bindings[s,"H32"]=(key,"bridge",True)
        return dict(estimators=fits,bindings=bindings,stats=stats,origin=self.origin(start))


def completed(directory,key,original):
    ref=training.verified_manifest(directory,key)
    if ref["fit"]!=key or storage.digest(ref["spec"])!=storage.digest(original):
        raise ValueError("Different comparator fit")
    return ref


def run(layout,reference,delivery,equations,meter):
    oldkey,oldspec,folder,meta,base_dirs=training.experiment(layout,reference)
    fixkey,fixspec,_,_,proof,fix_dirs=repair.identity(layout,reference,delivery)
    m0,m1=completed(base_dirs,oldkey,oldspec),completed(fix_dirs,fixkey,fixspec)
    if [r["window"] for r in m0["folds"]]!=[r["window"] for r in m1["folds"]]:
        raise ValueError("Misaligned parent folds")
    spec=dict(protocol=RULE,implementation=storage.file_hash(__file__),parent=storage.digest(m0),
              corrected=storage.digest(m1),features=contract(equations),data=fixspec["data"],
              protocol_prior=storage.digest(plan.RULES))
    scope=layout.scope("training","development")
    with study.track(scope,"fit",spec) as fit,threadpool_limits(limits=1):
        print("legacy order",fit.key,fit.attempt,flush=True)
        loc={role:layout.path(role,"development","t3",NAME,fit.key) for role in ("training","results")}
        source=pq.read_table(folder/"panel.parquet",use_threads=False)
        table,check=repair.combine(safe_child(fix_dirs["results"],"input"),source,meta,proof)
        if check["sha256"]!=m1["patch"]:
            raise ValueError("Mismatched technology evidence")
        panel=AlignedPanel(table,meta)
        panel.version=spec["data"]
        panel.x["bridge"]=aligned(panel.x["bridge"])
        panel.trade &= panel.primary & panel.joint
        starts=panel.starts+[len(panel.days)]
        folds={}
        new=out=0
        for i in [len(starts)-2,*range(len(starts)-2),len(starts)-1]:
            start=starts[i]
            r,n,o=training.checkpoint(panel,start,loc,fit.key)
            folds[i]=r
            new+=n
            out+=o
            if i==len(starts)-2 and n:
                snap=meter.snapshot()
                size=sum(storage.tree_bytes(safe_child(root,r["window"])) for root in loc.values())*len(starts)
                free=shutil.disk_usage(loc["training"]).free
                budget=dict(resources=snap,estimated_bytes=size,free=free,threads=1,
                            projected_seconds=snap["elapsed_s"]*len(starts),fold_concurrency=1)
                storage.publish(safe_child(loc["training"],"probe"),lambda p:storage.write(p/"budget.json",budget))
                print("probe",json.dumps(budget),flush=True)
                if snap["system_available_physical_bytes"]<snap["job_peak_commit_bytes"] or free<2*size:
                    raise RuntimeError("Insufficient resources")
            current=storage.read(safe_child(loc["training"],r["window"],"receipt.json"))
            for prev,roots,roster in ((m0,base_dirs,[s for s in plan.PRIMARY if s!=repair.SECTOR]),
                                      (m1,fix_dirs,[repair.SECTOR])):
                f=safe_child(roots["training"],r["window"],"receipt.json")
                if storage.file_hash(f)!=prev["folds"][i]["fit_receipt"]:
                    raise ValueError("Stale reference model")
                actual=storage.read(f)
                for sector in roster:
                    key=sector+"/long"
                    if any(actual["stats"][key][k]!=v for k,v in current["stats"][key].items()):
                        raise ValueError("A2 training support differs")
        identity=dict(fit=fit.key,windows=storage.digest([folds[i] for i in range(len(starts))]),
                      regressors=sum(f["regressors"] for f in folds.values()))
        fit.result=dict(identity,new_fits=new,new_oof=out,resources=meter.snapshot())
        print("completed",json.dumps(fit.result),flush=True)
    cfg=dict(fit_identity=identity,protocol_id=storage.digest(RULE),
             versions=[storage.file_hash(m.__file__) for m in (compare,evaluation)])
    with study.track(scope,"evaluation",cfg,planned_fit=fit.key,weight=.5) as trial:
        dest=layout.path("results","development","t3",NAME,trial.key)
        def publish(d):
            def oof(p,root,i,columns):
                name=p["window"]
                directory=safe_child(root["results"],name)
                if storage.file_hash(directory/"receipt.json")!=p["oof_receipt"]:
                    raise ValueError("Mismatched OOF reference")
                meta=storage.read(directory/"receipt.json")
                f=directory/"oof.parquet"
                if storage.file_hash(f)!=meta["sha256"] or meta["fit_receipt"]!=p["fit_receipt"]:
                    raise ValueError("Changed score binding")
                return pq.read_table(f,columns=columns,use_threads=False).to_pylist()
            from collections import defaultdict
            days=panel.days[panel.start:]
            by_sector={s:defaultdict(list) for s in plan.PRIMARY}
            fields=["sample_id","benchmark","rank","asset","decision_at","own_return","y"]
            source=table.select(fields).to_pylist()
            for i in range(len(panel.starts)):
                archived={}
                for parent,dirs,tech in ((m0,base_dirs,False),(m1,fix_dirs,True)):
                    for r in oof(parent["folds"][i],dirs,i,["sample_id","benchmark","H8","H34","H32"]):
                        if (r["benchmark"]==repair.SECTOR)==tech and r["H32"] is not None:
                            if r["H8"] is None or r["H34"] is None:
                                raise ValueError("Unmatched bridge controls")
                            archived[r["sample_id"]]=r
                for row in oof(folds[i],loc,i,["sample_id","panel_row","H32"]):
                    r=source[row["panel_row"]]
                    if row["sample_id"]!=r["sample_id"]:
                        raise ValueError("Different sample")
                    if row["H32"] is None:
                        continue
                    old=archived.pop(row["sample_id"])
                    by_sector[r["benchmark"]][r["decision_at"][:10]].append(dict(r,legacy=row["H32"],
                        H8=old["H8"],H34=old["H34"],H32=old["H32"]))
                if archived:
                    raise ValueError("Legacy control coverage changed")
            sectors={}
            series={}
            for s,by_day in by_sector.items():
                arms=("legacy",*compare.BRIDGE)
                common=compare.support(by_day,arms)
                res,paths,_,paired=compare.compare(days,common,arms,[("legacy",a) for a in compare.BRIDGE])
                sectors[s]=res
                for a in ("H8","H34"):
                    series[s+"-"+a]=[r["net_bps"]["high"] if r["date"] in paired else None
                                     for r in paths["legacy-"+a]]
            bounds=evaluation._block_confidence(list(zip(*series.values(),strict=True)),list(series),plan.REPLICATES)
            storage.write(d/"comparison.json",dict(identity=identity,trial=trial.key,data=spec["data"],
                          sectors=sectors,intervals=bounds,protocol=RULE))
        fresh=storage.publish(dest,publish)
        report=storage.read(dest/"comparison.json")
        if report["identity"]!=identity or report["trial"]!=trial.key:
            raise ValueError("Unbound comparison")
        trial.result=dict(evaluation=trial.key,fresh=fresh,report=str(dest/"comparison.json"),
            sha256=storage.file_hash(dest/"comparison.json"),resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


if __name__=="__main__":
    from . import pipeline
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference",required=True)
    ap.add_argument("--delivery",required=True)
    ap.add_argument("--equations",required=True,type=Path)
    args=ap.parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Wrong cutoff")
    run(pipeline.LAYOUT,args.reference,args.delivery,args.equations,JobMeter())
