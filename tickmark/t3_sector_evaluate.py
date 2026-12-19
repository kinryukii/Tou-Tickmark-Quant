"""Evaluate saved rolling sector fits on historical development calendars only."""
import argparse
from collections import defaultdict
import json

import numpy as np
import pyarrow.parquet as pq

from . import (data, storage, study, t3_common_ab, t3_direction_evaluation,
               t3_dual_label_evaluation, t3_sector_compare as cm, t3_sector_plan as plan,
               t3_sector_train as training)
from .layout import safe_child
from .resources import JobMeter


def fold_comparator(row):
    if row["EN8"] is None or row["Tree8"] is None:
        return None
    return .5*(row["EN8"]+row["Tree8"])


def inputs(folder,meta,roots,manifest,*,source=None,active=plan.ACTIVE):
    """Link by both immutable row and sample id. Never join on a future outcome."""
    days=[d for d in sorted(meta["calendar"]) if d>=plan.OUTER]
    groups={s:defaultdict(list) for s in active}
    thresholds={s:{} for s in active}
    fields=["sample_id","own_return","y","fixed","rs20","enhanced","trade_eligible"]
    panel=(pq.read_table(folder/"panel.parquet",columns=fields,use_threads=False)
           if source is None else source.select(fields))
    folds=manifest["folds"]
    starts=days[::plan.BLOCK]
    if [f["window"] for f in folds]!=[*starts,"terminal"]:
        raise ValueError("Missing or unexpected window")
    observed=set()
    fit_key=manifest["fit"]
    for i,fold in enumerate(folds):
        train=safe_child(roots["training"],fold["window"])
        origin=(meta["calendar"][fold["window"]] if i<len(starts) else data.HARD_STOP+"T00:00:00+00:00")
        ref=training.checked(train,"fit.joblib",fit_key,origin)
        if (fold["fit_receipt"]!=storage.file_hash(train/"receipt.json")
                or any(r["last_maturity"]>=origin for r in ref["models"].values())):
            raise ValueError("Stale fold receipt or leaked training labels")
        for s in plan.PRIMARY:
            bindings=ref["bindings"]
            h=[bindings.get(s+"/"+a) for a in cm.BRIDGE]
            if any(h) and (not all(h) or len({ref["models"][k]["rows"] for k in h})!=1):
                raise ValueError("Unmatched bridge fit")
        if i==len(starts):
            break
        valid=days[i*plan.BLOCK:(i+1)*plan.BLOCK]
        for s in active:
            for d in valid:
                thresholds[s][d]=ref["stats"][s+"/main"]
        path=safe_child(roots["results"],fold["window"])
        scores=training.checked(path,"oof.parquet",fit_key,origin)
        if (scores["fit_receipt"]!=fold["fit_receipt"]
                or storage.file_hash(path/"receipt.json")!=fold["oof_receipt"]):
            raise ValueError("Unlinked predictions")
        table=pq.read_table(path/"oof.parquet",use_threads=False)
        linked=panel.take(table["panel_row"])
        if not linked["sample_id"].equals(table["sample_id"]):
            raise ValueError("OOF/panel sample mismatch")
        for row,src in zip(table.to_pylist(),linked.to_pylist(),strict=True):
            s=row["benchmark"]
            d=row["decision_at"][:10]
            if (s not in active or d not in valid or row["sample_id"] in observed or not src["trade_eligible"]
                    or not row["decision_at"]<row["available_at"]<row["end_at"]<data.HARD_STOP
                    or not 1<=row["rank"]<=plan.direction.TRADE_RANK):
                raise ValueError("Unexpected OOF key, clock or eligibility")
            observed.add(row["sample_id"])
            for arm in plan.arms(s):
                if ((row[arm] is None)==(row[arm+"_reason"] is None)
                    or (row[arm] is not None and (not np.isfinite(row[arm]) or not row["feature_at"]
                                                 or row["feature_at"]>row["decision_at"]))):
                    raise ValueError("Invalid feature clock, forecast or missing code")
            x=src.pop("enhanced")
            if manifest.get("spec",{}).get("comparison_AB")=="same_fold_en8_tree8" and s!=plan.SHORT:
                if src["fixed"] is not None:
                    raise ValueError("Mixed legacy and newly fitted comparators")
                src["fixed"]=fold_comparator(row)
            groups[s][d].append({**src,**row,"vol":x[plan.BASE.index("volatility_20")] if x else None})
    if len(observed)!=manifest["rows"]:
        raise ValueError("Incomplete OOF panel")
    return days,groups,thresholds


def diagnostic(calendar,days,arms,pairs):
    common=cm.support(days,arms)
    return cm.compare(calendar,common,arms,pairs)[0]


def aligned_ab(calendar,days):
    # Same fold clocks, weights and support for both heads. This is not the legacy A/B run.
    local={}
    for d,rows in days.items():
        local[d]=[dict(r,localAB=fold_comparator(r)) for r in rows
                  if r["EN8"] is not None and r["Tree8"] is not None]
    return diagnostic(calendar,local,("J","localAB","rs20"),[("J","localAB"),("J","rs20")])


def analyze(calendar,s,days,thresholds):
    short=s==plan.SHORT
    refs=("rs20",) if short else cm.PRICE_KEYS
    arms=("J",*refs)
    group=cm.support(days,arms)
    joint,paths,picks,paired=cm.compare(calendar,group,arms,[("J",a) for a in refs])
    series={}
    daily=[]
    for d in calendar:
        if d in group:
            daily.append(dict(day=d,industry=s,eligible=len(group[d]),paired=d in paired,
                selection={k:v[d].asset for k,v in picks.items()},
                outcome={k:dict(own=v[d].own,excess=v[d].relative) for k,v in picks.items()}))
    diag={}
    for a in refs:
        path=paths["J-"+a]
        diag[a]=cm.attribution(calendar,group,s,a,path,picks,paired)
        series[s+"/"+a]=[r["net_bps"]["high"] if r["date"] in paired else None for r in path]
        for row,r in zip(daily,(x for x in path if x["slots"]),strict=True):
            if r["date"]!=row["day"]:
                raise ValueError("Mismatched calendar")
            row[a]=dict(gross=r["gross_bps"],switches=r["switches"],net=r["net_bps"])
    valid=cm.support(days,["J"])
    coverage={a:{"slots":len(cm.support(days,[a])),
                 "scored":sum(r[a] is not None for rows in days.values() for r in rows)}
              for a in (*plan.arms(s),*refs)}
    random=cm.compare(calendar,group,("J","random"),[("J","random")])[0]
    result={"coverage":coverage,"trade_candidates":sum(map(len,days.values())),
            "candidate_days":len(days),"main":joint,"attribution":diag,
            "admitted_main":sum(thresholds[d]["admitted"] for d in calendar[::plan.BLOCK]),
            "tails":cm.tails(days,thresholds,picks),"ranking":cm.rank_metrics(group,picks,paired),
            "random_control":random,"observed_J_only":sum(1 for rows in valid.values()
                if cm.pick([cm.candidate(r,"J") for r in rows],"J").relative is not None)}
    if short:
        return result,series,daily
    fixed=cm.support(days,["fixed"])
    fallback=cm.compare(calendar,fixed,("J","fixed"),[("J","fixed")],fallback=True)[0]
    ab_shared=len(cm.support(days,("fixed","J")))
    factorial=diagnostic(calendar,days,cm.FACTORIAL,
        [("L","P"),("F","L"),("M","L"),("J","L"),("J","F"),("J","M")])
    delta=factorial["delta"]
    interaction={k:delta["J-M"][k]-delta["F-L"][k] if factorial["paired"] else None
                 for k in ("gross","normal","high")}
    result.update(fallback=fallback,aligned_ab=aligned_ab(calendar,days),coverage_vs_fixed=ab_shared/len(fixed) if fixed else None,
                  fixed_shared=ab_shared,factorial=factorial,interaction=interaction,
                  matched_8_34=diagnostic(calendar,days,("EN8","EN34","Tree8","Tree34"),
                                        [("EN34","EN8"),("Tree34","Tree8")]),
                  bridge=diagnostic(calendar,days,cm.BRIDGE,[("H32","H8"),("H32","H34"),("H34","H8")]),
                  two_way={a:diagnostic(calendar,days,("J",a),[("J",a)]) for a in refs})
    return result,series,daily


def gates(s,r,intervals):
    g=plan.GATE
    delta=r["main"]["delta"]
    why=[]
    years=[]
    for a in cm.PRICE_KEYS:
        stats=delta["J-"+a]
        attribution=r["attribution"][a]
        if stats["days"]<g["paired"] or stats["different"]<g["changes"]:
            why.append(a+":support")
        if any(stats[c] is None or stats[c]<=0 for c in cm.COSTS):
            why.append(a+":net")
        lower=intervals[s+"/"+a]["lower"]
        if lower is None or lower<=0:
            why.append(a+":joint_bound")
        leave=attribution["leave_top_out"]
        if not leave or leave["high"] is None or leave["high"]<=0:
            why.append(a+":concentration")
        years.append({k for k,x in attribution["years"].items() if x["days"]>=g["year_pairs"] and x["high"]>0})
    if len(set.intersection(*years))<g["years"]:
        why.append("positive_years")
    if (r["coverage_vs_fixed"] or 0)<g["coverage"]:
        why.append("coverage")
    if (r["fallback"]["delta"]["J-fixed"]["high"] or 0)<=0:
        why.append("fallback")
    if any(v is None or v<0 for v in (r["factorial"]["delta"]["J-"+m]["high"] for m in ("L","F","M"))):
        why.append("simpler_model")
    return why


def evaluate(layout,reference,meter,delivery=None):
    return evaluate_experiment(layout,training.experiment(layout,reference),meter,reference,delivery)


def evaluate_experiment(layout,registered,meter,reference=None,delivery=None):
    key,spec,folder,meta,roots=registered
    if (spec["protocol"]["cutoff_exclusive"]!=data.HARD_STOP or spec["panel"]!=meta["sha256"]
            or storage.file_hash(safe_child(folder,"panel.parquet"))!=spec["panel"]):
        raise ValueError("Unbound historical evaluation input")
    manifest=training.verified_manifest(roots,key)
    if storage.digest(spec)!=storage.digest(manifest["spec"]):
        raise ValueError("Incompatible fitted specification")
    primary_key=key
    if delivery:
        from . import t3_sector_continuity as patch
        key,extra,_,_,proof,patch_dirs=patch.identity(layout,reference,delivery)
        revised=training.verified_manifest(patch_dirs,key)
        if (extra["parent"]!=primary_key or storage.digest(extra)!=storage.digest(revised["spec"])):
            raise ValueError("Incompatible supplemental fit")
    else:
        revised=manifest
    cfg={"fit_identity":dict(fit=key,manifest=storage.digest(revised)),
         "parent_manifest":storage.digest(manifest),"continuity":delivery,
         "protocol_id":storage.digest(revised["spec"]["protocol"]),"cutoff":data.HARD_STOP,
         "pairing":"shared stocks before selection, shared observable top returns after, full calendar t-5",
         "risk":"predecision positive vol20 ratio <= 1.25; market beta and dollar liquidity not matched",
         "family":"six sectors and two controls, joint moving-block max-t",
         "versions":[storage.file_hash(m) for m in (__file__,cm.__file__,t3_common_ab.__file__,
                     t3_direction_evaluation.__file__,t3_dual_label_evaluation.__file__)]}
    if delivery:
        base_cfg=dict(cfg,fit_identity=dict(fit=primary_key,manifest=storage.digest(manifest)),
                      continuity=None,protocol_id=storage.digest(manifest["spec"]["protocol"]))
        parent_eval=storage.digest({"stage":"evaluation","spec":base_cfg})
        previous=layout.path("results","development","t3",plan.NAME,parent_eval)
        cfg["unchanged_industries"]={"evaluation":parent_eval,"sha256":storage.file_hash(previous/"evaluation.json")}
    with study.track(layout.scope("training","development"),"evaluation",cfg,planned_fit=key,weight=.5) as trial:
        print("evaluation",trial.key,trial.attempt,trial.classification,flush=True)
        domain=spec["protocol"]["design"] if spec.get("comparison_AB")=="same_fold_en8_tree8" else plan.NAME
        suffix=("development","t3",domain,trial.key)
        archive=layout.path("results",*suffix)
        analysis=layout.path("analysis",*suffix)
        def build(output):
            comparisons,sectors,decisions={},{},[]
            if delivery:
                original=pq.read_table(folder/"panel.parquet",use_threads=False)
                table,check=patch.combine(safe_child(patch_dirs["results"],"input"),original,meta,proof)
                if revised["patch"]!=check["sha256"]:
                    raise ValueError("Inconsistent technology patch")
                calendar,groups,threshold=inputs(folder,meta,patch_dirs,revised,source=table,active=(patch.SECTOR,))
                parent=storage.read(previous/"evaluation.json")
                if (parent["evaluation"]!=parent_eval or parent["fit"]!=primary_key
                    or parent["decisions"]!=storage.file_hash(previous/"decisions.jsonl")
                    or parent["start"]!=calendar[0] or parent["end"]!=calendar[-1]
                    or parent["sessions"]!=len(calendar)):
                    raise ValueError("Different parent evaluation or scoring calendar")
                sectors.update(parent["sectors"])
                loc={d:i for i,d in enumerate(calendar)}
                comparisons={s+"/"+a:[None]*len(calendar) for s in plan.PRIMARY for a in cm.PRICE_KEYS}
                for row in storage.read_lines(previous/"decisions.jsonl"):
                    if row["industry"] in (plan.SHORT,patch.SECTOR) or not row["paired"]:
                        continue
                    for a in cm.PRICE_KEYS:
                        comparisons[row["industry"]+"/"+a][loc[row["day"]]]=row[a]["net"]["high"]
            else:
                calendar,groups,threshold=inputs(folder,meta,roots,manifest)
            for s in groups:
                result,paths,daily=analyze(calendar,s,groups[s],threshold[s])
                if s!=plan.SHORT:
                    comparisons.update(paths)
                sectors[s]=result
                decisions.extend(daily)
            joint=cm.simultaneous(comparisons)
            main=joint[str(plan.RULES["bootstrap"]["main"])]["comparisons"]
            for s in plan.PRIMARY:
                sectors[s]["failed"]=gates(s,sectors[s],main)
            dest=output/"decisions.jsonl"
            storage.write_lines(dest,decisions)
            report={"fit":key,"parent":primary_key,"evaluation":trial.key,"data":revised["version"],
                    "input":meta["id"],"algorithm":cfg,"technology_only_patch":delivery,
                    "model_source":{s:key if delivery and s==patch.SECTOR else primary_key for s in plan.ACTIVE},
                    "classification":trial.classification,"start":calendar[0],"end":calendar[-1],
                    "sessions":len(calendar),"oof_rows":manifest["rows"],"sectors":sectors,"joint":joint,
                    "short":"diagnostic only","strict":False,"account":False,"formal_test":False,
                    "decisions":storage.file_hash(dest),"cost_bps":plan.ROUND_TRIP_BPS}
            storage.write(output/"evaluation.json",report)
        new=storage.publish(archive,build)
        report=storage.read(archive/"evaluation.json")
        if (report["fit"]!=key or report["evaluation"]!=trial.key
                or report["decisions"]!=storage.file_hash(archive/"decisions.jsonl")):
            raise ValueError("Stale evaluation")
        receipt=dict(fit=key,evaluation=trial.key,report=str(archive/"evaluation.json"),
                     sha256=storage.file_hash(archive/"evaluation.json"),classification=trial.classification,
                     conditional_pass=[s for s in plan.PRIMARY if not report["sectors"][s]["failed"]])
        added=storage.publish(analysis,lambda dest:storage.write(dest/"receipt.json",receipt))
        if storage.read(analysis/"receipt.json")!=receipt:
            raise ValueError("Changed report identity")
        trial.result={**receipt,"new_fits":0,"new_evaluation":new,"new_receipt":added,
                      "bytes":storage.tree_bytes(archive)+storage.tree_bytes(analysis),"resources":meter.snapshot()}
        print(json.dumps(trial.result),flush=True)
        return trial.result


if __name__=="__main__":
    from . import pipeline
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",required=True)
    p.add_argument("--delivery",help="Include a separately registered technology continuity repair")
    args=p.parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Incompatible cutoff")
    evaluate(pipeline.LAYOUT,args.reference,JobMeter(),args.delivery)
