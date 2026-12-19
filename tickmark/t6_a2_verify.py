"""Independent re-inference, causal split and denominator audit for saved T6 fits."""
from collections import Counter
import numpy as np
import pyarrow.parquet as pq

from . import storage, t6_a2_engine as eng, t6_a2_fit as fit, t6_a2_train as run
from .t6_a2_plan import (END, FEATURES, RECIPES, require, keyed, check)
from .layout import safe_child


def shocks(p,idx):
    path=keyed("results","panel",p.key)
    cols=["day","asset_id","next_gap"]
    tab=pq.ParquetFile(path/"universe.parquet").read(columns=cols,use_threads=False)
    d,a,g=[tab[k].to_numpy() for k in cols]
    require((np.bincount(d)==300).all() and np.all(d[1:]>=d[:-1]),"Membership denominator")
    shock={(int(x),int(t)+1) for t,x in zip(d[g<=-.05+1.e-12],a[g<=-.05+1.e-12])}
    # Check every complete label against all five underlying signed gaps, not just first hit.
    matrix=np.full((len(p.index["assets"]),len(p.days)),np.nan)
    matrix[a,d]=g
    good=idx[np.isfinite(p.y[idx])]
    vals=matrix[p.a[good,None],p.d[good,None]+np.arange(5)]
    np.testing.assert_allclose(np.maximum(0.,-vals.min(1)),p.y[good],atol=0.,rtol=0.)
    return shock


def load_run(key):
    out=keyed("training","runs",key)
    forecast=keyed("results","oof",key)
    check(out/"design",key=key)
    spec=storage.read(out/"design/spec.json")
    require(storage.digest(spec)==key and storage.digest(run.specification(spec["panel"]))==key,
            "Frozen design or dependencies changed")
    check(out/"frozen",run=key)
    freeze=storage.read(out/"frozen/choices.json")
    rec=check(out/"complete",run=key)
    manifest=storage.read(out/"complete/manifest.json")
    require(rec["fields"]["manifest"]==storage.digest(manifest) and
            check(out/"frozen",selection=storage.digest(freeze))["digest"]==manifest["freeze"]
            and manifest["panel"]==spec["panel"] and not manifest["formal"], "Unsealed run")
    return out,forecast,spec,freeze,manifest


def verify_head(model,p,fold,tag,inner,ref=None):
    start=fold["start"]
    require(model["fold"]==fold and set(model["heads"])==({"P"} if inner else set(FEATURES)),
            "Inconsistent feature sets")
    high=0.
    for k,head in model["heads"].items():
        report=model["support"][k]
        for h,y,label in ((1,p.gap,"overnight"),(5,p.y,"probability")):
            ok=(p.d<start-h)&np.isfinite(y)&p.ok[k]
            r=report[label]
            require(r["rows"]==int(ok.sum()) and r["dates"]==len(np.unique(p.d[ok])) and
                    (not ok.any() or r["mature_through"]==p.days[int(p.d[ok].max())+h]<fold["decision"]),
                    "Wrong label interval "+tag)
        require(report["q_admitted"]==("q" in head or "q_ref" in head) and
                report["p_admitted"]==("lr" in head), "Unsupported model")
        for name in ("q","lr","en"):
            if name in head:
                require(len(head[name]["center"])==len(FEATURES[k]),"Feature mismatch")
        if "q" in head:
            high=max(high,max(item["duality_gap"] for item in head["q"]["checks"]))
        if "q_ref" in head:
            require(ref is not None and ref["fold"]==fold and
                    ref["heads"]["P"]["q"]["penalty"]==model["choices"]["linear_q"]["penalty"],
                    "Reused offset mismatch")
    if model.get("severity"):
        high=max(high,max(item["duality_gap"] for item in model["severity"]["checks"]))
    require(high<=fit.risk.PINBALL_DUAL_GAP,"Uncertified quantile")
    rec=model.get("calibration",{})
    if rec.get("fit_rows"):
        require(rec["latest_label_maturity_ns"]<=int(p.clock[start-1]),"Future calibration label")
    return high


def verify(key,manifest,selection,p,out,forecast):
    inner,outer,final=eng.splits(p.days)
    plan=[]
    for recipe in RECIPES:
        for i,fold in enumerate(inner):
            plan.append(("inner-%02d-%02d"%(recipe["round"],i),fold,eng.choices_for(recipe)))
    plan.extend(("outer-%03d"%i,f,selection["chosen"]) for i,f in enumerate(outer))
    plan.append(("final",final,selection["chosen"]))
    require(set(manifest["units"])=={x[0] for x in plan},"Incomplete training path")
    checks=Counter()
    counts=Counter()
    preds=[]
    high=0.
    seconds=0.
    mem=0
    held={}
    cal={}
    final_details={}
    trained=[]
    for tag,fold,choices in plan:
        ref=manifest["units"][tag]
        folder=safe_child(out,tag)
        receipt=check(folder,id=ref["identity"])
        fields=receipt["fields"]
        record=fields["identity"]
        require(receipt["digest"]==ref["training"] and storage.digest(record)==ref["identity"]
                and record["run"]==key and record["choices"]==choices and record["fold"]==fold,
                "Fold identity mismatch "+tag)
        ids=p.at(fold)
        is_inner=tag.startswith("inner")
        stage="inner" if is_inner else ("final" if tag=="final" else "outer")
        checks[stage+"_folds"]+=1
        seconds+=fields["elapsed"]
        mem=max(mem,fields["resources"]["process_peak_working_set_bytes"])
        if "skip" in fields:
            require(len(ids)==0 and tag!="final" and "predictions" not in ref, "Skipped nonempty predictions")
            checks["empty_"+stage]+=1
            continue
        model=run.load_weights(folder)
        require(storage.digest(model)==fields["weights_digest"] and run.counts(model)==fields["fit_counts"],
                "Unverified weights")
        counts.update(fields["fit_counts"])
        old=None
        if record["reference"]:
            prior=record["reference"]
            refpath=safe_child(out,prior["ref"])
            require(check(refpath)["digest"]==prior["digest"],"Earlier weights changed")
            old=run.load_weights(refpath)
        high=max(high,verify_head(model,p,fold,tag,is_inner,old))
        history_key=choices["logistic"]["round"]
        history=cal.setdefault(history_key,[])
        if "calibration" in model:
            recovered=fit.calibration(history,fold["start"])
            require(abs(recovered["intercept"]-model["calibration"]["intercept"])<1.e-10 and
                    recovered["fit_rows"]==model["calibration"]["fit_rows"],"Calibration not from earlier OOF")
        if tag=="final":
            # Historical dry inference checks serialization only. Never score this in-sample output.
            ids=np.unique(np.r_[np.arange(min(12,len(p.d))),np.arange(len(p.d)-12,len(p.d)),
                                *(np.flatnonzero(p.ok[k])[-4:] for k in FEATURES)])
            smoke=eng.delivered(eng.predict(p,ids,model))
            require(np.isfinite(smoke["q_P"]).all() and np.isfinite(smoke["calibrated"]).all(),
                    "Invalid final artifact")
            final_details=dict(fit_counts=fields["fit_counts"],support=fields["support"],
                               calibration=fields["calibration"],recovery=fields["recovery"],
                               severity_events=model.get("severity",{}).get("events") if model.get("severity") else None,
                               dry_rows=len(ids),weights=fields["weights_digest"])
            continue
        if not is_inner:
            trained.append(fold["decision"])
        rs=safe_child(forecast,tag)
        receipt_p=check(rs,id=ref["identity"],training=ref["training"])
        require(receipt_p["digest"]==ref["predictions"] and len(ids)==ref["rows"],"Prediction seal")
        replay=eng.predict(p,ids,model,old)
        if not is_inner:
            eng.delivered(replay)
        with np.load(rs/"predictions.npz",allow_pickle=False) as values:
            require(values.files==list(replay),"Output names")
            for field,x in replay.items():
                expected=values[field]
                if not np.array_equal(x,expected,equal_nan=True):
                    np.testing.assert_allclose(x,expected,atol=2e-12,rtol=1e-12,equal_nan=True)
        history.append(p.history(ids,replay))
        checks[stage+"_replayed_rows"]+=len(ids)
        if not is_inner:
            preds.append(replay)
        else:
            rd=choices["logistic"]["round"]
            held.setdefault(rd,[]).append(eng.inner_metrics(p,replay,outer[0]["start"]))
    for rd,row in enumerate(selection["rounds"],1):
        scores=run.combine(held[rd])
        for k in scores:
            require(scores[k]["rows"]==row["metrics"][k]["rows"] and
                    abs((scores[k]["loss"] or 0.)-(row["metrics"][k]["loss"] or 0.))<1.e-12,
                    "Tuning results not reproducible")
    for k,r in selection["chosen"].items():
        candidates=[(v["metrics"][k]["loss"],v["recipe"]["round"]) for v in selection["rounds"]
                    if v["metrics"][k]["loss"] is not None]
        require(r["round"]==(min(candidates)[1] if candidates else 1),"Wrong optimizer choice")
    joined={k:np.concatenate([m[k] for m in preds]) for k in preds[0]}
    require(np.array_equal(joined["row"],np.flatnonzero(p.d>=outer[0]["start"])),
            "Missing future-unscored eligible rows")
    audit=dict(counts=dict(checks),total_fits=dict(counts),max_duality_gap=high,
               training_seconds=seconds,peak_working_set=mem,final=final_details,
               nonempty_outer=len(trained),earliest_outer=trained[0],latest_outer=trained[-1],
               time_boundary=END,passed=True)
    return joined,audit
