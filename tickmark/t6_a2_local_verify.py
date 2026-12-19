"""Reload independent parameter banks and reissue every eligible historical forecast."""
import argparse
from collections import Counter
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from . import storage,study,t6_a2_local_selection as routing,t6_a2_local_models as lm,t6_a2_local_bank as bank
from .t6_a2_local_plan import (SCOPE,END,PROTOCOL,check,seal,path,deps,require,FIELDS)
from .resources import JobMeter
from .layout import safe_child


def verify_spec(route):
    tr=path("training","routing",route)
    rec=check(tr,key=route)
    spec=storage.read(tr/"rules.json")["spec"]
    run=spec["local"]
    manifest,digest=routing.ready(run)
    require(storage.digest(routing.id_spec(run,digest))==storage.digest(spec)==route,"Changed routing code")
    f=check(path("results","routing",route),key=route,run=run,weight=rec["digest"])
    return dict(protocol_id=storage.digest(PROTOCOL),fit_identity=dict(run=run,digest=digest,routing=route,
                weight=rec["digest"],prediction=f["digest"]),action="independent replay and maturity audit",
                implementation=deps("verify")),manifest


def assert_values(actual,expected):
    require(set(actual)==set(expected),"Incomplete output columns")
    for name,v in actual.items():
        z=expected[name]
        if not np.array_equal(v,z,equal_nan=True):
            np.testing.assert_allclose(v,z,atol=2.e-12,rtol=1.e-12,equal_nan=True,err_msg=name)


def verify_local(data,manifest,name):
    run=manifest["key"]
    p=data.p
    u=lm.Unit(data,name)
    models,train=bank.weights(run,u)
    decisions=bank.unpack(safe_child(bank.locations(run)[0],"decision",name,"choices.json.gz"))
    ids,saved=routing.checked_unit(data,manifest,name)
    require(set(decisions)==set(models) and np.array_equal(ids,u.ids),"Incomplete unit")
    counts=Counter()
    seconds=Counter()
    high=0.
    gradients=0.
    ncert=0
    final={}
    for s,t in u.blocks:
        model=models[str(s)]
        for h,task in ((1,"q"),(5,"p")):
            entry=model[task]
            sup=entry["support"]
            rows=u.mature(s,h)
            actual=u.support(rows,h)
            require(sup==actual and (not len(rows) or u.d[rows[-1]]+h<s),"Unit label purge failure")
            require(("F3" in entry["heads"])==sup["admit"],"Invented or missing eligible fit")
            for k,check_gate in entry["checks"].items():
                x=(u.mature(s,h,window=504) if k=="recent" else u.mature(s,h,k))
                require(u.support(x,h)==check_gate,"Partial support mismatch")
            seconds.update(entry.get("seconds",{}))
            for k,obj in entry["heads"].items():
                if isinstance(obj,dict) and "same" in obj:
                    require(k=="recent" and "light" in entry["heads"] and
                            np.array_equal(rows,u.mature(s,h,window=504)),"Unsafe fitted model reuse")
                    continue
                typ=k if k in FIELDS else "F3"
                require(entry["checks"].get(k,sup)["admit"],"Head lacks support")
                if k in ("elastic","weak","light","recent"):
                    require(sup["dates"]>=250,"Alternative requires 250 dates")
                if k=="tree":
                    require(sup["dates"]>=500,"Tree support")
                    counts[task+"_tree"]+=3 if h==1 else 1
                    continue
                require(len(obj["center"])==len(FIELDS[typ]) and min(obj["scale"])>0,"Scaler mismatch")
                if h==1:
                    for v in obj["checks"]:
                        high=max(high,v["duality_gap"])
                        ncert+=1
                    counts["q_linear"]+=3
                else:
                    gradients=max(gradients,obj["checks"]["gradient_max"])
                    counts["p_elastic" if k=="elastic" else "p_linear"]+=1
            if "severity" in entry:
                info=entry["severity"]
                require(sup["dates"]>=250 and info["events"]==int(u.event[rows].sum())>=20 and
                        info["dates"]>=10,"Conditional support")
                for v in info["checks"]:
                    high=max(high,v["duality_gap"])
                    ncert+=1
                counts["severity"]+=2
            if "model" in entry.get("recurrence",{}):
                rec=entry["recurrence"]
                require(rec["windows"]==int(u.mark[rows].sum())>=100 and rec["events"]>=20
                        and rec["event_dates"]>=10,"Recovery support")
                gradients=max(gradients,rec["model"]["checks"]["gradient_max"])
                counts["survival"]+=1
            if s==len(p.days):
                final[task]=dict(support=sup,heads=sorted(entry["heads"]),chosen=decisions[str(s)][task],
                                 checks=entry["checks"])
                if h==5:
                    final["recovery"]={k:v for k,v in entry["recurrence"].items() if k!="model"}
                    final["severity"]=entry.get("severity",{}).get("events",0)
                    final["calibration"]=decisions[str(s)]["calibration"]
        adj=decisions[str(s)]["calibration"]
        if adj["fit_rows"]:
            require(adj["latest_label_maturity_ns"]<int(p.clock[s]) if s<len(p.days)
                    else adj["latest_label_maturity_ns"]<=int(p.clock[-1]),"Unmatured calibration")
            counts["intercepts"]+=int(adj["status"]=="fit")
    require(high<=lm.fit.risk.PINBALL_DUAL_GAP and gradients<=2.e-6,"Optimizer tolerance")
    raw=lm.forecast_unit(u,models)
    again=lm.decisions(u,models,raw)
    for s,v in decisions.items():
        for task in ("q","p"):
            a,b=v[task],again[s][task]
            require((a is None and b is None) or
                    (a["head"]==b["head"] and abs(a["delta"]-b["delta"])<=1e-12 and a["days"]==b["days"]),
                    "Decision replay mismatch")
        require(v["calibration"]["fit_rows"]==again[s]["calibration"]["fit_rows"] and
                abs(v["calibration"]["intercept"]-again[s]["calibration"]["intercept"])<=1.e-10,
                "Calibration replay mismatch")
    predicted=lm.apply_decisions(u,raw,again)
    assert_values(predicted,{k:v for k,v in saved.items() if k!="row"})
    if len(ids):
        # Serialization smoke only, never report the full-history model's in-sample error.
        f=models[str(len(p.days))]
        sample=slice(0,min(3,len(ids)))
        smoke=lm.new_forecasts(len(ids))
        lm.forecast_head(u,sample,1,f["q"],smoke)
        lm.forecast_head(u,sample,5,f["p"],smoke)
        for task in ("q","p"):
            if final[task]["support"]["admit"]:
                require(np.isfinite(smoke[task][sample,1]).all(),"Final dry inference failed")
    return dict(final=final,fits=dict(counts),certificate_count=ncert,max_gap=high,max_gradient=gradients,
                block_count=len(u.blocks),replay_rows=len(ids),outer_rows=int((u.d>=data.edge).sum()),
                fit_seconds=dict(seconds),weight=manifest["groups"][name]["weight"])


def run(route):
    meter=JobMeter()
    spec,manifest=verify_spec(route)
    key=storage.digest(spec)
    dest=path("results","verification",key)
    with study.track(SCOPE,"evaluation",spec) as ev:
        def build(tmp):
            data=lm.Inputs(manifest["context"])
            units={}
            progress=perf_counter()
            for j,name in enumerate(data.units,1):
                units[name]=verify_local(data,manifest,name)
                if perf_counter()-progress>40:
                    print("verified",j,"of",len(data.units),flush=True)
                    progress=perf_counter()
            base=routing.parent(data)
            rows=routing.direct(data,manifest)
            rules,final=routing.select(data,base,rows)
            tr=path("training","routing",route)
            expected=storage.read(tr/"rules.json")
            require(expected["units"]==["pooled_D"]+data.units and final==expected["final"],"Final rules changed")
            with np.load(tr/"decision.npz",allow_pickle=False) as old:
                assert_values(rules,dict(old))
            pred=routing.predict(data,base,rows,rules)
            with np.load(path("results","routing",route)/"forecasts.npz",allow_pickle=False) as old:
                assert_values(pred,dict(old))
            result=dict(by_group=units,spec=spec,groups=len(units),outer=len(data.active),
                        certificates=sum(z["certificate_count"] for z in units.values()),
                        max_gap=max(z["max_gap"] for z in units.values()),
                        max_gradient=max(z["max_gradient"] for z in units.values()))
            storage.write(tmp/"replay.json",result)
            seal(tmp,dict(key=key,route=route,trial=ev.key,groups=len(units),
                          outer=len(data.active),max_gap=result["max_gap"],certs=result["certificates"]))
        fresh=storage.publish(dest,build)
        r=check(dest,key=key,route=route)
        ev.result=dict(key=key,digest=r["digest"],new=fresh,resources=meter.snapshot())
        print("verified",ev.result,"checks",r["fields"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("routing")
    with threadpool_limits(limits=1):
        run(cli.parse_args().routing)
