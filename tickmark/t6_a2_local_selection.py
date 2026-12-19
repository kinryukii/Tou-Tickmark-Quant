"""Per-asset, prequential comparison of separately fitted local heads and frozen pooled D."""
from collections import defaultdict
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage, study, t6_a2_local_bank as bank, t6_a2_local_models as lm,
               t6_a2_metrics as metrics)
from .t6_a2_local_plan import (check, seal, deps, code, require, SCOPE, END, T, PROTOCOL, path, parent_path)
from .layout import safe_child
from .resources import JobMeter

RULES=dict(pooled="Original D at the identical 20-session origin, no interpolated predictions",
    origin="Per unit and stock only where that membership was disclosed. Each asset has at most one row per date.",
    head="Among current direct local forecasts, compare date-mean paired loss against D on earlier "
         "co-observed mature predictions of the same asset and unit. Require >=60 distinct prior dates. "
         "Select only strictly lower loss, tie goes to pooled. No ex-post winners.",
    shrink="Convex blend n/(n+120) on selected group, complement on D. Never count fallback as local.",
    direct="Report all local predictions, no stacking. Overlapping technology themes in level summaries "
           "are resolved in alphabetical order by first available prediction, before any future outcome.",
    reference="one-day sorted pinball (.05/.90/.95), completed five-day shock Brier. Independent by horizon.")


def ready(run):
    tr,rs=bank.locations(run)
    check(tr/"design",key=run)
    spec=storage.read(tr/"design/spec.json")
    require(storage.digest(spec)==run==storage.digest(bank.specification(spec["context"])),"Source mismatch")
    m=check(tr/"complete",key=run)
    manifest=storage.read(tr/"complete/manifest.json")
    require(storage.digest(manifest)==m["fields"]["manifest"] and manifest["cutoff"]==END and
            not manifest["formal"] and manifest["context"]==spec["context"] and manifest["parent"]==spec["parent"],
            "Invalid independent fit manifest")
    return manifest,m["digest"]


def parent(data):
    tr=parent_path("training","runs",data.parent)
    rs=parent_path("results","oof",data.parent)
    record=check(tr/"complete",run=data.parent)
    meta=storage.read(tr/"complete/manifest.json")
    require(not meta["formal"] and meta["panel"]==data.p.key and
            record["fields"]["manifest"]==storage.digest(meta),"Pooled baseline mismatch")
    keys=("q_E","q_P","q_D","p_P","p_D","average","stock","tree_P","calibrated","severity","sev_base",
          "hazard","hazard_base")
    full={}
    seen=np.zeros(len(data.p.d),bool)
    outer=[(s,t) for s,t in zip(data.edges,data.edges[1:]) if s>=data.edge]
    for k,(s,t) in enumerate(outer):
        name="outer-%03d"%k
        refs=meta["units"][name]
        ids=np.flatnonzero((data.p.d>=s)&(data.p.d<t))
        require(len(ids)==refs["rows"],"Unequal validation support")
        train=check(safe_child(tr,name),id=refs["identity"])
        unit=train["fields"]["identity"]["fold"]
        require(train["digest"]==refs["training"] and (unit["start"],unit["stop"])==(s,t),
                "Nonmatching pooled origin")
        if not len(ids):
            continue
        folder=safe_child(rs,name)
        require(check(folder,id=refs["identity"],training=refs["training"])["digest"]==refs["predictions"],
                "Corrupted pooled forecasts")
        with np.load(folder/"predictions.npz",allow_pickle=False) as values:
            require(np.array_equal(values["row"],ids),"Pooled decision set")
            for col in keys:
                v=values[col]
                if col not in full:
                    full[col]=np.full((len(seen),*v.shape[1:]),np.nan)
                full[col][ids]=v
        seen[ids]=True
    require(np.array_equal(np.flatnonzero(seen),data.active) and np.isfinite(full["p_D"][seen]).all()
            and np.isfinite(full["q_D"][seen]).all(),"No matching shared D")
    return full


def checked_unit(data,manifest,name,fields=None):
    refs=manifest["groups"][name]
    tr,rs=bank.locations(manifest["key"])
    fit=check(safe_child(tr,"units",name))
    decisions=check(safe_child(tr,"decision",name),weight=refs["weight"],unit=name)
    raw=safe_child(rs,name)
    predictions=check(raw,decision=refs["choice"],unit=name)
    require((fit["digest"],decisions["digest"],predictions["digest"])==
            (refs["weight"],refs["choice"],refs["prediction"]),"Local training output changed")
    with np.load(raw/"local.npz",allow_pickle=False) as z:
        ids=z["row"]
        require(np.array_equal(ids,data.rows(name)),"Membership mismatch")
        out={k:z[k] for k in (z.files if fields is None else fields) if k!="row"}
    return ids,out


def direct(data,manifest):
    # Ignore unadmitted values instead of routing around them in the independent comparisons.
    rows={}
    for k,name in enumerate(data.units,1):
        ids,out=checked_unit(data,manifest,name,("q","p","q_choice","p_choice"))
        valid=data.p.d[ids]>=data.edge
        rows[k]=(ids[valid],lm.selected_values(out,"q")[valid],lm.selected_values(out,"p")[valid])
    return rows


def pair_history(d,origin,y,local,base,h):
    """At every origin compare only published forecasts whose full targets matured earlier."""
    if h==1:
        ok=np.isfinite(local).all(1)&np.isfinite(base).all(1)&np.isfinite(y)
        delta=metrics.quantile_loss(y[ok],local[ok])-metrics.quantile_loss(y[ok],base[ok])
    else:
        ok=np.isfinite(local)&np.isfinite(base)&np.isfinite(y)
        delta=(y[ok]-local[ok])**2-(y[ok]-base[ok])**2
    require((np.diff(d)>0).all(),"Repeated asset day")
    loc=np.searchsorted(d[ok]+h,origin,side="left")
    sums=np.r_[0.,np.cumsum(delta)]
    return loc,np.divide(sums[loc],loc,out=np.zeros(len(loc)),where=loc>0)


def select(data,base,rows):
    p=data.p
    n=len(p.d)
    require(len(data.units)<32767,"Too many routing keys")
    using=np.zeros((n,2),np.int16)
    counts=np.zeros((n,2),np.int32)
    best=np.zeros((n,2))
    origins=np.asarray(data.edges)[np.searchsorted(data.edges,p.d,"right")-1]
    # No final predictions are scored. Store rules only for classifications still known
    # at the final historical decision and flag stale histories separately.
    final={}
    for k,(ids,q,pred) in rows.items():
        if not len(ids):
            continue
        for a in np.unique(p.a[ids]):
            take=np.flatnonzero(p.a[ids]==a)
            i=ids[take]
            for col,h,observed,z,ref in ((0,1,p.gap,q,"q_D"),(1,5,p.event,pred,"p_D")):
                valid=np.isfinite(z[take,0] if col==0 else z[take])
                if not valid.any():
                    continue
                prior,delta=pair_history(p.d[i],np.r_[origins[i],len(p.days)],observed[i],
                                         z[take],base[ref][i],h)
                win=valid&(prior[:-1]>=60)&(delta[:-1]<best[i,col]-1.e-13)
                using[i[win],col]=k
                counts[i[win],col]=prior[:-1][win]
                best[i[win],col]=delta[:-1][win]
                if p.d[i[-1]]==len(p.days)-1 and valid[-1] and prior[-1]>=60 and delta[-1]<-1.e-13:
                    key=str(int(a))+"_"+str(h)
                    if key not in final or delta[-1]<final[key]["delta"]-1.e-13:
                        final[key]=dict(unit=k,n=int(prior[-1]),delta=float(delta[-1]))
    idx=data.active
    return dict(row=idx,unit=using[idx],n=counts[idx],delta=best[idx]),final


def predict(data,base,rows,route):
    idx=data.active
    require(np.array_equal(idx,route["row"]),"Router row order")
    ans={}
    for col,task in enumerate(("q","p")):
        control=base[task+"_D"][idx]
        values=control.copy()
        selected=route["unit"][:,col]
        for k in np.unique(selected):
            if k==0:
                continue
            hit=np.flatnonzero(selected==k)
            ids=rows[int(k)][0]
            loc=np.searchsorted(ids,idx[hit])
            require(np.array_equal(ids[loc],idx[hit]),"Routing outside group membership")
            values[hit]=rows[int(k)][col+1][loc]
        require(np.isfinite(values).all(),"Routing to an unsupported local forecast")
        n=route["n"][:,col]
        require(np.all((selected==0)==(n==0)) and np.all(n[selected!=0]>=60),"Invalid shrinkage support")
        w=n/(n+120.)
        if col==0:
            w=w[:,None]
        ans[task+"_winner"]=values
        ans[task+"_blend"]=values*w+control*(1.-w)
    for option in ("winner","blend"):
        q=ans["q_"+option]
        require(np.all(np.diff(q,axis=1)>=0.),"Crossed routed quantiles")
        ans["line_"+option],ans["stop_fallback_"+option]=lm.fit.lines(q,base["q_E"][idx])
    return ans


def id_spec(run,receipt):
    return dict(protocol=dict(target="T6",version=PROTOCOL["version"],rules=RULES),local=run,
                receipt=receipt,code={**deps("selection"),**code("t6_a2_metrics")})


def run_selection(key):
    meter=JobMeter()
    manifest,digest=ready(key)
    spec=id_spec(key,digest)
    identity=storage.digest(spec)
    tr=path("training","routing",identity)
    rs=path("results","routing",identity)
    cache={}
    def inputs():
        if not cache:
            data=lm.Inputs(manifest["context"])
            require(set(data.units)==set(manifest["groups"]),"Missing unit")
            cache["args"]=(data,parent(data),direct(data,manifest))
        return cache["args"]
    with study.track(SCOPE,"fit",spec) as trial:
        def build(tmp):
            data,common,outputs=inputs()
            route,final=select(data,common,outputs)
            np.savez_compressed(tmp/"decision.npz",**route)
            storage.write(tmp/"rules.json",dict(spec=spec,units=["pooled_D"]+data.units,final=final))
            seal(tmp,dict(key=identity,spec=storage.digest(spec),fit=trial.key))
        fitted=storage.publish(tr,build)
        weights=check(tr,key=identity)
        trial.result=dict(routing=identity,weights=weights["digest"])
    comp=dict(protocol_id=storage.digest(spec["protocol"]),fit_identity=trial.result,run=key)
    with study.track(SCOPE,"evaluation",comp) as ev:
        def apply(tmp):
            data,common,outputs=inputs()
            with np.load(tr/"decision.npz",allow_pickle=False) as z:
                route=dict(z)
            ans=predict(data,common,outputs,route)
            np.savez_compressed(tmp/"forecasts.npz",**ans)
            seal(tmp,dict(key=identity,run=key,weight=weights["digest"],study=ev.key))
        fresh=storage.publish(rs,apply)
        result=check(rs,key=identity,run=key,weight=weights["digest"])
        ev.result=dict(run=key,routing=identity,out=result["digest"],new_fit=fitted,new_output=fresh,
                       resources=meter.snapshot())
        print("routing",ev.result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    with threadpool_limits(limits=1):
        run_selection(cli.parse_args().run)
