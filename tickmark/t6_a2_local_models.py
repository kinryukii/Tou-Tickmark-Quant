"""Isolated fits using only the current unit and its strictly mature history."""
from collections import Counter
from time import perf_counter
import numpy as np
from scipy.special import expit

from . import t6_a2_local_solver as solver, storage, t6_a2_engine as eng, t6_a2_fit as fit, t6_a2_data as original
from .t6_a2_local_plan import (FIELDS, SECTOR, BETA, THEMES, T, DAYS, OUTER, ROUND,
                               REQUIREMENTS as G, METHODS, require, check, path, parent_path, END)

Q=tuple(METHODS)
P=Q+("elastic","calibrated")
HORIZONS=(1,5)


def grid(days):
    edge=int(np.searchsorted(days,OUTER))
    return sorted({0,len(days),*range(edge,0,-DAYS),*range(edge,len(days),DAYS)})


class Inputs:
    def __init__(self,ctx):
        loc=path("results","context",ctx)
        self.context=ctx
        self.digest=check(loc,key=ctx,cutoff=END)["digest"]
        self.info=storage.read(loc/"index.json")
        self.parent=self.info["run"]
        self.p=p=eng.Panel(self.info["panel"])
        self.edges=grid(p.days)
        self.edge=int(np.searchsorted(p.days,OUTER))
        with np.load(loc/"context.npz",allow_pickle=False) as z:
            self.z={k:z[k] for k in z.files}
        self.sec=self.z["sector"]
        self.names=p.index["assets"]
        self.position={a:k for k,a in enumerate(self.names)}
        self.groups=self.info["groups"]
        self.units=sorted(k for k,v in self.groups.items() if v["rows"] or not k.startswith("stock_"))
        self.by_asset={}
        order=np.argsort(p.a,kind="stable")
        for part in np.split(order,np.flatnonzero(np.diff(p.a[order]))+1):
            self.by_asset[int(p.a[part[0]])]=part
        self.active=np.flatnonzero(p.d>=self.edge)
        self.cols={k:[original.COLS.index(x) for x in v] for k,v in FIELDS.items() if k!="F7"}

    def rows(self,key):
        require(key in self.groups,"Unregistered group")
        level,name=key.split("_",1)
        if level=="stock":
            return self.by_asset.get(self.position[name],np.empty(0,int))
        if level=="sector":
            return np.flatnonzero(self.sec==self.info["symbols"].index(name))
        return np.flatnonzero(self.z["tags"]&(1<<THEMES.index(name)))


class Unit:
    def __init__(self,inpt,key):
        self.key=key
        self.level,self.name=key.split("_",1)
        self.ids=idx=inpt.rows(key)
        self.p=p=inpt.p
        require(len(idx)==inpt.groups[key]["rows"] and (np.diff(idx)>0).all(),"Wrong membership index")
        self.d,self.a=p.d[idx],p.a[idx]
        self.anchor=p.anchor[idx]
        self.event,self.y,self.gap=p.event[idx],p.y[idx],p.gap[idx]
        self.first=p.first[idx]
        self.mark=p.landmark[idx]
        self.edges=inpt.edges
        self.kinds=["F1","F3","F2","F4","F5","F6"]
        self.x={}
        mat=np.array(p.x[idx],copy=True)
        if len(idx):
            # Add only the newly verified industry histories. Never inherit a conflicted sector.
            cols=[original.COLS.index(s) for s in SECTOR+BETA]
            mat[np.ix_(inpt.sec[idx]==0,cols)]=np.nan
            common,i,j=np.intersect1d(idx,inpt.z["extra_rows"],assume_unique=True,return_indices=True)
            if len(common):
                mat[np.ix_(i,cols)]=inpt.z["extra_values"][j]
        for k in self.kinds:
            self.x[k]=np.ascontiguousarray(mat[:,inpt.cols[k]])
        if self.level=="leaf":
            self.x["F7"]=np.column_stack((self.x["F3"],inpt.z["features_"+self.name]))
            self.kinds.append("F7")
        self.valid={k:np.isfinite(v).all(1) for k,v in self.x.items()}
        require(self.valid["F1"].all() and self.valid["F3"].all(),"Core matrix missing")
        self.blocks=[(s,t) for s,t in zip(self.edges,self.edges[1:]) if
                     np.searchsorted(self.d,t)>np.searchsorted(self.d,s)]
        self.blocks.append((len(p.days),len(p.days)))

    def span(self,s,t):
        return slice(int(np.searchsorted(self.d,s)),int(np.searchsorted(self.d,t)))

    def mature(self,s,h,k="F3",window=0):
        y=self.gap if h==1 else self.y
        ok=(self.d+h<s)&np.isfinite(y)&self.valid[k]
        if window:
            ok&=self.d>=s-window
        return np.flatnonzero(ok)

    def support(self,ids,h):
        d=self.d[ids]
        if h==1:
            ok,desc=fit.support(d,self.gap[ids],self.anchor[ids])
        else:
            y=self.event[ids]
            ok,desc=fit.support(d,y)
            shock=d[y==1]+self.first[ids][y==1]
            desc["shock_dates"]=len(np.unique(shock))
            ok=ok and desc["shock_dates"]>=G["distinct_shock_dates"]
        desc["admit"]=bool(ok)
        desc["last_end"]=int(d[-1])+h if len(d) else None
        return desc


def fit_head(u,start,h,stats):
    before=perf_counter()
    all_ids=u.mature(start,h)
    base=u.support(all_ids,h)
    require(base["last_end"] is None or base["last_end"]<start,"Label crosses origin")
    result=dict(support=base,heads={},checks={},seconds={})
    heads=result["heads"]
    if h==5:
        wake=all_ids[u.mark[all_ids]]
        recur=fit.survival(u.x["F3"][wake],u.first[wake],u.d[wake],ROUND[0]["logistic"])
        result["recurrence"]=recur
        if "model" in recur:
            stats["survival"]+=1
        if base["dates"]>=G["medium"]:
            severity=solver.conditional(u.x["F3"][all_ids],u.y[all_ids],u.d[all_ids],ROUND[0]["lam"])
            if severity:
                result["severity"]=severity
                stats["severity"]+=2
        if base["dates"]>=G["min_dates"]:
            result["average"]=float(fit.risk._weights(u.d[all_ids])@u.event[all_ids])
    if base["dates"]<G["min_dates"]:
        return result
    def fit_one(method,k,ids,pen,what="linear",ratio=0.):
        t=perf_counter()
        x,d=u.x[k][ids],u.d[ids]
        if h==1:
            gap,anchors=u.gap[ids],u.anchor[ids]
            if what=="tree":
                model=[fit.fit_tree(x,gap-anchors[:,j],d,ROUND[3],tau) for j,tau in enumerate(T)]
            else:
                model=solver.model(x,gap,d,anchors,pen)
        else:
            model=(fit.fit_tree(x,u.event[ids],d,ROUND[3]) if what=="tree"
                   else fit.fit_logistic(x,u.event[ids],d,pen,ratio))
        heads[method]=model
        stats["q_"+what if h==1 else "p_"+what]+=3 if h==1 else 1
        result["seconds"][method]=perf_counter()-t
    for k in u.kinds:
        if k in ("F1","F2","F3"):
            ids,desc=all_ids,base
        else:
            ids=u.mature(start,h,k)
            desc=u.support(ids,h)
            result["checks"][k]=desc
        if desc["admit"]:
            fit_one(k,k,ids,ROUND[0]["lam" if h==1 else "logistic"])
    if base["admit"] and base["dates"]>=G["medium"]:
        key="lam" if h==1 else "logistic"
        fit_one("light","F3",all_ids,ROUND[1][key])
        if h==5:
            fit_one("elastic","F3",all_ids,ROUND[1]["elastic"],"elastic",ROUND[1]["l1_ratio"])
        recent=u.mature(start,h,window=ROUND[2]["trailing"])
        info=u.support(recent,h)
        result["checks"]["recent"]=info
        if info["admit"]:
            if len(recent)==len(all_ids):
                heads["recent"]={"same":"light"}
                stats["reused_recent"]+=1
            else:
                fit_one("recent","F3",recent,ROUND[2][key])
        if base["dates"]>=G["tree"]:
            fit_one("tree","F3",all_ids,None,"tree")
        fit_one("weak","F3",all_ids,ROUND[4][key])
    result["elapsed"]=perf_counter()-before
    return result


def train_unit(u,blocks=None):
    fits=Counter()
    models={}
    for s,t in (u.blocks if blocks is None else blocks):
        models[str(s)]=dict(stop=t,q=fit_head(u,s,1,fits),p=fit_head(u,s,5,fits))
    return models,dict(fits)


def forecast_head(u,sl,h,entry,output):
    names=Q if h==1 else P
    for name,m in entry["heads"].items():
        col=names.index(name)
        if isinstance(m,dict) and m.get("same"):
            output["q" if h==1 else "p"][sl,col]=output["q" if h==1 else "p"][sl,names.index(m["same"])]
            if h==1:
                output["cross"][sl,col]=output["cross"][sl,names.index(m["same"])]
            continue
        k=name if name in FIELDS else "F3"
        positions=np.flatnonzero(u.valid[k][sl])+sl.start
        if not len(positions):
            continue
        x=u.x[k][positions]
        if h==1:
            anchor=u.anchor[positions]
            if name=="tree":
                raw=anchor+np.column_stack([fit.tree_predict(tree,x) for tree in m])
                z,cross=np.sort(raw,axis=1),(np.diff(raw,axis=1)<0).any(1)
            else:
                z,cross=fit.predict_quantile(m,x,anchor)
            output["q"][positions,col]=z
            output["cross"][positions,col]=cross
        elif name=="tree":
            output["p"][positions,col]=fit.tree_predict(m,x)
        else:
            logit=fit.logodds(m,x)
            output["p"][positions,col]=expit(logit)
            if name=="F3":
                output["raw_logit"][positions]=logit
    if h==5:
        if "average" in entry:
            output["rate"][sl]=entry["average"]
        if entry.get("severity"):
            output["severity"][sl]=fit.severity_predict(entry["severity"],u.x["F3"][sl])
            output["sev_base"][sl]=entry["severity"]["base"]
        rec=entry["recurrence"]
        if "model" in rec:
            at=np.flatnonzero(u.mark[sl])+sl.start
            if len(at):
                output["hazard"][at]=fit.hazard_predict(rec,u.x["F3"][at])
                output["hazard_base"][at]=rec["baseline"]


def new_forecasts(n):
    def blank(*shape):
        return np.full((n,*shape),np.nan)
    return dict(q=blank(len(Q),3),p=blank(len(P)),cross=np.zeros((n,len(Q)),bool),raw_logit=blank(),
                rate=blank(),severity=blank(2),sev_base=blank(2),hazard=blank(3),hazard_base=blank(3))


def forecast_unit(u,weights):
    out=new_forecasts(len(u.ids))
    for a,entry in weights.items():
        s,t=int(a),entry["stop"]
        if s==t:
            continue
        sl=u.span(s,t)
        forecast_head(u,sl,1,entry["q"],out)
        forecast_head(u,sl,5,entry["p"],out)
    return out


def losses(p,y):
    if p.ndim==3:
        return fit.risk._pinball(y[:,None,None],p,np.array(T)).mean(2)
    return (p-y[:,None])**2


def choose(d,loss,control,allowed,minimum=G["prior_dates"]):
    """Compare candidates only on mature matched predictions. Ties favor control."""
    best=control
    advantage=0.
    score_count=0
    for k in allowed:
        if k==control:
            continue
        ok=np.isfinite(loss[:,k])&np.isfinite(loss[:,control])
        if ok.sum()<minimum:
            continue
        dt=d[ok]
        n=len(np.unique(dt))
        if n<minimum:
            continue
        delta=fit.risk._weights(dt)@(loss[ok,k]-loss[ok,control])
        if delta<advantage-1.e-13:
            best,advantage,score_count=k,float(delta),n
    return int(best),float(advantage),score_count


def decisions(u,weights,raw):
    """Only past, already issued raw scores and earlier outcomes can update a calibrator."""
    p=raw["p"].copy()
    q=raw["q"]
    ns=u.p.clock[np.minimum(u.d+5,len(u.p.days)-1)]
    eligible_logit=np.isfinite(raw["raw_logit"])&np.isfinite(u.event)
    outcome={"q":u.gap,"p":u.event}
    qq=losses(q,u.gap)
    pp=losses(p,u.event)
    selected={}
    for s,t in u.blocks:
        entry=weights[str(s)]
        sl=u.span(s,t)
        use=eligible_logit&(u.d+5<s)
        if use.any():
            adj=fit.recal._fit_shift(raw["raw_logit"][use],u.event[use].astype(bool),u.d[use],ns[use])
        else:
            adj={"fit_rows":0,"intercept":0.,"status":"no_mature_local_oof"}
        if adj.get("fit_rows") and adj["status"]=="fit" and "F3" in entry["p"]["heads"]:
            p[sl,-1]=expit(raw["raw_logit"][sl]+adj["intercept"])
            pp[sl,-1]=(p[sl,-1]-u.event[sl])**2
        result=dict(calibration=adj)
        for name,l,h,names in (("q",qq,1,Q),("p",pp,5,P)):
            avail=list(entry[name]["heads"])
            if name=="p" and adj["status"]=="fit" and "F3" in avail:
                avail.append("calibrated")
            if "F3" not in avail:
                result[name]=None
                continue
            prev=(u.d+h<s)&np.isfinite(outcome[name])
            k,delta,n=choose(u.d[prev],l[prev],names.index("F3"),[names.index(x) for x in sorted(avail)])
            result[name]=dict(head=names[k],delta=delta,days=n)
        selected[str(s)]=result
    return selected


def apply_decisions(u,raw,selected):
    out={k:v for k,v in raw.items() if k!="raw_logit"}
    out["p"]=raw["p"].copy()
    out["q_choice"]=np.full(len(u.d),-1,np.int8)
    out["p_choice"]=np.full(len(u.d),-1,np.int8)
    for s,t in u.blocks[:-1]:
        sl=u.span(s,t)
        r=selected[str(s)]
        adj=r["calibration"]
        if adj["status"]=="fit":
            out["p"][sl,-1]=expit(raw["raw_logit"][sl]+adj["intercept"])
        for name,names in (("q",Q),("p",P)):
            if r[name] is None:
                continue
            k=names.index(r[name]["head"])
            y=out[name][sl,k]
            usable=np.isfinite(y[:,0] if name=="q" else y)
            out[name+"_choice"][sl]=np.where(usable,k,names.index("F3"))
    return out


def selected_values(out,task):
    k=out[task+"_choice"]
    a=out[task][np.arange(len(k)),np.maximum(k,0)].copy()
    a[k<0]=np.nan
    return a
