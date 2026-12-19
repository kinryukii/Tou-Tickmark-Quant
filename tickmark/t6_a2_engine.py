"""Maturity-purged T6 fits. Store parameters separately from forecasts and targets."""
from datetime import datetime
import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit

from . import storage, t6_a2_fit as fit
from .t6_a2_plan import (END, T, DAYS, INNER, OUTER, FEATURES, RECIPES, keyed, check, require)
from .t6_a2_data import COLS


def partition(days, start, stop):
    require(0<=start<=stop<=len(days) and days[-1]<END,"Unsafe fold")
    return dict(start=start,stop=stop,decision=days[start] if start<len(days) else END,
                end_exclusive=days[stop] if stop<len(days) else END)


def splits(days):
    cut=np.searchsorted(days,INNER).tolist()
    inner=[partition(days,a,b) for a,b in zip(cut,cut[1:])]
    outer=[partition(days,a,min(a+DAYS,len(days))) for a in range(cut[-1],len(days),DAYS)]
    return inner,outer,partition(days,len(days),len(days))


def eligible(day,y,start,horizon):
    return (day+horizon<start)&np.isfinite(y)


class Panel:
    def __init__(self,key):
        path=keyed("results","panel",key)
        self.seal=check(path,key=key,cutoff=END)["digest"]
        self.key=key
        self.index=idx=storage.read(path/"index.json")
        self.days=days=idx["days"]
        require(days==sorted(set(days)) and days[-1]<END and list(COLS)==idx["columns"],
                "Invalid panel clock or schema")
        self.clock=np.array([round(datetime.fromisoformat(idx["calendar"][d][2]).timestamp()*1.e9)
                             for d in days],dtype=np.int64)
        self.x=np.load(path/"features.npy",allow_pickle=False,mmap_mode="r")
        with np.load(path/"extra.npz",allow_pickle=False) as e:
            self.landmark=e["landmark"]
            self.scale=e["ratios"]
        pf=pq.ParquetFile(path/"universe.parquet")
        names=["eligible_row","day","asset_id","next_gap","adverse5","first_shock5","sector","e05","e90","e95"]
        frame=pf.read(columns=names,use_threads=False).to_pandas()
        active=frame[frame.eligible_row>=0]
        require(np.array_equal(active.eligible_row,np.arange(len(self.x))) and
                len(frame)==len(days)*300 and len(self.x)==len(self.landmark)==len(self.scale),
                "Corrupt universe projection")
        self.d=active.day.to_numpy(dtype=int)
        self.a=active.asset_id.to_numpy(dtype=int)
        self.sector=active.sector.to_numpy()
        self.gap=active.next_gap.to_numpy()
        self.y=active.adverse5.to_numpy()
        self.event=np.where(np.isfinite(self.y),(self.y>=.05-1.e-12).astype(float),np.nan)
        self.first=active.first_shock5.to_numpy()
        self.anchor=active[["e05","e90","e95"]].to_numpy()
        require(np.isfinite(self.anchor).all() and (self.d[:-1]<=self.d[1:]).all()
                and np.array_equal(self.first>0,self.event==1)
                and np.all(self.d[np.isfinite(self.y)]+5<len(days))
                and np.all(self.d[np.isfinite(self.gap)]+1<len(days)), "Bad maturity or event")
        self.cols={k:np.array([COLS.index(c) for c in v]) for k,v in FEATURES.items()}
        self.ok={k:np.isfinite(self.x[:,cols]).all(1) for k,cols in self.cols.items()}
        require(self.ok["P"].all(),"Missing legacy input")
        self.freq=1.-(1.-self.x[:,COLS.index("gap_frequency120")])**5

    def at(self,fold):
        lo,hi=np.searchsorted(self.d,[fold["start"],fold["stop"]])
        return np.arange(lo,hi,dtype=int)

    def matrix(self,idx,group):
        return np.ascontiguousarray(self.x[np.ix_(idx,self.cols[group])])

    def history(self,idx,pred):
        s=pred["logit_P"]
        mature=np.minimum(self.d[idx]+5,len(self.days)-1)
        return self.d[idx],s,self.event[idx],self.clock[mature]


def train(panel,fold,choices,history,*,inner=False,prior=None):
    """At most one fit per distinct offset penalty in an inner fold."""
    cut=fold["start"]
    train1=eligible(panel.d,panel.gap,cut,1)
    train5=eligible(panel.d,panel.y,cut,5)
    pack=dict(fold=fold,choices=choices,heads={},support={})
    groups=["P"] if inner else FEATURES
    for group in groups:
        ids1=np.flatnonzero(train1&panel.ok[group])
        ids5=np.flatnonzero(train5&panel.ok[group])
        dt,df=panel.d[ids1],panel.d[ids5]
        gap,anchor=panel.gap[ids1],panel.anchor[ids1]
        ev=panel.event[ids5]
        qok,qinfo=fit.support(dt,gap,anchor)
        pok,pinfo=fit.support(df,ev)
        for info,h in ((qinfo,1),(pinfo,5)):
            info["mature_through"]=(panel.days[info["latest_day"]+h] if info["rows"] else None)
            require(not info["rows"] or info["latest_day"]+h<cut,"Unmatured label")
        pack["support"][group]=dict(overnight=qinfo,probability=pinfo,q_admitted=qok,p_admitted=pok)
        h=pack["heads"][group]={}
        if qok:
            x=panel.matrix(ids1,group)
            v=choices["linear_q"]["penalty"]
            if prior is None:
                h["q"]=fit.fit_quantile(x,gap,dt,anchor,v)
            else:
                require(prior["penalty"]==v,"Wrong shared offset fit")
                h["q_ref"]=prior["ref"]
            if group in ("P","F","G"):
                h["trees_q"]=[fit.fit_tree(x,gap-anchor[:,k],dt,choices["tree_q"],t) for k,t in enumerate(T)]
            del x
        if not pok:
            continue
        x=panel.matrix(ids5,group)
        h["lr"]=fit.fit_logistic(x,ev,df,choices["logistic"]["logistic"])
        if group in ("P","F","G"):
            r=choices["elastic"]
            h["en"]=fit.fit_logistic(x,ev,df,r["logistic"],r["l1_ratio"])
            h["gbm"]=fit.fit_tree(x,ev,df,choices["binary"])
        if group=="P":
            pack["baseline"]=float(fit.risk._weights(df)@ev)
            pack["calibration"]=fit.calibration(history,cut)
            if prior is None or choices["severity"]["penalty"]!=choices["linear_q"]["penalty"]:
                pack["severity"]=fit.severity(x,panel.y[ids5],df,choices["severity"]["penalty"])
            else:
                pack["severity_ref"]=prior["ref"]
            if not inner:
                wake=ids5[panel.landmark[ids5]]
                pack["recovery"]=fit.survival(panel.matrix(wake,"P"),panel.first[wake],panel.d[wake],
                                               choices["logistic"]["logistic"])
        del x
    return pack


def predict(panel,idx,model,prior=None):
    """Decision-only path. It never consumes a realized gap, severity or future mask."""
    n=len(idx)
    anchor=panel.anchor[idx]
    r=model["choices"]["ewma"]["round"]-1
    result=dict(row=idx,q_E=anchor,q_EWMA=anchor*panel.scale[idx,r,None],stock=panel.freq[idx],
                average=np.full(n,model.get("baseline",np.nan)))
    for group,h in model["heads"].items():
        use=panel.ok[group][idx]
        x=panel.matrix(idx[use],group)
        q=np.full((n,3),np.nan)
        crossed=np.zeros(n,bool)
        qr=h.get("q") if "q_ref" not in h else prior["heads"][group]["q"]
        if qr and len(x):
            q[use],crossed[use]=fit.predict_quantile(qr,x,anchor[use])
        result["q_"+group]=q
        result["cross_"+group]=crossed
        if group in ("P","F","G"):
            alt=np.full((n,3),np.nan)
            crossed=np.zeros(n,bool)
            if "trees_q" in h and len(x):
                raw=anchor[use]+np.column_stack([fit.tree_predict(t,x) for t in h["trees_q"]])
                alt[use]=np.sort(raw,axis=1)
                crossed[use]=(np.diff(raw,axis=1)<0).any(1)
            result["q_tree_"+group]=alt
            result["cross_tree_"+group]=crossed
        score=np.full(n,np.nan)
        if "lr" in h and len(x):
            score[use]=fit.logodds(h["lr"],x)
        result["p_"+group]=expit(score)
        if group in ("P","F","G"):
            en=np.full(n,np.nan)
            gbm=np.full(n,np.nan)
            if "en" in h and len(x):
                en[use]=expit(fit.logodds(h["en"],x))
                gbm[use]=fit.tree_predict(h["gbm"],x)
            result["elastic_"+group]=en
            result["tree_"+group]=gbm
        if group=="P":
            result["logit_P"]=score
            result["calibrated"]=expit(score+model.get("calibration",{}).get("intercept",0.))
            sev=model.get("severity") if "severity_ref" not in model else prior.get("severity")
            result["severity"]=(fit.severity_predict(sev,x) if sev else np.full((n,2),np.nan))
            result["sev_base"]=(np.tile(sev["base"],(n,1)) if sev else np.full((n,2),np.nan))
            rec=model.get("recovery",{})
            health=panel.landmark[idx]
            result["hazard"]=np.full((n,3),np.nan)
            result["hazard_base"]=np.full((n,3),np.nan)
            if "model" in rec and health.any():
                result["hazard"][health]=fit.hazard_predict(rec,x[health])
                result["hazard_base"][health]=rec["baseline"]
    return result


def delivered(pred):
    source=np.zeros(len(pred["row"]),np.int8)
    q=pred["q_E"].copy()
    for k,m in enumerate(("A","B","C"),1):
        if "q_"+m not in pred:
            continue
        use=np.isfinite(pred["q_"+m][:,0])
        q[use]=pred["q_"+m][use]
        source[use]=k
    pred["q_cascade"]=q
    pred["cascade_source"]=source
    for k in list(pred):
        if k.startswith("q_"):
            x=pred[k]
            ok=np.isfinite(x[:,0])
            lines=np.full_like(x,np.nan)
            lines[ok],fallback=fit.lines(x[ok],pred["q_E"][ok])
            pred["line_"+k[2:]]=lines
            pred["stop_fallback_"+k[2:]]=np.where(ok,~((x[:,0]>-1.)&(x[:,0]<0.)),False)
    return pred


SCORES=("linear_q","tree_q","logistic","elastic","binary","ewma","severity")


def choices_for(recipe):
    return {k:recipe for k in SCORES}


def inner_metrics(panel,pred,edge):
    idx=pred["row"]
    d=panel.d[idx]
    can1=eligible(d,panel.gap[idx],edge,1)
    can5=eligible(d,panel.y[idx],edge,5)
    ret={}
    for name,col in (("linear_q","q_P"),("tree_q","q_tree_P"),("ewma","q_EWMA"),
                     ("E","q_E"),("logistic","calibrated"),("elastic","elastic_P"),
                     ("binary","tree_P"),("average","average"),("stock","stock"),
                     ("severity","severity"),("severity_E","sev_base")):
        mat=pred[col]
        if col.startswith("q_"):
            ok=can1&np.isfinite(mat).all(1)
            y=panel.gap[idx[ok],None]
            loss=fit.risk._pinball(y,mat[ok],np.array(T)).mean(1)
        elif col in ("severity","sev_base"):
            ok=can5&(panel.event[idx]==1)&np.isfinite(mat).all(1)
            loss=fit.risk._pinball(panel.y[idx[ok],None],mat[ok],np.array([.5,.9])).mean(1)
        else:
            ok=can5&np.isfinite(mat)
            loss=(panel.event[idx[ok]]-mat[ok])**2
        n=len(np.unique(d[ok]))
        ret[name]=dict(days=n,rows=int(ok.sum()),loss=float(fit.risk._weights(d[ok])@loss) if n else None)
    return ret
