"""Date-matched comparisons for historical T6 units. No model fitting or parameter choices."""
from functools import lru_cache
import numpy as np

from . import t6_a2_metrics as base, t6_a2_local_models as lm
from .t6_a2_plan import require,T

RULES=dict(base=base.RULE,contrast="loss(local) minus frozen D on exact common dates and CUSIPs",
           control="F1 paired with pooled P. F3 with pooled D. L4 all rows against D. Q versus E and "
            "probabilities versus simple expanding historical rate also reported. No cross-label comparisons.",
           levels="One row per security/day/arm. First available theme in alphabetical order for top-level "
                  "aggregates. Retain all separate detailed leaf results; do not sum overlapping cohorts.",
           alerts="Forecast before observing outcome. Date-balanced top 10% on matched available names, "
                  "ties by CUSIP, ceil. At least two candidates to assess ranking. Distinct asset and shock "
                  "date, plus equal-budget uniform, individual history and pooled D references.",
           shocks="Realized next gap only for attribution. SPY/parent/leaf drop of 2% or more. "
                  "Isolated stock proxy: stock at least 5% below market and confirmed parent or leaf, "
                  "neither parent nor market dropping 2%. Never an entry signal.",
           reporting="no formal/unseen claim. Many overlapping comparisons are exploratory. "
                     "Five round comparisons on same supported sets only. No execution or capital tests.")


@lru_cache(maxsize=6)
def starts(n,width):
    return np.random.default_rng(611).integers(0,n,size=(2000,(n+width-1)//width))


def ci(day,diff,den=None,widths=(10,5,20)):
    # Same circular draws as A2. Prefix sums use O(draws * n / block) memory
    # instead of O(draws * n), including incomplete and missing-day blocks.
    keys,num=base.dm(day,diff)
    scale=base.dm(day,den)[1] if den is not None else np.ones(len(keys))
    length=int(keys[-1]-keys[0]+1)
    bins=np.zeros((length,2),float)
    bins[keys-keys[0]]=np.column_stack([num,scale])
    acc=np.vstack((np.zeros((1,2)),np.cumsum(np.tile(bins,(2,1)),axis=0)))
    result={}
    for w in widths:
        if len(keys)<2*w:
            result[str(w)]=None
            continue
        begin=starts(length,w)
        end=begin+w
        end[:,-1]-=((-length)%w)
        sums=np.column_stack([(acc[end,k]-acc[begin,k]).sum(1) for k in (0,1)])
        live=sums[:,1]>0
        result[str(w)]=np.quantile(sums[live,0]/sums[live,1],[.025,.975]).tolist() if live.any() else None
    return result


def compare(d,a,y,z,ref,detail=0):
    q=z.ndim==2
    ok=np.isfinite(y)&np.isfinite(z[:,0] if q else z)&np.isfinite(ref[:,0] if q else ref)
    if not ok.any():
        return None
    day,assets,target,x,b=[w[ok] for w in (d,a,y,z,ref)]
    if q:
        require((np.diff(x,axis=1)>=0).all(),"Crossed delivered quantiles")
        l1=base.quantile_loss(target,x)
        l0=base.quantile_loss(target,b)
    else:
        require(((x>=0)&(x<=1)).all(),"Probability outside [0,1]")
        l1=(target-x)**2
        l0=(target-b)**2
    rec=base.gain(day,l1,l0,ci=False)
    rec["assets"]=len(np.unique(assets))
    if detail:
        rec["ci95"]=ci(day,l1-l0,widths=(10,5,20) if detail>1 else (10,))
    if detail>1:
        w=lm.fit.risk._weights(day)
        rec["phases"]=[base.gain(day[day%5==k],l1[day%5==k],l0[day%5==k],ci=False) for k in range(5)]
        contrib=np.bincount(assets,weights=w*(l1-l0))
        denom=float(abs(contrib).sum())
        rec["top5_abs_share"]=float(np.sort(abs(contrib))[-5:].sum()/denom) if denom else None
        if q:
            rec["quantiles"]=base.overnight._metrics(x,target,day,np.zeros(len(day),bool),intervals=False)
            for i,t in enumerate(T):
                item=rec["quantiles"]["quantiles"][str(t)]
                item["coverage_ci"]=ci(day,(target<=x[:,i]).astype(float),widths=(10,))
                item["delta_ci"]=ci(day,lm.fit.risk._pinball(target,x[:,i],t)-
                                     lm.fit.risk._pinball(target,b[:,i],t),widths=(10,))
        else:
            rec.update(predicted=float(w@x),observed=float(w@target),
                       calibration=base.t6_gap._calibration(x,target,w))
    return rec


def ranking(d,a,y,p,control,historical,shocks):
    alive=np.isfinite(p)&np.isfinite(control)&np.isfinite(historical)
    eligible=alive&(np.bincount(d[alive],minlength=int(d.max())+1)[d]>=2)
    if not eligible.any():
        return None
    days,assets,target,model,pooled,stock=[x[eligible] for x in (d,a,y,p,control,historical)]
    valid=np.isfinite(target)
    if not valid.any() or not target[valid].sum():
        return None
    dt,asset,ev=days[valid],assets[valid],target[valid]
    w=lm.fit.risk._weights(dt)
    denom=w@ev
    answer=dict(rows=len(dt),dates=len(np.unique(dt)),events=int(ev.sum()),excluded=int(alive.sum()-eligible.sum()))
    flags={}
    for key,s in (("model",model),("D",pooled),("stock",stock)):
        chosen,expected=base.top(days,assets,s)
        sel=chosen[valid]
        flags[key]=sel.astype(float)
        answer[key]=dict(recall=float((w@(ev*sel))/denom),precision=float(w@(ev*sel)/(w@sel)) if w@sel else None,
                         alerts_without_label=int((chosen&~valid).sum()),actual=base.distinct(dt,asset,ev,sel,shocks))
    answer["uniform"]=float(w@(ev*expected[valid])/denom)
    for k,b in (("D",flags["D"]),("stock",flags["stock"]),("uniform",expected[valid])):
        answer["ci_vs_"+k]=ci(dt,ev*(flags["model"]-b),ev)
    return answer


def primary_metrics(d,a,actual,ev,q,p,ref,stock,shocks,detail):
    scores=dict(q=compare(d,a,actual,q,ref["q_D"],detail),
                p=compare(d,a,ev,p,ref["p_D"],detail),
                qE=compare(d,a,actual,q,ref["q_E"],0),pAvg=compare(d,a,ev,p,ref["average"],0))
    if detail>=2:
        scores["alerts"]=ranking(d,a,ev,p,ref["p_D"],stock,shocks)
        ok=np.isfinite(q[:,0])&np.isfinite(actual)
        if ok.any():
            lines,bad=lm.fit.lines(q[ok],ref["q_E"][ok])
            scores["lines"]=dict(rows=int(ok.sum()),stop_fallback=int(bad.sum()),
                                 low=int((actual[ok]<=lines[:,0]).sum()),high=int((actual[ok]>lines[:,1]).sum()))
    return scores


def individual(p,idx,z,b,intervals=True):
    d,a,y,ev=p.d[idx],p.a[idx],p.gap[idx],p.event[idx]
    if not len(idx):
        return {}
    scores={}
    for tag in ("q","p"):
        names=lm.Q if tag=="q" else lm.P
        target=y if tag=="q" else ev
        for k,n in enumerate(names):
            ref="P" if n=="F1" else "D"
            s=compare(d,a,target,z[tag][:,k],b[tag+"_"+ref],int(intervals and n=="F3"))
            if s is not None:
                scores[tag+"_"+n]=s
        pick=lm.selected_values(z,tag)
        scores[tag+"_selected"]=compare(d,a,target,pick,b[tag+"_D"],int(intervals))
    return scores


def features(d,a,y,ev,z,b,paired=None):
    out={}
    for tag,names,label in (("q",lm.Q,y),("p",lm.P,ev)):
        scores={}
        reference=z[tag][:,names.index("F3")]
        for k,name in enumerate(names):
            use=reference if paired is None else paired[tag][:,k]
            rec=compare(d,a,label,z[tag][:,k],use,1)
            if rec:
                scores[name]=rec
        if tag=="p":
            scores["local_rate"]=compare(d,a,label,z["rate"],reference if paired is None else paired["rate"],1)
        else:
            scores["F1_vs_pooled_P"]=compare(d,a,y,z["q"][:,lm.Q.index("F1")],b["q_P"],2)
        if tag=="p":
            scores["F1_vs_pooled_P"]=compare(d,a,ev,z["p"][:,lm.P.index("F1")],b["p_P"],2)
        out[tag]=scores
    return out


def risk_detail(p,idx,z):
    return dict(severity=base.conditional(p.d[idx],p.y[idx],z),
                survival=base.survival(p.d[idx],p.first[idx],z))


def contexts(data,idx):
    p=data.p
    d=p.d[idx]
    following=np.minimum(d+1,len(p.days)-1)
    actual=p.gap[idx]
    market=data.z["market"][following]
    sector=data.z["etf"][data.sec[idx],following]
    mask=data.z["tags"][idx]
    funds=np.full(len(idx),np.nan)
    for i in range(len(lm.THEMES)):
        rows=((mask&(1<<i))!=0)&~np.isfinite(funds)
        funds[rows]=data.z["fund"][i,following[rows]]
    industry=np.where(np.isfinite(funds),funds,sector)
    isolated=((actual-market<=-.05)&(actual-industry<=-.05)&(market>-.02)&(sector>-.02)&(industry>-.02))
    isolated_abs=(np.abs(actual-market)>=.05)&(np.abs(actual-industry)>=.05)&(np.abs(market)<.02)&(np.abs(sector)<.02)&(np.abs(industry)<.02)
    return dict(isolated_abs=isolated_abs,market_down=market<=-.02,sector_down=sector<=-.02,theme_down=funds<=-.02,
                isolated_down=isolated,market_abs=np.abs(market)>=.02,sector_abs=np.abs(sector)>=.02,
                theme_abs=np.abs(funds)>=.02,unclassified=data.sec[idx]==0)
