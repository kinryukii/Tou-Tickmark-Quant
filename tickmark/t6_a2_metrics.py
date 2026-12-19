"""Matched-date metrics for registered T6 forecasts. No fit entry point."""
from functools import lru_cache
import numpy as np
from . import t6_gap, t6_overnight_proxy_fit as overnight
from .t6_a2_plan import T,require
from .t6_gap_fit import _weights,_pinball

RULE=dict(seed=611,repeats=2000,session_blocks=[10,5,20],
          contrast="candidate loss minus reference, equal observed trading dates",
          resampling="circular calendar blocks, retain missing masks; never resample stocks independently",
          recall="daily top ceil(10%) on all forecasts before outcome selection, ties by CUSIP. "
                 "Date-balanced flagged events divided by date-balanced events.",
          distinct="unique asset and actual shock date covered by at least one complete five-session label",
          cohorts="own 20-day EWMA gap volatility >=2%, industry mapped, "
                  "same-day cross-sectional median gap absolute >=2%, idiosyncratic deviation >=5%",
          shocks="5% overnight proxy. Repeated large drops are not evidence of post-sale returns.",
          capacity="not tested. No order, quote or portfolio inference.")


def dm(day,x):
    keys,group,n=np.unique(day,return_inverse=True,return_counts=True)
    return keys,np.bincount(group,weights=x)/n


@lru_cache(maxsize=12)
def bootstrap_weights(n,b):
    rng=np.random.default_rng(RULE["seed"])
    draws=RULE["repeats"]
    starts=rng.integers(0,n,size=(draws,(n+b-1)//b))
    # For long spans keep calendar gaps in place. Integer count matrix is reused across pairs.
    freq=np.empty((draws,n),np.float32)
    for j in range(0,draws,100):
        block=((starts[j:j+100,:,None]+np.arange(b))%n).reshape(100,-1)[:,:n]
        freq[j:j+100]=np.bincount((block+n*np.arange(100)[:,None]).ravel(),
                                    minlength=n*100).reshape(100,n)
    return freq


def interval(day,values,denom=None):
    keys,avg=dm(day,values)
    den=np.ones(len(keys)) if denom is None else dm(day,denom)[1]
    loc=keys-keys[0]
    n=int(loc[-1])+1
    a=np.zeros((n,2),np.float32)
    a[loc,0]=avg
    a[loc,1]=den
    out={}
    for b in RULE["session_blocks"]:
        if len(keys)<2*b:
            out[str(b)]=None
            continue
        z=bootstrap_weights(n,b)@a
        hit=z[:,1]>0
        out[str(b)]=np.quantile(z[hit,0]/z[hit,1],[.025,.975]).tolist() if hit.any() else None
    return out


def gain(day,candidate,baseline,*,ci=True):
    if not len(day):
        return None
    w=_weights(day)
    a,b=float(w@candidate),float(w@baseline)
    out=dict(rows=len(day),dates=len(np.unique(day)),loss=a,reference=b,delta=a-b,
             reduction_pct=100*(b-a)/b if b else None)
    if ci:
        out["ci95"]=interval(day,candidate-baseline)
        out["phases"]=[gain(day[day%5==k],candidate[day%5==k],baseline[day%5==k],ci=False)
                       for k in range(5)]
    return out


def top(day,asset,prob):
    """The label mask is deliberately not an argument."""
    selected=np.zeros(len(day),bool)
    uniform=np.full(len(day),np.nan)
    eligible=np.flatnonzero(np.isfinite(prob))
    d=day[eligible]
    for lo,hi in zip(np.searchsorted(d,np.unique(d)),np.searchsorted(d,np.unique(d),side="right")):
        use=eligible[lo:hi]
        count=(len(use)+9)//10
        order=np.lexsort((asset[use],-prob[use]))
        selected[use[order[:count]]]=True
        uniform[use]=count/len(use)
    return selected,uniform


def distinct(d,a,ev,hit,shocks):
    found=set()
    warned=set()
    for j in np.flatnonzero(ev):
        for t in range(int(d[j])+1,int(d[j])+6):
            k=int(a[j]),t
            if k in shocks:
                found.add(k)
                if hit[j]:
                    warned.add(k)
    return dict(events=len(found),warned=len(warned),recall=len(warned)/len(found) if found else None,
                dates=len({d for _,d in found}),assets=len({a for a,_ in found}))


def quantile_loss(y,q):
    return _pinball(y[:,None],q,np.array(T)).mean(1)


def alerts(day,asset,y,p,base,shocks):
    hit,uniform=top(day,asset,p)
    live=np.isfinite(p)&np.isfinite(y)&np.isfinite(base)
    if not live.any():
        return None
    d,a,ev,s,flag,rnd,b=[x[live] for x in (day,asset,y,p,hit,uniform,base)]
    require(((s>=0)&(s<=1)).all(),"Probability range")
    w=_weights(d)
    rate=float(w@ev)
    comp=gain(d,(ev-s)**2,(ev-b)**2)
    out=dict(**comp,expected=float(w@s),observed=rate,raw_events=int(ev.sum()),assets=len(np.unique(a)),
             unscored_alerts=int((hit&~np.isfinite(y)).sum()),calibration=t6_gap._calibration(s,ev,w),
             share=float(w@flag),precision=float(w@(ev*flag)/(w@flag)) if w@flag else None)
    if rate:
        out.update(recall=float(w@(ev*flag)/rate),uniform=float(w@(ev*rnd)/rate),
                   recall_minus_uniform_ci=interval(d,ev*(flag-rnd),ev),
                   distinct=distinct(d,a,ev,flag,shocks))
    return out


def q_scores(day,asset,y,q,base,lines,cross):
    ok=np.isfinite(y)&np.isfinite(q).all(1)&np.isfinite(base).all(1)
    if not ok.any():
        return None
    d,a,v,x,b,z,c=[u[ok] for u in (day,asset,y,q,base,lines,cross)]
    require((np.diff(x,axis=1)>=0).all(),"Unsorted quantile forecast")
    gains=gain(d,quantile_loss(v,x),quantile_loss(v,b))
    each=overnight._metrics(x,v,d,c,intervals=False)
    qb=_pinball(v[:,None],b,np.array(T))
    qa=_pinball(v[:,None],x,np.array(T))
    for j,tau in enumerate(T):
        node=each["quantiles"][str(tau)]
        node["difference"]=gain(d,qa[:,j],qb[:,j],ci=False)
        node["delta_ci"]=interval(d,qa[:,j]-qb[:,j])
        node["coverage_ci"]=interval(d,(v<=x[:,j]).astype(float))
    low=np.isfinite(z[:,0])
    s=v<=z[:,0]
    high=v>z[:,1]
    each.update(gains)
    each.update(assets=len(np.unique(a)),stop_known=int(low.sum()),stop_hits=int(s.sum()),
                defer_hits=int(high.sum()),crossing_rate=float(c.mean()),
                stop_overshoot=float(_weights(d[s])@(z[s,0]-v[s])) if s.any() else None)
    return each


def pair(day,y,a,b):
    valid=np.isfinite(y)
    if a.ndim==1:
        ok=valid&np.isfinite(a)&np.isfinite(b)
        return gain(day[ok],(a[ok]-y[ok])**2,(b[ok]-y[ok])**2)
    ok=valid&np.isfinite(a).all(1)&np.isfinite(b).all(1)
    return gain(day[ok],quantile_loss(y[ok],a[ok]),quantile_loss(y[ok],b[ok]))


def subgroup(day,actual,event,pred,ref,mask,*,recall=False):
    one=mask&np.isfinite(actual)
    five=mask&np.isfinite(event)
    out={}
    for k in ("q_EWMA","q_P","q_A","q_tree_P","q_D","q_C","q_cascade","q_F","q_G",
              "q_tree_G","q_tree_F"):
        ok=one&np.isfinite(pred[k][:,0])
        out[k]=gain(day[ok],quantile_loss(actual[ok],pred[k][ok]),
                    quantile_loss(actual[ok],pred["q_E"][ok]),ci=False)
    for k in ("calibrated","p_P","elastic_P","tree_P","p_A","p_B","p_C","p_D","p_F","p_G",
              "elastic_G","tree_F","tree_G"):
        ok=five&np.isfinite(pred[k])
        val=gain(day[ok],(event[ok]-pred[k][ok])**2,(event[ok]-pred[ref][ok])**2,ci=False)
        if recall and val and event[ok].sum():
            # Ranks on all forecasts, including unscorable rows on the same day.
            use=(mask&np.isfinite(pred[k]))
            hit,rnd=top(day[use],np.arange(len(day))[use],pred[k][use])
            known=np.isfinite(event[use])
            y=event[ok]
            w=_weights(day[ok])
            val.update(recall=float(w@(hit[known]*y)/(w@y)),uniform=float(w@(rnd[known]*y)/(w@y)))
        out[k]=val
    return out


def conditional(day,y,pred):
    ok=np.isfinite(y)&(y>=.05-1.e-12)&np.isfinite(pred["severity"][:,0])
    if not ok.any():
        return None
    d,v,a,b=day[ok],y[ok,None],pred["severity"][ok],pred["sev_base"][ok]
    ta=np.array([.5,.9])
    candidate=_pinball(v,a,ta)
    base=_pinball(v,b,ta)
    comp=gain(d,candidate.mean(1),base.mean(1))
    comp["quantiles"]={str(t):dict(coverage=float(_weights(d)@(v[:,0]<=a[:,k])),
                       score=gain(d,candidate[:,k],base[:,k])) for k,t in enumerate(ta)}
    return comp


def survival(day,first,pred):
    use=(first>=0)&np.isfinite(pred["hazard"][:,0])
    if not use.any():
        return None
    a,b=pred["hazard"][use],pred["hazard_base"][use]
    require((np.diff(a,axis=1)>=0).all(),"Survival order")
    d=day[use]
    w=_weights(d)
    out={}
    for j,t in enumerate((1,3,5)):
        y=((first[use]>0)&(first[use]<=t)).astype(float)
        out[str(t)]=dict(events=int(y.sum()),observed=float(w@y),expected=float(w@a[:,j]),
                         score=gain(d,(y-a[:,j])**2,(y-b[:,j])**2))
    return out


def analyze(panel,pred,shocks,selection):
    idx=pred["row"]
    d,a,sec,y,v=panel.d[idx],panel.a[idx],panel.sector[idx],panel.gap[idx],panel.event[idx]
    baseline=selection["probability_reference"]
    price="q_"+selection["price_reference"]
    out=dict(baselines=[baseline,price],probability={},quantiles={},pairs={},yearly={},cohorts={},
             rows=len(idx),assets=len(np.unique(a)),dates=len(np.unique(d)),
             gap_rows=int(np.isfinite(y).sum()),five_rows=int(np.isfinite(v).sum()),
             missing_gap=int(np.isnan(y).sum()),missing_five=int(np.isnan(v).sum()))
    for k,x in pred.items():
        if k.startswith("q_"):
            name=k[2:]
            cross=pred.get("cross_"+name,np.zeros(len(d),bool))
            out["quantiles"][name]=q_scores(d,a,y,x,pred["q_E"],pred["line_"+name],cross)
        if k in ("average","stock","calibrated") or k.startswith(("p_","elastic_","tree_")):
            out["probability"][k]=alerts(d,a,v,x,pred[baseline],shocks)
    for k1,k2 in (("A","P"),("B","A"),("C","B"),("D","A"),("C","D"),("F","P"),("G","C"),
                  ("G","P"),("tree_G","tree_P"),("tree_F","tree_P"),("tree_P","P")):
        out["pairs"]["q_"+k1+"-"+k2]=pair(d,y,pred["q_"+k1],pred["q_"+k2])
        def col(k):
            return k if k.startswith("tree_") else "p_"+k
        out["pairs"]["p_"+k1+"-"+k2]=pair(d,v,pred[col(k1)],pred[col(k2)])
    for k1,k2 in (("calibrated","p_P"),("tree_P","calibrated"),("elastic_P","calibrated"),
                  ("elastic_G","elastic_P"),("elastic_F","elastic_P")):
        out["pairs"][k1+"-"+k2]=pair(d,v,pred[k1],pred[k2])
    if price!="q_E":
        for k in ("q_P","q_tree_P","q_cascade"):
            out["pairs"][k+"-EWMA"]=pair(d,y,pred[k],pred[price])
    out["severity"]=conditional(d,panel.y[idx],pred)
    out["recurrence"]=survival(d,panel.first[idx],pred)
    out["cascade_rows"]={k:int((pred["cascade_source"]==t).sum()) for t,k in enumerate("EABC")}
    years=np.array([x[:4] for x in panel.days])[d]
    for k in sorted(set(years)):
        out["yearly"][str(k)]=subgroup(d,y,v,pred,baseline,years==k,recall=True)
    median=np.full(len(panel.days),np.nan)
    for j in np.unique(d[np.isfinite(y)]):
        median[j]=np.nanmedian(y[d==j])
    vol=panel.x[idx,eng_col("gap_std20")]
    masks=dict(industry=sec>0,no_industry=sec==0,high_vol=vol>=.02,low_vol=vol<.02,
               market_shock=abs(median[d])>=.02,stock_shock=abs(y-median[d])>=.05,
               before_2025=years<"2025",exposed_2025=years=="2025")
    for k,name in enumerate(panel.index["symbols"]):
        if k and np.any(sec==k):
            masks[name]=sec==k
    for k,mask in masks.items():
        # Realized shock stratification is for overnight error attribution only.
        table=subgroup(d,y,v,pred,baseline,mask)
        if k in ("market_shock","stock_shock"):
            table={m:val for m,val in table.items() if m.startswith("q_")}
        out["cohorts"][k]=table
    perf={}
    for name in ("q_P","q_tree_P","calibrated","tree_P","elastic_P"):
        if name.startswith("q_"):
            use=np.isfinite(y)&np.isfinite(pred[name][:,0])
            delta=quantile_loss(y[use],pred[name][use])-quantile_loss(y[use],pred["q_E"][use])
        else:
            use=np.isfinite(v)&np.isfinite(pred[name])
            delta=(v[use]-pred[name][use])**2-(v[use]-pred[baseline][use])**2
        z=np.bincount(a[use],weights=_weights(d[use])*delta)
        denom=abs(z).sum()
        perf[name]=dict(top_five_abs_share=float(np.sort(abs(z))[-5:].sum()/denom) if denom else None,
                        net_delta=float(z.sum()),delta_ex_largest=float(z.sum()-z[abs(z).argmax()]))
    out["concentration"]=perf
    return out


def eng_col(name):
    from .t6_a2_data import COLS
    return COLS.index(name)
