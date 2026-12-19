"""Daily proxy A2 projection. Keep the entire disclosed denominator and future misses."""
import gc
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pyarrow as pa
import pyarrow.parquet as pq

from . import storage, study, t6_a2_sources as source, t6_overnight_proxy as proxy
from .resources import JobMeter
from .t6_a2_plan import (PROTOCOL, END, SCOPE, T, A2, RISK, SECTOR, SPY, BETA, SHARED,
                         require, code, keyed, check, seal)

REASONS = ["no_whole_session_observation","duplicate","identifier_or_source","unverified_basis",
           "action_coverage","missing_close","no_contiguous_121_closes","volume_history",
           "gap_history","volume_denominator","ready"]
COLS = A2+RISK+SECTOR+SPY+BETA+SHARED


def rolling_count(x, n):
    result=np.cumsum(x,axis=-1,dtype=np.int16)
    result[...,n:]-=result[...,:-n].copy()
    return result


def gap_series(stock):
    cl,op=stock["cl"],stock["op"]
    valid=stock["status"]==6
    bridged=np.zeros_like(valid)
    bridged[:,1:]=(valid[:,1:] & valid[:,:-1] & stock["clean"][:,1:] &
                   (stock["unit"][:,1:]==stock["unit"][:,:-1]))
    g=np.full_like(cl,np.nan)
    np.divide(op[:,1:],cl[:,:-1],out=g[:,1:],where=bridged[:,1:] &
              np.isfinite(op[:,1:]) & (op[:,1:]>0))
    return bridged,g-1.


def legacy(close,volume,*,scale=True):
    """Vector form of A2 feature contract in its original column order, no future price."""
    c,v=close,volume
    require(c.shape==v.shape and c.ndim==2 and c.shape[1]==121 and
            np.isfinite(c).all() and np.min(c)>0 and np.isfinite(v[:,1:]).all() and
            np.min(v[:,1:])>=0, "Not a 121-close A2 window")
    end=c[:,-1]
    out=[end/c[:,-1-n]-1 for n in (1,3,5,10,20,40,60,120)]
    ma={n:c[:,-n:].mean(1) for n in (10,20,50,120)}
    out.extend(end/m-1 for m in ma.values())
    out.extend(ma[a]/ma[b]-1 for a,b in ((10,20),(20,50),(50,120)))
    r=c[:,1:]/c[:,:-1]-1
    out.extend(r[:,-n:].std(1) for n in (5,10,20,60))
    out.extend(np.sqrt((f(r[:,-20:],0)**2).mean(1)) for f in (np.minimum,np.maximum))
    for fn in (np.max,np.min):
        out.extend(end/fn(c[:,-n:],axis=1)-1 for n in (20,60))
    for n in (20,60):
        w=c[:,-n:]
        out.append((w/np.maximum.accumulate(w,axis=1)-1).min(1))
    v5,v20,v60=(v[:,-n:].mean(1) for n in (5,20,60))
    dv=c[:,1:]*v[:,1:]
    dv20=dv[:,-20:].mean(1)
    require(np.all(v20>0) and np.all(v60>0), "Nonpositive A2 denominator")
    base=v[:,1:].mean(1) if scale else 1.
    out.extend([v20/base,v60/base,v5/v20,v20/v60,dv20/dv.mean(1) if scale else dv20])
    return np.column_stack(out)


def ewma(values, decay=.94):
    x=values[:,-20:]
    w=np.isfinite(x)*decay**np.arange(19,-1,-1)
    w/=w.sum(1,keepdims=True)
    z=np.nan_to_num(x)
    avg=(w*z).sum(1,keepdims=True)
    return np.sqrt((w*(z-avg)**2).sum(1)),np.sqrt((w*np.minimum(z,0)**2).sum(1))


def exposures(y,sector,market):
    """Batched analogue of t6_overnight_proxy._exposures with pairwise availability."""
    ok=np.isfinite(y)&np.isfinite(sector)&np.isfinite(market)
    keep=ok.sum(1)>=60
    result=np.full((len(y),6),np.nan)
    if not keep.any():
        return result
    ok=ok[keep]
    w=ok/ok.sum(1,keepdims=True)
    def centered(x):
        z=np.where(ok,x[keep],0.)
        return np.where(ok,z-(w*z).sum(1,keepdims=True),0.)
    def std(x):
        return np.sqrt((w*x*x).sum(1))
    def ridge(x,v):
        scale=np.sqrt(np.sum(w[:,:,None]*x*x,axis=1))
        scale[scale==0]=1.
        z=x/scale[:,None,:]
        zt=z.transpose(0,2,1)*w[:,None,:]
        coeff=np.linalg.solve(zt@z+.01*np.eye(x.shape[2]),zt@v[:,:,None])
        return v-(z@coeff)[:,:,0],coeff[:,:,0]/scale
    m,p,s=map(centered,(market,sector,y))
    u,b=ridge(m[:,:,None],p)
    resid,beta=ridge(np.stack([m,u],axis=2),s)
    result[keep]=np.column_stack([b,beta,std(resid),abs(beta[:,0])*std(m),abs(beta[:,1])*std(u)])
    return result


def etf_arrays(names, days, bars):
    raw=np.full((len(names)+1,len(days)),np.nan)
    env=np.full((*raw.shape,3),np.nan)
    for k,s in enumerate(names,1):
        pairs=[bars.get((s,d)) for d in days]
        gaps,changes=[],[]
        for j,b in enumerate(pairs):
            a=pairs[j-1] if j else None
            gaps.append(b["open"]/a["close"]-1 if a and b else None)
            changes.append(b["close"]/a["close"]-1 if a and b else None)
            v=proxy._environment(gaps,changes)
            if v is not None:
                env[k,j]=v
        raw[k]=gaps
    return raw,env


def labels(gap,i,j):
    """Labels are separate from the decision-time eligibility and rank masks."""
    future=np.full((len(i),5),np.nan)
    for k in range(1,6):
        live=j+k<gap.shape[1]
        future[live,k-1]=gap[i[live],j[live]+k]
    severe=np.maximum(0.,-np.min(future,axis=1))
    first=np.zeros(len(i),np.int8)
    for k in range(5):
        hit=future[:,k]<=-.05+1e-12
        first[(first==0)&hit]=k+1
    first[~np.isfinite(severe)]=-1
    return future[:,0],severe,first


def landmarks(i,j,today):
    last={}
    mark=np.zeros(len(i),bool)
    for p in np.flatnonzero(today<=-.05+1e-12):
        if j[p]>last.get(i[p],-6)+5:
            mark[p]=True
            last[i[p]]=j[p]
    return mark


def summarize(mask,i,j,days):
    a,b=i[mask],j[mask]
    return dict(rows=len(a),assets=len(np.unique(a)),dates=len(np.unique(b)),
                first=days[int(b.min())] if len(b) else None,last=days[int(b.max())] if len(b) else None)


def project(path,spec):
    days=sorted(spec["calendar"])
    ranks,by_day=source.memberships(spec,days)
    assets={x:k for k,x in enumerate(sorted(set.union(*(set(x) for x in ranks.values()))))}
    print("rosters",len(ranks),len(assets),len(days),flush=True)
    stock=source.stock_panel(spec,days,assets,ranks,by_day)
    names,sector,bars=source.environment(spec,days,assets,ranks,by_day)
    require(all(("SPY",d) in bars for d in days),"Calendar does not align with SPY")
    etf,env=etf_arrays(names,days,bars)
    spy=names.index("SPY")+1
    bridged,gap=gap_series(stock)
    cl,vol=stock["cl"],stock["vol"]
    reason=stock["status"].copy()
    reason[(reason==6)&(rolling_count(bridged,120)==120)]=7
    reason[(reason==7)&(rolling_count(np.isfinite(vol)&(vol>=0),120)==120)]=8
    known=np.isfinite(gap)
    enough=(rolling_count(known,120)>=60)&(rolling_count(known,5)>=1)
    reason[(reason==8)&enough&(rolling_count(known,20)>=15)]=9
    reason[(reason==9)&(rolling_count(np.isfinite(vol)&(vol>0),20)>0)]=10
    uday,uasset=np.nonzero(stock["rank"].T)
    ui=(uasset,uday)
    require(len(uday)==300*len(days),"Incomplete denominator")
    j,i=np.nonzero((reason==10).T)
    require(len(i)>0,"No A2 samples")
    print("eligible",len(i),"assets",len(np.unique(i)),flush=True)
    pos=np.full(gap.shape,-1,np.int32)
    pos[i,j]=np.arange(len(i))
    anchor=np.full((len(uday),3),np.nan)
    eligible=np.flatnonzero(enough[ui])
    trailing=sliding_window_view(np.pad(gap,((0,0),(119,0)),constant_values=np.nan),120,axis=1)
    for b in range(0,len(eligible),5000):
        ix=eligible[b:b+5000]
        w=trailing[uasset[ix],uday[ix]]
        full=np.isfinite(w).all(1)
        if full.any():
            anchor[ix[full]]=np.quantile(w[full],T,axis=1).T
        if (~full).any():
            anchor[ix[~full]]=np.nanquantile(w[~full],T,axis=1).T
    gap1,sev,first=labels(gap,uasset,uday)
    ready=reason[ui]==10
    require(np.array_equal(pos[ui][ready],np.arange(len(i))),"Wrong row ordering")
    today=gap[i,j]
    signal=landmarks(i,j,today)
    fp=path/"universe.parquet"
    pq.write_table(pa.table(dict(asset_id=uasset.astype(np.int16),day=uday.astype(np.int16),
        rank=stock["rank"][ui],unit=stock["unit"][ui],eligible_row=pos[ui],sector=sector[ui],
        status=reason[ui],next_gap=gap1,adverse5=sev,first_shock5=first,
        e05=anchor[:,0],e90=anchor[:,1],e95=anchor[:,2])),fp,compression="zstd")
    features=np.full((len(i),len(COLS)),np.nan)
    scale=np.empty((len(i),5))
    from .t6_a2_plan import RECIPES
    trailing_etf=sliding_window_view(etf,120,axis=1)
    for start in range(0,len(i),3000):
        sl=slice(start,start+3000)
        ids,t=i[sl],j[sl]
        sec=sector[ids,t]
        c=sliding_window_view(cl,121,axis=1)[ids,t-120]
        v=sliding_window_view(vol,121,axis=1)[ids,t-120]
        w=trailing[ids,t]
        x=legacy(c,v)
        gs,dn=ewma(w)
        cs,_=ewma(c[:,1:]/c[:,:-1]-1)
        freq=(w<=-.05+1e-12).sum(1)/np.isfinite(w).sum(1)
        risk=np.column_stack([gs,cs,dn,freq,-np.nanmin(w,axis=1)])
        beta=exposures(w,trailing_etf[sec,t-119],trailing_etf[spy,t-119])
        features[sl,:-len(SHARED)]=np.column_stack([x,risk,env[sec,t],env[spy,t],beta])
        std=np.nanstd(w,axis=1)
        for k,r in enumerate(RECIPES):
            sd,_=ewma(w,r["ewma_decay"])
            scale[sl,k]=np.clip(np.divide(sd,std,out=np.ones_like(sd),where=std>1.e-12),.5,2.)
    features[:,-len(SHARED):]=source.supplement(spec,days,assets,pos,len(i))
    require(len(set(COLS))==len(COLS) and np.isfinite(features[:,:37]).all() and
            np.isfinite(scale).all(),"Invalid model inputs")
    np.save(path/"features.npy",features,allow_pickle=False)
    np.savez(path/"extra.npz",ratios=scale,landmark=signal)
    valid1=np.isfinite(gap1[ready])
    valid5=np.isfinite(sev[ready])
    from .t6_a2_plan import FEATURES
    groups={k:np.isfinite(features[:,[COLS.index(c) for c in cols]]).all(1) for k,cols in FEATURES.items()}
    stats={k:dict(predict=summarize(m,i,j,days),one=summarize(m&valid1,i,j,days),
                  five=summarize(m&valid5,i,j,days)) for k,m in groups.items()}
    stats["recovery"]=summarize(signal&valid5,i,j,days)
    meta=dict(days=days,calendar=spec["calendar"],assets=list(assets),rosters=[by_day[d] for d in days],
              units=stock["vendors"],symbols=["unknown"]+names,columns=COLS,coverage=stats,
              sources_changed=sum(1 for p in spec["files"] if p["original"] and p["original"]!=p["sha"]),
              universe=summarize(np.ones(len(uday),bool),uasset,uday,days),
              empirical=summarize(np.isfinite(anchor[:,0]),uasset,uday,days),
              reasons={name:int((reason[ui]==k).sum()) for k,name in enumerate(REASONS)},
              status=REASONS,groups=list(groups),execution_eligible=0,release_proven=False,
              mature_counts=dict(shocks5=int((sev[ready]>=.05-1e-12).sum()),
                                 missing1=int((~valid1).sum()),missing5=int((~valid5).sum())))
    storage.write(path/"index.json",meta)
    print("support", {k:v["one"]["rows"] for k,v in stats.items() if "one" in v},flush=True)


def prepare():
    meter=JobMeter()
    inv=source.inventory()
    deps=code("t6_a2_plan","t6_a2_data","t6_a2_sources","t3_early_market","t3_expanded_input",
              "t6_overnight_proxy","t5_history_daily","t4_minute_index","t1_history_daily","data","t3_direction_features")
    spec=dict(protocol=PROTOCOL,operation="bounded daily projection",inventory=inv,code=deps,
              revision="align two full-session disclosure supplements, allow verified T5 split corroboration")
    key=storage.digest(spec)
    out=keyed("results","panel",key)
    with study.track(SCOPE,"fit",spec) as trial:
        def build(tmp):
            project(tmp,inv)
            seal(tmp,dict(key=key,study=trial.key,code=deps,inventory=storage.digest(inv),
                          cutoff=END,resources=meter.snapshot()))
        new=storage.publish(out,build)
        rec=check(out,key=key,cutoff=END)
        trial.result=dict(panel=key,digest=rec["digest"],new=new)
    gc.collect()
    print("panel",key,"new",new,"bytes",storage.tree_bytes(out),flush=True)
    return key


if __name__=="__main__":
    prepare()
