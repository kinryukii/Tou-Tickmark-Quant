"""Simplified one-share bar decisions. Never replace the certified quote replay APIs."""
import numpy as np
from .t6_bar_protocol import require, WATCH, EXIT, ENTRY, RESET, HORIZONS


def lower_lines(x):
    n=len(x["day"])
    return np.column_stack([np.full(n,-np.inf),np.full(n,-.05),-2*x["rms"],
                            x["line_E"][:,0],x["line_D"][:,0],x["q10"]])


def stop(x,bars):
    lines=lower_lines(x)
    obs=x["next_gap"]
    hit=obs[:,None]<=lines
    require(not hit[:,0].any(),"Hold must not sell")
    known=np.isfinite(obs)&np.isfinite(bars["now"])
    good=(lines>-1.)&(lines<0.)
    good[:,0]=True
    base=known&good[:,:5].all(1)
    cash=np.where(hit,bars["now"][:,None],0.)
    gross=np.where(hit[:,:,None],cash[:,:,None],x["term"][:,None,:])-1.
    overshoot=np.where(hit,lines-obs[:,None],0.)
    gross[~good|~known[:,None]]=np.nan
    return dict(eligible=base,valid=good,hit=hit,threshold=lines,overshoot=overshoot,
                gross=gross,turnover=cash)


def buy(x,bars):
    n=len(x["day"])
    high=x["next_gap"]>x["line_D"][:,1]
    ref=bars["now"]
    terminal=x["term"][:,0]
    starts=np.column_stack([np.ones(n,int),np.full(n,11),np.full(n,31),bars["release"],
                            np.where(high,-1,1)]).astype(np.int16)
    fill=np.column_stack([ref,bars["at11"],bars["at31"],bars["paid"],np.where(high,np.nan,ref)])
    ok=bars["whole"]&np.isfinite(terminal)&np.isfinite(x["next_gap"])
    require(np.array_equal(starts[ok]>=0,np.isfinite(fill[ok])) and
            (starts[ok,:3]>0).all() and (starts[ok]!=0).all(),"Incomplete day or invalid bar fill")
    # Current per-share opportunity cost equals terminal mark when not filled.
    paid=np.where(np.isfinite(fill),fill,terminal[:,None])
    cost=(paid-ref[:,None])/ref[:,None]
    notional=np.where(np.isfinite(fill),fill,0.)/ref[:,None]
    cost[~ok]=np.nan
    starts[~ok]=-2
    return dict(eligible=ok,high=high,high_E=x["next_gap"]>x["line_E"][:,1],
                starts=starts,filled=starts>=1,fill=fill,cost=cost,turnover=notional)


def origins(x):
    """Keep the first event even when its eventual data coverage is incomplete."""
    tripped=x["next_gap"]<=x["line_D"][:,0]
    d,a=x["day"],x["asset_id"]
    require((np.diff(d)>=0).all(),"Inverted chronology")
    lock={}
    origin=[]
    for j in np.flatnonzero(tripped):
        if d[j]>lock.get(int(a[j]),-1):
            origin.append(j)
            lock[int(a[j])]=int(d[j])+WATCH
    return np.array(origin,dtype=int)


def align(x,bars):
    origin=origins(x)
    d,a=x["day"].astype(int),x["asset_id"].astype(int)
    stride=int(d.max())+WATCH+2
    order=np.argsort(a*stride+d)
    labels=(a*stride+d)[order]
    require((np.diff(labels)>0).all(),"Repeated CUSIP decision")
    need=(a[origin]*stride+d[origin])[:,None]+np.arange(WATCH+1)
    j=order[np.minimum(np.searchsorted(labels,need),len(order)-1)]
    exists=((a*stride+d)[j]==need).all(1)
    series=np.isfinite(x["term"][j,0]).all(1)
    liquid=np.isfinite(bars["now"][j]).all(1)
    ok=exists&series&liquid
    return dict(origin=origin,idx=j,all_days=exists,clean=exists&series,eligible=ok)


def recover(x,bars,idx):
    """Rows are non-overlapping first-stop cases. Each path owns one cash and inventory state."""
    n,t=idx.shape
    require(t==WATCH+1,"Incomplete watch horizon")
    a=len(RESET)
    gap=x["next_gap"][idx]
    stop=gap<=x["line_D"][idx,0]
    term=x["term"][idx,0]
    closes=np.cumprod(term,axis=1)
    previous=np.column_stack((np.ones(n),closes[:,:-1]))
    trade=bars["now"][idx]*previous
    require(stop[:,0].all() and (trade>0).all() and np.isfinite(closes).all(),"Recovery alignment")
    vol,p,sec,industry,market=[x[k][idx] for k in ("rms","p_P","sector","industry_std","spy_std")]
    require(np.isfinite(p).all() and np.isfinite(vol).all(),"Core risk missing")
    common=(np.isfinite(industry).all(1)&np.isfinite(market).all(1)&(sec[:,0]>0)&
            (sec==sec[:,0,None]).all(1))
    holding=np.ones((n,a),bool)
    allowed=np.zeros((n,a),bool)
    money=np.zeros((n,a));volume=np.zeros((n,a))
    first=np.full((n,a),-1,np.int8);release=first.copy()
    records={k:np.zeros((n,t,a),bool) for k in ("sold","bought","cancel","permitted","holding","blocked")}
    gross=np.zeros((n,t,a));turnover=np.zeros_like(gross)
    ref=np.zeros(n,int)
    positions=np.arange(n)
    for h in range(t):
        trigger=stop[:,h]
        ref[trigger]=h
        shock=trigger[:,None]
        # At the open, only decisions and permissions frozen on earlier closes are used.
        sell=holding&shock
        buy=(~holding)&allowed&~shock
        records["cancel"][:,h]=~holding&allowed&shock
        price=trade[:,h,None]
        money+=np.where(sell,price,np.where(buy,-price,0.))
        volume+=np.where(buy|sell,price,0.)
        holding=(holding&~sell)|buy
        first[buy&(first<0)]=h
        gross[:,h]=money+holding*closes[:,h,None]-1.
        turnover[:,h]=volume
        records["sold"][:,h]=sell;records["bought"][:,h]=buy;records["holding"][:,h]=holding
        if h==t-1:
            break
        # At this close the features of the next decision become visible. The last close
        # does not release new orders outside the episode.
        days_out=h-ref
        stable=vol[:,h+1]<=vol[positions,ref]
        at_risk=p[:,h+1]<p[positions,ref+1]
        eligible=(sec[:,h+1]==sec[positions,ref])&(sec[:,h+1]>0)
        eligible&=(np.isfinite(industry[:,h+1])&np.isfinite(industry[positions,ref])&
                   np.isfinite(market[:,h+1])&np.isfinite(market[positions,ref]))
        joint=eligible&stable&(industry[:,h+1]<=industry[positions,ref])&(market[:,h+1]<=market[positions,ref])
        permit=np.column_stack([days_out>=k for k in (0,1,3,5)]+[stable,at_risk,joint])&~holding
        records["blocked"][:,h,-1]=~eligible&~holding[:,-1]
        records["permitted"][:,h]=permit
        release[permit&(release<0)]=h
        allowed=permit
    require((records["sold"].sum(1)-records["bought"].sum(1)==(~holding).astype(int)).all()
            and not (records["sold"]&records["bought"]).any(),"Inventory imbalance")
    return dict(gross=gross,turnover=turnover,close=closes,trade=trade,first=first,
                first_release=release,common=common,trigger=stop,**records)
