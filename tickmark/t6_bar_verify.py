"""Audit immutable T6 bar results against marked inventories, event clocks and independent arithmetic."""
import argparse
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import storage,study,t6_bar_score as score,t6_bar_runner as runner,t4_minute_index as minutes
from .t6_bar_protocol import (SCOPE,END,POLICY,require,check,seal,root,modules,keyed,
                              EXIT,ENTRY,RESET,WATCH,FEES,HORIZONS)
from .resources import JobMeter


def binding(rid):
    loc=root("results","evaluation",rid)
    r=check(loc,key=rid)
    s=storage.read(loc/"scores.json")
    key=s["spec"]["fit_identity"]["key"]
    info,manifest=score.identity(key)
    require(storage.digest(info)==rid==storage.digest(s["spec"]) and s["cutoff"]==END and
            not s["formal"] and r["fields"]["source"]==key,"Wrong evaluation binding")
    audit=dict(protocol_id=storage.digest(POLICY),fit_identity=info["fit_identity"],
               result=rid,score_digest=r["digest"],code=modules("verify"),
               checks="Post-fit accounting audit, no arms added. One raw minute source per year "
                      "and event type, full recorded population, exposure and stop order invariants.")
    return audit,s,manifest


def equal(v,w):
    np.testing.assert_allclose(v,w,atol=1e-9,rtol=1e-11,equal_nan=True)


def confirm(aggregate,days,values,names):
    """Independent, unvectorized weighted fractional tail boundary and paired day totals."""
    if not len(days):
        require(aggregate is None,"Empty subgroup reported")
        return 0
    ids,n=np.unique(days,return_counts=True)
    sizes=dict(zip(ids,n))
    w=np.array([1./sizes[k] for k in days])
    require(aggregate["rows"]==len(days) and aggregate["dates"]==len(ids),"Wrong denominator")
    ref=values[:,names.index(aggregate["reference"])]
    for name,v in zip(names,values.T,strict=True):
        rec=aggregate["arms"][name]
        equal(rec["value"],np.average(v,weights=w))
        equal(rec["gain"],np.average(v-ref,weights=w))
        target=.05*len(ids)
        left=target
        acc=0.
        for i in np.argsort(v):
            take=min(left,w[i]);acc+=take*v[i];left-=take
            if left<=1.e-12:
                break
        equal(rec["es"],-acc/target)
    return len(names)


def spot(x,b,days,assets):
    events=np.isfinite(b["now"])
    first={}
    for p in np.flatnonzero(events):
        d=days[x["day"][p]+1]
        kind=("low" if x["next_gap"][p]<=x["line_D"][p,0] else
              "high" if x["next_gap"][p]>x["line_D"][p,1] else "regular")
        if kind=="high" and not b["whole"][p]:
            continue
        first.setdefault((d[:4],kind),int(p))
    ix=minutes.MinuteIndex()
    wanted=defaultdict(dict)
    for p in first.values():
        d=days[x["day"][p]+1]
        wanted[d[:7]][d,assets[x["asset_id"][p]],int(b["source"][p])]=p
    checked=set()
    for m,lookup in wanted.items():
        tab=pq.ParquetFile(ix._part("months/"+m+".parquet")).read(use_threads=False)
        for r in tab.to_pylist():
            f=r["source_id"]
            p=lookup.get((r["session"],r["asset"],f))
            if p is None or p in checked or b["vendor"][p]!=r["vendor"]:
                continue
            z=list(minutes._source(f,ix.files[str(f)],[r],ix.hours))[0][1]
            values=np.frombuffer(z["tape"],"<f8").reshape(-1,5)
            scale=(1+x["next_gap"][p])/values[0,0]
            equal(b["now"][p],values[1,0]*scale)
            if b["whole"][p]:
                equal([b["at11"][p],b["at31"][p]],values[[11,31],0]*scale)
                for j,k in enumerate(("line_E","line_D")):
                    _,u,h=x[k][p]
                    eligible=range(1,len(values))
                    at=next((t for t in eligible if x["next_gap"][p]<=u or values[t,0]*scale<=1+h),-1)
                    require(b["release"][p,j]==at,"Order filled outside authorized cap or too late")
                    equal(b["paid"][p,j],np.nan if at<0 else values[at,0]*scale)
            checked.add(p)
    require(checked==set(first.values()),"A registered source could not be reconstructed")
    return len(checked)


def audit_results(loc,s,m):
    rid=s["spec"]["fit_identity"]["key"]
    x,b=runner.load(rid,m)
    meta=storage.read(keyed("results","panel",runner.resolve(rid)[0]["panel"])/"index.json")
    days=meta["days"];assets=meta["assets"]
    samples=spot(x,b,days,assets)
    table=pq.ParquetFile(loc/"opportunities.parquet").read(use_threads=False)
    v={k:table[k].to_numpy() for k in table.column_names}
    require(np.array_equal(v["row"],x["row"]) and all(y<END for y in v["session"]),"Calendar or row mismatch")
    d=x["day"].astype(int)+1
    limits=np.column_stack((np.full(len(d),-np.inf),np.full(len(d),-.05),
            -2*x["rms"],x["line_E"][:,0],x["line_D"][:,0],x["q10"]))
    signal=x["next_gap"][:,None]<=limits
    for j,name in enumerate(EXIT[1:],1):
        expect=signal[:,j]&np.isfinite(b["now"])&(limits[:,j]>-1)&(limits[:,j]<0)
        require(np.array_equal(v["sell_"+name],expect),"Stop crossed on wrong day")
    compared=0
    for j,h in enumerate(HORIZONS):
        use=v["stop_valid_"+str(h)]
        for f in FEES:
            outcome=np.where(signal[use,:5],b["now"][use,None]*(10000-f),x["term"][use,j,None]*10000)-10000
            compared+=confirm(s["stop"][str(h)]["fees"][str(f)],d[use],outcome,EXIT[:5])
    full=v["buy_valid"]
    gap=x["next_gap"][full]
    high=v["line_high"][full]
    now=b["now"][full];end=x["term"][full,0]
    for f in FEES:
        outcomes=[]
        for j,name in enumerate(ENTRY):
            start=v["buy_at_"+name][full]
            require(((start>=1)|(start==-1)).all(),"Missing simulated order")
            if j<3:
                require((start==(1,11,31)[j]).all(),"Wrong delay")
            elif j<5:
                _,u,h=x[("line_E","line_D")[j-3]][full].T
                require((start[gap<=u]==1).all(),"Paused on equality")
                passed=(gap>u)&(start>0)
                require((b["paid"][full,j-3][passed]<=h[passed]+1).all(),"Exceeded buy cap")
            else:
                require(np.array_equal(start==-1,high),"Wrong skip policy")
            price=(now,b["at11"][full],b["at31"][full],b["paid"][full,0],b["paid"][full,1],now)[j]
            marked=np.where(start>0,price*(1.+f/10000),end)
            score0=(1-marked/now)*10000
            equal(score0,-v["buy_cost0_bp_"+name][full]-v["buy_gross_notional_"+name][full]*f)
            outcomes.append(score0)
        outcomes=np.column_stack(outcomes)
        compared+=confirm(s["buy"]["fees"][str(f)],d[full],outcomes,ENTRY)
        compared+=confirm(s["buy"]["on_model_hits"][str(f)],d[full][high],outcomes[high],ENTRY)
    raw=pq.ParquetFile(loc/"reentry.parquet").read(use_threads=False)
    records={k:raw[k].to_numpy().reshape(-1,WATCH+1) for k in raw.column_names}
    idx=np.searchsorted(x["row"],records["decision_row"])
    require(np.array_equal(x["row"][idx],records["decision_row"]) and (np.diff(d[idx])==1).all()
            and not np.diff(x["asset_id"][idx]).any(),"Non-contiguous position path")
    need=np.flatnonzero(v["episode_complete"])
    require(np.array_equal(idx[:,0],need),"Episode disappearance")
    last={}
    for z in np.flatnonzero(v["episode"]):
        a=x["asset_id"][z]
        require(signal[z,4] and d[z]-last.get(a,-100)>WATCH,"Double counted event window")
        last[a]=d[z]
    require(np.array_equal(records["trigger"],signal[idx,4]),"Unconfirmed trigger")
    common=records["aligned_joint"][:,0]
    require(np.array_equal(common,v["episode_joint"][need]),"Misreported joint comparison")
    close=np.cumprod(x["term"][idx,0],axis=1)
    price=np.column_stack((np.ones(len(need)),close[:,:-1]))*b["now"][idx]
    equal(records["close"],close);equal(records["price"],price)
    gross=[];vols=[]
    for name in RESET:
        sells=records["sold_"+name];buys=records["bought_"+name]
        possession=1+np.cumsum(buys.astype(int)-sells,axis=1)
        require(not (sells&buys).any() and not (buys&records["trigger"]).any() and
                np.array_equal(possession,records["holding_"+name].astype(int)) and
                np.array_equal(buys[:,1:],records["permitted_"+name][:,:-1]&~records["trigger"][:,1:]),
                "Inconsistent re-entry cash or inventory")
        net=np.cumsum((sells.astype(int)-buys)*price,axis=1)+possession*close-1.
        turnover=np.cumsum((sells|buys)*price,axis=1)
        equal(net,records["gross_"+name]);equal(turnover,records["turnover_"+name])
        gross.append(net);vols.append(turnover)
    for h in (*HORIZONS,WATCH):
        for f in FEES:
            net=(np.stack(gross,axis=2)[:,h]*10000.-np.stack(vols,axis=2)[:,h]*f)
            z=s["reset"]["horizons"][str(h)]
            compared+=confirm(z["core"][str(f)],d[need],net[:,:6],RESET[:6])
            compared+=confirm(z["joint"][str(f)],d[need][common],net[common],RESET)
    return dict(raw_spots=samples,opportunities=len(d),buy_cases=int(full.sum()),
                arm_checks=compared,episodes=len(idx),position_days=raw.num_rows,
                strategy_state_rows=raw.num_rows*len(RESET))


def run(rid):
    meter=JobMeter()
    spec,s,m=binding(rid)
    audit=storage.digest(spec)
    dest=root("results","audit",audit)
    with study.track(SCOPE,"evaluation",spec) as ev:
        def build(tmp):
            evidence=audit_results(root("results","evaluation",rid),s,m)
            storage.write(tmp/"review.json",dict(spec=spec,evidence=evidence,resources=meter.snapshot()))
            seal(tmp,dict(key=audit,score=rid,trial=ev.key))
        new=storage.publish(dest,build)
        rec=check(dest,key=audit,score=rid)
        ev.result=dict(audit=audit,new=new,digest=rec["digest"],resources=meter.snapshot())
        print("audit",ev.result,storage.read(dest/"review.json")["evidence"],flush=True)
    return audit


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("score")
    with threadpool_limits(limits=1):
        run(cli.parse_args().score)
