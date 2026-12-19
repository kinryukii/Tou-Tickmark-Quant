"""Assess all three T6 components on their own matched support, using no outcome to choose a model."""
import argparse
from time import perf_counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (study,storage,t6_bar_rules as rules,t6_bar_runner as runner,t6_bar_stats as stats)
from .resources import JobMeter
from .t6_bar_protocol import (SCOPE,END,POLICY,require,check,seal,root,modules,code,keyed,
                              EXIT,ENTRY,RESET,WATCH,FEES,HORIZONS)


def identity(key):
    m,rec=runner.ready(key)
    return dict(protocol_id=storage.digest(POLICY),fit_identity=dict(key=key,receipt=rec),
                methods={**modules("runner","score","stats"),**code("t6_a2_local_metrics","t6_a2_metrics")},
                report="Matched development. Costs are per side, weighted average day then asset. "
                "Negative buy-cost utility. ES95 difference positive for risk reduction. "
                "No payoff for incomplete paths. Complete tapes and observed stable sector "
                "define post-hoc matched subsets, not order conditions."),m


class Stats:
    def __init__(self,x,b,meta):
        self.x=x
        self.b=b
        self.meta=meta
        self.d=x["day"].astype(int)+1
        self.a=x["asset_id"].astype(int)
        self.known=np.isfinite(x["next_gap"])
        self.low=x["next_gap"]<=x["line_D"][:,0]
        self.high=x["next_gap"]>x["line_D"][:,1]
        self.days=np.asarray(meta["days"]+[""],dtype="U10")
        self.dates=self.days[self.d]
        self.cusip=np.asarray(meta["assets"])[self.a]
        self.years=np.array([int(d[:4]) if d else 0 for d in self.dates])
        self.checks={"as_traded":x["basis"],"base_stream":b["stream"]==0,"full_day":b["whole"],
                     "aligned_close":b["whole"]&(np.abs(b["close"]/x["term"][:,0]-1.)<=.01)}
        self.records=dict(row=x["row"],decision=self.days[x["day"]],session=self.dates,
                          cusip=self.cusip,known=self.known,as_traded=x["basis"],line_stop=self.low,
                          line_high=self.high,minute_source=b["source"],minute_count=b["count"],
                          session_length=b["length"],start_available=np.isfinite(b["now"]),
                          complete=b["whole"],same_close_1pct=self.checks["aligned_close"])
        self.n=len(self.d)

    def count(self,mask):
        n=np.flatnonzero(mask)
        return dict(rows=len(n),assets=len(np.unique(self.a[n])),dates=len(np.unique(self.d[n])),
                    low=int(self.low[n].sum()),high=int(self.high[n].sum()),
                    start=str(self.dates[n[0]]) if len(n) else None,end=str(self.dates[n[-1]]) if len(n) else None)

    def profile(self,ids,v,names,ref,main,other=(),extra=None,slices=None):
        d=self.d[ids]
        a=self.a[ids]
        r=stats.summarize(d,a,v,names,ref,primary=main,other=other,extra=extra)
        if r and slices is not None:
            r["split"]=stats.sliced(d,a,v,names,ref,self.years[ids],slices)
        return r

    def exits(self):
        x,b=self.x,self.b
        z=rules.stop(x,b)
        gross=z["gross"]
        turnover=z["turnover"]
        out={}
        for j,h in enumerate(HORIZONS):
            cohort=z["eligible"]&np.isfinite(x["term"][:,j])
            ids=np.flatnonzero(cohort)
            self.records["stop_valid_"+str(h)]=cohort
            require(len(ids)>0,"No usable overnight sample")
            turn=turnover[ids,:5]
            hit=z["hit"][ids,:5]
            info=dict(population=self.count(cohort),fees={},trade_cases={})
            for f in FEES:
                net=gross[ids,:5,j]*10000.-f*turn
                main=(f==5 and h==5)
                split={k:u[ids] for k,u in self.checks.items()} if main else None
                info["fees"][str(f)]=self.profile(ids,net,EXIT[:5],"hold",main,("history","fixed5","ewma2"),
                                extra={"trigger":hit,"turnover":turn},slices=split)
                if f==5:
                    triggered=self.low[ids]
                    info["on_model_hits"]=self.profile(ids[triggered],net[triggered],EXIT[:5],"hold",False)
                    for col,tag in enumerate(EXIT[:5]):
                        sel=hit[:,col]
                        if not sel.any():
                            continue
                        w=stats.weights(self.d[ids[sel]])
                        gain=(net[sel,col]-net[sel,0])
                        info["trade_cases"][tag]=dict(count=int(sel.sum()),gain=float(w@gain),
                            missed_rebound=float(w@np.maximum(-gain,0.)),saved_fall=float(w@np.maximum(gain,0.)),
                            rebound_fraction=float(w@(gain<0)),
                            gap_over_line_bp=float(w@z["overshoot"][ids[sel],col])*10000.)
            include=cohort&z["valid"][:,5]
            sub=np.flatnonzero(include)
            info["legacy"]=self.profile(sub,gross[sub,:,j]*10000.-5*turnover[sub],EXIT,"legacy5q10",h==5)
            out[str(h)]=info
        for col,tag in enumerate(EXIT[1:],1):
            self.records["sell_"+tag]=z["hit"][:,col]&np.isfinite(b["now"])&z["valid"][:,col]
        self.records["sell_signal_px_move"]=x["line_D"][:,0]
        self.records["sell_realized_bp_if_triggered"]=np.where(self.low,10000*(b["now"]-1.),np.nan)
        return out

    def purchases(self):
        x,b=self.x,self.b
        z=rules.buy(x,b)
        out=dict(population=self.count(z["eligible"]),fees={},trade_cases={},on_model_hits={})
        ids=np.flatnonzero(z["eligible"])
        require(len(ids)>0,"No complete minute paths")
        ref=self.high[ids]
        fills=z["filled"][ids]
        refcost=z["turnover"][ids]
        for f in FEES:
            utility=-10000*z["cost"][ids]-f*refcost
            main=(f==5)
            split={k:v[ids] for k,v in self.checks.items()} if main else None
            out["fees"][str(f)]=self.profile(ids,utility,ENTRY,"now",main,("history","wait10","wait30"),
                         extra=dict(completion=fills,turnover=refcost),slices=split)
            out["on_model_hits"][str(f)]=self.profile(ids[ref],utility[ref],ENTRY,"now",main,
                          ("history","wait10"),extra=dict(completion=fills[ref]))
            if main:
                for k,name in enumerate(ENTRY):
                    q=ref if name!="history" else z["high_E"][ids]
                    if not q.any():
                        continue
                    w=stats.weights(self.d[ids[q]])
                    missing=~fills[q,k]
                    opportunities=z["cost"][ids[q],k]*10000.
                    filled=~missing
                    when=z["starts"][ids[q],k]
                    gain=utility[q,k]-utility[q,0]
                    out["trade_cases"][name]=dict(count=int(q.sum()),unfilled=int(missing.sum()),
                              weighted_miss=float(w@missing),net_gain=float(w@gain),
                              median_fill_minute=float(np.median(when[filled])) if filled.any() else None,
                              lost_rally_bp=float(w@(np.maximum(opportunities,0.)*missing)),
                              avoided_loss_bp=float(w@(np.maximum(-opportunities,0.)*missing)))
        self.records["buy_valid"]=z["eligible"]
        for j,k in enumerate(ENTRY):
            self.records["buy_at_"+k]=z["starts"][:,j]
            self.records["buy_cost0_bp_"+k]=10000*z["cost"][:,j]
            self.records["buy_gross_notional_"+k]=np.where(z["eligible"],z["turnover"][:,j],np.nan)
        return out


    def reentries(self,dest):
        x,b=self.x,self.b
        align=rules.align(x,b)
        origin=align["origin"]
        idx=align["idx"][align["eligible"]]
        ids=idx[:,0]
        require(len(ids)>0,"No comparable recovery window")
        z=rules.recover(x,b,idx)
        common=z["common"]
        sids=ids[common]
        exposed=np.zeros(self.n,bool);exposed[origin]=True
        planned=np.zeros(self.n,bool);planned[ids]=True
        joint=np.zeros(self.n,bool);joint[sids]=True
        self.records.update(episode=exposed,episode_complete=planned,episode_joint=joint)
        out=dict(raw_hits=int(self.low.sum()),after_lock=len(origin),
                 all_days=int(align["all_days"].sum()),clean=int(align["clean"].sum()),
                 population=self.count(planned),joint_population=self.count(joint),
                 missing_joint=int((~common).sum()),horizons={})
        rerecord=z["sold"][:,1:].any(1)
        skip=z["first"]<0
        no_signal=z["first_release"]<0
        extra=dict(reentered=~skip,permission=~no_signal,repeat=rerecord,holding=z["holding"][:,-1],
                   days_out=(~z["holding"][:,1:]).sum(1),sell_count=z["sold"].sum(1),
                   buy_count=z["bought"].sum(1),missed_by_missing=z["blocked"].any(1))
        for h in (*HORIZONS,WATCH):
            bucket={"core":{},"joint":{}}
            for f in FEES:
                v=z["gross"][:,h]*10000-f*z["turnover"][:,h]
                for k,mask,l in (("core",np.ones(len(ids),bool),6),("joint",common,7)):
                    main=(h==WATCH and f==5)
                    extra_h={a:d[mask,:l] for a,d in extra.items()} if h==WATCH else None
                    split={k0:m[ids[mask]] for k0,m in self.checks.items()} if main else None
                    report=self.profile(ids[mask],v[mask,:l],RESET[:l],"immediate",main,("wait3",),
                                        extra=extra_h,slices=split)
                    if report and h==WATCH and f==5:
                        w=stats.weights(self.d[ids[mask]])
                        for j,tag in enumerate(RESET[:l]):
                            sel=z["first"][mask,j]
                            delta=v[mask,j]-v[mask,0]
                            report["arms"][tag].update(reentered_count=int((sel>0).sum()),
                                 repeat_count=int(rerecord[mask,j].sum()),
                                 denied_count=int((sel<0).sum()),blocked_count=int(extra["missed_by_missing"][mask,j].sum()),
                                 median_entry=float(np.median(sel[sel>=0])) if (sel>=0).any() else None,
                                 avoided_bp=float(w@np.maximum(delta,0.)),missed_bp=float(w@np.maximum(-delta,0.)))
                        report["no_reentry"]=float(w@(z["gross"][mask,0,0]*10000-f*z["turnover"][mask,0,0]))
                        report["no_stop"]=float(w@((z["close"][mask,h]-1)*10000))
                    bucket[k][str(f)]=report
            out["horizons"][str(h)]=bucket
        data={"origin_row":np.repeat(x["row"][ids],WATCH+1),"decision_row":x["row"][idx].ravel(),
              "cusip":self.cusip[idx].ravel(),"session":self.dates[idx].ravel(),
              "after":np.tile(np.arange(WATCH+1),len(idx)),
              "trigger":z["trigger"].ravel(),"aligned_joint":np.repeat(common,WATCH+1),
              "close":z["close"].ravel(),"price":z["trade"].ravel()}
        for k in ("sold","bought","holding","cancel","permitted","blocked","gross","turnover"):
            for j,name in enumerate(RESET):
                data[k+"_"+name]=z[k][:,:,j].ravel()
        write_table(dest/"reentry.parquet",data)
        return out


def write_table(path,data):
    t=pa.table(data)
    require(t.num_columns==len(data),"Incomplete projection")
    pq.write_table(t,path,compression="zstd",row_group_size=8192)


def evaluate(folder,key,manifest,spec,attempt):
    meter=JobMeter()
    x,b=runner.load(key,manifest)
    meta=storage.read(keyed("results","panel",runner.resolve(key)[0]["panel"])/"index.json")
    obj=Stats(x,b,meta)
    support=dict(known=obj.known,minutes=b["source"]>=0,first=np.isfinite(b["offset0"]),
                 first_two=np.isfinite(b["now"]),whole=b["whole"],**obj.checks)
    counts={k:obj.count(v) for k,v in support.items()}
    counts.update(as_traded_and_complete=obj.count(x["basis"]&b["whole"]),
                  usable_alignment=obj.count(np.isfinite(b["now"])&obj.checks["aligned_close"]))
    ans={"spec":spec,"coverage":counts,"rows":obj.n,"cutoff":END,"formal":False}
    for name,compute in (("stop",obj.exits),("buy",obj.purchases),("reset",lambda:obj.reentries(folder))):
        start=perf_counter()
        ans[name]=compute()
        ans[name]["elapsed"]=perf_counter()-start
        print("scored",name,"seconds",round(ans[name]["elapsed"],2),flush=True)
    write_table(folder/"opportunities.parquet",obj.records)
    ans["meter"]=meter.snapshot()
    storage.write(folder/"scores.json",ans)
    seal(folder,dict(key=storage.digest(spec),source=key,trial=attempt))


def run(key):
    meter=JobMeter()
    spec,manifest=identity(key)
    rid=storage.digest(spec)
    loc=root("results","evaluation",rid)
    with study.track(SCOPE,"evaluation",spec) as event:
        fresh=storage.publish(loc,lambda tmp:evaluate(tmp,key,manifest,spec,event.key))
        receipt=check(loc,key=rid,source=key)
        event.result=dict(key=rid,hash=receipt["digest"],new=fresh,new_fit=0,
                          bytes=storage.tree_bytes(loc),resources=meter.snapshot())
        print("scores",event.result,flush=True)
    return rid


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    with threadpool_limits(limits=1):
        run(cli.parse_args().key)
