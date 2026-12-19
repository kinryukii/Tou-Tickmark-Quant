"""Representative-fold, registered CPU/RAM measurements. No evaluation results consumed."""
import argparse
import gc
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import (t4_wide as w,t4_wide_bank as b,study,storage,t4_research_models as rm,
               t4_sector_models as sm,t4_timing_models as tm,t4_windowed_models as win,
               t4_research_fast_fit as fast,t4_research_fast_predict as fastp,t4_intraday as intra)
from .resources import JobMeter

PILOT=('2023-02','2023-04')
MODS=('t4_wide_bench','t4_wide_bank','t4_research_models','t4_sector_models','t4_timing_models',
      't4_windowed_models','t4_research_fast_fit','t4_research_fast_predict','t4_intraday')


def measure(key,s,mode):
    meter=JobMeter()
    ref=b.frames_for(key,PILOT)
    spec=w.register('fixed performance development pilot, no evaluation',dict(input=ref.id,blocks=ref.hashes),
             MODS,range=PILOT,probe=mode,sector=s,branch=rm.MODEL_PROTOCOL,paired=sm.MODEL_SPEC,
             backward=tm.MODEL_SPEC,window=win.MODEL_SPEC,primary=intra.GBDT,threads=1,
             side='buy or joint sides',fold=[30,20],discard='only operational pilot statistics retained')
    with study.track(w.scope(),'fit',spec) as trial,threadpool_limits(limits=1):
        w.emit('registered',attempt=trial.attempt,sector=s,mode=mode,design=trial.key)
        bk=b.Bank(ref,s)
        origin=bk.day0+30
        hist=bk.history(origin,30)
        result=dict(fit=trial.key,days=len(hist),timing={},sector=s,mode=mode)
        def note(name,stamp,**extra):
            r=w.guard(meter)
            result['timing'][name]=dict(seconds=round(perf_counter()-stamp,4),peak=r['job_peak_commit_bytes'],**extra)
            w.emit(name,**result['timing'][name],available=r['system_available_physical_bytes'])
        if mode=='core':
            fast.install(duplicate_heads=True,histogram_bins=True)
            fastp.install()
            stamp=perf_counter()
            a=bk.load(hist,stress=0,side=0)
            x=b.fixed(a,324,0)
            v=b.realtime(x)
            end=b.deadline(a['width'])
            sch=a['schedule'].reshape(-1,324)
            y=b.paired(b.paths(a,0),b.grid(sch,end))
            ww,ok=b.ready_rows(y,end)
            ready=np.isfinite(v).all(axis=-1)&(np.arange(324)<end[:,None])
            assets=np.repeat(a['ticker_id'],2)
            ix,minute=np.where(ready)
            raw=v[ix,minute]
            target=y[ix,minute]
            asset=assets[ix]
            def batches():
                for i in range(0,len(raw),4096):
                    yield raw[i:i+4096],target[i:i+4096],asset[i:i+4096]
            note('project',stamp,rows=len(raw),stock_days=len(hist))
            for model in ('ridge','str','hist_gbdt','extra_trees','mixed_ridge','quantile','gam','tail_history'):
                stamp=perf_counter()
                z=rm.fit_tabular(model,batches)
                note('fit_'+model,stamp)
                stamp=perf_counter()
                for i in range(0,len(raw),4096):
                    if not np.isfinite(z.predict(raw[i:i+4096],asset[i:i+4096])).all():
                        raise ValueError('Nonfinite estimator')
                note('predict_'+model,stamp)
                del z
                gc.collect()
            a1,a2=np.where(ok)
            def order_batches():
                for i in range(0,len(a1),4096):
                    ix=a1[i:i+4096],a2[i:i+4096]
                    yield x[ix],y[ix],ww[ix],np.full(len(ix[0]),w.SECTORS.index(s)+1,dtype=np.int8)
            stamp=perf_counter()
            models=sm.fit_tabular(order_batches,capacity_column=5,remaining_column=2)
            note('paired',stamp,n=len(models),rows=len(a1))
            stamp=perf_counter()
            for args in order_batches():
                for model in models.values():
                    model.predict(args[0],args[-1])
            note('paired_predict',stamp)
        else:
            stamp=perf_counter()
            history=[]
            for d in np.unique(bk.meta['day'][hist]):
                a=bk.load(bk.dates(d,d+1),stress=0)
                z=b.make_block(bk,a,int(a['width'][0]))
                if mode=='window':
                    z['continuation']=win.continuation(z,None)
                history.append(z)
            clock=bk.ref.calendar[bk.name(origin)][0]
            note('history',stamp,n=len(history))
            stamp=perf_counter()
            if mode=='window':
                model=win.fit(history,clock)
                note('window_fit',stamp)
                stamp=perf_counter()
                for a in history:
                    z=win._signals({k:v for k,v in a.items() if k!='first_at'},model)
                note('window_predict',stamp)
            elif mode=='backward':
                model=tm.fit(history,clock)
                note('backward_fit',stamp,n=len(model['levels']))
                stamp=perf_counter()
                for a in history[:3]:
                    tm.actions(a,model)
                note('backward_predict_3days',stamp)
        trial.result=dict(**result,resources=meter.snapshot())
        w.emit('measured',sector=s,resources=trial.result['resources'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tape')
    p.add_argument('sector',choices=w.SECTORS)
    p.add_argument('mode',choices=['core','backward','window'])
    a=p.parse_args()
    measure(a.tape,a.sector,a.mode)
