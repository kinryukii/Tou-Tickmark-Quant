"""Bounded synthetic workspace comparison. Same time, support, outputs and recursive updates."""
import hashlib,sys,subprocess,gc
from contextlib import nullcontext
from time import perf_counter,process_time
import numpy as np
from tickmark import (t4_v3 as v,t4_v3_fast10 as fast,t4_v3_pressure as pressure,
    t4_wide as w,t4_timing_models as tm,t4_wide_backward as base,t4_tech_time_rules as rules,study,storage)
from tickmark.t4_research_ten_hooks import temporary

class Sample:
    def __init__(self,n):
        self.support=[np.ones((4*n,2),bool)]
        self.support[0][::53]=False
        self.widths=[np.where(np.arange(n)%6,10,7)]
    def read(self,r,start):
        n=(self.widths[0][start:]>r).sum()
        rng=np.random.default_rng(1741+r)
        out=np.empty(n,base.RECORD)
        out['h']=rng.random((n,2,5),dtype='f')
        out['v']=rng.random((n,9),dtype='f')
        out['v'][::23]=np.nan
        out['schedule']=r+3
        for key in ('now','capacity'):
            out[key]=rng.random((n,4,2))
            out[key][::71]=np.nan
        return out

def trial(mode,n):
    meter=v.JobMeter()
    pressure.headroom(meter,1480)
    spec=v.register('synthetic memory pressure replay',['t4_v3_fast10','t4_wide_backward','t4_timing_models'],
                runner=storage.file_hash(__file__),mode=mode,sessions=n,
                purpose='Memory and arithmetic only. Hash every response, mask and state with deterministic surrogate decisions. No real inputs or model selection.')
    tape=hashlib.sha256()
    def add(*args):
        for x in args:
            tape.update(np.ascontiguousarray(x).view('u1'))
    def fit(x,y,paired,side,arms):
        add(x,y,paired,side)
        return None
    def choose(x,side,scheduled,minute,level,arms,ready,*,own_wait_only):
        add(scheduled,minute,ready)
        starts=np.empty(ready.shape,bool)
        for j,a in enumerate(arms):
            starts[:,j]=(a.wait=='own')&ready[:,j]&((np.arange(len(side))+j+minute)%3==0)
        return starts,~ready
    with study.track(w.scope(),'fit',spec) as t,rules.activate(),temporary(tm,'_fit_level',fit),temporary(tm,'_decisions',choose):
        with fast.enable('backward') if mode else nullcontext():
            subject=Sample(n)
            gc.collect()
            begin=perf_counter()
            cpu=process_time()
            results=[]
            for primary,start in ((False,0),(True,n//2)):
                results.append(base.induction(subject,start,primary,lambda:w.guard(meter)))
            cost=process_time()-cpu
            elapsed=perf_counter()-begin
            after=w.guard(meter)
            result=dict(attempt=t.attempt,new_fits=0,mode=mode,n=n,digest=storage.digest([tape.hexdigest(),results]),
                        peak=after['job_peak_commit_bytes'],rss=after['process_peak_working_set_bytes'],elapsed=elapsed,cpu=cost)
            storage.atomic_write(v.path('training','perf','ram-'+str(t.attempt)+'.json'),result)
            t.result=result
            w.emit('pressure_case',**result)
if __name__=='__main__':
    if len(sys.argv)==1:
        for mode in '0110':
            subprocess.run([sys.executable,'-B','-u','-m','tools.t4_v3_memory',mode,'36000'],check=True)
    else:
        trial(*map(int,sys.argv[1:]))
