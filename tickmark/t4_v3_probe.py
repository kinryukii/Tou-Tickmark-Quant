"""Extra V3 speed work. Measure on immutable, already completed development folds, no model promotion."""
from argparse import ArgumentParser
from contextlib import nullcontext,ExitStack
from time import perf_counter,process_time
from hashlib import sha256
from pathlib import Path
import cProfile,pstats,sys,gc,os,json,importlib
import numpy as np
from threadpoolctl import threadpool_limits
from . import (t4_v3 as v,t4_v3_classic as core,t4_v3_bank as bank,t4_v3_store as disk,t4_v3_runtime as runtime,
               t4_wide as w,t4_wide_run as run,study,storage)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

def stats(p):
    result=[]
    for (file,line,name),(cc,n,own,tot,_) in pstats.Stats(p).stats.items():
        if own+tot>.001:
            result.append(dict(name=Path(file).name+':'+str(line)+' '+name[:68],calls=n,own=round(own,6),total=round(tot,6)))
    return dict(own=sorted(result,key=lambda r:-r['own'])[:35],total=sorted(result,key=lambda r:-r['total'])[:65])

def probe(label,k,i,experiment,mode,profile):
    meter=JobMeter()
    cfg=core.optimizers()
    proof=disk.complete(label,k)
    with __import__('sqlite3').connect((disk.base('training',label,k)/'fits.db').as_uri()+'?mode=ro',uri=True) as d:
        key=json.loads(d.execute('select item from fit where i=?',(i,)).fetchone()[0])['key']
    modules=['t4_v3_probe','t4_v3_classic','t4_v3_bank','t4_v3_store','t4_v3_runtime']
    exp=None
    if experiment:
        name='t4_v3_fast'+str(experiment)
        exp=importlib.import_module('.'+name,'tickmark')
        modules.append(name)
    spec=v.register('concurrent speed test on committed V3 fold',modules,registered_fit=key,cohort=label,
          phase=k,origin_index=i,method=experiment,variant=mode,profile=profile,
          purpose='time and RAM only; no tuning from returns; same training rows and outcomes, identical policy arrays',
          feature='unchanged',goal=exp.GOAL if exp else 'profile the original numerical implementation')
    with study.track(w.scope(),'fit',spec) as t,threadpool_limits(limits=1),ExitStack() as stack:
        w.emit('profile_begin',attempt=t.attempt,phase=k,cohort=label,origin=i)
        common=bank.Shared()
        bk=bank.Bank(common,label)
        stack.enter_context(runtime.bound(bk,k))
        stack.enter_context(core.active(bk,k,cfg))
        original=core.design(bk,k,cfg)
        if run.key_for(original)!=key:
            raise ValueError('Different V3 reference')
        # A read-only snapshot of a completed development origin. Never change a running production chain.
        class Snapshot(disk.Chain):
            def check_head(self):
                if len(self.items)<=i:
                    raise ValueError('Origin not complete')
        c=stack.enter_context(Snapshot(label,k,key,create=False))
        e=core.Engine(bk,original,core.module(k),meter,c)
        e.training=v.path("training","perf")
        e.completed=[(s['name'],s['model'],s['oof']) for s in c.items[:i]]
        e.number=i
        e.origin=e.origins[i]
        e.end=e.origins[i+1]
        e.forward=bk.dates(e.origin,e.end)
        e.name=bk.name(e.origin)
        if c.items[i]['name']!=e.name or not c.items[i]['oof']:
            raise ValueError('No matching earlier development forecast')
        stack.enter_context(temporary(run,'read_output',e.get_output))
        stack.enter_context(temporary(run,'read_model',e.get_model))
        counters=None
        if exp and mode:
            counters=stack.enter_context(exp.enable(k))
        p=cProfile.Profile() if profile else None
        gc.collect()
        before=meter.snapshot()
        start=perf_counter()
        cpu=process_time()
        if p:
            p.enable()
        models,details,count=e.module.train(e)
        split=perf_counter()
        out=e.predict(models,details,e.forward)
        if p:
            p.disable()
        stop=perf_counter()
        cost=process_time()-cpu
        if k=='backward' and 'history' in e.cache:
            e.cache['history'].file.close()
        after=meter.snapshot()
        saved=c.output(e.name)
        if int(count)!=c.items[i]['fits'] or storage.digest(details)!=storage.digest(c.items[i]['details']) or out.keys()!=saved.keys():
            raise ValueError('Different rows or fit outputs')
        fingerprint=sha256()
        for name,a in out.items():
            if a.dtype!=saved[name].dtype or not np.array_equal(a,saved[name],equal_nan=True):
                raise ValueError('Different predictions or timings: '+name)
            fingerprint.update(np.ascontiguousarray(a).tobytes())
        result=dict(attempt=t.attempt,key=t.key,reference=key,new_fits=0,measured_fits=int(count),
            agree=True,digest=fingerprint.hexdigest(),label=label,phase=k,fold=i,mode=mode,experiment=experiment,
            counters=counters,profiled=profile,elapsed=stop-start,train=split-start,predict=stop-split,cpu=cost,rows=len(e.forward),
            peak=after['job_peak_commit_bytes'],rss=after['process_peak_working_set_bytes'],
            read=after['io_read_bytes']-before['io_read_bytes'],available=before['system_available_physical_bytes'])
        storage.atomic_write(v.path('training','perf','extra-'+str(t.attempt)+'.json'),
                         dict(result=result,profile=stats(p) if p else None))
        t.result=result
        w.emit('profile_end',**result)

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('label')
    ap.add_argument('phase')
    ap.add_argument('fold',type=int)
    ap.add_argument('--experiment',type=int,default=0)
    ap.add_argument('--mode',type=int,default=0,choices=(0,1))
    ap.add_argument('--profile',action='store_true')
    args=ap.parse_args()
    probe(args.label,args.phase,args.fold,args.experiment,args.mode,args.profile)
