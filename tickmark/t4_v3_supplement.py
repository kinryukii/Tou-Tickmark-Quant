"""Finish pending, disjoint conditional cohorts with proven weight handling in spare CPU time."""
from argparse import ArgumentParser
from time import perf_counter
import gc,os
from threadpoolctl import threadpool_limits
from . import (t4_v3 as v,t4_wide as w,storage,study,t4_v3_size as size,t4_v3_bank as bank,t4_v3_compare as compare,
               t4_v3_fast21 as pct,t4_v3_fast24 as trees,t4_v3_store as disk,t4_v3_bincheck as bins,t4_v3_pressure as pressure)
from .t4_sector import single_writer

def run(labels):
    meter=v.JobMeter()
    pressure.headroom(meter,1940)
    cfg=size.settings()
    common=bank.Shared()
    priority=sorted((sum(len(x) for x in common.select(*k)),label) for label,k in common.names.items()
                     if label!='per_security')
    queue=[k for _,k in sorted(priority,key=lambda x:(-x[0],x[1]))]
    if not labels or len(set(labels))!=len(labels) or not set(labels)<=set(queue):
        raise ValueError('Unknown or repeated conditional group')
    proof={k:compare.verify(k) for k in ('percentcheck','weightcheck')}
    if not all(x['accepted'] for x in proof.values()):
        raise ValueError('Missing weighted tree timing or accuracy proof')
    spec=v.register('Conditional validated weighted trees on disjoint remaining cohorts',
        ['t4_v3_supplement','t4_v3_fast24','t4_v3_weightcheck','t4_v3_fast21','t4_v3_size'],
        cohorts=labels,proof=proof,ceiling=1,config=cfg,weight=trees.GOAL,
        rule='Only unstarted cohorts at least nine places behind the current dispatch or explicit zero-increment validation. Same design/checkpoints and estimators. No account.')
    journal=v.path('training','progress','conditional-supplement.json')
    with (single_writer(v.path('training','locks','conditional-supplement')),study.track(w.scope(),'fit',spec) as trial,
          threadpool_limits(limits=1),pct.enable('conditional') as quantile,
          trees.enable() as counts,bins.sharing(cfg['proof']['19']['accepted']) as cache):
        begin=perf_counter()
        complete={}
        held=[]
        def report(current):
            info=dict(pid=os.getpid(),current=current,attempt=trial.attempt,completed=complete,held=held,trees=counts,
                     quantile=quantile,cache=cache,elapsed=round(perf_counter()-begin,3),meter=meter.snapshot())
            storage.atomic_write(journal,info)
            return info
        for label in labels:
            pressure.headroom(meter,1860)
            state=storage.read(v.path('training','progress','conditional.json'))
            done=disk.complete(label,size.GROUP)
            if not done and state['remaining']:
                active=state['running']
                if label in active or (disk.base('training',label,size.GROUP)/'fits.db').exists():
                    held.append(label)
                    continue
                waiting=[x for x in queue if not disk.complete(x,size.GROUP) and x not in active]
                if label not in waiting or waiting.index(label)<9:
                    held.append(label)
                    continue
            report(label)
            w.emit('supplement_begin',attempt=trial.attempt,label=label,free=meter.snapshot()['system_available_physical_bytes'])
            result=size.fit_group(common,label,cfg,meter)
            if not result['complete'] or (done and (result['new_fits'] or result['new_bytes'])):
                raise ValueError('Different conditional completion')
            complete[label]=result
            w.emit('supplement_complete',**result)
            gc.collect()
        info=report(None)
        trial.result=dict(info,new_fits=0,subtrials=[x['attempt'] for x in complete.values()])
        w.emit('supplement_end',trial=trial.attempt,finished=len(complete),held=held,trees=counts)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='+')
    run(p.parse_args().labels)
