"""Finite, disjoint assistance for an existing V3 conditional queue with unchanged statistical identity."""
from argparse import ArgumentParser
from contextlib import closing
from time import perf_counter
import gc,os,sqlite3,json
from threadpoolctl import threadpool_limits
from . import (t4_v3 as v,storage,study,t4_wide as w,t4_v3_safeio as safe,t4_v3_pressure as pressure,
      t4_v3_bank as bank,t4_v3_size as size,t4_v3_store as disk,t4_v3_compare as compare,
      t4_v3_fast21 as pct,t4_v3_fast24 as trees,t4_v3_bincheck as bins)
from .t4_sector import single_writer

def dispatch_order(attempt):
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""SELECT json_extract(d.spec,'$.protocol.cohorts'),json_extract(d.spec,'$.protocol.workers'),
               a.status FROM attempts a JOIN designs d ON d.id=a.design_id WHERE a.id=? AND
               json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.design')=? AND
               json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND
               json_extract(d.spec,'$.protocol.stage')='Finite V3 conditional cohort queue'""",(attempt,v.NAME,w.END)).fetchone()
        if not row:raise ValueError('Missing conditional queue')
        started={name for name, in db.execute("""SELECT json_extract(d.spec,'$.protocol.cohort') FROM attempts a
                JOIN designs d ON d.id=a.design_id WHERE a.id>? AND a.status='started' AND
                json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.design')=? AND
                json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.family')=?
                AND json_extract(d.spec,'$.protocol.stage')='V3 conditional multi-size development training'""",
                (attempt,v.NAME,w.END,size.GROUP))}
    order=json.loads(row[0])
    # Read only the immutable dispatch identity and checkpoint state. Live JSON sharing is not required.
    free=[n for n in order if n not in started and not disk.complete(n,size.GROUP)
          and not (disk.base('training',n,size.GROUP)/'fits.db').exists()]
    gap=row[1] if row[2]=='started' else 0
    return order,free,gap

def run(attempt,labels):
    meter=v.JobMeter()
    pressure.headroom(meter,1870)
    order,available,offset=dispatch_order(attempt)
    if not labels:labels=available[offset:]
    if not labels or not set(labels)<=set(order) or len(set(labels))!=len(labels):
        raise ValueError('Missing or duplicate requested worker')
    proof={k:compare.verify(k) for k in ('percentcheck','weightcheck')}
    if not all(p['accepted'] for p in proof.values()):
        raise ValueError('Missing equivalent threshold or tree result')
    cfg=size.settings()
    common=bank.Shared()
    spec=v.register('Disjoint precomputed conditional cohorts using the exact queue order',
        ['t4_v3_frontier','t4_v3_size','t4_v3_compare','t4_v3_fast21','t4_v3_fast24','t4_v3_safeio','t4_v3_store'],
        dispatch=attempt,settings=cfg,checks=proof,cohorts=labels,
        condition='One supplemental CPU lane. Use the current registered dispatch list. Skip at least one entire pending wave of active controller width. Recheck unclaimed status before each start. No preemption of partial, locked or sealed cohorts.')
    journal=v.path('training','progress','conditional-supplement.json')
    with (single_writer(v.path('training','locks','conditional-supplement')),safe.progress() as retry,
          study.track(w.scope(),'fit',spec) as trial,threadpool_limits(limits=1),pct.enable('conditional') as hist,
          trees.enable() as weighted,bins.sharing(cfg['proof']['19']['accepted']) as cache):
        started=perf_counter()
        completed={}
        held=[]
        def status(label):
            obj=dict(pid=os.getpid(),current=label,attempt=trial.attempt,completed=completed,held=held,
                     trees=weighted,quantile=hist,cache=cache,retries=retry,elapsed=round(perf_counter()-started,3),
                     meter=meter.snapshot())
            storage.atomic_write(journal,obj)
            return obj
        for label in labels:
            pressure.headroom(meter,1780)
            sequence,ready,depth=dispatch_order(attempt)
            if sequence!=order:raise ValueError('Different master dispatch order')
            if label not in ready[depth:]:
                held.append(label)
                continue
            status(label)
            result=size.fit_group(common,label,cfg,meter)
            if not result.get('complete') or result.get('reused'):
                raise ValueError('Incompatible supplemental worker')
            completed[label]=result
            w.emit('supplement_complete',**result)
            common.maps.clear()
            gc.collect()
        trial.result=dict(status(None),new_fits=0,subtrials=[x['attempt'] for x in completed.values()])
        w.emit('supplement_end',attempt=trial.attempt,finished=len(completed),held=held)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('dispatch',type=int)
    p.add_argument('labels',nargs='*')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.check:
        seq,free,gap=dispatch_order(a.dispatch)
        print(len(seq),len(free),gap,free[:gap],free[gap:gap+9])
    else:
        run(a.dispatch,a.labels)
