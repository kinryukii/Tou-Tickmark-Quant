"""T4 historical-family assessment. Only finished development folds, at the original quantities."""
from argparse import ArgumentParser
from contextlib import closing
from time import perf_counter
import gc
import os
import sqlite3
import numpy as np
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_wide as w,t4_wide_run as training,t4_v3 as v,
    t4_v3_review as review,t4_v3_scoring as score,t4_v3_runtime as runtime,
    t4_v3_pressure as pressure,t4_v3_safeio as safe,t4_v3_classic as classic,
    t4_v3_store as disk,t4_v3_bank as bank,t4_v3_clockproof as clock,
    t4_v3_rowindex as index,t4_v3_compare as compare,t4_v3_costpaths as cost)
from .t4_sector import single_writer

FAMILIES=tuple(k for k in classic.PHASES if k!='terminal')
CODE=list(dict.fromkeys([*review.CODE,'t4_v3_archived','t4_v3_classic','t4_v3_runtime',
          't4_v3_rowindex','t4_v3_rowindexcheck','t4_wide_run']))
FLAGS=np.asarray([1,2,3,3,3,3,5,3],'u1')
LIMIT=600

def settings():
    active=review.settings()
    active['rowindexcheck']=compare.verify('rowindexcheck')
    return active

def path(label,phase):
    if phase not in FAMILIES:
        raise ValueError('Only families with development forecasts are eligible')
    return v.path('results','assessment','classic',label,phase)

def reference(bk,k,config):
    if k not in FAMILIES or (bk.label=='per_security')!=(k=='individual'):
        raise ValueError('Unexpected compatibility release')
    r=disk.complete(bk.label,k)
    with runtime.bound(bk,k),classic.active(bk,k,config):
        model=classic.design(bk,k,config)
    key=training.key_for(model)
    rule=model['protocol']['rule']
    origins=bk.folds(step=rule['step'],first=rule.get('first',30)) if bk.n else []
    rows=len(bk.dates(origins[0],bk.stop)) if origins else 0
    expect=dict(label=bk.label,group=k,cutoff=w.END,design=key,source=storage.digest(bk.commits),rows=rows,origins=len(origins))
    if (not r or any(r.get(q)!=a for q,a in expect.items()) or r.get('fits',-1)<0
        or model['protocol']['opening']!=v.clock.POLICY or model['input']['projection']!=bk.common.key
        or tuple(model['protocol']['order_sizes'])!=(10,1000) or tuple(model['protocol']['sides'])!=w.SIDES):
        raise ValueError('Different source, forecast clock or training identity')
    if origins:
        if not r.get('head') or tuple(r.get('arms',()))!=tuple(rule['arms']):
            raise ValueError('No traceable model heads')
    elif r['fits'] or r.get('head') or r.get('reason')!='no eligible data':
        raise ValueError('Unexpected no-data group')
    teacher=model['input'].get('teacher')
    if teacher and (not teacher[0] or (origins and not teacher[1])):
        raise ValueError('Unverified input teacher')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        hit=db.execute("""SELECT a.id FROM designs d JOIN attempts a ON d.id=a.design_id WHERE d.id=?
         AND d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
         AND json_extract(d.spec,'$.protocol.design')=? AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
         AND json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
         AND json_extract(d.spec,'$.protocol.cohort')=? AND json_extract(d.spec,'$.protocol.family')=?
         AND ((?=1 AND json_extract(a.result,'$.complete')=1 AND json_extract(a.result,'$.key')=d.id
               AND json_extract(a.result,'$.fits')=? AND json_extract(a.result,'$.rows')=?)
              OR (?=0 AND json_extract(a.result,'$.reason')='no eligible data' AND json_extract(a.result,'$.new_fits')=0))
         ORDER BY a.id LIMIT 1""",(key,v.NAME,w.END,bk.label,k,int(bool(origins)),r['fits'],rows,int(bool(origins)))).fetchone()
    if not hit:
        raise ValueError('Unknown training attempt')
    return r,model,origins,hit[0]

def admissible(bk,origins):
    if not origins:
        return np.empty(0,'i8')
    rows=bk.dates(origins[0],bk.stop)
    return rows[bk.meta['rank'][rows]<=150]

def protocol(bk,k,ref,checks):
    r,fit,_,attempt=ref
    spec=v.register('T4 historical methods development evidence',CODE,cohort=bk.label,family=k,
         release=r,checks=checks,rule=score.RULE,coverage=score.SCOPE,stability=score.STABILITY,
         inference=score.INFERENCE,clock=v.clock.POLICY,codes=training.CODES,sizes=w.SHARES,
         conditions='Within each original family only. Rank <=150. Keep missing and fallback counts. No terminal, no training or account use. No fabricated 1000-share legacy actions.')
    spec.update(fit_identity=r['design'],fit_attempt=attempt,protocol_id=storage.digest(fit['protocol']))
    return spec

def origin_rows(bk,chain,folds):
    if len(chain.items)!=len(folds) or not folds or folds[-1]!=bk.stop:
        raise ValueError('Missing terminal or origin')
    total=0
    for j,(origin,entry) in enumerate(zip(folds,chain.items,strict=True)):
        terminal=j==len(folds)-1
        end=origin if terminal else folds[j+1]
        name='terminal' if terminal else bk.name(origin)
        rows=bk.dates(origin,end)
        if (entry['origin']!=origin or entry['stop']!=end or entry['terminal']!=terminal or entry['name']!=name
            or entry['cutoff_ns']!=int(bk.cutoff(origin)) or origin<=bk.day0 or origin>bk.stop
            or bk.clocks[origin-1]>=entry['cutoff_ns'] or entry['label']!=bk.label
            or (entry['oof'] is None)!=terminal or entry['forward']!=len(rows)):
            raise ValueError('Incorrect training and forecast boundary')
        total+=entry['fits']
        if not terminal and len(rows):
            yield name,rows
    if total!=chain.check_head()['fits']:
        raise ValueError('Incomplete fit accounting')

def validate(bk,record,rows,k):
    for name in ('row','day'):
        if not np.array_equal(record[name],bk.meta[name][rows]):
            raise ValueError('Mismatched development order ids')
    a,b=record['start'],record['reason']
    if (a.shape!=(len(rows),2,2,k) or b.shape!=a.shape or a.dtype.kind!='i' or b.dtype.kind not in 'iu'
            or b.min()<0 or b.max()>=len(FLAGS) or (a< -1).any() or not np.array_equal(a<0,b==6)
            or (a>=bk.meta['width'][rows,None,None,None]).any()):
        raise ValueError('Wrong original support, timing or direction')

def strips(days,limit=LIMIT):
    if len(days)>1 and (days[1:]<days[:-1]).any():
        raise ValueError('Out of order')
    start=0
    while start<len(days):
        end=min(start+limit,len(days))
        if end<len(days) and days[end-1]==days[end]:
            end=int(np.searchsorted(days,days[end-1],side='right'))
        if end-start>16384 or days[end-1]-days[start]>=366:
            raise ValueError('Unsupported strip')
        yield slice(start,end)
        start=end

def piece(bk,ids,indices,pred,panels,checks):
    days=bk.meta['day'][ids].astype('i4')
    raw=bk.raw(ids)
    width=bk.meta['width'][ids]
    fast=checks['clockproofcheck']['accepted']
    replay=index.replay if checks['rowindexcheck']['accepted'] else clock.replay
    for qi,qty in enumerate(w.SHARES):
        for side in range(2):
            a=pred['start'][indices,qi,side]
            why=pred['reason'][indices,qi,side]
            slots=np.empty((len(ids),a.shape[1]+2),'i2')
            slots[:,:-2]=a
            slots[:,-2]=0
            slots[:,-1]=10
            observed=replay(raw,width,slots,qty,side,fast)
            if (a<0).any() and not np.isnan(observed[:,:-2][a<0]).all():
                raise ValueError('Unsupported order created a measurement')
            panels[qty,side].add(days,observed[:,:-2],observed[:,-2:],FLAGS[why])
            del observed

def build(where,bk,k,ref,checks,meter,trial,status):
    r,fit,folds,_=ref
    ids=admissible(bk,folds)
    calendar=np.asarray([int(x[:4]) for x in bk.common.m.days],dtype='i4')
    days=bk.meta['day'][ids].astype('i4')
    arms=tuple(fit['protocol']['rule']['arms'])
    n=len(ids)
    if not arms or len(set(arms))!=len(arms):
        raise ValueError('Duplicated or absent timing rule')
    pressure.headroom(meter,1210+(len(arms)*4*(n*24+len(calendar)*72))//2**20)
    panels={(q,s):score.Panel(calendar,days,len(arms),checks['reducecheck']['accepted'])
            for q in w.SHARES for s in range(2)}
    pos=0
    reasons=np.zeros((2,2,len(arms),len(FLAGS)),dtype='i8')
    if folds:
        with disk.open_release(bk.label,k) as chain:
            if chain.check_head()!=r:
                raise ValueError('Changed release')
            chain.validate()
            for j,(name,rows) in enumerate(origin_rows(bk,chain,folds)):
                pred=chain.output(name,('start','reason','row','day'))
                validate(bk,pred,rows,len(arms))
                ix=np.flatnonzero(bk.meta['rank'][rows]<=150)
                if not np.array_equal(rows[ix],ids[pos:pos+len(ix)]):
                    raise ValueError('Omitted or reordered candidate')
                if not len(ix):
                    continue
                for sl in strips(bk.meta['day'][rows[ix]]):
                    pressure.headroom(meter,980)
                    w.guard(meter)
                    chosen=ix[sl]
                    piece(bk,rows[chosen],chosen,pred,panels,checks)
                    why=pred['reason'][chosen]
                    for code in training.CODES:
                        reasons[:,:,:,code]+=(why==code).sum(axis=0)
                    pos+=len(chosen)
                if j%10==0:
                    status('orders',pos,n)
    if pos!=n or not (reasons.sum(axis=3)==n).all():
        raise ValueError('Coverage incomplete')
    status('date_blocks',pos,n)
    review.write_panels(where,panels,checks,meter)
    w.seal(where,trial.key,fit=r['design'],cohort=bk.label,mode='classic',family=k,eligible=n,
        forward=r['rows'],names={str(q):arms for q in w.SHARES},sides=w.SIDES,quantities=w.SHARES,
        date_count=len(np.unique(days)),metrics=cost.METRICS,flags=score.FLAGS,reason_counts=reasons.tolist(),
        reason_codes=training.CODES,coordinates=score.paired.COORDS,thresholds=score.RULE,calendar=bk.common.key,
        classification=trial.classification,adjusted_grades='pending full comparison universe')

def ready(common,requested):
    available=set()
    for label in common.names:
        for k in FAMILIES:
            if (label=='per_security')!=(k=='individual'):
                continue
            if (disk.base('training',label,k)/'complete.json').is_file():
                available.add((label,k))
    if requested:
        todo=[tuple(x.split('/')) for x in requested]
        if len(set(todo))!=len(todo) or not set(todo)<=available:
            raise ValueError('Missing or duplicated compatibility input')
        return todo
    return sorted((l,k) for l,k in available if not (path(l,k)/'manifest.json').is_file())

def run(requested):
    meter=v.JobMeter()
    pressure.headroom(meter,1590)
    common=bank.Shared()
    cfg=classic.optimizers()
    checks=settings()
    todo=ready(common,requested)
    if not todo:
        w.emit('no_pending_review',mode='classic')
        return
    job=v.register('Finite historical family validation of development orders',CODE,
          released=todo,checks=checks,scope='OOF evidence only, no model choice or account.')
    job.update(fit_identity={l+'/'+k:disk.complete(l,k)['design'] for l,k in todo},
               protocol_id=storage.digest(job['protocol']))
    mark=v.path('training','progress','review-classic.json')
    with (single_writer(v.path('training','locks','review-classic')),safe.progress() as retries,
          threadpool_limits(limits=1),study.track(w.scope(),'evaluation',job,weight=.5) as task):
        complete={}
        def status(state,done=0,total=0):
            storage.atomic_write(mark,dict(attempt=task.attempt,pid=os.getpid(),mode='classic',stage=state,
                label=name if state!='done' else None,done=done,total=total,meter=meter.snapshot(),
                seconds=round(perf_counter()-start,3),completed=complete,retries=retries))
        for label,k in todo:
            name=label+'/'+k
            start=perf_counter()
            status('input')
            bk=bank.Bank(common,label)
            ref=reference(bk,k,cfg)
            spec=protocol(bk,k,ref,checks)
            target=path(label,k)
            with study.track(w.scope(),'evaluation',spec,planned_fit=ref[0]['design'],weight=.5) as trial:
                if trial.classification!='exploratory_development':
                    raise ValueError('Unexpected exposure classification')
                if not target.exists():
                    storage.publish(target,lambda where:build(where,bk,k,ref,checks,meter,trial,status))
                checked=w.verify(target,trial.key)
                if (checked['cohort']!=label or checked['family']!=k or checked['fit']!=ref[0]['design']
                    or checked['mode']!='classic' or checked['eligible']!=len(admissible(bk,ref[2]))
                    or checked['forward']!=ref[0]['rows'] or len(checked['files'])!=4):
                    raise ValueError('Incomplete historical evidence')
                trial.result=dict(key=trial.key,attempt=trial.attempt,cohort=label,mode='classic',phase=k,
                    rows=checked['forward'],eligible=checked['eligible'],days=checked['date_count'],
                    elapsed=round(perf_counter()-start,4),peak=meter.snapshot()['job_peak_commit_bytes'],
                    new_fits=0,files=len(checked['files']),digest=storage.file_hash(target/'manifest.json'))
                complete[name]=trial.result
                w.emit('development_review',**trial.result)
            del bk
            common.maps.clear()
            gc.collect()
        status('done')
        task.result=dict(new_fits=0,cohorts=complete,retries=retries)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='*')
    run(p.parse_args().labels)
