"""Matched production-fold timing checks. Same open+30 task, frozen earlier teachers and unseen-by-fit inputs."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter,process_time
import sqlite3
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_runtime_scope as scope,t4_tech_runtime as ops,t4_tech_train as train,
               t4_tech_perf as proof,t4_tech_clock as clock,t4_wide as w,t4_wide_bank as bank,t4_wide_run as run)
from .resources import JobMeter

CASES=(('XLP','forest'),('hold_SRVR','sequence'),('hold_SRVR','backward'))
DAY='2024-11-29'
CODE=('t4_tech_runtime_fold',*scope.CODE,'t4_tech_train','t4_tech_binary','t4_tech_sampled',
      't4_wide_run','t4_wide_bank','t4_wide_four','t4_wide_backward','t4_timing_models')
RULE=dict(target='T4',stage='paired resource verification of a full registered opening fold, no selection',
          cutoff_exclusive=w.END,opening=clock.POLICY,cases=CASES,session=DAY,
          reference='One fold covering a US short session, fixed in advance for all three calls. One fresh process per arm. Independently refit using only earlier training inputs.',
          endpoints='CPU and wall from fold history load to serialized model and all checked forward arrays. Exclude global setup and final comparison. Peak memory for the whole process.',
          proof='Match stored training sample details, fitted counts, and every output array byte including teachers, prices, waits, reasons and full order identifiers.',
          limitations='Single fold per method. Same earlier decision clock throughout. No use of evaluation returns and no updates to live models.')


def define(engine,policy,mode):
    bk=engine.bk
    number=max(i for i,t in enumerate(engine.origins) if t<bk.stop and bk.name(t)<=DAY)
    origin,end=engine.origins[number:number+2]
    label=bk.name(origin)
    if not label<=DAY<bk.name(end)<w.END:
        raise ValueError('Outside benchmark scope')
    name,phase=bk.sector,engine.group
    source=engine.training/'complete.json'
    roll=storage.read(source)
    if (roll['design']!=engine.key or roll['sector']!=name or roll['source']!=engine.source or
        len(roll['folds'])!=len(engine.origins) or roll['folds'][-1][0]!='terminal'):
        raise ValueError('Incomplete source fold chain')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=45)) as db:
        row=db.execute("""SELECT a.id FROM attempts a JOIN designs d ON d.id=a.design_id
             WHERE d.id=? AND d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
             AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(a.result,'$.new_fits')>0
             ORDER BY a.id LIMIT 1""",(engine.key,w.END)).fetchone()
    if not row:
        raise ValueError('A verified completed baseline is necessary')
    engine.number,engine.origin,engine.end,engine.name=number,origin,end,label
    engine.completed=roll['folds'][:number]
    engine.forward=bk.dates(origin,end)
    anchor=roll['folds'][number]
    inputs=engine.training/label
    outputs=engine.result/label
    if (anchor!=[label,storage.file_hash(inputs/'manifest.json'),storage.file_hash(outputs/'manifest.json')]
        or not len(engine.forward) or not (bk.meta['width'][engine.forward]==bank.SHORT).any()):
        raise ValueError('Expected a real short session and exact receipts')
    meta=storage.read(inputs/'manifest.json')
    info=meta['info']
    if (info['label']!=label or info['origin']!=origin or info['study']!=engine.key
        or info['end_exclusive']!=bk.name(end) or info['cutoff_ns']!=bk.cutoff(origin)
        or info['previous']!=storage.digest(engine.completed[-1]) or meta['models']<=0):
        raise ValueError('Stale or empty original fold')
    observation=w.verify(outputs,info['key'])
    if observation['fit']!=anchor[1] or observation['rows']!=len(engine.forward):
        raise ValueError('Missing original forecast linkage')
    contract=dict(protocol=RULE,mode=mode,code=w.pipeline._implementation(*CODE),
          input=dict(source=engine.key,original=row[0],subject=name,method=phase,anchor=anchor,info=info,
                     receipt=storage.file_hash(source),profile=policy['implementation'],active=ops.active(policy['choices'],phase)))
    return contract,meta,outputs


def digest(folder):
    out=run.read_output(folder)
    names=sorted(out)
    return dict(columns=names,**proof.hash_outputs(lambda:(out[k] for k in names)))


def perform(engine,source,outputs,trial,where):
    # Training data are prior to this origin. Keep all generated fit and forecast files temporary.
    engine.training=Path(where)
    model=engine.training/engine.name
    model.mkdir()
    result=engine.training/'forecast'
    result.mkdir()
    parent=source['info']
    key=storage.digest([trial.key,engine.name])
    info=dict(parent,study=trial.key,key=key)
    engine.guard()
    t,c=perf_counter(),process_time()
    try:
        engine._fit(model,info)
        meta=w.verify(model,key)
        midpoint=perf_counter()
        engine._predict(result,info,meta)
        observed=w.verify(result,key)
        elapsed,cpu=perf_counter()-t,process_time()-c
        state=engine.guard()
    finally:
        if 'history' in engine.cache:
            engine.cache['history'].file.close()
    if (meta['models']!=source['models'] or meta['details']!=source['details'] or
        observed['rows']!=len(engine.forward) or observed['fit']!=storage.file_hash(model/'manifest.json')):
        raise ValueError('Mismatched training counts or history')
    proof1=digest(result)
    if proof1!=digest(outputs):
        raise ValueError('Different held-forward arrays at identical training clock')
    return dict(wall=elapsed,cpu=cpu,training_s=midpoint-t,prediction_s=elapsed-(midpoint-t),
                rows=len(engine.forward),proof=proof1,details=storage.digest(meta['details']),new_bytes=0,
                new_fits=meta['models'],scratch_bytes=storage.tree_bytes(model)+storage.tree_bytes(result),resources=state)


def execute(index,profile,serial,receipt,case,mode):
    name,phase=CASES[case]
    previous=train.sampled.apply
    meter=JobMeter()
    with (threadpool_limits(limits=1),scope.resource(index,profile,serial,receipt,name,phase) as policy,
          train.model_scope(index,profile,serial,name) as (tape,ref,conf,io),
          previous(conf,phase),train.binary.enable(io,phase),
          ops.enabled(policy['choices'] if mode=='after' else [],phase) as active):
        bk=bank.Bank(ref,name)
        module=run.family_module(train.TABLE[phase][0])
        engine=run.Engine(bk,run.design(module,phase,ref,False),module,meter)
        spec,meta,outputs=define(engine,policy,mode)
        if bool(active)!=(mode=='after'):
            raise ValueError('Missing intervention')
        with study.track(w.scope(),'fit',spec) as trial:
            w.emit('fold_probe',attempt=trial.attempt,case=case,mode=mode,operations=active,subject=name,method=phase)
            with TemporaryDirectory(dir=w.path('training','progress'),prefix='.t4-compute-') as where:
                trial.result=perform(engine,meta,outputs,trial,where)
            w.emit('fold_verified',attempt=trial.attempt,case=case,mode=mode,wall=trial.result['wall'],
                   cpu=trial.result['cpu'],fits=trial.result['new_fits'],rows=trial.result['rows'],
                   values=trial.result['proof']['values'],proof=trial.result['proof']['hash'][:16],
                   peak=trial.result['resources']['process_peak_working_set_bytes']//2**20)


if __name__=='__main__':
    p=ArgumentParser()
    for k in ('index','profile','serial','receipt'):
        p.add_argument(k)
    p.add_argument('case',type=int,choices=range(len(CASES)))
    p.add_argument('mode',choices=('before','after'))
    a=p.parse_args()
    execute(a.index,a.profile,a.serial,a.receipt,a.case,a.mode)
