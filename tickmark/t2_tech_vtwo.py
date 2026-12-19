"""T2 V2. Exposed pre-2026 development only. Train, score or verify a saved 27-ETF run."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import (pipeline,resources,storage,study,t2_tech_panel as panel,
               t2_tech_learners as alg,t2_tech_forward as forward)
from .layout import safe_child
from .t2_tech_panel import v1,fit,f,src

VARIANT='tech_vtwo'
ENTRY='python -B -m tickmark.t2_tech_vtwo run --base-run ID'
RANK_SCOPE='daily centered ranks. 27 funds, separately 9 frozen anchors once per theme, min 3'
DESIGN=dict(target='T2',variant=VARIANT,entry=ENTRY,revision=2,train=alg.PLAN,input=panel.RULES,
            development='prior exposure incl 2025, no independent holdout or promotion',
            cutoff_exclusive=src.CUT,execution='t+1 open to t+5 close, published t+6',unit=fit.UNIT,
            refit=f.plan.BLOCK,anchor=f.plan.OUTER,minimum=fit.MIN['etf'],nested=forward.PLAN,
            primary_return='calibrated vs lag8_matched and enhanced34 and zero. Equal days then funds, MSE excess XLK',
            primary_rank='rank_hier on 27 and rank_anchor on 9 vs lag8_matched, enhanced34, RS20. Daily Spearman',
            primary_contrast='hier vs pool vs local, identical inputs, common alpha per average loss',
            secondary='MAE, calibration, win Brier, total returns, 32 features on matched subset, high-low return',
            rank=RANK_SCOPE,uncertainty='paired moving-block 95% descriptive ranges, 20 dates, 2000 draws',
            periods='all eligible, years, 2023 onward, full simultaneous basket and T3 common calendar',
            relationships='reuse verified V1 DCC unchanged; not a return model',costs='gross forecasts only',
            live=False,threads=1,limits=v1.DESIGN['limits'])


def root(project,role,key):
    return project.path(role,'development','t2',VARIANT,key)


def implementation():
    files=pipeline._implementation('t2_tech_vtwo','t2_tech_panel','t2_tech_shared','t2_tech_learners',
         't2_tech_forward','t3_sector_estimators','t1_market','t1_market_data','study')
    return dict(files=files,numeric={k:version(k) for k in ('numpy','scipy','scikit-learn','pyarrow')},
                trees=alg.TREE_VERSIONS,upstream=v1.code())


def profile(project):
    return project.path('training','engineering','t2',VARIANT,'profiles',
                 storage.digest([DESIGN,implementation()])+'.json')


def preflight(project,config,base_run):
    binding,reference,args=panel.binding(project,config,base_run)
    return dict(protocol=DESIGN,inputs=binding,implementation=implementation()),reference,args


def simulation(n=3200,width=27):
    """Synthetic numeric fixture for a full-size mature fold plus sparse starts."""
    rng=np.random.default_rng(48271)
    days=tuple(str(d) for d in np.busday_offset('2002-01-02',np.arange(n)))
    symbols=['S%02d'%i for i in range(width)]
    def clock(t):
        return [d+'T'+t+':00+00:00' for d in days]
    raw=dict(sessions=days,decision_at=clock('21:05'),opened=clock('14:30'),closed=clock('21:00'),
             symbols=[src.PARENT,*symbols])
    a=rng.normal(size=(n,width+1,len(f.PLUS)))
    for col,name in enumerate(f.PLUS):
        if name.endswith('_present'):
            a[:,:,col]=1.
    lag=rng.normal(0,.025,(n,width+1,4))
    for j in range(width):
        a[:60+7*j,j+1]=np.nan
    bank=dict(enhanced=a,lag=lag)
    y=rng.normal(0,.02,(n,width+1))
    y[-f.MATURITY:]=np.nan
    route={'fund_'+s:dict(theme='g'+str(j%9),symbol=s,anchor=symbols[j%9]) for j,s in enumerate(symbols)}
    return panel.assemble(raw,bank,y,route,rng.normal(size=(n,4)),np.zeros(n,dtype=int))


def benchmark(project,meter,lib):
    path=profile(project)
    if path.is_file():
        return storage.read(path)
    base=project.path('training','engineering','t2',VARIANT)
    result_root=project.path('results','engineering','t2',VARIANT)
    for p in (base,result_root):
        p.mkdir(parents=True,exist_ok=True)
    before=v1.resource_check(meter)
    start=perf_counter()
    P=simulation()
    start_time=perf_counter()
    stats=[]
    with tempfile.TemporaryDirectory(dir=base) as td,tempfile.TemporaryDirectory(dir=result_root) as rd:
        for step in [forward.origins(P)[0],P['starts'][-2]]:
            tick=perf_counter()
            g=alg.batches(P,step)
            path_=Path(td)/str(step)
            args=P,step,g,dict(synthetic=step),path_,lib
            pred,info=forward.reload_unit(*args)
            fit_seconds=perf_counter()-tick
            same,resume=forward.reload_unit(*args,verify=True)
            if resume['new_bytes'] or set(pred)!=set(same):
                raise ValueError('Rerun created duplicate synthetic fits')
            for k,v in pred.items():
                np.testing.assert_array_equal(v,same[k])
            fit.table(Path(rd)/(str(step)+'.parquet'),{k:v.flatten() for k,v in pred.items()})
            stats.append(dict(rows=len(g['main'][0]),models=len(info['methods']),bytes=info['new_bytes'],
                         fit_s=fit_seconds,whole_s=perf_counter()-tick,resources=v1.resource_check(meter)))
        io=storage.tree_bytes(Path(td))+storage.tree_bytes(Path(rd))
    after=v1.resource_check(meter)
    result=dict(synthetic=True,full_fold=stats[-1],sparse_fold=stats[0],threads=1,spec=path.stem,
        temporary_payload_bytes=io,setup_seconds=start_time-start,resources=after,
        delta={k:after[k]-before[k] for k in ['io_read_bytes','io_write_bytes']})
    storage.atomic_write(path,result)
    return result


def check(project,spec,key,*,deep=True):
    training=root(project,'training',key)
    results=root(project,'results',key)
    final=fit.verify(safe_child(training,'index'),dict(run=key),['index.json'])
    body=storage.read(safe_child(training,'index','index.json'))
    record=fit.verify(results,dict(run=key),forward.FILES)
    if (storage.digest(body['spec'])!=storage.digest(spec) or storage.digest(record)!=body['results']
            or final['result']!=body['fits']):
        raise ValueError('Invalid V2 binding or output')
    if deep:
        history=storage.read(safe_child(results,'history.json'))['folds']
        if record['result']['history_digest']!=storage.digest(history) or history[-1]['decision']!='terminal':
            raise ValueError('Missing terminal fit')
        for z in history:
            origin=z['origin']
            folder=safe_child(training,'folds',f'b{origin:05d}')
            model=fit.verify(folder,dict(run=key,origin=origin),alg.MODEL_FILES)
            if storage.digest(model)!=z['hash']:
                raise ValueError('Saved fold changed')
    return dict(target='T2',variant=VARIANT,run=key,index_sha256=storage.digest(final),
                results_sha256=storage.digest(record),rows=record['result']['rows'],
                dates=record['result']['dates'],fitted_sets=body['fits'],reload_verified=True)


def train(project,meter,lib,spec,reference,args,verify=False):
    path=profile(project)
    bench=storage.read(path)
    if bench['spec']!=path.stem or not bench['synthetic']:
        raise ValueError('Benchmark required before training')
    ram=v1.resource_check(meter)['system_available_physical_bytes']
    if ram<bench['resources']['job_peak_commit_bytes']+384*1024**2 or shutil.disk_usage(project.training).free<v1.MAX_WRITE:
        raise RuntimeError('Insufficient physical or disk headroom')
    with study.track(project.scope('training','development'),'fit',spec) as trial:
        key=trial.key
        training=root(project,'training',key)
        results=root(project,'results',key)
        index=safe_child(training,'index')
        if verify and not index.is_dir():
            raise ValueError('No saved V2 model')
        delta=Counter(training=0,results=0,analysis=0,fits=0)
        stages={}
        if not index.is_dir() or verify:
            start=perf_counter()
            P=panel.load(project,spec['inputs'],reference,args)
            v1.resource_check(meter)
            stages['panel']=perf_counter()-start
            tick=perf_counter()
            outputs,history,added=forward.run(P,key,safe_child(training,'folds'),lib,meter,
                                              verify=verify,progress=True)
            stages['model']=perf_counter()-tick
            delta.update(added)
            tick=perf_counter()
            def export(dest):
                return forward.write(dest,P,outputs,history)
            record,size=fit.publish(results,dict(run=key),forward.FILES,export)
            delta['results']+=size
            if not size:
                coverage=forward.audit(P,outputs)
                expect=record['result']
                if (expect['coverage_digest']!=storage.digest(coverage) or
                    expect['history_digest']!=storage.digest(history) or
                    expect['predictions_digest']!=fit.checksum(*[v[P['eligible']] for _,v in sorted(outputs.items())])):
                    raise ValueError('Replayed V2 forecasts differ from saved results')
            if implementation()!=spec['implementation']:
                raise ValueError('Code changed during training')
            def finish(dest):
                payload=dict(spec=spec,results=storage.digest(record),
                             fits=sum(len(z['methods']) for z in history))
                storage.write(dest/'index.json',payload)
                return payload['fits']
            _,added=fit.publish(index,dict(run=key),['index.json'],finish)
            delta['training']+=added
            stages['write']=perf_counter()-tick
        info=check(project,spec,key)
        return v1.attempt(project,trial,meter,info,delta,stages)


def execute(project,config,meter,opts):
    op=opts.action
    if op=='benchmark':
        return benchmark(project,meter,alg.libraries(project))
    spec,reference,args=preflight(project,config,opts.base_run)
    key=storage.digest(dict(stage='fit',spec=spec))
    if op=='status':
        return dict(run=key,base=opts.base_run,market=spec['inputs']['market'],cutoff=src.CUT,
                   funds=sum(g.startswith('fund_') for g in spec['inputs']['routes']),
                   profile=profile(project).is_file(),complete=safe_child(root(project,'training',key),'index').is_dir(),
                   training=str(root(project,'training',key)),results=str(root(project,'results',key)))
    reply={}
    if op in ('train','run','verify'):
        reply['fit']=train(project,meter,alg.libraries(project),spec,reference,args,op=='verify')
    if op in ('evaluate','run','verify'):
        from . import t2_tech_compare
        reply['evaluation']=t2_tech_compare.evaluate(project,meter,spec,reference,key)
    return reply


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('status','benchmark','train','evaluate','run','verify'))
    parser.add_argument('--base-run',default='')
    opts=parser.parse_args()
    meter=resources.JobMeter()
    with threadpool_limits(limits=1):
        output=execute(pipeline.LAYOUT,pipeline.CONFIG,meter,opts)
    print(json.dumps(output,ensure_ascii=True,allow_nan=False))


if __name__=='__main__':
    main()
