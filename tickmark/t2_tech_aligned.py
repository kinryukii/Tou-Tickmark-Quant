"""Registered development-only T2 technology training on the frozen T3 grouping."""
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
from . import (pipeline, storage, study, resources, t2_tech_inputs as src,
               t2_tech_features as f, t2_tech_fit as fit, t2_tech_linkage as linkage,
               t2_tech_dcc as legacy)
from .layout import safe_child

VARIANT='tech_aligned'
MAX_WRITE=1024**3
ENTRY='python -B -m tickmark.t2_tech_aligned run --snapshot ID --members ID --early ID'
DESIGN=dict(target='T2',variant=VARIANT,version=1,entry=ENTRY,
            scope='exposed historical development, date-order proxy before verified sessions',
            cutoff_exclusive=src.CUT,authorized_for_trading=False,
            mapping='T3 theme -> anchor, fund -> own ETF, member overlay -> theme anchor',
            labels=fit.TARGETS,unit=fit.UNIT,entry_session=1,close_session=f.H,maturity=f.MATURITY,
            eligibility='decision to fifth close continuous, t+6 publication strictly before next fold',
            etf_information='through preceding close only, cross section excludes self',
            members='T3 eligible non-shadow member means at decision, minimum two, no backfill',
            features= f.VIEWS,context=f.CONTEXT,algorithm='StandardScaler -> Ridge, Cholesky',
            alpha=f.model.ALPHA,minimum=fit.MIN,fold_sessions=f.plan.BLOCK,origin=f.plan.OUTER,
            fit='independent per ETF or context, expanding grid plus terminal fit, no tuning',
            benchmarks=['lag8','base8','zero','RS20 for ranking only'],
            primary='equal date MSE of excess_xlk enhanced34 vs lag8_matched; common support',
            secondary='MAE, RMSE, calibration, daily rank and head-tail, matched adapted32 and member contrasts',
            inference='descriptive paired moving block intervals, 20 sessions; no promotion',
            relationship=linkage.DESIGN,cost='forecast errors only, no orders or realized portfolio',
            limits=dict(threads=1,peak_commit=legacy.MAX_JOB_BYTES,payload_bytes=MAX_WRITE))


def code():
    impl=pipeline._implementation('t2_tech_aligned','t2_tech_inputs','t2_tech_features','t2_tech_fit',
        't2_tech_linkage','t2_tech_dcc','t2_etf','t2_etf_data','t2_etf_legacy','t2_etf_models',
        't2_dcc','t3_direction_features','t3_sector_inputs','t3_sector_plan','t3_peer_groups',
        't3_long_baseline','data','t1_history','resources','storage')
    impl['cohorts']=storage.file_hash(Path(src.catalog.__file__))
    return dict(files=impl,libraries={k:version(k) for k in ('numpy','scikit-learn','pyarrow','scipy')})


def identity(project,args):
    binding,(_,folders,meta)=src.preflight(project,*args)
    return dict(protocol=DESIGN,binding=binding,implementation=code()),folders,meta


def scope(project,role,key):
    return project.path(role,'development','t2',VARIANT,key)


def resource_check(meter):
    info=legacy._resources(meter)
    if info['system_available_physical_bytes']<256*1024**2:
        raise RuntimeError('Insufficient available physical memory')
    return info


def profile_path(project):
    return project.path('training','engineering','t2',VARIANT,'resources',
                        storage.digest([DESIGN,code()])+'.json')


def synthetic(n=540,width=27):
    base=fit.etf._fixture(True)
    days=base['sessions'][:n]
    if len(days)!=n:
        raise ValueError('Synthetic fixture too short')
    rng=np.random.default_rng(fit.etf.BENCHMARK_SEED)
    shape=(n,width+1)
    r=rng.normal(.0005,.008,size=shape)
    r[:,1:]+=.65*r[:,:1]
    c=100*np.cumprod(1+r,axis=0)
    clocks=base['decision_at'][:n]
    return dict(sessions=days,symbols=(src.PARENT,*(f'SIM{i:02d}' for i in range(1,width+1))),
                raw_close=c.copy(),adjusted_close=c,adjusted_open=c/(1+r/3),returns=r,
                opened=[d+'T14:30:00+00:00' for d in days],closed=[d+'T21:00:00+00:00' for d in days],
                volume=rng.integers(100000,9000000,shape).astype(float),volume_source=np.ones(shape,dtype=int),
                decision_at=clocks,reference=src.PARENT,positions={d:i for i,d in enumerate(days)})


def benchmark(project,meter):
    where=profile_path(project)
    if where.is_file():
        return storage.read(where)
    roots=[project.path(k,'engineering','t2',VARIANT) for k in ('training','results')]
    for folder in roots:
        folder.mkdir(parents=True,exist_ok=True)
    before=resource_check(meter)
    start=perf_counter()
    panel=synthetic()
    n=len(panel['sessions'])
    bank=f.extract(panel)
    y=f.outcomes(panel)
    starts=fit.fold_grid(panel)
    rs=fit.etf._compound(panel['returns'],20,2)
    x=np.random.default_rng(14).normal(size=(n,len(f.MEMBER)))
    timings=dict(feature_seconds=perf_counter()-start)
    start=perf_counter()
    with tempfile.TemporaryDirectory(dir=roots[0]) as td, tempfile.TemporaryDirectory(dir=roots[1]) as rd:
        t,r=Path(td),Path(rd)
        for group,views,counts in [('etf',f.etf_views(bank,1),None),('context',f.group_views(bank,1,x),np.full(n,2))]:
            args=(t,r,'synthetic',panel,group,panel['symbols'][1],views,fit.targets(panel,y,1),starts)
            kw=dict(member_counts=counts,rs=rs[:,1]-rs[:,0])
            record,added=fit.unit(*args,**kw)
            other,repeat=fit.unit(*args,**kw)
            if not added['fits'] or any(repeat.values()) or record!=other:
                raise ValueError('Representative fold or reuse failed')
        rng=np.random.default_rng(48)
        wide=rng.normal(size=(6600,48))
        targets=rng.normal(size=(len(wide),2))
        fit.fit_view(wide,targets,[6580],fit.MIN['etf'])
        timings['ridge_seconds']=perf_counter()-start
        start=perf_counter()
        linkage.save(r,panel)
        timings['correlation_seconds']=perf_counter()-start
        size=storage.tree_bytes(t)+storage.tree_bytes(r)
    metrics=resource_check(meter)
    result=dict(synthetic_only=True,sessions=n,etfs=27,peak_width=48,large_fold=6580,
                resources=metrics,temporary_bytes=size,timings=timings,unchanged_rerun=True,
                io_delta={k:metrics[k]-before[k] for k in ('io_read_bytes','io_write_bytes')},
                spec=where.stem)
    storage.atomic_write(where,result)
    return result


def attempt(project,trial,meter,details,added,stages=None):
    receipt=project.path('training','development','t2','attempts',str(trial.attempt)+'.json')
    written=sum(added[k] for k in ('training','results','analysis'))
    if written>MAX_WRITE:
        raise RuntimeError('Technology payload limit exceeded')
    trial.result=details
    reply=dict(**details,receipt=str(receipt),study=trial.key,classification=trial.classification,
               added=dict(added),seconds=stages or {},resources=resource_check(meter),payload_verified=True,
               new_payload_bytes=written,new_fits=added['fits'])
    storage.atomic_write(receipt,reply)
    reply['receipt_bytes']=receipt.stat().st_size
    return reply


def check(project,spec,run):
    t,r=[scope(project,k,run) for k in ('training','results')]
    record=fit.verify(safe_child(t,'index'),dict(run=run),['index.json'])
    index=storage.read(safe_child(t,'index','index.json'))
    if storage.digest(index['spec'])!=storage.digest(spec) or record['result']!=len(index['units']):
        raise ValueError('Technology run mismatch')
    route=spec['binding']['routing']
    expected={'etf_'+v['symbol'] for v in route.values()}|{'group_'+g for g in route}
    if set(index['units'])!=expected:
        raise ValueError('Missing or unexpected T3-aligned units')
    for k,unit in index['units'].items():
        folder=safe_child(t,k)
        info=pipeline._verified_manifest(folder,[fit.WEIGHTS])
        if (storage.digest(info)!=unit['training'] or info['identity']['run']!=run or
                info['identity']['key']!=k or info['identity']['symbol']!=unit['symbol']):
            raise ValueError('Bad weight dependency '+k)
        out=fit.verify(safe_child(r,k),dict(run=run,key=k,weights=unit['training']),[fit.OOF])
        if storage.digest(out)!=unit['results'] or out['result']!=unit['views']:
            raise ValueError('Bad forecast dependency '+k)
    for name,files in [('outcomes',['labels.parquet']),('linkage',linkage.FILES)]:
        manifest=fit.verify(safe_child(r,name),dict(run=run),files)
        if storage.digest(manifest)!=index[name]:
            raise ValueError('Bad dependency '+name)
    return index,storage.digest(record)


def train(project,args,spec,folders,meta,meter,*,replay=False):
    profile=profile_path(project)
    if storage.read(profile)['spec']!=profile.stem:
        raise ValueError('Missing representative fold')
    budget=resource_check(meter)
    if shutil.disk_usage(project.training).free<MAX_WRITE or budget['system_available_physical_bytes']<2*storage.read(
            profile)['resources']['job_peak_commit_bytes']:
        raise RuntimeError('Insufficient resource headroom')
    with study.track(project.scope('training','development'),'fit',spec) as trial:
        run=trial.key
        t,r=[scope(project,k,run) for k in ('training','results')]
        added=Counter(training=0,results=0,analysis=0,fits=0)
        stages={}
        dest=safe_child(t,'index')
        if replay and not dest.is_dir():
            raise ValueError('No published fit to replay')
        if not dest.is_dir() or replay:
            start=perf_counter()
            panel,peers,counts=src.load(project,args,spec['binding'])
            starts=fit.fold_grid(panel)
            y=f.outcomes(panel)
            parity=f.check_t3(panel,folders['members'],meta['members'],y)
            stages['inputs']=perf_counter()-start
            resource_check(meter)
            start=perf_counter()
            bank=f.extract(panel)
            rs=fit.etf._compound(panel['returns'],20,2)
            stages['features']=perf_counter()-start
            resource_check(meter)
            start=perf_counter()
            outcome,size=fit.publish(safe_child(r,'outcomes'),dict(run=run),['labels.parquet'],
                                    lambda path:fit.labels(path,panel,y))
            added['results']+=size
            units={}
            def compute(key,symbol,x,**kw):
                j=panel['symbols'].index(symbol)
                item,delta=fit.unit(t,r,run,panel,key,symbol,x,fit.targets(panel,y,j),starts,**kw)
                units[key]=item
                added.update(delta)
                if len(units)%5==0:
                    resource_check(meter)
                    if added['training']+added['results']>MAX_WRITE:
                        raise RuntimeError('Payload budget exceeded')
            for j,s in enumerate(panel['symbols'][1:],1):
                compute('etf_'+s,s,f.etf_views(bank,j),rs=rs[:,j]-rs[:,0])
            for g,route in spec['binding']['routing'].items():
                anchor=route['anchor']
                j=panel['symbols'].index(anchor)
                compute('group_'+g,anchor,f.group_views(bank,j,peers[g]),member_counts=counts[g])
            stages['models']=perf_counter()-start
            start=perf_counter()
            links,size=fit.publish(safe_child(r,'linkage'),dict(run=run),linkage.FILES,
                                   lambda path:linkage.save(path,panel))
            added['results']+=size
            stages['linkage']=perf_counter()-start
            index=dict(spec=spec,units=units,outcomes=storage.digest(outcome),linkage=storage.digest(links),
                       decisions=len(y),folds=starts,parity=parity,feature_missing=bank['missing'],
                       exposures='historical development, including exposed 2025',
                       data_hashes=panel['audit']['input_sha256'],official_from=panel['official_first'],
                       shared_calendar=[min(panel['calendar_t3']),max(panel['calendar_t3']),len(panel['calendar_t3'])],
                       members={g:fit.bounds(panel['sessions'],v>=2) for g,v in counts.items()})
            if code()!=spec['implementation']:
                raise ValueError('Implementation changed during fit')
            def save_index(path):
                storage.write(path/'index.json',index)
                return len(units)
            _,size=fit.publish(dest,dict(run=run),['index.json'],save_index)
            added['training']+=size
            if storage.digest(index)!=storage.digest(storage.read(dest/'index.json')):
                raise ValueError('Replayed model index differs from original')
        index,sha=check(project,spec,run)
        details=dict(target='T2',variant=VARIANT,run=run,index_sha256=sha,index=str(dest/'index.json'),
                     units=len(index['units']),reload_verified=True,total_fits=sum(
                         item['fits'] for item in index['units'].values()))
        return attempt(project,trial,meter,details,added,stages)


def execute(project,config,opts,meter):
    if opts.action=='benchmark':
        return benchmark(project,meter)
    if not all((opts.snapshot,opts.members,opts.early)):
        raise ValueError('Require exact --snapshot --members --early')
    args=(config,opts.snapshot,opts.members,opts.early)
    spec,folders,meta=identity(project,args)
    run=storage.digest(dict(stage='fit',spec=spec))
    if opts.action=='status':
        route=spec['binding']['routing']
        return dict(run=run,themes=sum(g==a['theme'] for g,a in route.items()),groups=len(route),
                    funds=len(set(v['symbol'] for v in route.values())),cutoff=src.CUT,
                    training=str(scope(project,'training',run)),results=str(scope(project,'results',run)),
                    profile=str(profile_path(project)),profiled=profile_path(project).is_file(),
                    complete=safe_child(scope(project,'training',run),'index').is_dir())
    reply={}
    if opts.action in ('run','train','verify'):
        reply['fit']=train(project,args,spec,folders,meta,meter,replay=opts.action=='verify')
    if opts.action in ('run','evaluate','verify'):
        from . import t2_tech_scoring
        reply['evaluation']=t2_tech_scoring.evaluate(project,spec,run,meter)
    return reply


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('status','benchmark','train','evaluate','run','verify'))
    for k in ('snapshot','members','early'):
        parser.add_argument('--'+k)
    args=parser.parse_args()
    meter=resources.JobMeter()
    with threadpool_limits(limits=1):
        result=execute(pipeline.LAYOUT,pipeline.CONFIG,args,meter)
    print(json.dumps(result,ensure_ascii=True,allow_nan=False))


if __name__=='__main__':
    main()
