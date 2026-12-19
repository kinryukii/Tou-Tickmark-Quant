"""Process-isolated A/B benchmarks of the next five T4 opening-clock optimizations."""
from argparse import ArgumentParser
from contextlib import closing
import gc,json,sqlite3,tracemalloc
from statistics import median
from time import perf_counter,process_time
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_perf as perf,t4_tech_sampled as prior,
               t4_tech_runtime as ops,t4_tech_open_bank as opened,t4_tech_time_rules as rules,
               t4_wide as w,t4_wide_bank as b,t4_wide_four as four,t4_timing_models as tm,
               t4_wide_run as run)
from .resources import JobMeter
from .t4_sector import single_writer

MIB=2**20
ORIGIN='2024-10-04'
MONTH='2024-11'
STEPS=tuple(ops.STEPS)
CODE=('t4_tech_runtime_perf','t4_tech_runtime','t4_tech_open_bank','t4_tech_time_rules',
      't4_tech_sampled','t4_tech_fast','t4_tech_perf','t4_tech_scores','t4_tech_scope',
      't4_wide_four','t4_wide_two','t4_wide_bank','t4_timing_models','t4_sector_models',
      't4_wide_backward','t4_research_sequence','t4_wide_accel')
RULE=dict(target='T4',stage='resource comparison rounds 13 to 17, open plus 30',
          cutoff_exclusive=w.END,opening=opened.clock.POLICY,operations=ops.STEPS,
          benchmark='November 2024 XLK. Deterministic 128 stock days or all if fewer. Both session lengths. No returned economics.',
          endpoints='One warmup hash and a recheck, median of seven one-thread calls after loading. CPU, elapsed seconds, peak working set, job commit. Separate single-call allocation trace.',
          acceptance=perf.RULE['accept']+' Require byte equality, median elapsed <= 108% and no more than 1 MiB extra traced allocations.',
          status='Previously exposed development data only. No refit, no tuning of models or validation dates.')
REPEAT={13:16,14:5,15:2,16:1,17:2}


def spec(binding,profile,backward):
    m,conf=prior.certify(binding,profile)
    if len(backward)!=64 or set(backward)-set('0123456789abcdef'):
        raise ValueError('Invalid backward model')
    folder=run.locations(backward,opened.PARENT)[0]/ORIGIN
    meta=storage.read(folder/'manifest.json')
    if (meta['info']['study']!=backward or meta['info']['label']!=ORIGIN or
        meta['info']['sector']!=opened.PARENT or not ORIGIN[:7]<MONTH<w.END[:7]):
        raise ValueError('Earlier XLK model required')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=40)) as db:
        match=db.execute("""SELECT d.id FROM designs d JOIN attempts a ON d.id=a.design_id WHERE d.id=?
          AND d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
          AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.family')='backward'
          AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
          AND json_extract(d.spec,'$.input.projection.binding')=?
          AND json_extract(d.spec,'$.input.projection.theme')=? LIMIT 1""",
          (backward,w.END,binding,opened.PARENT)).fetchone()
    if not match:
        raise ValueError('Missing registered backward fit for this binding')
    source=w.path('training','projections',m['parent'],MONTH)
    return (dict(protocol=RULE,code=w.pipeline._implementation(*CODE),numpy=np.__version__,
                 input=dict(binding=binding,profile=profile,backward=backward,projection=m['parent'],
                            origin=ORIGIN,month=MONTH,source=storage.file_hash(source/'manifest.json'),
                            model=storage.file_hash(folder/'manifest.json')),repeats=REPEAT),conf,folder)


def data(bk,ref):
    days=[i for i,d in enumerate(ref.days) if d[:7]==MONTH]
    rows=np.flatnonzero(np.isin(bk.meta['day'],days))
    ids=rows[np.linspace(0,len(rows)-1,min(len(rows),128),dtype=int)]
    if not np.isin([b.WIDTH,b.SHORT],bk.meta['width'][ids]).all():
        raise ValueError('Both session lengths required')
    return ids


def workload(i,bk,ids,folder):
    # Preload the same immutable inputs in both processes. Do not count disk I/O as CPU savings.
    a=bk.load(ids,fields=('history','live','schedule','anchor'))
    if i==13:
        def direct():
            for view in (a,rules.trim(a)):
                n=view['live'].shape[1]
                for side in (0,1):
                    yield four.b.realtime(four.b.fixed(view,n,side))
        return direct
    if i in (14,15):
        raw=bk.raw(ids)
    if i==14:
        source=[bk.load(ids,side=side,stress=0) for side in (0,1)]
        bank=SimpleNamespace(name=bk.name,load=lambda ids,side,stress:source[side],raw=lambda ids:raw)
        engines=[SimpleNamespace(rule=four.protocol(phase),bk=bank) for phase in ops.PHASES[14]]
        def sparse():
            for engine in engines:
                for side in (0,1):
                    for x in four.layout(engine,ids,side):
                        if x is not None:
                            yield x
        return sparse
    if i==15:
        anchor=a['anchor']
        ix=np.where(np.repeat(anchor>=0,2,axis=0))
        batches=[(ix[0][k:k+four.BATCH],ix[1][k:k+four.BATCH]) for k in range(0,len(ix[0]),four.BATCH)]
        if not batches:
            raise ValueError('No authorized sequence data')
        def windows():
            for p,q in batches:
                yield b.sequence(raw,anchor,p,q)
        return windows
    # This is a shape and arithmetic probe. No target or score enters standardization.
    x=np.stack([b.fixed(a,b.WIDTH,s) for s in (0,1)],axis=2).reshape(-1,26)
    x=x[np.isfinite(x).all(axis=1)]
    if len(x)<2048:
        raise ValueError('Insufficient finite feature rows')
    if i==16:
        examples=[]
        for n in (12000,45000):
            z=x[:n,tm._ARMS[3].features].astype('d',order='C')
            basis=tm._standardize(z)
            examples.append((basis,basis.standardized(z)))
        def splines():
            for basis,z in examples:
                yield tm._spline_design(basis,z)
        return splines
    if i==17:
        primary,_=run.read_model(folder)
        levels=primary['levels']
        chosen=[levels[n] for n in (0,40,130,260) if levels[n]]
        if len(chosen)!=4:
            raise ValueError('Expected four complete backward levels')
        examples=[]
        for n,level in zip((480,2048,8192,16384),chosen):
            values=x[:n]
            side=np.arange(len(values))%2
            minute=values[:,1].astype(np.int32)-opened.clock.FIRST
            ready=tm._ready_matrix(values,tm._ARMS)
            examples.append((values,side,minute,level,ready))
        def heads():
            for values,side,minute,level,ready in examples:
                for d,models in enumerate(level):
                    part=values[side==d]
                    for pair in models:
                        for head in pair:
                            if head is not None:
                                yield head.predict(part)
                yield from tm._decisions(values,side,minute+1,minute,level,tm._ARMS,ready)
        return heads
    raise ValueError('Unknown comparison')


def consume(fn,repeats):
    for _ in range(repeats):
        for item in fn():
            if not item.size:
                raise ValueError('Empty benchmark')
            del item


def measure(binding,profile,backward,i,version):
    common,conf,folder=spec(binding,profile,backward)
    probe=dict(common,round=i,mode=version)
    meter=JobMeter()
    phase={13:'denseforest',14:'forest',15:'sequence',16:'backward',17:'backward'}[i]
    with (study.track(w.scope(),'fit',probe) as trial,threadpool_limits(limits=1),
          opened.provider(binding,opened.PARENT) as (_,ref,_inputs),prior.apply(conf,phase),
          ops.enabled([i] if version=='after' else [],phase) as active):
        if bool(active)!=(version=='after') or ref.id['parent']!=common['input']['projection'] or max(ref.days)>=w.END:
            raise ValueError('Wrong adapter or scope')
        w.emit('resource_start',attempt=trial.attempt,step=i,mode=version)
        w.guard(meter)
        bk=b.Bank(ref,opened.PARENT)
        ids=data(bk,ref)
        fn=workload(i,bk,ids,folder)
        proof=perf.hash_outputs(fn)
        gc.collect()
        wall=[]
        cpu=[]
        for _ in range(7):
            w.guard(meter)
            t,c=perf_counter(),process_time()
            consume(fn,REPEAT[i])
            cpu.append(process_time()-c)
            wall.append(perf_counter()-t)
        state=w.guard(meter)
        if proof!=perf.hash_outputs(fn):
            raise ValueError('Repeated measurement changed')
        gc.collect()
        tracemalloc.start()
        try:
            consume(fn,1)
            allocated=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        w.guard(meter)
        trial.result=dict(proof=proof,wall=median(wall),cpu=median(cpu) or sum(cpu)/len(cpu),
            times=wall,process_times=cpu,resource=state,new_fits=0,new_bytes=0,allocated=allocated,
            rows=len(ids),short=int((bk.meta['width'][ids]==b.SHORT).sum()),input_rows=storage.digest(ids.tolist()))
        w.emit('measured',attempt=trial.attempt,step=i,mode=version,digest=proof['hash'][:12],
               rows=len(ids),short=trial.result['short'],wall=trial.result['wall'],cpu=trial.result['cpu'],
               rss=state['process_peak_working_set_bytes']//MIB,commit=state['job_peak_commit_bytes']//MIB,
               allocated=round(allocated/MIB,3),values=proof['values'])


def assess(a,z):
    if a['input_rows']!=z['input_rows'] or a['short']!=z['short']:
        raise ValueError('Different inputs')
    verdict=perf.assessment(a,z)
    delta=(z['allocated']-a['allocated'])/MIB
    return dict(verdict,allocated_change_mib=delta,
                approved=verdict['approved'] and verdict['wall_ratio']<=1.08 and delta<=1.)


def collect(common,numbers):
    if len(numbers)!=2*len(STEPS) or len(set(numbers))!=len(numbers):
        raise ValueError('Ten independent processes required')
    rows=[]
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=40)) as db:
        for j,attempt in enumerate(numbers):
            expected=dict(common,round=STEPS[j//2],mode=('before','after')[j%2])
            rec=db.execute("SELECT design_id,result FROM attempts WHERE id=? AND status='completed'",(attempt,)).fetchone()
            if not rec or rec[0]!=storage.digest(dict(stage='fit',spec=expected)):
                raise ValueError('Unverified trial '+str(attempt))
            rows.append(json.loads(rec[1]))
    return rows


def record(common,numbers):
    rows=collect(common,numbers)
    decisions={str(i):assess(*rows[j*2:j*2+2]) for j,i in enumerate(STEPS)}
    choices=[i for i in STEPS if decisions[str(i)]['approved']]
    return dict(configuration=common,attempts=numbers,decisions=decisions,choices=choices,
                evidence=storage.digest(rows))


def verify(key,binding,profile):
    if len(key)!=64 or set(key)-set('0123456789abcdef'):
        raise ValueError('Invalid resource profile')
    folder=w.path('training','profiles','open30',key)
    w.verify(folder,key)
    saved=storage.read(folder/'profile.json')
    proof=saved['configuration']
    if (storage.digest(saved)!=key or proof['code']!=w.pipeline._implementation(*CODE)
        or storage.digest(proof['protocol'])!=storage.digest(RULE)
        or proof['input']['binding']!=binding or proof['input']['profile']!=profile
        or proof['numpy']!=np.__version__ or storage.digest(record(proof,saved['attempts']))!=key):
        raise ValueError('Stale profile or incompatible earlier benchmark')
    return saved


def certify(binding,profile,backward,numbers):
    common,_,_=spec(binding,profile,backward)
    saved=record(common,numbers)
    key=storage.digest(saved)
    folder=w.path('training','profiles','open30',key)
    contract=dict(protocol=dict(RULE,stage='verify compute and RAM gains 13 to 17'),record=saved)
    with study.track(w.scope(),'fit',contract) as trial,single_writer(folder.parent/('lock-'+key)):
        def save(tmp):
            storage.write(tmp/'profile.json',saved)
            w.seal(tmp,key)
        created=storage.publish(folder,save)
        verified=verify(key,binding,profile)
        trial.result=dict(profile=key,new_fits=0,new_bytes=storage.tree_bytes(folder) if created else 0,
                          choices=verified['choices'],measurements=numbers)
        w.emit('profile',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('binding','profile','backward'):
        p.add_argument(name)
    sub=p.add_subparsers(dest='job',required=True)
    single=sub.add_parser('measure')
    single.add_argument('step',type=int,choices=STEPS)
    single.add_argument('mode',choices=('before','after'))
    sub.add_parser('certify').add_argument('numbers',type=int,nargs=len(STEPS)*2)
    a=p.parse_args()
    if a.job=='measure':
        measure(a.binding,a.profile,a.backward,a.step,a.mode)
    else:
        certify(a.binding,a.profile,a.backward,a.numbers)
