"""Validate speed-only experiments and install at a clean next forward origin in opted-in V3 workers."""
from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack, closing
from importlib import import_module
from statistics import mean
from pathlib import Path
import sqlite3,json
from . import t4_v3 as v, t4_wide as w,storage,study
from .t4_research_ten_hooks import temporary

def module(n):
    return import_module('.t4_v3_fast'+str(int(n)),'tickmark')

def binary(mod):
    return mod.binary()[1]['files']['wide.dll'] if hasattr(mod,'binary') else None

# A process loaded before the binding-order fix must not read a decision that
# can outlive its prerequisite. The retired pointers only retain safe methods.
SCOPED={'densesequence':(62,), 'backward':(25,), 'denseforest':(23,26)}
def published(k):
    prefix='accepted-scoped-' if k in SCOPED else 'accepted-'
    return v.path('training','perf',prefix+k+'.json')

def certify(n,attempts):
    mod=module(n)
    key=mod.__name__.split('.')[-1]
    code=storage.file_hash(mod.__file__)
    binid=binary(mod)
    rule='ABBA or BAAB. At least 2% lower CPU and wall within +3% OR at least 5% wall benefit with no CPU increase. Both peaks within +32 MiB. All saved arrays equal. Positive use count.'
    spec=v.register('performance-only paired check and release',[key,'t4_v3_rollout'],method=n,
        attempts=attempts,acceptance=rule,binary=binid,purpose='Use next unstarted origin only. No return data.')
    with study.track(w.scope(),'fit',spec) as t,closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        rows=[]
        if len(set(attempts))!=4:
            raise ValueError('Four different attempts required')
        for i in attempts:
            hit=db.execute("""select json_extract(d.spec,'$.code'),a.result from attempts a join designs d on a.design_id=d.id
                where a.id=? and a.status='completed' and json_extract(d.spec,'$.protocol.target')='T4'
                and json_extract(d.spec,'$.protocol.design')=? and json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
                and json_extract(d.spec,'$.protocol.stage')='concurrent speed test on committed V3 fold'""",(i,v.NAME,w.END)).fetchone()
            if not hit or json.loads(hit[0])[key]!=code:
                raise ValueError('Missing reference probe or different tested implementation')
            r=json.loads(hit[1])
            if (r!=storage.read(v.path('training','perf','extra-'+str(i)+'.json'))['result'] or not r['agree']
                or r['experiment']!=n or r['profiled'] or not r['rows'] or r['phase'] not in mod.PHASES):
                raise ValueError('Invalid performance reference')
            rows.append(r)
        if len({(r['reference'],r['digest'],r['fold'],r['phase'],r['label'],r['measured_fits']) for r in rows})!=1:
            raise ValueError('Different reference outcomes')
        if [r['mode'] for r in rows] not in ([0,1,1,0],[1,0,0,1]):
            raise ValueError('Not paired')
        k=rows[0]['phase']
        def stats(mode):
            group=[r for r in rows if r['mode']==mode]
            return {s:(mean if s in ('cpu','elapsed') else max)(r[s] for r in group)
                    for s in ('cpu','elapsed','peak','rss')}
        a,b=stats(0),stats(1)
        cpu=b['cpu']/a['cpu']
        elapsed=b['elapsed']/a['elapsed']
        active=all(sum(c for name,c in (r['counters'] or {}).items() if name not in ('misses','fallback','other'))>0
                   for r in rows if r['mode'])
        accept=active and ((cpu<=.98 and elapsed<=1.03) or (elapsed<=.95 and cpu<=1.0)) and all(
            b[s]<=a[s]+32*1024**2 for s in ('peak','rss'))
        result=dict(attempt=t.attempt,key=t.key,new_fits=0,method=n,phase=k,trials=attempts,before=a,after=b,
                    cpu_ratio=cpu,elapsed_ratio=elapsed,used=active,accepted=accept,code=code,binary=binid)
        storage.atomic_write(v.path('training','perf','decision-'+str(t.attempt)+'.json'),result)
        t.result=result
    if accept:
        transfer(k,result)
    w.emit('paired_comparison',**result)

def transfer(k,result):
    from .t4_sector import single_writer
    with single_writer(v.path('training','locks','acceleration-'+k)):
        path=published(k)
        current=storage.read(path) if path.is_file() else {}
        current[str(result['method'])]=dict(trial=result['attempt'],hash=storage.digest(result))
        storage.atomic_write(path,current)

@contextmanager
def applying(bk,k):
    """Unwind accelerators before restoring the base optimizer, also on failure."""
    from . import t4_v3_classic as core
    original=core.active
    @contextmanager
    def activate(owner,phase,settings):
        if owner is not bk or phase!=k:
            raise ValueError('Unexpected worker scope')
        with original(owner,phase,settings),_installed(owner,phase):
            yield
    with temporary(core,'active',activate):
        yield

@contextmanager
def _installed(bk,k):
    from . import t4_v3_classic as core
    if k=='terminal':
        yield
        return
    path=published(k)
    target=core.module(k)
    original=target.train
    stamp=None
    installed={}
    with ExitStack() as stack:
        def train(engine):
            nonlocal stamp
            if path.is_file() and stamp!=path.stat().st_mtime_ns:
                stamp=path.stat().st_mtime_ns
                versions=storage.read(path)
                for num,ref in versions.items():
                    if num in installed:
                        continue
                    record=storage.read(v.path('training','perf','decision-'+str(ref['trial'])+'.json'))
                    mod=module(num)
                    if (storage.digest(record)!=ref['hash'] or not record['accepted'] or record['method']!=int(num)
                         or record['phase']!=k or k not in mod.PHASES or storage.file_hash(mod.__file__)!=record['code']
                         or binary(mod)!=record['binary']):
                        raise ValueError('Unverified optimization')
                    spec=v.register('use proven equivalent computation at boundary',
                        [mod.__name__.split('.')[-1],'t4_v3_rollout'],family=k,cohort=bk.label,
                        decision=ref,origin=engine.number,reference=engine.key,binary=record['binary'])
                    t=stack.enter_context(study.track(w.scope(),'fit',spec))
                    counters=stack.enter_context(mod.enable(k))
                    installed[num]=t.attempt
                    t.result=dict(new_fits=0,trial=t.attempt,from_origin=engine.number,used=counters,method=int(num))
                    w.emit('acceleration',label=bk.label,phase=k,trial=t.attempt,method=num,origin=engine.number)
            return original(engine)
        stack.enter_context(temporary(target,'train',train))
        yield

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('method',type=int)
    p.add_argument('ids',nargs=4,type=int)
    a=p.parse_args()
    certify(a.method,a.ids)
