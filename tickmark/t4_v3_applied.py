"""End-to-end ABBA timing of the published T4 additions on one committed V3 origin."""
from contextlib import contextmanager,ExitStack,closing
from statistics import mean
import json,subprocess,sys,sqlite3
from . import (storage,study,t4_v3 as v,t4_wide as w,t4_v3_store as disk,
               t4_v3_pressure as pressure,t4_v3_rollout as rollout)
from .t4_research_ten_hooks import temporary

STAGE='T4 V3 deployed acceleration bundle timing'
SEQUENCES=('densesequence','densepairedseq','sequence','pairedseq')
PHASES=('backward','denseforest','forest','candidates','intraday','pilot15','smooth','window','context','paired',*SEQUENCES)
ORDER=(0,1,1,0)

def verify(k):
    if k not in PHASES:
        raise ValueError('Use a tested performance target')
    refs=storage.read(rollout.published(k))
    if not refs:
        raise ValueError('No accepted additions to compare')
    mods=[]
    for n,item in refs.items():
        m=rollout.module(n)
        rec=storage.read(v.path('training','perf','decision-'+str(item['trial'])+'.json'))
        if (not rec['accepted'] or rec['phase']!=k or rec['method']!=int(n) or k not in m.PHASES
                or storage.digest(rec)!=item['hash'] or rec['code']!=storage.file_hash(m.__file__)
                or rec['binary']!=rollout.binary(m)):
            raise ValueError('Unexpected acceleration reference')
        mods.append(m)
    return refs,mods

def timing(samples):
    if len(samples)!=4 or tuple(s['mode'] for s in samples)!=ORDER or len({s['attempt'] for s in samples})!=4:
        raise ValueError('Requires four distinct ABBA trials')
    if any(not s['agree'] or s['profiled'] or s['measured_fits']<=0 or s['rows']<=0 for s in samples):
        raise ValueError('Not a completed comparison')
    for name in ('label','phase','reference','digest','fold','measured_fits','rows'):
        if len({s[name] for s in samples})!=1:
            raise ValueError('Changed trial dimension '+name)
    def stats(mode):
        group=[s for s in samples if s['mode']==mode]
        return {key:(max if key in ('peak','rss') else mean)(s[key] for s in group)
                for key in ('train','predict','elapsed','cpu','peak','rss')}
    a,b=stats(0),stats(1)
    return dict(before=a,after=b,ratio=b['elapsed']/a['elapsed'],cpu_ratio=b['cpu']/a['cpu'],
        trials=[s['attempt'] for s in samples],rows=samples[0]['rows'],measured_fits=samples[0]['measured_fits'],
        reference=samples[0]['reference'],digest=samples[0]['digest'])

def check_origin(k,fold):
    if k not in PHASES or int(fold)<0 or (k in ('window','context') and int(fold)!=0):
        raise ValueError('Use an eligible forward fold and the first origin for rolling checkpoints')

def worker(k,label,fold,mode,digest):
    check_origin(k,fold)
    from . import t4_v3_probe as probe,t4_v3_classic as base
    refs,mods=verify(k)
    if storage.digest(refs)!=digest:
        raise ValueError('Bundle changed while measuring')
    active=base.active
    register=v.register
    raw_probe=probe.probe
    code=['t4_v3_applied','t4_v3_rollout',*(m.__name__.split('.')[-1] for m in mods)]
    helpers={}
    if k=='candidates':
        from tools import t4_v3_candidate_probe as c
        helpers['warmup']=storage.file_hash(c.__file__)
    elif k in SEQUENCES:
        from tools import t4_v3_warm_probe as seq
        helpers['warmup']=storage.file_hash(seq.__file__)
        seq.warm(k)
    @contextmanager
    def attached(bk,phase,config):
        if phase!=k:
            raise ValueError('Inconsistent phase')
        with active(bk,k,config),ExitStack() as scope:
            if int(mode):
                for m in mods:
                    scope.enter_context(m.enable(k))
            yield
    def registered(stage,modules=(),**kw):
        if stage=='concurrent speed test on committed V3 fold':
            modules=[*modules,*code]
            kw.update(bundle=refs,helpers=helpers,goal='Direct ABBA, original V3 versus deployed additions. No algorithm selection.')
        return register(stage,modules,**kw)
    def measured(*unused):
        raw_probe(label,k,int(fold),0,int(mode),False)
    with temporary(v,'register',registered),temporary(base,'active',attached):
        if k=='candidates':
            with temporary(probe,'probe',measured):
                c.worker('0',k,label,fold,mode)
        else:
            measured()

def run(k,label,fold):
    meter=v.JobMeter()
    pressure.headroom(meter,1510)
    check_origin(k,fold)
    refs,mods=verify(k)
    code=['t4_v3_applied','t4_v3_probe','t4_v3_rollout','t4_v3_pressure',*(m.__name__.split('.')[-1] for m in mods)]
    if k=='candidates':
        code.append('t4_v3_probeparents')
    path=disk.base('training',label,k)/'fits.db'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        hit=db.execute("""select json_extract(item,'$.key'),json_extract(item,'$.fits'),json_extract(item,'$.forward')
            from fit where i=? and json_extract(item,'$.oof') is not null""",(int(fold),)).fetchone()
    if not hit or not all(hit):
        raise ValueError('Missing committed origin with actual fits')
    warm_identity={}
    if k in SEQUENCES:
        from tools import t4_v3_warm_probe as seq
        warm_identity['warmup']=storage.file_hash(seq.__file__)
    spec=v.register(STAGE,code,helpers=warm_identity,phase=k,cohort=label,origin_index=int(fold),bundle=refs,source=hit[0],
        order=ORDER,scope='Measure committed development fit and prediction time only. No model changes or selection.')
    samples=[]
    with study.track(w.scope(),'fit',spec) as task:
        for mode in ORDER:
            pressure.headroom(meter,1840 if k in SEQUENCES else 1800 if k=='candidates' else 1510)
            proc=subprocess.run([sys.executable,'-B','-u','-m','tickmark.t4_v3_applied',
                k,label,str(fold),str(mode),storage.digest(refs)],stdout=subprocess.PIPE,encoding='utf8',check=True)
            rows=[json.loads(t) for t in proc.stdout.splitlines() if t.startswith('{') and 'profile_end' in t]
            if len(rows)!=1:
                raise ValueError('Missing fold comparison receipt')
            r=rows[0]
            if (r['reference'],r['measured_fits'],r['rows'])!=hit or r['mode']!=mode or r['fold']!=int(fold):
                raise ValueError('Fold changed')
            samples.append(r)
            w.emit('bundle_step',attempt=task.attempt,trial=r['attempt'],mode=mode,elapsed=round(r['elapsed'],3))
        task.result=dict(timing(samples),new_fits=0,attempt=task.attempt,cohort=label,phase=k,
            origin=int(fold),versions=list(refs),approvals=[x['trial'] for x in refs.values()])
        w.emit('bundle_result',**task.result)
if __name__=='__main__':
    (run if len(sys.argv)==4 else worker)(*sys.argv[1:])
