"""One ABBA runner for conditional fitting kernels, separate from the training release."""
from importlib import import_module
from contextlib import closing
from statistics import median
import json,sys,subprocess,sqlite3
from . import t4_v3 as v,storage,study,t4_wide as w,t4_v3_pressure as pressure

def implementation(name):
    if not (name.isidentifier() and name.endswith('check')):
        raise ValueError('Invalid comparison')
    return import_module('.t4_v3_'+name,'tickmark')

def spec(name):
    mod=implementation(name)
    return v.register('Precommitted kernel comparison',['t4_v3_compare','t4_v3_'+name,*mod.MODULES],
          k=mod.ROUND,component=name,reference=mod.design(),
          method='Two fresh runs each, ABBA. Full row and action hash, explicit precision check where needed. Prefer lower median wall and CPU, subject to current host and job budgets; retain slower trials.')

def run(name):
    mod=implementation(name)
    cfg=spec(name)
    meter=v.JobMeter()
    with study.track(w.scope(),'fit',cfg) as t:
        path=v.path('training','perf','kernel-'+str(t.attempt)+'.json')
        records=[]
        for use in (0,1,1,0):
            pressure.headroom(meter,mod.FREE)
            cmd=[sys.executable,'-B','-u','-m','tickmark.t4_v3_compare','worker',name,str(use)]
            row=json.loads(subprocess.check_output(cmd,text=True).strip().splitlines()[-1])
            records.append(row)
            storage.atomic_write(path,dict(runs=records,complete=False,key=t.key))
            w.emit('kernel',trial=t.attempt,k=mod.ROUND,use=use,seconds=round(row['elapsed'],4),
                   mb=round(row['peak']/2**20,1),match=records[0]['digest']==row['digest'])
        def pair(key,fn=median):
            return [fn(r[key] for r in records if r['fast']==m) for m in (0,1)]
        agree=len({(x['rows'],x['digest']) for x in records})==1 and row['rows']>0
        wall,cpu,peak=pair('elapsed'),pair('cpu'),pair('peak',max)
        accepted=agree and wall[1]<wall[0] and cpu[1]<=cpu[0] and max(peak)<3*2**30
        t.result=dict(key=t.key,attempt=t.attempt,k=mod.ROUND,component=name,new_fits=0,probe_fits=sum(r['fits'] for r in records),
          rows=row['rows'],elapsed=wall,cpu=cpu,peak=peak,rss=pair('rss',max),agree=agree,accepted=accepted,complete=True)
        storage.atomic_write(path,dict(runs=records,result=t.result))
        w.emit('kernel_decision',**t.result)
    if not agree:
        raise ValueError('Different outputs')
    storage.atomic_write(v.path('training','perf','verdict-'+str(mod.ROUND)+'.json'),
        dict(attempt=t.attempt,hash=storage.file_hash(path)))

def verify(name):
    mod=implementation(name)
    p=v.path('training','perf','verdict-'+str(mod.ROUND)+'.json')
    ref=storage.read(p)
    r=storage.read(v.checked(p.parent,'kernel-'+str(ref['attempt'])+'.json',ref['hash']))['result']
    if (r['attempt']!=ref['attempt'] or r['component']!=name or r['k']!=mod.ROUND or not r['agree']):
        raise ValueError('Incompatible kernel verification')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""SELECT d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
             WHERE a.id=? AND d.id=? AND a.status='completed'""",(r['attempt'],r['key'])).fetchone()
    if row is None or json.loads(row[1])!=r or storage.digest(json.loads(row[0]))!=storage.digest(spec(name)):
        raise ValueError('Unregistered kernel')
    return dict(**ref,accepted=r['accepted'])

if __name__=='__main__':
    if sys.argv[1]=='worker':
        print(json.dumps(implementation(sys.argv[2]).worker(bool(int(sys.argv[3])))))
    else:
        for name in sys.argv[1:]:
            run(name)
