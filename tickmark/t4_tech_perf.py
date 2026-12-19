"""Independent, one-thread measurements on the actual earlier T4 projection. No optimization on economic scores."""
from argparse import ArgumentParser
from contextlib import closing
import gc,hashlib,json,os,sqlite3,sys,subprocess
from statistics import median
from time import perf_counter,process_time
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_fast as fast,t4_tech_clock as clock,t4_tech_time_rules as timing,
               t4_wide as w,t4_wide_run as run,t4_wide_bank as bank,t4_wide_two as two,
               t4_wide_backward as back,t4_wide_context as ctx,t4_wide_accel as previous)
from .resources import JobMeter
from .t4_sector import single_writer

MONTH='2024-11'
FOLD='2016-01-20'
UNIT=2**20
RULE=dict(target='T4',stage='one-thread opening clock compute and memory benchmarks',cutoff_exclusive=w.END,
         family_names=fast.KERNELS,proof='byte equality of complete arrays or scores, starts, waits, both directions and true short sessions',
         policy='separate process per version, identical warmup, median of seven consecutive measurements. No change of rows. Project-scope changes only.',
         accept='identical proof, at least 2% shorter median CPU time and wall time ratio <=1.08 with <=16 MiB peak increase, or >=4 MiB memory reduction with CPU ratio <=1.05.',
         endpoints='elapsed and CPU seconds, process peak working set, peak job commit, input and output bytes. No selection on returns.')


def plan(projection,fit):
    dest=w.path('training','projections',projection,MONTH)
    m=storage.read(dest/'manifest.json')
    if m['clock']!=clock.POLICY or m['id']!=storage.digest([projection,MONTH]):
        raise ValueError('Expected opening-clock input')
    f=run.locations(fit,'XLK')[0]/FOLD
    z=storage.read(f/'manifest.json')
    if z['info']['study']!=fit or z['info']['label']!=FOLD or FOLD[:7]>=MONTH:
        raise ValueError('Unexpected earlier fit')
    spec=dict(protocol=RULE,input=dict(projection=projection,month=MONTH,fit=fit,origin=FOLD,
              source=storage.file_hash(dest/'manifest.json'),model=storage.file_hash(f/'manifest.json'),
              native=previous.binary()[1]),code=w.pipeline._implementation('t4_tech_fast','t4_tech_perf',
              't4_tech_time_rules','t4_wide_context','t4_wide_two','t4_wide_backward','t4_wide_accel','t4_wide_bank'))
    return spec,dest,f


class Sample:
    def __init__(self,root,key):
        w.verify(root,storage.digest([key,MONTH]))
        with np.load(root/'XLK.npz',allow_pickle=False) as a:
            self.data={name:a[name] for name in (*bank.META,*bank.NORMAL)}
        self.data['idx']=np.arange(len(self.data['day']))
        if not np.isin([bank.WIDTH,bank.SHORT],self.data['width']).all():
            raise ValueError('Evaluation requires both session lengths')
    def load(self,ids,fields=bank.NORMAL,side=None,stress=None):
        out={k:self.data[k][ids] for k in (*bank.META,'idx',*fields) if k!='paths'}
        if 'paths' in fields:
            a=self.data['paths']
            if side is not None:
                a=a[:,:,side:side+1]
            if stress is not None:
                a=a[:,:,:,stress:stress+1]
            out['paths']=a[ids]
        return out


def hash_outputs(fun):
    h=hashlib.sha256()
    count=0
    dims=0
    for x in fun():
        y=np.ascontiguousarray(x)
        count+=1
        dims+=y.size
        h.update(str((y.dtype.str,y.shape)).encode())
        h.update(memoryview(y).cast('B'))
    return dict(hash=h.hexdigest(),arrays=count,values=dims)


def task(i,bk,fp):
    a=bk.data
    n=bank.WIDTH
    ids=a['idx']
    ends=bank.deadline(a['width'])
    sch=a['schedule'].reshape(-1,n)
    engine=SimpleNamespace(bk=bk)
    if i==1:
        x=bank.fixed(a,n,0)
        grids=[x[:,:,6],x[:,:,9],x[:,:,12],np.full_like(x[:,:,6],-1.)]
        def calls():
            for score in grids:
                yield from bank.choose(score,sch,ends)
                yield bank.choose(score,sch,ends,waits=True)
    elif i==2:
        def calls():
            for side in (0,1):
                for data in two.rows(engine,ids,side,None,1,200):
                    yield from data
    elif i==3:
        def calls():
            for side in (0,1):
                for start in range(0,len(ids),100):
                    yield from ctx.train_rows(bk,ids[start:start+100],side,sampled=True)
    elif i==4:
        trained=run.read_model(fp)
        x=[bank.realtime(bank.fixed(a,n,side)) for side in (0,1)]
        def calls():
            for side in (0,1):
                for label in ('r1_historical','r1_realtime'):
                    signals=two.score(trained[side][label],x[side][:,:,:5] if label.endswith('historical') else x[side])
                    yield signals
                    yield from bank.choose(signals,sch,ends)
                    yield bank.choose(signals,sch,ends,waits=True)
    elif i==5:
        data=[]
        for width in (bank.WIDTH,bank.SHORT):
            q=ids[a['width']==width]
            rec=back.transpose(bk.load(q))[0]
            for pos in range(1,min(width,130),32):
                r=rec[pos:pos+32].reshape(-1)
                minute=np.repeat(width-1-np.arange(pos,pos+32),len(q))
                data.append((r,minute,pos))
        def calls():
            for r,minute,pos in data:
                yield back.matrix(r,minute,pos)
    elif i==6:
        def calls():
            for side in (0,1):
                yield bank.fixed(a,n,side)
    else:
        raise ValueError('Unknown round')
    return calls


def measure(projection,fit,i,version):
    spec,root,fp=plan(projection,fit)
    probe=dict(spec,round=i,mode=version)
    meter=JobMeter()
    with (study.track(w.scope(),'fit',probe) as trial,threadpool_limits(limits=1),timing.activate(),
          fast.enabled([i] if version=='after' else [])):
        bk=Sample(root,projection)
        fn=task(i,bk,fp)
        proof=hash_outputs(fn)
        gc.collect()
        wall=[]
        cpu=[]
        for r in range(7):
            w.guard(meter)
            start=perf_counter()
            t=process_time()
            for item in fn():
                if not item.size:
                    raise ValueError('Empty measurement')
                del item
            cpu.append(process_time()-t)
            wall.append(perf_counter()-start)
        if proof!=hash_outputs(fn):
            raise ValueError('Operation changed between measurements')
        state=w.guard(meter)
        trial.result=dict(proof=proof,wall=median(wall),cpu=median(cpu) or sum(cpu)/len(cpu),
               times=wall,process_times=cpu,resource=state,new_fits=0,new_bytes=0,rows=len(bk.data['row']))
        w.emit('measured',attempt=trial.attempt,step=i,mode=version,digest=proof['hash'][:10],
               wall=trial.result['wall'],cpu=trial.result['cpu'],rss=state['process_peak_working_set_bytes']//UNIT,
               commit=state['job_peak_commit_bytes']//UNIT)


def assessment(a,z):
    if a['proof']!=z['proof'] or a['rows']!=z['rows']:
        raise ValueError('Non-equivalent transformation')
    t=z['wall']/a['wall']
    c=z['cpu']/a['cpu'] if a['cpu']>0 else t
    delta=[(z['resource'][k]-a['resource'][k])/UNIT for k in ('process_peak_working_set_bytes','job_peak_commit_bytes')]
    ok=(c<=.98 and t<=1.08 and max(delta)<=16) or (min(delta)<=-4 and max(delta)<=16 and c<=1.05)
    return dict(wall_ratio=t,cpu_ratio=c,rss_change_mib=delta[0],commit_change_mib=delta[1],approved=ok)


def certify(projection,fit,numbers):
    spec,_,_=plan(projection,fit)
    measures=[]
    if len(numbers)!=len(fast.KERNELS)*2:
        raise ValueError('Not all comparisons were performed')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        for j,attempt in enumerate(numbers):
            expected=dict(spec,round=1+j//2,mode=('before','after')[j%2])
            rec=db.execute("SELECT design_id,result FROM attempts WHERE id=? AND status='completed'",(attempt,)).fetchone()
            if not rec or rec[0]!=storage.digest(dict(stage='fit',spec=expected)):
                raise ValueError('Wrong version, evidence or order')
            measures.append(json.loads(rec[1]))
    decisions={str(1+j//2):assessment(*measures[j:j+2]) for j in range(0,len(numbers),2)}
    choices=sorted(int(k) for k,v in decisions.items() if v['approved'])
    record=dict(configuration=spec,attempts=numbers,decisions=decisions,choices=choices)
    key=storage.digest(record)
    folder=w.path('training','profiles','open30',key)
    contract=dict(protocol=dict(RULE,stage='approve measured opening-clock numerical kernels'),record=record)
    with study.track(w.scope(),'fit',contract) as trial,single_writer(folder.parent/('lock-'+key)):
        def save(tmp):
            storage.write(tmp/'profile.json',record)
            w.seal(tmp,key)
        created=storage.publish(folder,save)
        verified=verify(key)
        if choices!=verified:
            raise ValueError('Wrong settings')
        trial.result=dict(profile=key,new_fits=0,new_bytes=storage.tree_bytes(folder) if created else 0,choices=choices,measurements=numbers)
        w.emit('profile',attempt=trial.attempt,**trial.result)


def verify(key):
    folder=w.path('training','profiles','open30',key)
    w.verify(folder,key)
    evidence=storage.read(folder/'profile.json')
    proof=evidence['configuration']
    if (storage.digest(evidence)!=key or proof['code']!=w.pipeline._implementation(*proof['code'])
        or storage.digest(proof['protocol'])!=storage.digest(RULE) or previous.binary()[1]!=proof['input']['native']):
        raise ValueError('Different opening optimization profile')
    return evidence['choices']


def execute(projection,fit,attempts):
    numbers=[]
    for j in range(len(fast.KERNELS)*2):
        if j<len(attempts):
            numbers.append(attempts[j])
            continue
        cmd=[sys.executable,'-B','-u','-m','tickmark.t4_tech_perf',projection,fit,'--one',str(j+1)]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        result=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,text=True,encoding='utf-8',check=True,
             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        r=json.loads(result.stdout.strip().splitlines()[-1])
        numbers.append(r['attempt'])
        print(json.dumps(r),flush=True)
    certify(projection,fit,numbers)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('projection')
    p.add_argument('fit')
    p.add_argument('--one',type=int,choices=range(1,2*len(fast.KERNELS)+1))
    p.add_argument('--attempts',type=int,nargs='*',default=[])
    a=p.parse_args()
    if a.one:
        measure(a.projection,a.fit,(a.one+1)//2,'before' if a.one%2 else 'after')
    else:
        execute(a.projection,a.fit,a.attempts)
