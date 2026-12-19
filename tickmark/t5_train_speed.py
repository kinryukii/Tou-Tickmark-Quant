"""Algorithm-local synthetic preparation. Tune execution only, never labels or hyperparameters."""
import time,os,sys,platform,argparse,gc,threading
from pathlib import Path
from importlib.metadata import version
import numpy as np
from . import storage,pipeline
from .resources import JobMeter

BLOCKS=[256,512,1024,2048,4096,8192]
NAMES=['mean','elastic','gam','pool01','pool1','pool10','gam_base','gam_no_t2','quantile','gbr','scenario','A','B','C']
def family(name):
    return 'gam' if name.startswith('gam_') else name

def mod(name):
    if name in ('B','C'): return 't5_r2_tree'
    if name=='scenario': return 't5_r2_scenarios'
    if name=='A': return 't5_train_speed'
    return 't5_r1_models'

def signature(name):
    deps=[mod(name),'t5_train_speed','resources']
    if mod(name)=='t5_r1_models':
        deps+=['methods','t5_gam']
    if name=='scenario':
        deps+=['t5_simple_ledger','account']
    return dict(algorithm=name,synthetic_only=True,seed=47,blocks=BLOCKS,
                platform=[platform.python_version(),platform.machine(),os.cpu_count()],
                packages={k:version(k) for k in ['numpy','scipy','scikit-learn']},
                files={f:storage.file_hash(Path(__file__).with_name(f+'.py')) for f in deps})

def location(name):
    return pipeline.LAYOUT.path('results','engineering','t5','benchmarks',storage.digest(signature(name)))

def fixed(m,v,b,block):
    # Later column wins ties; columns are sorted by the retained share count.
    out=np.empty((len(m),len(b)),np.int8)
    for i in range(0,len(m),block):
        sl=slice(i,i+block)
        score=m[sl,None,:]-v[sl,None,:]/(20000*np.asarray(b)[None,:,None])
        out[sl]=score.shape[-1]-1-score[:,:,::-1].argmax(axis=2)
    return out

def task(name):
    rng=np.random.default_rng(47)
    n=3400 if name=='gbr' else (6800 if name in ('B','C') else 14000)
    k=8 if name=='gam_base' else 16 if name=='gam_no_t2' else 17
    X=rng.standard_normal((n,k))
    z=rng.integers(0,4,n)
    hold=np.arange(n)//4
    y=X[:,0]*.006+rng.normal(0,.02,n)
    Y=np.column_stack((y,15000*y,(y<0),np.minimum(y,0.)**2,y**2))
    Y[:n//6,4]=np.nan
    w=np.full(n,1/n)
    if name in ('B','C'):
        from . import t5_r2_tree as trees
        x=y[:,None]*np.arange(5)[None,:]*1000
        d=np.minimum(x,0)**2
        act=np.sort(rng.integers(0,5,(n,5)),axis=1) if name=='B' else np.tile(np.arange(5),(n,1))
        def work(b,t):
            result=trees.fit_grid(X[:,:9],x-x[:,4:],d,act,w,hold//2,hold,float(d[:,2].mean()),
                                  group_block=b//2)
            return np.column_stack([np.full(n,-1) if q is None else q.predict(X[:,:9]) for q in result.values()])
        return work,n
    if name=='scenario':
        from . import t5_r2_scenarios as s
        from datetime import date,timedelta
        dates=np.array([int((date(2019,1,1)+timedelta(i)).strftime('%Y%m%d')) for i in range(1005)])
        hist=dict(day=dates[hold//4],next_day=dates[hold//4+1],asset=hold%4,at=np.arange(n),sector=z,
                  mu=X[:,0],risk=X[:,1]**2,price=np.full(n,100.),now=np.full(n,100.),later=(1+y)*100,div=np.zeros(n))
        nn=800
        q=dict(day=np.full(nn,20220101),next_day=np.full(nn,20220102),sector=z[:nn],mu=X[:nn,0],
               risk=X[:nn,1]**2,price=np.full(nn,100.),H=np.full(nn,115.7),nav=np.full(nn,1e5),
               basis=np.full(nn,11200.),realized=np.zeros(nn))
        def work(b,t):
            m,v,support=s.estimate(hist,q,pairs=32*b)
            return np.column_stack((m,v,support))
        return work,n
    if name=='A':
        m=X[:,:5]
        v=X[:,5:10]**2*100
        return lambda b,t:fixed(m,v,[.0005,.001,.002,.004,.008],b),n
    from . import t5_r1_models as alg
    def work(b,t):
        alg.BLOCK=b
        os.environ['T5_GBR_THREADS']=str(t)
        model=alg.fit(family(name),X,Y,w,z)
        return model.predict(X,z)
    return work,n

def tune(name):
    spec=signature(name)
    folder=location(name)
    def build(tmp):
        meter=JobMeter()
        work,n=task(name)
        rows=[]
        first=None
        for ix,b in enumerate(BLOCKS):
            gc.collect()
            t=1+ix%3 if name=='gbr' else 1
            before=meter.snapshot()
            if before.get('system_available_physical_bytes',0)<900*2**20:
                raise MemoryError('insufficient engineering RAM')
            stop=threading.Event()
            samples=[before['process_working_set_bytes']]
            def observe():
                while not stop.wait(.003):
                    samples.append(meter.snapshot()['process_working_set_bytes'])
            watcher=threading.Thread(target=observe,daemon=True)
            watcher.start()
            start=time.perf_counter()
            cpu=time.process_time()
            reps=10 if name in ('mean','elastic','A') else 1
            try:
                for _ in range(reps):
                    output=work(b,t)
            finally:
                end=time.perf_counter()
                cpu=time.process_time()-cpu
                stop.set()
                watcher.join()
            resources=meter.snapshot()
            peak=max(*samples,resources['process_working_set_bytes'])
            if first is None:
                first=output.copy()
            if not np.isfinite(output).any() or not np.allclose(first,output,equal_nan=True,rtol=1e-7,atol=1e-8):
                raise ValueError('Numerical disagreement at block '+str(b))
            elapsed=(end-start)/reps
            # Time, CPU time and observed working set; all candidates use identical data.
            score=(elapsed+.2*cpu/reps)*(1+peak/1024**3)
            rows.append(dict(round=ix,block=b//2 if name in ('B','C') else b,threads=t,scenario_pairs=32*b if name=='scenario' else None,
                         elapsed=elapsed,cpu=cpu/reps,rows=n,equivalent=True,
                         peak_sampled_rss=peak,resources=resources,score=score))
        winner=min(rows,key=lambda r:r['score'])
        storage.write(tmp/'benchmark.json',dict(spec=spec,trials=rows,selected=winner,
                     unit='synthetic seconds per pass, bytes, process lifetime peaks in resources',
                     changes='reference plus 5 compute/memory block changes; gbr includes concurrent output count'))
    storage.publish(folder,build)
    return verified(name)

def verified(name):
    path=location(name)
    result=storage.read(path/'benchmark.json')
    if result['spec']!=signature(name) or not 6<=len(result['trials'])<=11 or not all(t['equivalent'] for t in result['trials']):
        raise ValueError('Invalid performance tuning record')
    return dict(identity=path.name,sha=storage.file_hash(path/'benchmark.json'),**result['selected'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+',choices=NAMES)
    for name in p.parse_args().names:
        b=tune(name)
        print('PREPARED',name,b['block'],b['threads'],round(b['elapsed'],5),b['peak_sampled_rss'],flush=True)
