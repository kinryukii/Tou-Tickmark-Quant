"""Three larger engineering cross-checks for R2, concurrent with R1."""
import gc,time,sys
from datetime import date,timedelta
import numpy as np
from . import pipeline,storage,t5_train_speed as speed,t5_r2_tree as tree,t5_r2_scenarios as scenarios
from .resources import JobMeter
from .t5_train_plan import BS

def config(name):
    dep=speed.verified(name)
    return dict(initial=dep['identity'],digest=dep['sha'],name=name,n=52000,seed=47,source=storage.file_hash(__file__))

def path(name):
    return pipeline.LAYOUT.path('results','engineering','t5','benchmarks',storage.digest(config(name)))

def verified(name):
    trial=storage.read(path(name)/'benchmark.json')
    if trial['config']!=config(name) or not all(v['equivalent'] for v in trial['rounds']):
        raise ValueError('Invalid engineering predecessor')
    return dict(key=path(name).name,sha=storage.file_hash(path(name)/'benchmark.json'),**trial['selected'])

def benchmark(name):
    cfg=config(name)
    def build(tmp):
        meter=JobMeter()
        rng=np.random.default_rng(cfg['seed'])
        n=cfg['n']
        w=np.full(n,1./n)
        h=np.arange(n)//30
        days=np.arange(n)//80
        X=rng.normal(size=(n,14))
        X[:,9:13]=np.eye(4)[rng.integers(0,4,n)]
        gain=X[:,2]*.001+X[:,0]*.004+rng.normal(0,.02,n)
        x=gain[:,None]*np.arange(5)*400
        g=x-x[:,4:]
        d=np.minimum(x,0.)**2
        actions=np.sort(rng.integers(0,5,(n,5)),axis=1) if name=='B' else np.tile(np.arange(5),(n,1))
        if name=='scenario':
            dates=np.array([int((date(2019,1,1)+timedelta(i)).strftime('%Y%m%d')) for i in range(800)])
            groups=np.argmax(X[:,9:13],axis=1)
            hist=dict(day=dates[days],next_day=dates[days+1],asset=h%32,at=np.arange(n),sector=groups,
                   mu=X[:,0],risk=X[:,1]**2,price=np.full(n,100.),now=np.full(n,100.),later=(1+gain)*100,div=np.zeros(n))
            nn=1600
            query=dict(day=np.full(nn,20220101),next_day=np.full(nn,20220102),sector=groups[:nn],
                       mu=X[:nn,0],risk=X[:nn,1]**2,price=np.full(nn,100.),H=np.full(nn,115.7),
                       nav=np.full(nn,1e5),basis=np.full(nn,11200.),realized=np.zeros(nn))
        raw=speed.verified(name)['block']
        sizes=sorted([raw//2,raw,raw*2])
        if name in ('B','C'):
            sizes=[max(64,min(4096,s)) for s in sizes]
            if len(set(sizes))<3:
                sizes=[1024,2048,4096] if raw>1024 else [64,128,256]
        ref=None
        records=[]
        for b in sizes:
            gc.collect()
            before=meter.snapshot()
            if before['system_available_physical_bytes']<1100*2**20:
                raise MemoryError('Wait for memory before benchmarking')
            start=time.perf_counter()
            cpu=time.process_time()
            if name in ('B','C'):
                grid=tree.fit_grid(X,g,d,actions,w,days,h,float(d[:,2].mean()),group_block=b)
                pred=np.column_stack([z.predict(X) if z else np.full(n,-1) for z in grid.values()])
                if not np.any(pred>=0):
                    raise ArithmeticError('No tree on synthetic sample')
            elif name=='A':
                pred=speed.fixed(X[:,:5],d,BS,b)
            elif name=='scenario':
                pred=np.column_stack(scenarios.estimate(hist,query,pairs=32*b))
            else:
                raise ValueError(name)
            elapsed=time.perf_counter()-start
            cpu=time.process_time()-cpu
            measures=meter.snapshot()
            if ref is None:
                ref=pred.copy()
            if not np.isfinite(pred).all() or not np.allclose(pred,ref,rtol=1e-10,atol=1e-9):
                raise ArithmeticError('Chunk invariance')
            cost=(elapsed+.2*cpu)*(1+measures['process_working_set_bytes']/1024**3)
            records.append(dict(block=b,scenario_pairs=b*32,elapsed=elapsed,cpu=cpu,score=cost,equivalent=True,resources=measures))
        storage.write(tmp/'benchmark.json',dict(config=cfg,rounds=records,selected=min(records,key=lambda q:q['score'])))
    storage.publish(path(name),build)
    return verified(name)

if __name__=='__main__':
    for key in sys.argv[1:]:
        best=benchmark(key)
        print(key,best['block'],round(best['elapsed'],4),best['resources']['process_peak_working_set_bytes'],flush=True)
