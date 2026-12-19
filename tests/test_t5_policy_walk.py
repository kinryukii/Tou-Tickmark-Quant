"""Engineering-only end-to-end policy checks on invented arrays."""
import unittest
from datetime import date,timedelta
import numpy as np
from tickmark import storage, pipeline, t5_train as r1, t5_r2 as r2, t5_train_data as data

def panel():
    n=320
    series=np.zeros(n*3,dtype=data.FIELDS)
    days=[date(2021,1,1)+timedelta(i) for i in range(n+1)]
    d=np.array([int(t.strftime('%Y%m%d')) for t in days])
    series['day']=np.repeat(d[:-1],3)
    series['next_day']=np.repeat(d[1:],3)
    series['at']=1609513200+np.arange(len(series))//3*86400
    series['available_at']=series['at']+86400+6*3600
    series['terminal']=series['at']+86460
    series['asset']=np.arange(len(series))%3
    series['sector']=series['asset']
    series['hold']=np.arange(len(series))//6
    series['ready']=True
    series['price']=100
    series['H']=200
    series['nav']=100000
    series['now']=100
    rng=np.random.default_rng(417)
    series['X']=rng.normal(size=series['X'].shape)
    series['X'][:,11:15]=[.2,20000,80000,0]
    y=series['X'][:,0]*.01+rng.normal(.002,.02,len(series))
    series['later']=100*(1+y)
    series['Y'][:,0]=y
    series['Y'][:,1]=y*20000
    series['Y'][:,3]=np.minimum(0,y)**2
    series['x']=y[:,None]*np.arange(5)[None,:]*500.
    series['g']=series['x']-series['x'][:,4:]
    series['d']=np.minimum(0,series['x'])**2
    scores={m:rng.normal(size=(len(series),5))*.001 for m in r2.p.NAMES}
    for score in scores.values():
        score[:,0]=series['X'][:,0]*.01
        score[:,3]=np.abs(score[:,3])
    return series,r1.folds(series,d[:-1]),scores

class PolicyValidation(unittest.TestCase):
    def test_discrete(self):
        m=(np.arange(5)*2.)[None,:]
        d=(np.arange(5)**2*25.)[None,:]
        for k in r2.GRIDS:
            a=r2.actions(m,d,k,128)
            self.assertTrue(set(a.ravel()).issubset(r2.GRIDS[k]))
        self.assertEqual(r2.actions(m,d,5,128).tolist(),[[0,1,2,3,4]])

    def test_walk(self):
        a,folds,forecasts=panel()
        key=storage.digest(data.code('t5_r2','t5_train','t5_train_data','t5_r2_scenarios',
                                't5_r2_tree','t5_r2_stats')|{'test':storage.file_hash(__file__)})
        root=pipeline.LAYOUT.path('results','engineering','t5','walkthrough',key)
        def simulate(tmp):
            r2.estimate(a,folds,forecasts,dict(scenario_pairs=8192),tmp)
            market=r2.npz(tmp/'values.npz')
            fixed,record=r2.fixed_grid(a,folds,market,5,dict(block=200))
            self.assertTrue(np.any(fixed['A2']>=0))
            X=r2.make_X(a,market,forecasts)
            outputs={}
            for name in ('B','C','C_reachable'):
                res=tmp/name
                res.mkdir()
                r2.select_policy(a,folds,X,fixed,name,5,dict(block=256),res/'trees',res)
                outputs[name]=r2.npz(res/'suggestions.npz')['action']
                self.assertTrue(np.any(outputs[name]>=0))
            report=r2.comparisons(a,market,fixed,outputs,folds)
            self.assertTrue(report['coverage']['common_rows']>0)
            storage.write(tmp/'verification.json',report)
            # Perturb future outcomes only; all previous policy inputs must be unchanged.
            last=folds[-1]
            for col in ('Y','g','d','x','later'):
                a[col][last['start']:]*=20
            nxt=tmp/'disturbance'
            nxt.mkdir()
            r2.estimate(a,folds,forecasts,dict(scenario_pairs=8192),nxt)
            other=r2.npz(nxt/'values.npz')
            for col in ('mu','risk','m','v'):
                np.testing.assert_allclose(market[col],other[col],equal_nan=True)
            fx,_=r2.fixed_grid(a,folds,other,5,dict(block=256))
            np.testing.assert_array_equal(fx['A2'],fixed['A2'])
        storage.publish(root,simulate)
        self.assertGreater(storage.read(root/'verification.json')['coverage']['common_rows'],0)
