"""Development-independent controls for the released-child path and feature boundaries."""
import unittest
from types import SimpleNamespace
import numpy as np
from tickmark import (t4_v3_child as child,t4_v3_batch as batch,t4_v3_paths as paths,
    t4_v3_state as state,t4_v3_stop as stop,t4_v3_features as features,t4_v3_qty as qty)

class Releases(unittest.TestCase):
    def setUp(self):
        self.width=np.array([175,355,355,175,355,355,355,175],'i4')
        n=len(self.width)
        rng=np.random.default_rng(1741)
        x=rng.uniform(80.,110.,(n,390,5))
        x[:,:,4]=rng.choice([0.,1.,35.,50.,83.,111.,932.,10300.,100000.],x.shape[:2])
        x[0,30]=np.nan
        x[1,30:35,4]=0
        x[2,30:35,4]=76
        x[3,30,4]=1000000
        x[3,31]=np.nan
        x[4,30,4]=86
        x[4,31]=np.nan
        x[self.width==175,210:]=np.nan
        self.x=x
        self.rows=np.arange(n,dtype='i4')
    def test_child_proof(self):
        q=np.full(len(self.rows),10,'i4')
        for z in (0,1,2):
            for start in (self.rows*0,self.width-1,self.rows*5):
                x=self.x,self.rows,start,q,z
                a=batch.fill5(*x)
                b=child.fill5(*x)
                for k,j in zip(a,b,strict=True):
                    np.testing.assert_array_equal(k,j)
        lots,money,visible,gap=child.fill5(self.x,self.rows,self.rows*0,q,0)
        self.assertTrue(gap[0] and gap[4])
        self.assertFalse(gap[3] or gap[1])
        self.assertEqual((lots[1],lots[2],lots[3],lots[4]),(0,3800000,10000000,860000))
        self.assertEqual((visible[0],visible[3]),(-1,3))
        with self.assertRaises(ValueError):
            child.fill5(self.x,self.rows,self.rows-1,q,0)
    def test_modes(self):
        for z in (0,1,2):
            for lag in (0,10,500):
                def rule(r):
                    self.assertTrue(np.all(r.prior[:,2]<=r.release))
                    return np.minimum(r.release+lag,r.width-1)
                actual=paths.expand(paths.simulate(self.x,self.width,z,rule))
                for i,(q,name) in enumerate(paths.PLANS):
                    reference=batch.simulate(self.x,self.width,q,name,z,
                                lambda row,t,amt,old,end,k:np.minimum(t+lag,end-1),incremental=False)
                    np.testing.assert_array_equal(actual[:,i],reference)
                    self.assertTrue((actual[:,i,0]<=q*1e6).all())
        a=paths.simulate(self.x,self.width,0)
        r,c=state.market(SimpleNamespace(raw=self.x,width=self.width))[:2]
        metrics=paths.metrics(a,r,c,0,0)
        self.assertTrue(np.isnan(metrics[0]).all())
        self.assertGreater(metrics[1,0,7],.99)
    def test_child_partial_and_asof(self):
        visits=[]
        target=paths.ORDER[paths.PLANS.index((10,'conditional'))]
        def visit(r,start):
            i=np.flatnonzero((r.plan==target)&(r.row==2))
            if len(i):
                visits.append((r.k,r.release[i[0]],r.child[i[0]],r.prior[i[0],0]))
        paths.simulate(self.x,self.width,0,trace=visit)
        self.assertEqual(visits[:2],[(0,0,5,0.),(1,7,4,3800000.)])
        b=SimpleNamespace(raw=self.x,width=self.width)
        ref,_,bp,known=state.market(b)
        b.raw=b.raw.copy()
        b.raw[:,28:,3]*=7.
        r,_,c,k=state.market(b)
        for a,d in ((r,ref),(bp[:,0],c[:,0]),(k[:,0],known[:,0])):
            np.testing.assert_array_equal(a,d)
    def test_score_oracle(self):
        rng=np.random.default_rng(1741)
        n=len(self.rows)
        b=SimpleNamespace(raw=self.x,width=self.width,daily=rng.normal(size=(n,features.D)),
            minute=rng.normal(size=(n,355,features.M-features.Q)).astype('f'))
        marks=state.market(b)
        cap=SimpleNamespace(n=n,index=lambda r,q:r,info=rng.normal(size=(n,355,5)).astype('f'))
        for a in (rng.normal(size=state.P+1),np.r_[-1.,np.zeros(state.P)],np.zeros(state.P+1)):
            p=stop.Policy(b,cap,marks,a)
            def choose(r):
                st=state.fixed(r,marks[0])
                j=p(r)
                for t,expected in ((r.release,p.output[1]),(j,p.output[2])):
                    z=np.column_stack((np.ones(len(j)),qty.LOG[r.child],cap.info[r.row,t],b.minute[r.row,t],
                         st,state.varying(r,st,*marks[2:],np.arange(len(j)),t),b.daily[r.row][:,state.DAILY]))
                    np.testing.assert_allclose(z@a,expected,atol=2e-5,rtol=1e-6)
                if not a[1:].any():
                    np.testing.assert_array_equal(j,r.release if a[0]==0 else r.width-1)
                return j
            paths.simulate(self.x,self.width,0,choose)

if __name__=='__main__':
    unittest.main()
