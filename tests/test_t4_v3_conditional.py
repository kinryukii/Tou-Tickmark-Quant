"""Synthetic regressions for the conditional T4 rollout."""
from types import SimpleNamespace
import unittest
import numpy as np
from sklearn.linear_model import ElasticNet
from tickmark import t4_v3_features as f,t4_v3_learning as learner,t4_v3_matrix as matrix
from tickmark import t4_v3_factor as kernel,t4_v3_history as roll,t4_v3_size as size

class TestConditional(unittest.TestCase):
    def test_elastic_kkt(self):
        rng=np.random.default_rng(1741)
        n=640
        x=rng.normal(size=(n,12))
        x[:,10]=1
        x[:,11]=x[:,1]
        y=rng.normal(size=(n,2))*4
        w=rng.uniform(.2,2.,n)
        g=matrix.weighted(x,y,w)
        ix=np.arange(12)
        result,_=learner.elastic(g,ix)
        mu=np.average(x,axis=0,weights=w)
        sigma=np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
        sigma[sigma<1e-8]=1
        for side in (0,1):
            expected=ElasticNet(**learner.CFG['elastic_net'],tol=1.e-11,max_iter=100000)
            z=(x-mu)/sigma
            expected.fit(z,y[:,side],sample_weight=w)
            np.testing.assert_allclose(x@result[ix+1,side]+result[0,side],expected.predict(z),atol=1e-7)

    def test_short_and_absent(self):
        bk=SimpleNamespace(n=0)
        y=size.merge(bk,np.empty(0,'i8'),[])
        self.assertEqual(y['start'].shape,(0,13,2,len(learner.ARMS)))
        b=SimpleNamespace(ids=np.array([1,2]),width=np.array([175,355]),
                          schedule=np.broadcast_to(np.array([174,354],'i2')[:,None,None],(2,13,355)))
        out=learner.predict(None,b)
        self.assertTrue((out['reason']==0).all())
        self.assertTrue(np.isnan(out['score']).all())
        self.assertTrue((out['start'][0]==174).all())

    def test_released_moments(self):
        bk=SimpleNamespace(day0=0,folds=lambda:[30,50,70,100])
        h=roll.History(bk)
        self.assertRaises(ValueError,h.ingest,[],10,30)
        sample=SimpleNamespace(day=np.array([2,5,8]),ids=np.arange(3),daily=np.zeros((3,f.D)))
        raw=np.zeros((6,f.M),'f')
        y=np.arange(12).reshape(6,2).astype(float)
        w=np.full(6,.5)
        owner=np.repeat(np.arange(3),2)
        sample.samples=lambda:(raw,y,w,owner,None,None)
        h.ingest([sample],0,30)
        self.assertEqual(h.plans,3)
        self.assertEqual(h.sessions,3)
        self.assertAlmostEqual(h.exp[0,0],np.exp2((sample.day-30)/252.).sum(),places=10)
        np.testing.assert_array_equal(h.table()[3][:,-2:],y.reshape(3,2,2).mean(1))
        h.ingest([],30,50)
        np.testing.assert_array_equal(h.previous[1],h.g)
        self.assertEqual(h.inner[0,0],0)
        self.assertIsNone(learner.fit(h,None)[0])
        self.assertRaises(ValueError,h.ingest,[sample],50,70)

if __name__=='__main__':
    unittest.main()
