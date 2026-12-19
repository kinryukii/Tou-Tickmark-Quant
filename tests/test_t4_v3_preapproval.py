"""No market data or accounts. Deterministic checks on partial proof, clocks and reconstruction."""
import unittest
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
from tickmark import (t4_v3_preapproval as approve,t4_v3_surface as surface,t4_v3_pool as pool,t4_v3_offer as model,
      t4_v3_features as f,t4_routing as routing,t4_v3_upper as upper,t4_v3_cashless as phase)

class PreApproval(unittest.TestCase):
    def test_terms(self):
        n=3
        x=np.zeros((n,model.K,*surface.PARTS))
        x[...,0]=2.
        x[...,1]=490.
        x[...,2]=-7.
        x[...,3:5]=1.
        x[...,5:8]=[.3,.3,.4]
        width=np.array([175,355,355])
        y=surface.project(x,width)
        self.assertTrue(np.all(y[...,1]==.7))
        self.assertTrue(np.all(y[0,...,2]==174.))
        self.assertTrue(np.all(y[...,0]==-5.))
        when='2025-02-04T14:59:00+00:00'
        s=approve.w.SIDES[0]
        raw=approve.term(y[0,0,0,0,0],s,10,when,8.)
        self.assertEqual(Decimal(raw['signed_cost_bps']),-5)
        self.assertEqual(routing.estimate(raw,s,10,routing.instant(when)),Decimal(0))
        self.assertIsNone(routing.estimate(raw,s,3,routing.instant(when)))
        self.assertIsNone(approve.term(np.full(10,np.nan),s,10,when))
        with self.assertRaises(ValueError):
            routing.estimate(raw,s,10,routing.instant('2025-02-04T14:58:00+00:00'))
    def test_asof(self):
        rng=np.random.default_rng(941)
        n=4
        b=SimpleNamespace(ids=np.arange(n),daily=rng.normal(size=(n,f.D)),
           minute=rng.normal(size=(n,3,f.M-f.Q)).astype('f'),
           info=rng.normal(size=(n,len(f.SIZES),3,5)).astype('f'))
        c=rng.normal(size=(*pool.DIMS,model.P,model.H))
        u=model.components(b)
        record=surface.encode(*u,c)
        b.minute[:,1:]=np.nan
        b.info[:,:,1:]=np.nan
        for i,j in zip(u,model.components(b),strict=True):
            np.testing.assert_array_equal(i,j)
        np.testing.assert_allclose(surface.decode(record),surface.dense(*u,c),atol=2e-12,rtol=1e-12)
    def test_history(self):
        r=upper.Ring()
        a=SimpleNamespace(day=np.arange(30,dtype='i4'))
        noise=np.broadcast_to(a.day[:,None,None,None,None],(30,*upper.SHAPE)).astype('d')
        noise[10:,:,0]=np.nan
        r.add(a,noise)
        with self.assertRaises(ValueError):r.prior(29)
        early=r.prior(30)
        self.assertTrue(np.isnan(early['q95'][:,0]).all())
        self.assertTrue((early['q95'][:,1:]==28).all())
        later=r.prior(282)
        self.assertTrue(np.isnan(later['q95']).all())
        self.assertTrue((later['valid']==0).all())
    def test_missing_evidence(self):
        y=np.ones((2,model.K,10))
        y[0,0,0]=y[0,0,6]=np.nan
        y[0,1]=np.nan
        (keep,_),(close,_)=model.blocks(y)
        self.assertTrue(keep[0,0] and not close[0,0])
        self.assertFalse(keep[0,1] or close[0,1])
        self.assertEqual(int(keep.sum()-close.sum()),1)
    def test_blank(self):
        a=phase.History(0)
        b=SimpleNamespace(n=0,history=lambda stop,length:np.empty(0,'i8'))
        fwd=a.advance(b,20,lambda ids:iter(()),a.fit())
        x,q=phase.prediction(fwd)
        self.assertEqual(x.shape,(0,*upper.SHAPE,10))
        self.assertEqual(q.shape,(0,*upper.SHAPE))
        self.assertFalse(fwd['ready'].any())
