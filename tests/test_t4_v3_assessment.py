"""T4 V3: engineering invariants. No market, portfolio or test-store reads."""
import unittest
import numpy as np
from tickmark import (t4_v3_scoring as score,t4_v3_calibration as cal,t4_v3_diagnostics as diag,
    t4_v3_adjust as adjust,t4_v3_paired as paired,t4_v3_tail as tail)

class Diagnostics(unittest.TestCase):
    def test_partial_marks_and_dates(self):
        shape=(3,*diag.TERMS)
        zero=np.zeros((*shape,10))
        p=zero.copy()
        y=zero.copy()
        p[...,8]=1
        y[...,9]=1
        y[:2,...,0]=3.
        y[2,...,0]=-1.
        y[1,...,0]=np.nan
        p[2,...,1]=np.nan
        y[:2,...,1]=1.
        upper=np.ones(shape)
        raw=cal.contributions(np.array([0,0,1]),p,y,upper,2,False)
        report=diag.Report([2024,2025])
        report.add(np.array([0,1]),np.array([2,1]),raw)
        result=report.close()
        self.assertTrue((result['raw'][...,20]==2).all())
        self.assertTrue((result['raw'][...,21]==2).all())
        self.assertTrue((result['days'][...,1]==1).all())
        self.assertTrue((result['date_means'][...,20]==2.).all())
        self.assertTrue((result['date_means'][...,30]==2.).all())
        self.assertTrue((result['date_means'][...,31]==.5).all())
        self.assertTrue((result['date_means'][...,32]==1.).all())
        self.assertEqual(result['yearly_rows'].tolist(),[2,1])
        with self.assertRaises(ValueError):report.add(np.array([0,1]),np.array([2,1]),raw)
    def test_pairing(self):
        d=np.array([0,0,1,2])
        a=np.zeros((4,3,3,10))
        a[:,:,:,1]=.9
        ref=np.ones((4,2,3,10))
        ref[...,0]=4
        a[0,2,0,0]=np.nan
        ref[1,1,1,0]=np.nan
        flags=np.ones((4,3),'u1')
        flags[2,1]=3
        panel=score.Panel([2020,2020,2021],d,3,False)
        with self.assertRaises(ValueError):panel.add(d[:1],a[:1],ref[:1],flags[:1])
        panel.add(d,a,ref,flags)
        got=panel.finish({k:dict(accepted=False) for k in ('tailcheck','adjustcheck','jointcheck')},None)
        self.assertEqual(got['paired'][:,0].tolist(),[3,3,2])
        self.assertEqual(got['model_only'][:,0].tolist(),[3,2,2])
        self.assertEqual(got['within_suite'][:,0].tolist(),[2,2,2])
        np.testing.assert_allclose(got['paired'][:,2:],np.tile([4,4,-.1,-.1]*2,(3,1)))
        self.assertTrue(np.isnan(got['se_10']).all())
    def test_date_equality(self):
        x=np.zeros((3,1,3,10))
        x[:2,:,:,0]=3
        x[2,:,:,0]=12
        b=np.zeros((3,2,3,10))
        p,_=paired.daily(np.array([2,2,5]),x,b,6)
        np.testing.assert_array_equal(score.select(p)[0,:4],[3,2,-7.5,-7.5])
        d=np.r_[np.zeros(99,'i4'),1]
        v=np.r_[np.zeros(99),14.]
        np.testing.assert_allclose(tail.tails(d,v[:,None]),[[14,14]])
    def test_point_boundaries(self):
        x=np.tile([200,60,1,1,-.005,-.005,1,1,-.005,-.005],(5,1)).astype('d')
        x[1,0]=199
        x[2,1]=59
        x[3,-1]=-.00501
        x[4,7]=.999
        ok,judge=score.point(x)
        self.assertEqual(ok.tolist(),[True,False,False,True,True])
        self.assertEqual(judge.tolist(),[True,False,False,False,False])
    def test_missing_draws_and_constants(self):
        x=np.ones((3,8,2000))
        x[1,:,:1010]=np.nan
        count,se,m=adjust.bounds(np.ones((3,8)),x,np.array([208,1000,0]),np.full(3,80))
        self.assertEqual(count.tolist(),[2000,990,0])
        self.assertTrue((se[0]==0).all())
        self.assertTrue(np.isnan(se[1:]).all())
        self.assertEqual(adjust.critical(m),0.)
        self.assertIsNone(adjust.critical(np.full(2000,np.nan)))
    def test_boundary(self):
        with self.assertRaises(ValueError):diag.Report([2026])
        with self.assertRaises(ValueError):score.Panel([2026],np.array([0]),2,False)
        with self.assertRaises(ValueError):score.Panel([2024,2024],np.array([1,0]),2,False)

if __name__=='__main__':
    unittest.main()
