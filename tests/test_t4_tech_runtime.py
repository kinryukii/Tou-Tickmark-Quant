import unittest
from types import SimpleNamespace
import numpy as np
from tickmark import (t4_tech_runtime as rt,t4_tech_time_rules as clock,t4_tech_fast as fast,
                      t4_wide_bank as b,t4_wide_four as four,t4_timing_models as tm)
from tickmark.t4_research_ten_hooks import temporary


def mock_data():
    rng=np.random.default_rng(182)
    n=b.WIDTH
    width=np.array([n,b.SHORT,n],np.int16)
    schedule=np.broadcast_to((width-1)[:,None,None],(3,2,n)).copy()
    a=dict(day=np.arange(3),width=width,history=rng.normal(size=(3,2,n,5)).astype('f'),
           live=rng.normal(size=(3,n,9)).astype('f'),ticker_id=np.arange(3)+4,
           schedule=schedule,paths=rng.normal(size=(3,2,1,1,n,2)),anchor=rng.integers(0,40,size=(3,n)))
    a['live'][0,2,0]=np.inf
    a['live'][1,3,1]=-np.nan
    a['live'][2,4,2]=-np.inf
    a['live'][2,5,3]=0
    a['history'][1,1,21,0]=np.nan
    a['anchor'][:,:2]=-1
    return a


class Operations(unittest.TestCase):
    def same(self,x,y):
        if x is None:
            self.assertIsNone(y)
            return
        self.assertEqual((x.dtype,x.shape),(y.dtype,y.shape))
        self.assertEqual(x.tobytes(),y.tobytes())

    def test_clock_and_missing(self):
        with clock.activate(),fast.enabled([6]):
            a=mock_data()
            del a['paths']
            for v in (a,clock.trim(a)):
                for side in (0,1):
                    n=v['live'].shape[1]
                    x=b.realtime(b.fixed(v,n,side))
                    with rt.enabled([13],'denseforest'),temporary(b,'WIDTH',n):
                        self.same(x,four.b.realtime(four.b.fixed(v,four.b.WIDTH,side)))
                        self.assertEqual(b.fixed(v,1,side).shape[2],26)
                    self.assertIs(four.b,b)

    def test_layout_and_empty(self):
        with clock.activate(),fast.enabled([6]):
            a=mock_data()
            bk=SimpleNamespace(name=lambda i:('2024-11-15','2024-11-29','2024-11-22')[i],
                               raw=lambda ids:np.zeros((len(ids),390,5)),load=lambda *args,**kw:a)
            for phase in rt.PHASES[14]:
                engine=SimpleNamespace(bk=bk,rule=four.protocol(phase))
                for side in (0,1):
                    for missing in (True,False):
                        a['anchor'][:,2:]=-1 if missing else 5
                        expected=four.layout(engine,np.arange(3),side)
                        with rt.enabled([13,14],phase):
                            actual=four.layout(engine,np.arange(3),side)
                        for x,y in zip(expected,actual,strict=True):
                            self.same(x,y)

    def test_expand(self):
        rng=np.random.default_rng(26)
        raw=rng.uniform(0.02,130,size=(2600,5))
        raw[501,3]=np.nan
        raw[0,4]=0
        for v in (raw,raw[::2],raw.astype('f')):
            prior=v.copy()
            for indices in ([],[0,-1,12,-1,12],[0,0]*135,[-1]*700,
                            rng.integers(-1,103,size=1341),np.arange(900)[::-1],
                            np.arange(900),np.tile(np.arange(825),2)):
                self.same(rt.BASE_WINDOW(v,indices),rt.expand(v,indices))
            self.same(v,prior)
        for bad in ([-2],[len(raw)-29]):
            with self.assertRaises(IndexError):
                rt.expand(raw,bad)
        with self.assertRaises(ValueError):
            rt.expand(raw[:,1:],[0])

    def test_spline_design(self):
        rng=np.random.default_rng(31)
        for n in (1,769,1025,16384,16385):
            z=rng.normal(size=(n,6))[:,::2]
            basis=tm._standardize(z)
            z[0]=[-0.,0.,-.75]
            x,y=tm._spline_design(basis,z),rt.spline(basis,z)
            self.same(x,y)
            self.same(x.T@x,y.T@y)
            self.assertTrue(y.flags.c_contiguous)

    def test_head(self):
        rng=np.random.default_rng(902)
        idx=(0,2,9)
        basis=tm.models._Basis(np.array([.25,0,-.5]),np.array([.7,2.,.1]))
        for n in (0,2,95,96,1256):
            x=rng.normal(size=(n,20)).astype('f')[:,::2]
            x[:5,2]=-0.
            for columns in ([0],[0,3,1],list(range(34))[::-1],[3,8,13,6,8]):
                term=tm.models._Terms(np.array(columns),rng.normal(size=len(columns)))
                head=tm._Head(basis,term,idx)
                self.same(rt.BASE_PREDICT(head,x),rt.predict(head,x))

    def test_hooks(self):
        with self.assertRaises(ValueError),rt.enabled([17],'backward'):
            pass
        with clock.activate():
            with rt.enabled(list(rt.STEPS),'pairedseq') as settings:
                self.assertEqual(settings,(14,15))
                self.assertIs(four.b,b)
                self.assertIs(b.research.sequence.expand_sequence,rt.expand)
            self.assertIs(b.research.sequence.expand_sequence,rt.BASE_WINDOW)
            with rt.enabled(list(rt.STEPS),'backward') as settings:
                self.assertEqual(settings,(16,17))
                self.assertIs(tm._Head.predict,rt.predict)
            self.assertIs(tm._Head.predict,rt.BASE_PREDICT)
            for phase in ('ledger','score','terminal','context','intraday'):
                self.assertEqual(rt.active(list(rt.STEPS),phase),())


if __name__=='__main__':
    unittest.main()
