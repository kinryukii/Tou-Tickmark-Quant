"""Synthetic timing and parity tests. No external, historical or sealed-test reads."""
from datetime import datetime,timedelta,timezone
from types import SimpleNamespace
import unittest
import numpy as np

from tickmark import (t4_tech_project as p,t4_tech_clock as clock,t4_tech_time_rules as rules,
                      t4_wide_bank as bank,t4_tech_sources as sources,t4_tech_compare as compare,
                      t4_wide_run as run,t4_wide_stats as stats,t4_wide_classic as classic)


class OpeningClock(unittest.TestCase):
    def bars(self,n,change=False):
        v=np.tile([100.,102.,99.,101.,500.],(n,1))
        if change:
            v[28:,:4]*=1.5
            v[28:,4]*=3
        return v

    def plans(self,n,change=False,parity=False):
        op=datetime(2024,3,1,14,30,tzinfo=timezone.utc)
        times=[op.isoformat(),(op+timedelta(minutes=n)).isoformat()]
        def run0(x,past,prior):
            return p.pack.project('123456789','2024-03-01',times,x,past,prior,True,audit=parity)
        with p.temporary(p.pack.orders,'_plans',p.adjusted_plans(p.pack.orders._plans)):
            _,history=run0(self.bars(n),(),None)
            val,_=run0(self.bars(n,change),(history,),[.01,np.log1p(500)])
            return val

    def test_windows_and_scalar_ledger(self):
        for n,length in [(210,175),(390,355)]:
            with self.subTest(n=n):
                val=self.plans(n,parity=True)
                self.assertTrue(np.isnan(val['live'][:2,6:]).all())
                self.assertTrue(np.isfinite(val['live'][2]).all())
                self.assertEqual(val['anchor'][:3].tolist(),[-1,-1,0])
                self.assertEqual(val['paths'].shape,(2,2,2,length,2))
                self.assertEqual(p.padded(val)['live'].shape,(355,9))
                self.assertEqual(val['schedule'][0,-1],length-1)

    def test_clock_has_no_future_data(self):
        a=self.plans(390)
        b=self.plans(390,True)
        for key in ('live','anchor'):
            np.testing.assert_equal(a[key][0],b[key][0])
        np.testing.assert_equal(a['history'][:,:,0],b['history'][:,:,0])
        self.assertEqual(a['prices'][0],b['prices'][0])
        self.assertNotEqual(a['prices'][1],b['prices'][1])
        self.assertNotEqual(a['paths'][0,0,0,0,0],b['paths'][0,0,0,0,0])
        arr=self.bars(390)
        arr[28:,4]=np.nan
        self.assertEqual(sources.classify(arr),(28,0))
        arr[:]=np.nan
        arr[28,4]=100
        self.assertEqual(sources.classify(arr)[0],0)

    def test_first_tradable_and_delay(self):
        opened='2024-02-02T14:30:00+00:00'
        times=clock.clocks(opened,'2024-02-02T21:00:00+00:00')
        self.assertEqual(times['decision_from'][11:16],'14:59')
        self.assertEqual(times['earliest_execution'][11:16],'15:00')
        self.assertEqual(times['deadline'][11:16],'20:53')
        self.assertEqual(clock.clocks(opened,'2024-02-02T18:00:00+00:00')['deadline'][11:16],'17:53')
        op=datetime.fromisoformat(opened)
        end=op+timedelta(minutes=390)
        bars=self.bars(390)
        bars[:,4]=0
        for slot,volume in [(29,9000),(30,1000),(35,4000),(36,8000)]: bars[slot,4]=volume
        i,profile=p.pack.indexed('X',op,end,bars)
        plans=p.adjusted_plans(p.pack.orders._plans)('X','2024-02-02',op,end,i,(),p.w.SHARES,p.w.EXECUTION,p.w.END,
              first_minute=60,profile=profile,window_features=p.pack.local._Features)
        # 10:00 through 10:04 contains only slot 30. Stress 10:01 through 10:05 contains slot 35.
        self.assertAlmostEqual(p.pack.encode(plans[2],np.array([0]),False)[0,1],.01)
        self.assertAlmostEqual(p.pack.encode(plans[2],np.array([0]),True)[0,1],.02)
        self.assertEqual(plans[0].first_at+timedelta(minutes=1),op+timedelta(minutes=30))
        with self.assertRaises(ValueError):
            clock.width(389)

    def test_elapsed_and_width_rollback(self):
        a=self.plans(390)
        block={k:x[None] for k,x in a.items()}
        block.update(day=np.array([3]),width=np.array([355]))
        with rules.activate():
            x=bank.fixed(block,355,0)
            self.assertEqual(x[0,[0,-1],1].tolist(),[29,383])
            self.assertEqual(x[0,[0,-1],2].tolist(),[354,0])
            self.assertEqual(bank.paths(block,1).shape,(2,355,2))
            self.assertTrue(np.isfinite(x).all())
            z=rules.trim({k:v for k,v in block.items() if k!='paths'})
            self.assertEqual(bank.fixed(z,353,0)[0,0,1],31)
            self.assertEqual(run.CONTRACT['opening']['first_decision'],29)
            self.assertEqual(bank.WIDTH,355)
            self.assertEqual(classic.protocol('legacy')['overlap'],clock.POLICY['legacy'])
            with self.assertRaises(ValueError),rules.activate():
                pass
        self.assertEqual(bank.WIDTH,324)
        self.assertNotIn('opening',run.CONTRACT)

    def test_complete_model_wait_and_legacy(self):
        schedule=np.arange(5)[None,:]
        ends=np.array([4])
        y=np.array([[np.nan,np.nan,-1.,1.,0.]]).view(rules.AwaitFullWindow)
        with rules.activate():
            self.assertEqual(bank.choose(y,schedule,ends)[0][0],3)
            self.assertEqual(bank.choose(y,schedule,ends,waits=True)[0].tolist(),[3,3,3,4,4])
            self.assertEqual(bank.choose(y.view(np.ndarray),schedule,ends)[0][0],0)
            self.assertEqual(bank.choose(y.view(np.ndarray),schedule,ends)[1][0],2)
        out=SimpleNamespace(start=np.array([0,10,-1]),initial=np.zeros(3),extra={})
        rules.legacy_actions(lambda e,m,o:None)(None,None,out)
        self.assertEqual(out.start.tolist(),[31,41,-1])
        self.assertTrue(np.isnan(out.initial).all())

    def test_early_and_late_teachers(self):
        out=run.Output(None,np.arange(1),('r1_head',))
        out.start.fill(4)
        out.reason.fill(0)
        out.start[0,1]=0
        out.reason[0,1]=3
        out.extra['wait_head']=np.full((1,2,2,353),-1,np.int16)
        out.extra['wait_head'][0,0]=np.minimum(352,np.maximum(4,np.arange(353)+1))
        rules.restore(out,np.array([[1,0]]))
        u=out.extra['wait_head']
        self.assertEqual(u.shape,(1,2,2,355))
        self.assertTrue((u[0,0,:,:2]==6).all())
        self.assertTrue((u[0,1]==-1).all())
        self.assertTrue((u[0,0,0,:-1]>np.arange(354)).all())
        self.assertEqual(out.start[0,1,1,0],0)

    def test_index_and_duplicate_tags(self):
        ids=np.array([7,2,8])
        self.assertEqual(compare.verify_order_keys(ids,np.array([2,8])).tolist(),[1,2])
        with self.assertRaises(ValueError):
            compare.verify_order_keys(ids,np.array([2,2]))
        with self.assertRaises(ValueError):
            compare.verify_order_keys(ids,np.array([9]))
        tags=compare.MultiTag(np.array([0,2,1,2]))
        tags.add(np.array([1,2,3]),np.ones((3,4)),np.ones(3))
        tags.add(np.array([1]),np.full((1,4),5.),np.zeros(1))
        ix,v,d=tags.finish()
        self.assertEqual(ix.tolist(),[1,2])
        self.assertEqual(v[:,0].tolist(),[3.,1.])
        self.assertEqual(d.tolist(),[.5,1.])
        self.assertEqual(stats.ADAPT,'context.adaptive')


if __name__=='__main__':
    unittest.main()
