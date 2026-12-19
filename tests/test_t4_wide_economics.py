"""Synthetic controls for the normalized OOF execution ledger and statistical summaries."""
import unittest
from types import SimpleNamespace

import numpy as np

from tickmark import (t4_research_score as scoring,t4_wide_book as book,t4_wide_stats as stats,
                      t4_wide_report as report,t4_wide_bank as bank)


class WideEconomics(unittest.TestCase):
    def test_normalized_paths(self):
        rng=np.random.default_rng(75)
        path=rng.normal(size=(7,2,bank.WIDTH,2))
        path[:,:,:,1]=rng.random((7,2,bank.WIDTH))
        path[1,:,1,1]=-.1-1
        choice=np.array([[0,5,5,8,100,-1],[0,1,1,143,20,2],[0,0,0,0,0,0],
                         [0,44,44,10,323,99],[1,8,8,180,7,13],[9,12,17,57,-1,0],[5,12,0,1,8,5]],np.int16)
        rows,minutes,events,index=book.lookup(choice,path)
        self.assertEqual(len(events),sum(len(set(row[row>=0])) for row in choice))
        for i,j in np.ndindex(choice.shape):
            k=index[i,j]
            if choice[i,j]<0:
                self.assertEqual(k,-1)
                continue
            self.assertEqual((rows[k],minutes[k]),(i,choice[i,j]))
            np.testing.assert_array_equal(events[k],path[i,:,choice[i,j]])
        self.assertEqual(index[0,1],index[0,2])

    def test_resampling_matches_public_scorer(self):
        n=61
        rng=np.random.default_rng(705)
        d=rng.integers(0,n,size=500)
        d[d%5==0]=1
        difference=rng.normal(size=(len(d),4))
        counts,sums=stats.combine(d,difference,n)
        x=np.stack([np.vstack([counts,sums])])
        average,boot=stats.bootstrap(x,stats.blocks(n))
        oracle=scoring._blocks(range(n))
        for j in range(4):
            m=np.array([difference[d==i,j].mean() if i in d else np.nan for i in range(n)])
            self.assertAlmostEqual(average[0,j],np.nanmean(m))
            np.testing.assert_allclose(boot[0,j],scoring._sample_means(m,oracle),rtol=1.e-10,atol=1.e-12)
        self.assertNotAlmostEqual(difference[:,0].mean(),average[0,0])

    def test_paired_sign_and_common_orders(self):
        def action(k,cost,fill):
            z=np.ones(5,bool)
            return SimpleNamespace(key=k,admit=z,complete=z.copy(),direct=z.copy(),
                cost=np.full((5,2),cost),fill=np.full((5,2),fill),
                opp=np.full((5,2),(1.-fill)*100),start=np.arange(5))
        now=action('immediate',3.,.7)
        wait=action('wait_10m',1.5,.8)
        a=action(stats.ADAPT,1.,.9)
        a.direct[3]=False
        now.complete[0]=False
        wait.complete[-1]=False
        ref={'immediate':now,'wait_10m':wait}
        ledger=SimpleNamespace(has34=np.ones(5,bool),get=ref.__getitem__)
        _,i,d=stats.contrast(ledger,a,now,'policy')
        _,j,e=stats.contrast(ledger,a,wait,'policy')
        np.testing.assert_array_equal(i,[1,2,3])
        np.testing.assert_array_equal(i,j)
        np.testing.assert_allclose(d[0,:6],[2.,2.,.2,.2,20.,20.])
        np.testing.assert_allclose(e[:,0],.5)
        _,i,_=stats.contrast(ledger,a,now,'direct34')
        np.testing.assert_array_equal(i,[1,2])

    def test_sparse_decision_and_multiplicity(self):
        rng=np.random.default_rng(111)
        entries=[]
        for count in (199,200,350):
            row=dict(orders=count,days=60,base_saved_bp=3.,stress_saved_bp=2.5,
                base_fill_delta=0.,stress_fill_delta=0.)
            centers=np.array([3.,2.5,0.,0.])
            samples=rng.normal(centers[:,None],np.array([.1,.2,.001,.001])[:,None],(4,scoring.DRAWS))
            entries.append((row,centers,samples))
        result=report.simultaneous(entries)
        self.assertEqual(result['comparisons'],2)
        self.assertIsNone(entries[0][0]['point_gate'])
        self.assertGreater(result['critical'],1.96)
        self.assertTrue(entries[1][0]['adjusted_gate'])
        entries[1][0]['fill_stress_simultaneous_low']=-.006
        self.assertFalse(report.gate(entries[1][0],True))

    def test_summary_obeys_frozen_block(self):
        # Only the first six arms are used for this chronology test.
        f=SimpleNamespace(arms=(*book.BASE,'backward.b_mars'))
        bk=SimpleNamespace(name=lambda d:str(d).zfill(3),day0=0)
        control=book.Controls(f,bk)
        def apply(d,c_now,c_wait):
            h=np.zeros((1,2,bank.WIDTH,5),np.float32)
            h[:,:,:,1]=3
            data=np.ones((1,2,2,2,bank.WIDTH,2))
            data[:,:,:,:,0,0]=c_now
            data[:,:,:,:,10,0]=c_wait
            sched=np.broadcast_to(np.arange(bank.WIDTH),(1,2,bank.WIDTH))
            a=dict(row=[d],day=np.array([d]),asset=['test'],width=np.array([bank.WIDTH]),
                   history=h,paths=data,schedule=sched)
            acts=np.zeros((4,len(f.arms)),np.int16)
            code=np.zeros_like(acts)
            acts[:,-1]=7
            control.update(a,acts,code)
            return acts[0,4],acts[0,5]
        self.assertEqual(apply(30,8,-10),(0,0))
        self.assertEqual(apply(31,8,-10),(0,7))
        self.assertEqual(apply(52,-80,9),(10,7))


if __name__=='__main__':
    unittest.main()
