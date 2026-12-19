"""Synthetic-only controls for V2 pooling, ranking, cutoffs, and prequential selection."""
from copy import deepcopy
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from tickmark import (t2_tech_panel as panel,t2_tech_shared as shared,
    t2_tech_vtwo as job,t2_tech_learners as alg,t2_tech_forward as forward)


class TechnologyTwo(unittest.TestCase):
    def test_dense_equivalence(self):
        rng=np.random.default_rng(54321)
        with threadpool_limits(1):
            groups=np.array([0,0,1,2,2,2])
            z=rng.normal(size=(240,4))
            ids=rng.integers(0,5,len(z))
            y=rng.normal(size=(len(z),3))
            w=rng.uniform(.1,2,len(z))
            S,T=shared.moments(z,y,ids,w,len(groups))
            lam=.27
            got=shared.solve(S,T,groups,lam,'hier')
            x=np.column_stack((np.ones(len(z)),z))
            d=x.shape[1]
            P=[0]+[lam*w.sum()]*(d-1)
            arrays=[x]
            for label,n,mult in [(groups[ids],3,shared.SHRINK[0]),(ids,len(groups),shared.SHRINK[1])]:
                for j in range(n):
                    subset=label==j
                    arrays.append(x*subset[:,None])
                    P.extend([lam*mult*max(w.sum()/n,w[subset].sum())]*d)
            design=np.column_stack(arrays)
            direct=np.linalg.solve((design.T*w)@design+np.diag(P),(design.T*w)@y).reshape(-1,d,3)
            np.testing.assert_allclose(got,direct[0]+direct[1+groups]+direct[4:],atol=1e-12)

    def test_same_day_theme_weights_and_missing_rank_label(self):
        w=shared.weights(np.array([0,0,0,1,1]),np.array([0,0,1,1,1]))
        np.testing.assert_allclose(w,[.625,.625,1.25,1.25,1.25])
        y=np.array([[.11,.1,.1,np.nan],[.12,np.nan,.16,.2],[.3,.1,.2,.7]])
        mask=np.ones_like(y,dtype=bool)
        mask[0,3]=False
        score,universe=panel.ranks(y,mask)
        np.testing.assert_allclose(score[0,:3],[1,-.5,-.5])
        self.assertTrue(universe[1].all())
        self.assertTrue(np.isnan(score[1]).all())
        self.assertFalse(np.isfinite(score[0,3]))

    def test_market_publication(self):
        d=['2011-02-08','2011-02-09','2011-02-10']
        clocks=[day+'T21:05' for day in d]
        state={s:{d[i]:(d[i]+('T21:05' if i==0 else 'T23:59'),(i,1)) for i in range(3)}
               for s in ('SPY','QQQ')}
        x,age=panel.align_markets(state,d,clocks)
        np.testing.assert_equal(age,[0,1,1])
        np.testing.assert_equal(x[:,0],[0,0,1])
        state['SPY'].pop(d[1])
        x,age=panel.align_markets(state,d,clocks)
        self.assertEqual(age[2],-1)
        self.assertTrue(np.isnan(x[2]).all())

    def test_cutoff_and_immature_validation(self):
        P=job.simulation(780,9)
        s=P['starts'][-3]
        t,j,_=alg.batches(P,s)['main']
        self.assertTrue((t+job.f.MATURITY<s).all())
        for name,(_,_,ready) in alg.batches(P,s).items():
            self.assertTrue(ready,name)
        rng=np.random.default_rng(33)
        pred={k:rng.normal(0,.02,P['valid'].shape) for k in alg.columns()}
        first=forward.select(P,pred,s)
        self.assertGreaterEqual(first['inner_dates'],forward.BURN)
        P['y'][s-job.f.MATURITY:]=1.e5
        for value in pred.values():
            value[s-job.f.MATURITY:]=100.
        self.assertEqual(first,forward.select(P,pred,s))
        self.assertLess(first['last_mature_date'],P['days'][s])
        bad=dict(sessions=('2025-12-31','2026-01-01'),decision_at=('2025-12-31','2026-01-01'))
        with self.assertRaises(ValueError):
            job.fit.fold_grid(bad)

    def test_future_does_not_change_model_and_prediction(self):
        P=job.simulation(740,9)
        s=P['starts'][-4]
        Q=deepcopy(P)
        Q['x']['core'][s+1:]*=100.
        Q['y'][s-job.f.MATURITY:]=999.
        def estimate(data):
            t,j,_=alg.batches(data,s)['main']
            models=shared.ridge_models(data['x']['core'][t,j],data['y'][t,j],t,j,data['theme'],alg.CORE_CASES)
            z=data['x']['core'][s]
            return shared.predict(models['hier'],z,np.arange(len(z)))
        np.testing.assert_equal(estimate(P),estimate(Q))

    def test_invalid_layout_or_constant_training(self):
        x=np.ones((400,6))
        model=shared.prepare(x,np.linspace(.03,2,len(x)))
        np.testing.assert_equal(shared.transform(model,x),np.zeros_like(x))
        with self.assertRaises(ValueError):
            shared.prepare(x,np.zeros(400))
        with self.assertRaises(ValueError):
            panel.binding(None,{},'short-id')


if __name__=='__main__':
    unittest.main()
