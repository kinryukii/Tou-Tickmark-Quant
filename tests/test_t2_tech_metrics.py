"""Known-answer ranking, calibration and paired scoring tests without accessing observations."""
import unittest
import numpy as np
from tickmark import t2_tech_metrics as metrics, t2_tech_compare as reporting, storage


class Scores(unittest.TestCase):
    def test_tied_and_undefined_rank(self):
        y=np.array([[.03,.02,.01],[0.,.02,.02],[.04,.06,.07]])
        p=np.array([[3,2,1],[0,1,1],[1,1,1]])
        o=metrics.daily_rank(y,p,np.ones_like(y,dtype=bool))
        np.testing.assert_allclose(o['ic'],[1.,1.,np.nan])
        np.testing.assert_allclose(o['spread'],[200.,200.,0.])

    def test_same_scoring_days_and_distinct_baskets(self):
        n=125
        width=27
        days=np.array([str(d) for d in np.busday_offset('2023-01-03',np.arange(n))])
        y=np.random.default_rng(530).normal(0,.01,(n,width))
        names=list(reporting.NAMES)*3
        symbols=['Q'+str(i) for i in range(width)]
        routes={'fund_'+k:dict(theme=names[j],anchor=symbols[j%9],symbol=k)
                for j,k in enumerate(symbols)}
        present=np.ones_like(y,dtype=bool)
        anchor=np.arange(width)<9
        p={k+'_score':y.copy() for k in metrics.alg.RANKS}
        p['rank_anchor_score'][:,~anchor]=np.nan
        p['rank_hier_score'][:5]=np.nan
        p['rs20']=-y
        for k in set(metrics.RETURN)|{'v1_32'}:
            for h in ('total','excess_xlk'):
                p[k+'_'+h]=np.zeros_like(y) if k=='zero' else (-y if k in metrics.BASELINES else y)
            p[k+'_win']=(y>0).astype(float)
        P=dict(days=days,anchor=anchor,present=present,symbols=symbols,routes=routes,
               y=dict(total=y,excess_xlk=y,win=(y>0).astype(float)),p=p,
               shared=[days[0],days[-1],n],result_root='synthetic',
               hist=dict(universe={s:{} for s in symbols},coverage={},market_age_counts={'0':n,'1':0,'-1':0},
                 folds=[dict(training={},selection=dict(heads={k:dict(slope=1.,model='hier')
                         for k in metrics.alg.HEADS})) for i in range(2)]))
        x=metrics.calculate(P)
        self.assertEqual(x['themes']['excess']['periods']['all']['rows'],9*n)
        self.assertEqual(x['funds']['ranking']['paired_days'],n-5)
        self.assertEqual(x['themes']['ranking']['paired_days'],n-5)
        self.assertAlmostEqual(x['funds']['ranking']['pairs']['v1_34_vs_rank_hier']['ic']['gain'],2.)
        self.assertEqual(x['funds']['excess']['periods']['all']['methods']['calibrated']['mse'],0)
        self.assertEqual(x['themes']['win']['calibrated']['brier'],0.)
        x.update(fit='synthetic',base='synthetic')
        self.assertIn('27 只基金',reporting.report(x))
        self.assertTrue(list(reporting.all_rows(x)))
        self.assertTrue(storage.encode(x))

    def test_nested_correction_excludes_latest_label(self):
        n=300
        valid=np.ones((n,3),bool)
        y=np.ones((n,3,2))*.01
        y[294:]=-.1
        P=dict(days=[str(j).zfill(4) for j in range(n)],y=y,valid=valid,eligible=valid)
        forecasts={k:np.full_like(y[:,:,0],.02) for k in metrics.alg.columns()}
        choice=metrics.forward.select(P,forecasts,n)
        self.assertEqual(choice['inner_dates'],294)
        self.assertAlmostEqual(choice['heads']['total']['slope'],.5)
        self.assertEqual(choice['heads']['total']['model'],'hier')


if __name__=='__main__':
    unittest.main()
