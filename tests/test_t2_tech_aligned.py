"""Synthetic controls only. Never open a real ETF archive or a test window."""
import unittest
from copy import deepcopy
import numpy as np
from threadpoolctl import threadpool_limits
from tickmark import (t2_tech_aligned as study,t2_tech_fit as fit,t2_tech_features as f,
                      t2_tech_inputs as src,t2_dcc as dcc,t2_tech_dcc as original,
                      t2_tech_linkage as link)


class Aligned(unittest.TestCase):
    def test_asof_view_separates_own_and_anchor(self):
        from unittest.mock import patch
        from pathlib import Path
        from tickmark import t2_tech_state as state, storage
        theme='mock_theme'
        spec={'binding':dict(cutoff=src.CUT,routing={theme:dict(theme=theme,symbol='AAA',anchor='AAA'),
                'fund_BBB':dict(theme=theme,symbol='BBB',anchor='AAA')})}
        run=storage.digest(dict(stage='fit',spec=spec))
        index=dict(spec=spec,shared_calendar=['2015-02-02','2015-02-02',1],
            units={key:dict(symbol=s) for key,s in [('etf_AAA','AAA'),('etf_BBB','BBB'),
                  ('group_mock_theme','AAA'),('group_fund_BBB','AAA')]})
        def rows(root,info,identity,key,views):
            yield dict(session='2015-02-02',decision_at='2015-02-02T21:05:00+00:00',
                       target_etf=info['units'][key]['symbol'],execution_start='2015-02-03T14:30:00+00:00',
                       end_at='2015-02-09T21:00:00+00:00',fold_start='2015-02-02T21:05:00+00:00')
        with patch.object(state.job,'scope',return_value=Path.cwd()),patch.object(state,'_rows',rows), \
             patch.object(fit,'verify'),patch.object(storage,'read',return_value=index):
            child,=state.iter_state(None,run,'fund_BBB')
            self.assertEqual([child[k]['target_etf'] for k in ('own','anchor','context')],['BBB','AAA','AAA'])
            parent,=state.iter_state(None,run,theme)
            self.assertEqual(parent['own'],parent['anchor'])
            with self.assertRaises(ValueError):
                next(state.iter_state(None,run,'fund_XXX'))
            with self.assertRaises(ValueError):
                next(state.iter_state(None,'partial',theme))
            index['units']['group_fund_BBB']['symbol']='BBB'
            with self.assertRaises(ValueError):
                next(state.iter_state(None,run,'fund_BBB'))

    def test_catalog(self):
        cohorts={k:[a] for k,a in src.groups.ANCHORS.items()}
        g=next(iter(cohorts))
        cohorts[g].append('ZZZZZ')
        mapping={**{k:k for k in cohorts},**{'fund_'+s:k for k,v in cohorts.items() for s in v}}
        route=src.routes(cohorts,mapping)
        self.assertEqual(route['fund_ZZZZZ']['anchor'],src.groups.ANCHORS[g])
        self.assertEqual(route['fund_ZZZZZ']['symbol'],'ZZZZZ')
        with self.assertRaises(ValueError):
            src.routes(cohorts,{**mapping,'fund_ZZZZZ':'other'})

    def test_cutoff(self):
        panel=study.synthetic(10,2)
        panel['sessions']=(*panel['sessions'][:-1],src.CUT)
        with self.assertRaises(ValueError):
            f.extract(panel)
        with self.assertRaises(ValueError):
            link.compare(panel,None,None)

    def test_future_and_break(self):
        with threadpool_limits(1):
            base=study.synthetic(396,3)
            base['returns'][85,1]=np.nan
            alt=deepcopy(base)
            for k in ('adjusted_close','adjusted_open','volume','raw_close'):
                alt[k][367:,1]*=1.4
            alt['returns'][367,1]+=.41
            a,b=[f.extract(z) for z in (base,alt)]
            for k in ('lag','enhanced','adapted'):
                np.testing.assert_equal(a[k][:368],b[k][:368])
            self.assertFalse(np.isfinite(a['enhanced'][86:146,1]).any())
            self.assertFalse(np.isfinite(a['adapted'][86:206,1]).any())
            self.assertTrue(np.isfinite(a['enhanced'][146,1]).all())
            y=f.outcomes(base)
            self.assertFalse(np.isfinite(y[-f.MATURITY:]).any())
            self.assertFalse(np.isfinite(y[80:86,1]).any())
            self.assertAlmostEqual(y[306,1],base['adjusted_close'][311,1]/base['adjusted_open'][307,1]-1)
            starts=fit.fold_grid(base)
            pred=[]
            for z,bank in ((base,a),(alt,b)):
                x=f.etf_views(bank,2)['enhanced34']
                target=fit.targets(z,f.outcomes(z),2)
                records,expect=fit.fit_view(x,target,starts,fit.MIN['etf'])
                result,_=fit.replay(x,target,starts,fit.MIN['etf'],records)
                np.testing.assert_allclose(result,expect,atol=1e-12)
                self.assertTrue(np.isfinite(result[367]).all())
                pred.append(result)
            np.testing.assert_equal(pred[0][:368],pred[1][:368])

    def test_maturity_and_unavailable_group(self):
        panel=study.synthetic(420,2)
        starts=fit.fold_grid(panel)
        x=np.ones((420,3))
        y=fit.targets(panel,f.outcomes(panel),1)
        rec,_=fit.fit_view(x,y,starts,fit.MIN['etf'])
        self.assertTrue(len(rec))
        self.assertTrue((rec[:,2]<rec[:,0]).all())
        self.assertTrue((rec[:,1]==rec[:,0]-f.MATURITY).all())
        rec[0,2]=rec[0,0]
        with self.assertRaises(ValueError):
            fit.replay(x,y,starts,fit.MIN['etf'],rec)
        x[:]=np.nan
        weights,pred=fit.fit_view(x,y,starts,fit.MIN['context'])
        self.assertEqual(len(weights),0)
        self.assertTrue(np.isnan(pred).all())

    def test_dynamic_market_slot_matches_original_xlk(self):
        panel=study.synthetic(170,10)
        panel['returns'][102,4]=np.nan
        a,b,c,d=[],[],[],[]
        dcc.evaluate(panel,original._fixture_signals(panel),cutoff=src.CUT,forecast_sink=a.append,
                     evaluation_sink=b.append,tech_comparison=True)
        link.compare(panel,c.append,d.append)
        self.assertEqual(len(c),len(a))
        self.assertEqual(len(d),len(b))
        self.assertTrue(d)
        for x,y in zip(a,c,strict=True):
            self.assertEqual(y['reference'],'XLK')
            for k in ('session','decision_at','symbols','stable_updates'):
                self.assertEqual(x[k],y[k])
            for method,v in x['packed_correlation'].items():
                np.testing.assert_equal(v,y[method])
        for x,y in zip(b,d,strict=True):
            self.assertEqual(x['session'],y['session'])
            for method,v in x['mean_pairwise_corr_mse'].items():
                self.assertAlmostEqual(v,y[method],places=12)
        panel['reference']='SPY'
        with self.assertRaises(ValueError):
            link.compare(panel,c.append,d.append)


if __name__=='__main__':
    unittest.main()
