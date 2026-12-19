from types import SimpleNamespace
import unittest
import warnings

import numpy as np

from tickmark import (t3_theme_recovery as wave, t3_theme_checks as check,
                      t3_long_targets as target, t3_sector_plan as plan)


class RecoverLeaf(unittest.TestCase):
    @staticmethod
    def fixture():
        day=np.arange(453)//3
        rng=np.random.default_rng(71)
        x=rng.standard_normal((len(day),34))
        x[:,30:]=1.
        finite=np.ones(len(day),bool)
        peer=finite.copy()
        peer[-2]=False
        release=np.where(day<149,'2014-08-01','2014-09-01').astype(object)
        return SimpleNamespace(kind='leaf',name='test',day=day,
             ok=dict(enhanced=finite,peer=peer),x=dict(enhanced=x),names=dict(enhanced=plan.ENHANCED),
             ids=np.array([str(i) for i in range(len(x))]),source=np.arange(len(x)),
             asset=np.tile(['a','b','c'],151),fit=finite,shadow=~finite,
             own=np.tile([-.03,0.,.03],151),y=rng.normal(0,.018,len(x)),own_mature=release,mature=release)

    def replay(self,g,day=150):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return wave.Replay.fit(g,day,'2014-09-01',np.arange(450,453),False)

    def test_cutoff_peer_and_both_estimators(self):
        g=self.fixture()
        r=self.replay(g)
        self.assertEqual(r['fits'],2)
        self.assertEqual(r['stats']['relative']['rows'],447)
        for v in r['pred'].values():
            self.assertEqual(np.isfinite(v).tolist(),[True,False,True])
        for k,pair in r['model'].items():
            self.assertEqual(check.same_terminal(pair,pair),0)
            self.assertEqual(len(pair[0].mean_),34)
        keys=wave.num.FIELDS['logistic']
        self.assertTrue(np.allclose(sum(r['pred'][k][[0,2]] for k in keys),1.))
        g.y[447:]=1.e5
        g.own[447:]=-1.e5
        g.x['enhanced'][447:450]=2.e5
        for k,v in self.replay(g)['pred'].items():
            self.assertEqual(check.equality(v,r['pred'][k]),0)

    def test_missing_class_and_missing_train_dates(self):
        g=self.fixture()
        g.own[:]=.03
        v=self.replay(g)
        self.assertEqual(set(v['model']),{'mlp'})
        for field in wave.num.FIELDS['logistic']:
            self.assertEqual(v['status'][field].tolist(),[3,1,3])
        self.assertEqual(self.replay(g,80)['fits'],0)

    def test_changed_parameters_and_support_rejected(self):
        a=np.array([0.,np.nan])
        for b in (np.array([1.,np.nan]),np.array([0.,0.]),np.array([0.,np.inf]),a[:1]):
            self.assertRaises(ValueError,check.equality,a,b)
        self.assertRaises(ValueError,check.same_terminal,None,(None,None))

    def test_cli_and_predecessor(self):
        from tickmark import t3_long as cli, t3_long_tables as tbl
        self.assertIn('optimizer-themes',cli.parts('train','all'))
        self.assertIn('recovery-themes',cli.parts('evaluate','all'))
        self.assertNotIn('optimizer-themes',cli.continuous.PARTS)
        self.assertEqual(cli.SCORES,tbl.BRANCHES)
        self.assertRaises(ValueError,check.design,None,None,None,'sector')

    def test_detailed_coverage_is_lossless(self):
        from tickmark import t3_long_tables as t
        a='missing point-in-time price'
        data={f'{a}: SEC{j}/2015-01-05':2 for j in range(4000)}
        data['available']=3
        counts,records=t.reason_counts('group',{'rows':8003,'main_missing_reasons':data})
        self.assertEqual(counts,{a:8000,'available':3})
        self.assertEqual({r[-1]:r[-2] for r in records},data)
        self.assertIn(['group',a,'SEC5','2015-01-05',2,a+': SEC5/2015-01-05'],records)
        self.assertRaises(ValueError,t.reason_counts,'group',{'rows':2,'main_missing_reasons':data})

    def test_missing_features_not_scored(self):
        g=self.fixture()
        g.ok['enhanced']=g.ok['enhanced'].copy()
        g.ok['enhanced'][-3:]=False
        r=self.replay(g)
        self.assertTrue(all(np.isnan(v).all() for v in r['pred'].values()))
        p=target.prepare(wave.wide.enriched(g),150,'2014-09-01',np.arange(450,453))
        self.assertEqual(len(p.test),0)
