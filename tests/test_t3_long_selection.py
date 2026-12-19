"""Contract tests for the common pre-outcome selection comparison."""
import unittest
from types import SimpleNamespace
import numpy as np

from tickmark import t3_long_same as same


def panel():
    d=SimpleNamespace(days=['2018-05-%02d'%i for i in range(1,14)],starts=[0])
    n=len(d.days)*3
    valid=np.ones(n,bool)
    g=SimpleNamespace(name='XLK',kind='sector',target='XLK',x={},own=np.tile([.09,.02,-.01],13),
           trade=valid,fit=valid.copy(),shadow=~valid,y=np.tile([.08,.01,-.02],13),
           asset=np.tile(['Z','A','K'],13),day=np.arange(n)//3,rank=np.arange(n)+1,
           ids=np.arange(n).astype(str))
    values={k:np.tile([3.,2.,1.],13) for k in same.ARMS}
    values['AB8']=np.tile([1.,2.,3.],13)
    values['rs20']=np.tile([1.,3.,2.],13)
    return d,g,values


class SamePool(unittest.TestCase):
    def test_common_intersection_precedes_labels(self):
        d,g,v=panel()
        g.own[0]=g.y[0]=np.nan
        v['mlp'][3]=np.nan
        g.shadow[-1]=True
        x=same.compare(d,g,v)
        self.assertEqual(x['days'],13)
        self.assertEqual(x['paired'],12)
        self.assertEqual(x['names'],37)
        self.assertEqual(len(x['delta']),15)
        for r in x['delta'].values():
            self.assertEqual(r['days'],12)
        self.assertLess(x['delta']['AB8-rs20']['high'],0.)
        self.assertGreater(x['delta']['pairwise-AB8']['high'],0.)
        self.assertNotIn('mae_bp',x['ranks']['pairwise'])

    def test_zero_support_and_short_only_group(self):
        d,g,v=panel()
        v['AB34'][:]=np.nan
        r=same.compare(d,g,v)
        self.assertEqual(r['days'],0)
        self.assertIsNone(r['delta']['extra-rs20']['high'])
        g.name='XLP'
        with self.assertRaises(ValueError):
            same.compare(d,g,v)

    def test_nonfinite_one_arm_has_no_choice(self):
        d,g,v=panel()
        v['pairwise'][:2]=np.nan
        x=same.compare(d,g,v)
        self.assertEqual(x['paired'],12)
        self.assertEqual(x['days'],12)
        self.assertEqual(x['names'],36)
        del v['mlp']
        with self.assertRaises(ValueError):
            same.compare(d,g,v)


class ScalerAndDisplay(unittest.TestCase):
    def test_constant_scale_safeguard(self):
        from tickmark import t3_long_numerics as num
        sc=SimpleNamespace(mean_=np.zeros(34),scale_=np.ones(34),var_=np.zeros(34))
        sc.var_[4]=-1e-35
        self.assertEqual(num.check_scale(sc),(1,-1e-35))
        sc.scale_[4]=1e-3
        with self.assertRaises(ValueError):
            num.check_scale(sc)
        sc.scale_[4]=np.nan
        with self.assertRaises(ValueError):
            num.check_scale(sc)

    def test_report_uses_each_cli_evaluation(self):
        from tickmark import t3_long as replay,t3_long_tables as tables
        self.assertEqual(set(tables.BRANCHES),set(replay.SCORES))
        d,g,v=panel()
        group=same.compare(d,g,v)
        output=tables.build('same-sector',{'XLK':group})
        self.assertEqual(output['same-sector_matched.csv'][1],15)
        self.assertEqual(output['same-sector_periods.csv'][1],90)


class IterationCheck(unittest.TestCase):
    def test_frozen_cap_trigger(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        from tickmark import t3_long_iterations as it
        rng=np.random.default_rng(305)
        n=90
        x=rng.normal(size=(n,len(it.plan.ENHANCED)))
        sc=StandardScaler().fit(x)
        w=sc.mean_.copy()
        y=np.column_stack([np.eye(3)[np.arange(n)%3],np.zeros((n,2)),rng.normal(size=n)*.01])
        d=SimpleNamespace(x=x,y=y,rel=np.arange(n)>8,own=np.arange(n)<75,day=np.arange(n)//3)
        for label,kind in [('mlp',MLPRegressor),('logistic',LogisticRegression)]:
            original=kind(**it.PARAMS[label])
            original.n_iter_=original.max_iter-1
            out,log=it.reestimate(label,sc,original,d)
            self.assertIsNone(out)
            self.assertFalse(log['trigger'])
            original.n_iter_=original.max_iter
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning)
                out,log=it.reestimate(label,sc,original,d)
            self.assertTrue(log['trigger'])
            self.assertEqual(log['cap'],10*original.max_iter)
            self.assertEqual(out.get_params(),dict(original.get_params(),max_iter=log['cap']))
            self.assertFalse(hasattr(original,'n_features_in_'))
            self.assertTrue(np.array_equal(w,sc.mean_))
            original.max_iter+=1
            with self.assertRaises(ValueError):
                it.reestimate(label,sc,original,d)
        self.assertFalse(it.More.include(it.plan.SHORT))
        self.assertEqual(set(it.UNITS),set().union(*it.num.FIELDS.values()))

    def test_change_requires_matching_eligibility(self):
        from tickmark import t3_long_iteration_metrics as audit
        before=np.array([0.,1.,np.nan,4.])
        patch=np.array([3.,np.nan,np.nan,5.])
        change=np.array([True,False,True,True])
        v=audit.combine(before,patch,change)
        np.testing.assert_equal(v,[3.,1.,np.nan,5.])
        for i in (0,1,2):
            wrong=patch.copy()
            wrong[i]=1. if np.isnan(wrong[i]) else np.nan
            with self.assertRaises(ValueError):
                audit.combine(before,wrong,change)

    def test_same_prediction_has_zero_effect(self):
        from tickmark import t3_long_iteration_metrics as audit,t3_long_tables as tables
        from tickmark import t3_long_explanation as notes
        d,g,v=panel()
        x=dict(mlp=v['mlp'],**{k:np.full(len(g.ids),1./3) for k in audit.num.FIELDS['logistic']})
        log={n:dict(original=5,triggered=1,at_limit=0,limit=400,max_steps=61,
                    terminal_retry=False,terminal_capped=None,updated_rows=2) for n in audit.num.FIELDS}
        r,path=audit.measure(d,g,log,x,x)
        self.assertEqual(r['error']['gain'],0.)
        self.assertEqual(r['top']['different'],0)
        self.assertTrue(np.allclose(path,0.))
        self.assertAlmostEqual(r['direction']['brier_gain'],0.)
        groups={name:r for name in audit.plan.PRIMARY}
        out=tables.build('iterations-sector',groups)
        self.assertEqual(out['iterations-sector_limits.csv'][1],12)
        self.assertEqual(out['iterations-sector_effects.csv'][1],6)
        self.assertIn('Brier',notes.render('iterations-sector',groups))


class TrainingDuration(unittest.TestCase):
    def test_annual_support_does_not_count_rolling_reuse(self):
        from tickmark import t3_long_duration as coverage
        days=['2018-12-31','2019-01-02','2019-01-03','2019-01-04']
        dates=np.array([0,0,1,2,2])
        release=np.array(['2019-01-09']*2+['2019-01-10']+['2019-01-11']*2)
        assets=np.array(['a','b','a','a','c'])
        r=dict(rows=5,dates=3,multi=2,qualified=False,latest='2019-01-11')
        args=('XLK','long-main',r,days,assets,dates,release)
        result=list(coverage.reconcile(*args))
        self.assertEqual([k[6] for k in result],[2,3])
        self.assertEqual([k[5] for k in result],[2,2])
        self.assertEqual((r['first'],r['last'],r['assets']),(days[0],days[2],3))
        with self.assertRaises(ValueError):
            list(coverage.reconcile(*args))
        r.pop('first')
        release[-1]='2026-01-01'
        r['latest']=str(release[-1])
        with self.assertRaises(ValueError):
            list(coverage.reconcile(*args))

    def test_no_ready_samples_have_no_dates(self):
        from tickmark import t3_long_duration as coverage
        r=dict(rows=0,dates=0,multi=0,qualified=False,latest=None)
        out=list(coverage.reconcile('fund_TEST','peer',r,['2019-01-03'],np.array([],str),
                        np.array([],int),np.array([],str)))
        self.assertEqual(out,[])
        self.assertIsNone(r['first'])
        self.assertEqual(r['assets'],0)


class FinalMinuteBatch(unittest.TestCase):
    def test_disjoint_dates_keep_original_request_scope(self):
        from tools import t3_fund_interval_delivery as batch
        logical=batch.dec.design('IGV')
        a,b=batch.windows(logical)
        self.assertEqual(a['params']['startDate'],logical['params']['startDate'])
        self.assertEqual(b['params']['endDate'],logical['params']['endDate'])
        self.assertLess(a['params']['endDate'],b['params']['startDate'])
        self.assertEqual(a['endpoint'],b['endpoint'])
        with self.assertRaises(ValueError):
            batch.windows(batch.dec.design('SKYY'))
        row=dict(date='2025-12-12T15:31:00+00:00',open=11,low=10,high=12,close=11,volume=8)
        self.assertEqual(len(batch.page([row],a)),1)
        with self.assertRaises(ValueError):
            batch.page([row],b)

    def test_stop_after_a_provider_limit(self):
        from tools import t3_fund_interval_delivery as batch
        from unittest.mock import patch
        reason=RuntimeError('Provider did not supply minute bars: provider_rate_limit')
        logical=batch.dec.design('IGV')
        with patch.object(batch.dec,'fetch',side_effect=reason) as fetch:
            events,pages=batch.collect(None,logical)
        self.assertEqual(fetch.call_count,1)
        self.assertEqual(events[0]['status'],'provider_rate_limit')
        self.assertEqual(pages,[])
        row=dict(date='2025-12-12T15:31:00+00:00',open=11,low=10,high=12,close=11,volume=8)
        with patch.object(batch.dec,'fetch',side_effect=[('8'*64,[row]),reason]) as fetch:
            events,pages=batch.collect(None,logical)
        self.assertEqual([v['status'] for v in events],['ok','provider_rate_limit'])
        self.assertEqual(len(pages),1)
        with patch.object(batch.dec,'fetch',side_effect=RuntimeError('No access')):
            with self.assertRaises(RuntimeError):
                batch.collect(None,logical)


class EqualOutcomeDays(unittest.TestCase):
    def test_take_differences_after_the_date_intersection(self):
        from tickmark import t3_long_three as three,t3_long_tables as tables
        dates=['2019-11-21','2019-11-22','2019-11-25']
        def source(ref,values,cost,mae,prior):
            rows=[dict(day=d,eligible=3,candidate='K',reference=ref,paired=v is not None,
                    gross=v,normal=v,high=v) for d,v in zip(dates,values)]
            return dict(top=dict(slots=3,days=sum(v is not None for v in values),gross=cost,normal=cost,high=cost),
                        error=dict(candidate_mae=mae,reference_mae=prior,rows=5,days=3,first=dates[0],
                                   last=dates[-1],common=9),picks=rows)
        a=source('A',[3.,9.,None],6.,3.,1.)
        b=source('B',[1.,None,101.],51.,3.,2.)
        c=source('A',[2.,None,None],2.,2.,1.)
        records={'H34-H8':a,'H34-H32':b,'H32-H8':c}
        r=three.compare(dates,records)
        self.assertEqual((r['days'],r['slots'],r['missing']),(1,3,2))
        self.assertEqual(r['results']['H32-H8']['high'],2.)
        self.assertEqual(r['results']['H34-H8']['high'],3.)
        self.assertEqual(tables.table(three.HEADER,three.rows({'XLK':r}))[1],3)
        b['picks'][1]['candidate']='X'
        with self.assertRaises(ValueError):
            three.compare(dates,records)

    def test_empty_group_is_not_a_zero_result(self):
        from tickmark import t3_long_three as three
        empty=dict(top=dict(slots=0,days=0,gross=None,normal=None,high=None),
                   error=dict(rows=0,days=0,first=None,last=None,common=0,
                              candidate_mae=None,reference_mae=None),picks=[])
        r=three.compare(['2025-12-01'],dict.fromkeys(three.PAIRS,empty))
        self.assertEqual(r['days'],0)
        self.assertIsNone(r['results']['H34-H32']['high'])


class SupplementCoverage(unittest.TestCase):
    def test_zero_projection_is_distinct_from_no_archive(self):
        from tickmark import t3_long_duration as coverage,t3_long_explanation as notes
        r=dict(asset='A',day='2025-12-11',slot=30,entry=1.)
        q=dict(r,slot=60,entry=None)
        values=coverage.dated_counts([r,q],['A','B'])
        self.assertEqual(values['A'],dict(openings=1,slots=2,entries=1))
        self.assertEqual(values['B'],dict(openings=0,slots=0,entries=0))
        with self.assertRaises(ValueError):
            coverage.dated_counts([r,r],['A'])
        with self.assertRaises(ValueError):
            coverage.dated_counts([r],['C'])
        data={s:dict(v,rows=12,first='2025-12-01',last='2025-12-24') for s,v in values.items()}
        self.assertIn('IGV',notes.december(dict(data,IGV=None)))


class IdenticalPeerChoices(unittest.TestCase):
    def test_fund_and_peer_increment_adds_after_costs_and_exclusion(self):
        from tickmark import t3_long_steps as steps,t3_long_tables as tables,t3_long_explanation as notes
        d,g,v=panel()
        g.name='ai_and_robotics'
        g.x['peer']=np.ones((len(g.ids),14))
        g.kind='leaf'
        g.asset=g.asset.astype(object)
        g.asset[::3]=steps.EXCLUDE
        x=dict(local=v['AB8'],fund=v['rs20'],peer=v['mlp'])
        g.y[0]=g.own[0]=np.nan
        s,p=steps.compare(d,g,x)
        self.assertEqual(s['days'],13)
        self.assertEqual(s['paired'],12)
        self.assertEqual(s['removed']['paired'],13)
        self.assertEqual(s['exposures'],13)
        for key in ('gross','normal','high'):
            delta=s['delta']
            self.assertAlmostEqual(delta['fund-local'][key]+delta['peer-fund'][key],delta['peer-local'][key])
        for stats in s['delta'].values():
            stats.update(family_size=9,lower={'5':None,'20':None,'40':None})
        self.assertEqual(tables.build('steps-themes',{g.name:s})['steps-themes_common.csv'][1],3)
        self.assertIn('NVDA',notes.render('steps-themes',{g.name:s}))
        x['fund'][1]=np.nan
        with self.assertRaises(ValueError):
            steps.compare(d,g,x)

    def test_without_eligible_peers(self):
        from tickmark import t3_long_steps as steps
        d,g,v=panel()
        s,p=steps.compare(d,g,{k:np.full(len(g.ids),np.nan) for k in steps.ARMS})
        self.assertEqual(s['paired'],0)
        self.assertIsNone(s['delta']['peer-local']['high'])
        self.assertIsNone(s['removed'])


class ConditionalFundAttribution(unittest.TestCase):
    def make(self):
        days=['2017-01-%02d'%j for j in range(1,15)]
        def rows(i,universe):
            return [dict(sample_id=d+'-'+tag,asset=tag,rank=j+1,benchmark='SEM',
              own_return=[.04,.02,-.02][j],y=[.03,.01,-.03][j],vol=.2,linked=(d,1,2,j),
              J=[1.,2.,3.][j] if universe else [3.,1.][j],AB8=[2.,3.,1.][j])
              for j,tag in enumerate('ABC' if universe else 'AB') for d in [days[i]]]
        return (days,*[{d:rows(i,flag) for i,d in enumerate(days)} for flag in (True,False)])

    def test_ordered_changes_same_horizon_and_slate(self):
        from tickmark import t3_long_fund_attribution as study
        days,u,v=self.make()
        out,checks=study.contrasts(days,study.shared(u,v))
        self.assertEqual(out['paired'],14)
        self.assertEqual((out['primary'],out['common']),(42,28))
        self.assertAlmostEqual(out['relative']['union']['high'],-400.)
        self.assertAlmostEqual(out['effects']['slate']['high'],400.)
        self.assertAlmostEqual(out['effects']['scores']['high'],200.)
        np.testing.assert_allclose(checks['total'],600.)
        u[days[4]][2].update(y=None,own_return=None)
        v[days[2]]=v[days[2]][:1]
        out,checks=study.contrasts(days,study.shared(u,v))
        self.assertEqual((out['days'],out['paired'],out['missing']),(13,12,1))
        self.assertTrue(np.isnan(checks['total'][4]))
        self.assertTrue(np.isnan(checks['total'][2]))

    def test_empty_and_discordant_inputs(self):
        from tickmark import t3_long_fund_attribution as study
        days,u,v=self.make()
        out,_=study.contrasts(days,study.shared(u,{}))
        self.assertEqual(out['paired'],0)
        self.assertIsNone(out['effects']['slate']['high'])
        v[days[0]][0]['linked']=('bad',1,2,3)
        with self.assertRaises(ValueError):
            study.shared(u,v)

    def test_nine_way_removal_replays_baseline(self):
        from tickmark import t3_long_fund_attribution as study
        d,g,v=panel()
        ref=same.compare(d,g,v)
        h=study.mt.groups(d,g,v['AB34'],v['rs20'],np.ones(len(g.ids),bool))
        for rows in h.values():
            for r in rows:
                r.update({k:float(x[r['idx']]) for k,x in v.items() if k not in ('AB34','rs20')})
        check=study.stress(d.days,h,g.target,ref)
        self.assertEqual(check['observed'],ref['paired'])
        bad=dict(ref,days=-1)
        with self.assertRaises(ValueError):
            study.stress(d.days,h,g.target,bad)
