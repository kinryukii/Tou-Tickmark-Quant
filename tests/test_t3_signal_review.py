"""All fixtures synthetic. Exercise accounting, masks, chronology and the registered entry."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.stats import spearmanr

from tools import t3_execution_probe as fixture
from tickmark import (t3_signal_study as lab,t3_signal_math as stats,t3_signal_daily as daily,
                      t3_long_metrics as mt,t3_long_bank as bank,t3_sector_plan as plan)


class SignalTests(unittest.TestCase):
    def test_ties_and_undefined(self):
        day=np.repeat([0,1,4],[4,1,3])
        x=np.array([3.,3,7,5,1,9,9,9])
        y=np.array([2.,5,5,4,4,7,6,5])
        v=stats.spearman(5,day,x,y)
        self.assertAlmostEqual(v[0],spearmanr(x[:4],y[:4]).statistic)
        self.assertTrue(np.isnan(v[1:]).all())

    def test_original_calendar_and_missing_winners(self):
        d,g,a,b,mask=fixture.review_fixture(145,8)
        g.own[::3]=np.nan_to_num(g.y[::3])
        ix=np.flatnonzero(mask&np.isfinite(a)&np.isfinite(b))
        actual=stats.payoffs(len(d.days),g.day[ix],g.asset[ix],g.own[ix],g.y[ix],np.c_[a[ix],b[ix],b[ix]])
        old,series,_=mt.selection(d,g,a,b,mask)
        np.testing.assert_allclose(series,actual['high'][:,0],equal_nan=True,atol=1.e-11)
        self.assertAlmostEqual(np.nanmean(actual['normal']),old['normal'])
        self.assertTrue(np.isnan(stats.payoffs(2,*[np.array([])]*4,np.empty((0,2)))['high']).all())

    def test_t5_return_and_no_backfill(self):
        d,g,a,b,_=fixture.review_fixture(12,4)
        y=np.ones(48)
        y[3]=np.nan
        a=g.rank.copy()
        b=-g.rank.copy()
        a[20]=7
        check=stats.payoffs(12,g.day,g.asset,g.own,y,np.c_[a,b])
        self.assertTrue(np.isnan(check['high'][0,0]))
        self.assertEqual(check['high'][5,0],-plan.ROUND_TRIP_BPS['high'])

    def test_seeded_rotation_and_missingness(self):
        t=np.repeat([1,3,8],[3,2,1])
        asset=np.array(list('cbabae'))
        x=np.array([[4.,1.],[0.,0.],[2.,1.],[5.,1.],[3.,1.],[7.,1.]])
        q=stats.donor(t,asset,47)
        for row in q:
            np.testing.assert_array_equal(t[row],t)
            self.assertTrue((row[:5]!=np.arange(5)).all())
            np.testing.assert_array_equal(np.sort(row),np.arange(6))
        seen=[]
        def predict(z,ix):
            seen.append(z)
            return z[:,0]
        result,err=stats.permute(t,asset,x,['feature','feature_present'],x[:,0],predict,47)
        self.assertEqual(err,0.)
        self.assertEqual(result[1,0,1],0.)
        self.assertNotEqual(result[1,1,1],0.)
        self.assertTrue(all(np.array_equal(z[:,0]!=0.,z[:,1]==1.) for z in seen))
        with self.assertRaisesRegex(ValueError,'mismatch'):
            stats.permute(t,asset,x,['feature','feature_present'],x[:,0]+1.,predict,47)
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            list(stats.features(['feature_present']))

    def test_same_block_draws_as_repository(self):
        z=np.random.default_rng(3).normal(size=(231,4))
        z[::7,1]=np.nan
        z[:,3]=np.nan
        q=mt.interval._block_confidence(z,list(range(4)),127)
        intervals=stats.intervals(z,127)
        for col in range(3):
            it=[s[col]['central_95pct_familywise_bps'] for s in q.values()]
            np.testing.assert_allclose(intervals[col],[min(i[0] for i in it),max(i[1] for i in it)],atol=1.e-12)
        self.assertEqual(intervals[3],[None,None])

    def test_support_and_time(self):
        d,g,_=fixture.sample(87,6)
        g.names={'base':('x','constant')}
        g.x={'base':np.c_[g.rank,np.zeros(len(g.rank))]}
        s=g.rank.astype(float)
        test=daily.Replay(d,g,s,mt.eligible(d,g),'base')
        for j in d.starts:
            test.update(g,j,lambda z,t:z[:,0])
        report=test.record(d,g,g.trade)
        self.assertEqual(report['fields'][1]['affected_days'],0)
        self.assertIsNone(report['fields'][1]['ic'])
        self.assertGreater(report['fields'][0]['affected_days'],0)
        d.days[-1]='2026-01-01'
        with self.assertRaisesRegex(ValueError,'Off-grid'):
            mt.eligible(d,g)

    def test_entry_and_unbound_source(self):
        sha='a'*64
        args=['verify','--part','daily-sector']
        for opt in ('cash-supplement','industry','early','continuous-report','history-report'):
            args.extend(['--'+opt,sha])
        with patch.object(lab,'inputs',return_value='ctx'),patch.object(lab,'design',return_value='job') as d,patch.object(lab,'execute') as e:
            lab.main(args)
            d.assert_called_once_with('ctx','daily-sector')
            e.assert_called_once_with('job',True)
        with self.assertRaisesRegex(ValueError,'Fit not'):
            lab.bind(SimpleNamespace(spec={'fit_identity':{}}),(sha,None,{'fit':sha}))
        with self.assertRaises(ValueError):
            lab.implementation('formal')


class ClockTests(unittest.TestCase):
    def test_reconstruct_original_corrections_only(self):
        from tickmark import t3_signal_clock as clock
        d,g,rng=fixture.sample(213,5)
        g.names={'minute':clock.replay.bars.NAMES,'last':clock.replay.bars.hm.FEATURES}
        g.x={k:rng.normal(size=(len(g.ids),3)) for k in g.names}
        g.ok={k:np.ones(len(g.ids),bool) for k in g.names}
        g.oof={k:rng.normal(0.,.02,len(g.ids)) for k in ('AB8','AB34')}
        s=180
        ix=bank.forward(g,s,len(d.days))
        frozen=clock.replay.residual(g,s,d.origin(s),ix,False)
        scores={k:np.full(len(g.ids),np.nan) for k in frozen['pred']}
        for k,r in frozen['pred'].items():
            scores[k][ix]=r
        e=SimpleNamespace(values=scores)
        work={k:daily.Replay(d,g,scores[k],g.trade,v) for k,(_,v) in clock.replay.CORRECTIONS.items()}
        g.y[g.day>=s]=.9
        self.assertEqual(clock.reproduce(g,d,s,e,work),3)
        self.assertTrue(all(np.isfinite(a.pred).all() for a in work.values()))
        scores['Cum34'][ix[0]]+=.01
        with self.assertRaisesRegex(ValueError,'not reproduced'):
            clock.reproduce(g,d,s,e,work)


class ProfileTests(unittest.TestCase):
    def test_all_score_comparisons_match_stored_pairing(self):
        from tickmark import t3_signal_models as models
        d,g,a,b,mask=fixture.review_fixture(123,7)
        g.trade=mask
        base=dict(AB34=b,alternative=a,rank=a,duplicate=b,empty=np.full(len(a),np.nan))
        units=dict.fromkeys(base,'excess_return')
        units['rank']='rank_score'
        native=mt.selection(d,g,a,b,mask)[0]
        existing={'selection':{'alternative-AB34':native}}
        results=models.rank(d,g,base,units,'AB34',existing,dict.fromkeys(base,'synthetic'))
        self.assertTrue(results['alternative']['reconciled'])
        self.assertEqual(results['duplicate']['changed'],0)
        self.assertIsNone(results['empty']['high'])
        self.assertEqual(results['rank']['high'],results['alternative']['high'])
        self.assertNotIn('mae',results['rank'])
        native['days']+=1
        with self.assertRaisesRegex(ValueError,'mismatch'):
            models.rank(d,g,base,units,'AB34',existing,dict.fromkeys(base,'synthetic'))

    def test_no_probability_ranking_by_loss_unit(self):
        from tickmark import t3_signal_models as models
        d,g,rng=fixture.sample(103,5)
        y=np.tile([.5,.2,.3],(len(g.ids),1))
        z=np.tile([.3,.4,.3],(len(g.ids),1))
        y[g.day%9==4]=np.nan
        x={name+'_'+suffix:v[:,j] for name,v in [('m',y),('prior',z)]
           for j,suffix in enumerate(models.scores.DIRECTIONS)}
        old=models.scores.probs(d,g,y,mt.eligible(d,g),z)
        out=models.direction(d,g,x,{'probabilities':{'m':old}})
        self.assertAlmostEqual(out['m']['brier_gain'],old['brier_gain'])
        old['brier_gain']+=.1
        with self.assertRaisesRegex(ValueError,'differ'):
            models.direction(d,g,x,{'probabilities':{'m':old}})


class HoldingTests(unittest.TestCase):
    def test_signed_books_missing_champions_and_additivity(self):
        from tickmark import t3_signal_holdings as h
        names=('A','B','C')
        days=['2025-01-%02d'%d for d in range(1,11)]
        rows={a:dict(picks=dict.fromkeys(h.ARMS,0),realized=dict.fromkeys(h.ARMS,0),gross={},shared=0) for a in names}
        panels={}
        for i,d in enumerate(days):
            vals=panels[d]=[]
            for j,a in enumerate(names):
                v=None if i==3 and j==2 else (j+1)/100
                r=dict(asset=a,benchmark='XLK',rank=j,sample_id=d+a,y=v,own_return=v,J=j,AB8=-j,control=int(j==1))
                r.update({k:j for k in ('industry',*h.funds.same.RANK,h.funds.same.LEARN)})
                vals.append(r)
        prior=dict(paired=9,days=10,missing=1,first=days[0],last=days[-1],names=30,
            delta={'AB34-'+b:dict(different=9,gross=value,normal=value,high=value) for b,value in [('AB8',200),('rs20',100)]})
        q=h.attribute(rows,panels,days,prior)
        self.assertEqual(rows['C']['picks']['J'],10)
        self.assertEqual(rows['C']['realized']['J'],9)
        self.assertAlmostEqual(rows['C']['gross']['AB8'],300.)
        self.assertAlmostEqual(rows['A']['gross']['AB8'],-100.)
        self.assertAlmostEqual(q['effects']['rs20']['cost_difference'],0.)
        with self.assertRaisesRegex(ValueError,'shared candidates'):
            h.attribute(rows,panels,days,dict(prior,paired=10))


class ContextTests(unittest.TestCase):
    def test_delayed_eligibility_and_interactions(self):
        from tickmark import t3_signal_lags as lag
        d,g,_=fixture.sample(100,4)
        x=np.zeros((len(g.ids),10))
        x[:,2]=.4
        x[:,6]=.2
        x[:,7]=.6
        x[:,8]=.12
        old=np.repeat([[.02,.33,.14]],len(x),axis=0)
        p=lag.adjust_theme(x,old,'fund20')
        np.testing.assert_allclose(p[:,6],.07)
        np.testing.assert_allclose(p[:,8],.042)
        np.testing.assert_allclose(x[:,8],.12)
        x[:,1]=g.day
        t=lag.dates(len(d.days),g.day,x[:,[1,2,7]])
        t[30]=np.nan
        r=lag.Work(d,g,'peer',x[:,2],x,t,[])
        for h,m in r.valid.items():
            self.assertFalse(m[r.day<h].any())
            self.assertFalse(m[(r.day==30)|(r.day==30+h)].any())
            self.assertTrue(m.any())
        with self.assertRaisesRegex(ValueError,'differs by asset'):
            lag.dates(2,np.array([0,0]),np.array([[.2],[.1]]))
        with self.assertRaisesRegex(ValueError,'Incorrect archived'):
            r.refresh(r.day[0],g,lambda z:z[:,2]+1.)


class EvidenceTests(unittest.TestCase):
    def test_unsupported_signs_and_meaning(self):
        from tickmark import t3_signal_archive as a
        from tickmark import t3_signal_guide as s
        years={'2022':[68,1.],'2023':[52,1.]}
        self.assertEqual(s.result(120,years,(.1,2),30),'区间全正')
        self.assertEqual(s.result(120,years,(-1,2),0),'未改变首选')
        self.assertEqual(s.result(120,years,(-1,2),30),'方向未定')
        self.assertEqual(s.result(119,years,(.1,2),30),'跨期样本不足')
        self.assertEqual(s.result(200,years,(-2,-1),30),'区间全负')
        for name in (*plan.ENHANCED,*plan.ADAPTED,*bank.PEER):
            self.assertTrue(s.field(name))
        self.assertEqual(a.convert('证券标识','004245222'),'004245222')
        self.assertEqual(a.convert('数值','-1.245e-2'),-.01245)
        self.assertIsNone(a.convert('数值',''))
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            a.find([dict(key=1),dict(key=1)],key=1)

    def test_no_read_beyond_requested_group(self):
        from tickmark import t3_signal_tables as t
        self.assertEqual(t.stamp(30),'10:00')
        self.assertEqual(t.stamp(360),'15:30')
        with self.assertRaisesRegex(ValueError,'Unexpected report year'):
            t.annual({'annual':[]},'x','synthetic','test','value',{'2026':[1,0]})
        with self.assertRaisesRegex(ValueError,'Prediction mismatch'):
            t.factors({},'XLK','日频','AB34',dict(gap=1.e-6))


class AlternateTests(unittest.TestCase):
    def test_every_reference_uses_identical_dates(self):
        from tickmark import t3_signal_references as refs
        d,g,_=fixture.sample(130,4)
        names=refs.CANDIDATES+refs.REFS
        v={k:g.rank.astype(float)*(-1 if i%2 else 1) for i,k in enumerate(names)}
        v['rs20'][g.day%7==0]=np.nan
        s=refs.check(d,g,v,{(g.name,'mixed1_own')})
        self.assertEqual(len(s['contrasts']),25)
        self.assertEqual({v['days'] for v in s['contrasts']},{s['days']})
        self.assertEqual(sum(v['selected'] for v in s['contrasts']),5)
        self.assertLess(s['slots'],s['possible'])
        with self.assertRaisesRegex(ValueError,'Missing common'):
            refs.check(d,g,{},set())


class SignalViewerTests(unittest.TestCase):
    def test_bundle_schema_consistency_and_escaped_payload(self):
        import json
        from tickmark import t3_signal_view as viewer
        meta={'evaluation':'0'*64,'reproduction':{'technology':0,'minute':0,'gap':0}}
        v={'XLK':{'groups':[{'label':'</script>\u2028试验','kind':'一级行业'}],
                  'common':[],'attempts':[dict(first=1,score=0.14),dict(first=None,score=-12.2)]}}
        data=viewer.pack(v,meta)
        self.assertNotIn('</script>',data)
        self.assertEqual(json.loads(data)['groups']['XLK']['groups'][0][0],'</script>\u2028试验')
        raw=viewer.render(v,meta).decode('utf-8')
        self.assertEqual(raw.count('</script>'),2)
        self.assertNotIn('script src=',raw)
        self.assertIn("default-src 'none'",raw)
        v['XLK']['attempts'].append({'first':2})
        with self.assertRaisesRegex(ValueError,'Mismatched fields'):
            viewer.pack(v,meta)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            viewer.small(float('nan'))

    def test_supplement_only_exports_new_observations(self):
        import csv
        from tickmark import t3_signal_report as report
        g={'XLK':{'factors':[dict(kind='日频'),dict(kind='盘中',field='excess_path')],
                 'annual':[dict(arm='AB34',kind='特征'),dict(arm='Cum34',kind='特征'),
                           dict(arm='arm',kind='共同参照')],'robust':[dict(arm='a',ref='AB34')]}}
        extra=report.extra_tables(g)
        self.assertEqual({k:n for k,(_,n) in extra.items()},{'minute_factors.csv':0,'minute_summary.csv':1,
                         'common_controls.csv':1,'followup_years.csv':2})
        r=next(csv.DictReader(extra['minute_summary.csv'][0].decode('utf-8-sig').splitlines()))
        self.assertEqual(r['字段'],'excess_path')
