"""No historical files or outcomes are needed by these contract checks."""
from datetime import datetime,timezone
from types import SimpleNamespace
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from tickmark import (t3_long_bank as bank,t3_long_inputs as inputs,t3_long_baseline as controls,
    t3_long_targets as targets,t3_bounded_kernel as bounded,t3_joint_models as joint,
    t3_review_bars as bars,t3_review_join as link,t3_review_replay as review,
    t3_sector_plan as plan,t3_long_read as check,t3_long_runner as runner)
from tools import t3_fund_blocks as blocks,t3_fund_edges as edges


class HistoricalBoundary(unittest.TestCase):
    def test_cutoff_and_clock(self):
        good='2025-12-31T20:00:00+00:00'
        g=SimpleNamespace(own=np.ones(5),y=np.ones(5),fit=np.array([1,1,0,1,1],bool),day=np.array([0,1,2,3,4]),
             mature=np.array([good,bank.CUTOFF,good,'z',good]),own_mature=np.array([good]*5))
        np.testing.assert_array_equal(bank.training(g,4,bank.CUTOFF,np.ones(5,bool)),[0])
        np.testing.assert_array_equal(bank.training(g,4,bank.CUTOFF,np.ones(5,bool),own=True),[0,1,3])
        self.assertEqual(bank.training(g,4,good,np.ones(5,bool)).size,0)
        self.assertRaises(ValueError,controls.grid,{inputs.END:bank.CUTOFF})

    def test_anchors_and_slots(self):
        self.assertEqual(set(blocks.early_plan()['2013-08']),set(plan.ACTIVE)-{'XLC'})
        self.assertEqual(bars.SLOTS,tuple(range(30,390,30)))
        self.assertTrue(edges.eligible('2020-01','2020-01-30','2020-02-01'))
        self.assertFalse(edges.eligible('2025-12','2025-12-31',inputs.END))
        self.assertFalse(edges.eligible('2019-12','2019-11-15','2019-12-10'))
        self.assertRaises(ValueError,blocks.spec,None,'2026-01',['XLK'])
        self.assertRaises(ValueError,blocks.spec,None,'2025-12',['SPY'])
        self.assertFalse(set(plan.ACTIVE)&{'XLE','XLU','XLB','XLRE'})
        self.assertEqual([len(plan.BASE),len(plan.ENHANCED),len(plan.ADAPTED),len(plan.feature_names(plan.SHORT,'custom'))],[8,34,32,4])

    def test_physical_cutoff_before_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'synthetic.parquet'
            stamp=datetime(2025,12,31,15,tzinfo=timezone.utc)
            def write(ts,day):
                pq.write_table(pa.table(dict(ts=[stamp,ts],session=['2025-12-31',day],
                      open=[1,1],close=[1,1],volume=[1,1],asset=['FAKE','FAKE'])),p,row_group_size=1)
            write(stamp,'2025-12-31')
            self.assertEqual(bars.physical(p)[:2],('2025-12-31','2025-12-31'))
            write(datetime.fromisoformat(bank.CUTOFF),inputs.END)
            self.assertRaises(ValueError,bars.physical,p)
            write(stamp,inputs.END)
            self.assertRaises(ValueError,bars.physical,p)

    def test_cohort_visibility(self):
        base=dict(membership_id='m',valid_from='2020-01-02',valid_to='2020-01-03',rank=15,
                  benchmark='XLK',trade_eligible=True,published_at='2020-01-02T14:00:00+00:00')
        day='2020-01-03'
        op=datetime(2020,1,3,14,30,tzinfo=timezone.utc)
        late=dict(base,published_at='2020-01-03T15:20:00+00:00',benchmark='XLI')
        self.assertEqual(link.membership_intervals([base,late],day,'XLK',op,210),(1,1))
        self.assertEqual(link.membership_intervals([base,late],day,'XLI',op,210),(62,62))
        self.assertEqual(link.membership_intervals([dict(base,rank=170)],day,'XLK',op,210),(63,0))

    def test_no_duplicate_or_execution_minute_in_features(self):
        op=datetime(2015,1,5,14,30,tzinfo=timezone.utc)
        d=bars.Day(210)
        idx=np.arange(61)
        prices=np.ones(61)*10
        prices[30]=22
        vol=np.arange(1,62,dtype=float)
        vol[30]=5000
        d.add(idx,prices,prices,vol)
        first=next(d.values('A','2015-01-05','syncster',0,op))
        self.assertEqual(first[5:],(0.,30.,465.,30,0,2.2))
        d.add(np.array([30]),np.array([77.]),np.array([77.]),np.array([100.]))
        again=next(d.values('A','2015-01-05','syncster',0,op))
        self.assertEqual(first[:-1],again[:-1])
        self.assertIsNone(again[-1])
        d.add(np.array([29]),np.array([77.]),np.array([77.]),np.array([100.]))
        earlier=next(d.values('A','2015-01-05','syncster',0,op))
        self.assertEqual(earlier[6:10],(None,435.,29,1))

    def test_cumulative_not_single_bar(self):
        a,b='2015-01-05','2015-01-06'
        def r(d,s,p,v,c,e):
            return ('a',d,30,s,0,p,v,c,30,0,e)
        items=link.combine([r(a,1,.02,5,50,1.),r(b,0,.99,3,7,1.02),r(b,1,.03,10,75,None)],{b:a})
        row=items['a',b]
        self.assertEqual(row[:6],[.99,1.02,.03,.5,.03,1.])
        self.assertIsNone(link.combine([r(a,1,.02,5,50,1.),r(b,0,.99,3,7,1.02)],{b:a})['a',b][3])

    def test_origin_adjustment_and_missing(self):
        v=np.array([1.,np.nan])
        x=review.review_outcome(np.ones(2)*.2,np.ones(2)*.1,1.05*v,v)
        self.assertAlmostEqual(x[0],1.2/1.05-1.1)
        self.assertTrue(np.isnan(x[1]))
        self.assertRaises(ValueError,review.review_outcome,v,v,-v,v)

    def test_no_unpaired_output(self):
        g=SimpleNamespace(ids=np.array(['x']),asset=np.array(['a']),decision=np.array(['2017-08-01']),
            entry=np.array(['2017-08-02']),end=np.array(['2017-08-08']),shadow=np.array([False]),
            name='n',target='m')
        b=dict(pred={'r':np.array([2.])},status={'r':np.array([1],np.uint8)},units={'r':'test_value'})
        idx=np.array([0])
        self.assertRaises(ValueError,runner.table,g,idx,b,'x','2017-08-01')
        b['status']['r'][:]=0
        table=runner.table(g,idx,b,'x','2017-08-01')
        check.verify_keys(table,g,idx,'x','2017-08-01')
        g.end[0]='2017-08-09'
        self.assertRaises(ValueError,check.verify_keys,table,g,idx,'x','2017-08-01')

    def test_fold_only_selection_and_targets(self):
        x=np.array([[0.,1.],[10.,1.],[0.,100.],[5.,100.]])
        y=np.array([0.,3.,0.,4.])
        days=np.array([1,1,2,2])
        chosen,corr=bank.select(x,y,days,1)
        self.assertEqual(chosen.tolist(),[0])
        self.assertEqual(corr[1],0.)
        self.assertRaises(ValueError,bank.select,x,y,days,3)
        g=SimpleNamespace(own=np.array([.1,-.1]),y=np.array([.02,.01]))
        vals=targets.targets(g,np.arange(2),np.array([True,False]),np.array([False,True]))
        self.assertTrue(np.isnan(vals[0,5]) and np.isnan(vals[1,:5]).all())

    def test_kernel_cholesky_parity(self):
        gen=np.random.default_rng(47)
        n=569
        x=gen.normal(size=(n,34))
        a=(np.arange(n)%13).astype(str)
        dates=np.arange(n)//4
        y=np.column_stack([np.eye(3)[gen.integers(0,3,n)],gen.random((n,2)),gen.normal(size=n)])
        test=gen.normal(size=(18,34))
        with threadpool_limits(limits=1):
            for mixed in (False,True):
                if mixed:
                    y[::3,5]=np.nan
                    y[1::3,:5]=np.nan
                old=joint.fit_candidates('krr',x,y,a,dates)
                new=bounded.solve(x,y,a,dates)
                self.assertEqual(set(old),set(new))
                for alpha,model in old.items():
                    self.assertEqual(model.audit['masks'],new[alpha].audit['masks'])
                    b=joint.predict(new[alpha],test,a[:18])
                    for k,v in joint.predict(model,test,a[:18]).items():
                        np.testing.assert_allclose(b[k],v,atol=1e-11,rtol=0.)


    def test_offsets_exact_and_immutable(self):
        from tickmark import t3_long_offsets as offsets
        days=np.busday_offset('2024-08-01',np.arange(180)).astype(str)
        ends=np.busday_offset('2024-08-01',np.arange(180)+5).astype(str)
        clock=lambda k:k+'T21:05:00+00:00'
        d=SimpleNamespace(days=list(days),starts=list(range(0,len(days),20)),
            windows=lambda:[*range(0,len(days),20),len(days)],
            origin=lambda i:clock(days[i]) if i<len(days) else bank.CUTOFF)
        rng=np.random.default_rng(38)
        idx=np.repeat(np.arange(len(days)),3)
        group=np.array(['X','Y','X']*len(days))
        own=rng.normal(.003,.025,len(idx))+(group=='X')*.007
        v=rng.normal(.01,.004,len(idx))
        direct=rng.standard_normal(len(idx))
        direct[::8]=np.nan
        m=np.array([clock(ends[j]) for j in idx])
        rows=[dict(day=days[j],maturity=m[i],origin=d.origin(j-j%20),fold=j//20,
              sample=('',)*5+(group[i],),own=own[i],forecasts=(v[i],direct[i],0.))
              for i,j in enumerate(idx)]
        baseline,model,rounds,_,_=offsets.core._fit(rows,bank.CUTOFF)
        r=offsets.replay(d,v,own,direct,m,idx,group)
        self.assertEqual(len(rounds),5)
        self.assertEqual(model['recipe'],r[len(days)]['recipe'])
        for i,j in enumerate(idx):
            h=r[j-j%20]
            np.testing.assert_allclose(baseline[i,[1,2,5]],v[i]+np.array(
                [h['median'],h['mean'],h['groups'].get(group[i],h['default'])]),rtol=0,atol=1e-12)
        own[m>=d.origin(80)]=5.
        s=offsets.replay(d,v,own,direct,m,idx,group)
        for j in range(0,81,20):
            self.assertEqual(s[j],r[j])
        self.assertTrue(all(s[j]['recipe']==s[len(days)]['recipe'] for j in s if d.origin(j)>=offsets.LOCK))

    def test_primary_select_before_label(self):
        from tickmark import t3_long_metrics as mt,storage
        d=SimpleNamespace(days=['2014-08-%02d'%i for i in range(1,11)],starts=[0])
        n=30
        yes=np.ones(n,bool)
        g=SimpleNamespace(kind='sector',target='XLK',x={},own=np.tile([.1,.02,-.01],10),
                 trade=yes,fit=yes.copy(),shadow=~yes,y=np.tile([.09,.01,-.02],10),
                 asset=np.tile(['Z','A','K'],10),day=np.arange(n)//3,rank=np.arange(n)+1,
                 ids=np.arange(n).astype(str))
        g.y[0]=g.own[0]=np.nan
        g.fit[-1]=False
        g.shadow[-1]=True
        a,b=np.tile([.4,.3,.2],10),np.tile([0.,.3,.2],10)
        a[1]=.4
        a[2]=.6
        a[0]=1
        a[4]=.4
        a[-1]=1.
        m=mt.eligible(d,g)
        item,path,picks=mt.selection(d,g,a,b,m,attribute=True,rank=True,keep=True,parent=g.y)
        self.assertEqual(picks[0]['candidate'],'Z')
        self.assertTrue(np.isnan(path[0]))
        self.assertEqual(item['missing'],1)
        self.assertEqual(picks[1]['candidate'],'A')
        self.assertEqual(picks[-1]['candidate'],'Z')
        self.assertEqual(item['different'],8)
        self.assertEqual(item['days'],9)
        self.assertEqual(item['decomposition']['fund_minus_parent'],0.)
        storage.digest(dict(result=item,picks=picks))
        missing=np.full(n,np.nan)
        er,_=mt.errors(d,g,missing,b,g.y,m)
        self.assertIsNone(er['gain'])
        self.assertEqual(mt.selection(d,g,missing,b,m)[0]['days'],0)
        values=np.array([1.,1.,1.,5.])
        self.assertAlmostEqual(mt.average(mt.dates(np.array([0,0,0,1]),values,3)),3.)

    def test_control_error_axes_and_joint_interaction(self):
        from tickmark import t3_long_compare as compare,storage
        d=SimpleNamespace(days=['2017-02-%02d'%i for i in range(1,11)],starts=[0])
        n=30
        yes=np.ones(n,bool)
        g=SimpleNamespace(kind='sector',name='XLK',target='XLK',x={},own=np.tile([.1,.02,-.01],10),
                 trade=yes,fit=yes.copy(),shadow=~yes,y=np.tile([.09,.01,-.02],10),
                 asset=np.tile(['Z','A','K'],10),day=np.arange(n)//3,rank=np.arange(n)+1,
                 ids=np.arange(n).astype(str),reason=np.full(n,''))
        g.y[0]=g.own[0]=np.nan
        a,b=np.tile([.4,.3,.2],10),np.tile([0.,.3,.2],10)
        vals={key:b for pair in (*compare.FACTOR,*compare.MAIN,*compare.COMMON) for key in pair}
        vals.update(F=a,AB34=a,H34=a)
        item,paths=compare.compare(d,g,vals,'sector')
        self.assertEqual(item['factorial']['common']['paired'],9)
        self.assertEqual(item['contrasts']['H34-H32']['top']['missing'],1)
        self.assertTrue(np.isnan(paths['H34-H8/top'][0]))
        self.assertIn('AB34-nativeAB34/mae',paths)
        storage.digest(item)
        vals['H34']=np.full(n,np.nan)
        with self.assertRaises(ValueError):
            compare.compare(d,g,vals,'sector')

    def test_december_and_date_weights(self):
        from tickmark import t3_long_intraday_metrics as score
        from tools import t3_fund_december as dec
        sample=dict(date='2025-12-12T16:30:00Z',open=10.,high=11.,low=8.,close=9.,volume=5)
        self.assertEqual(len(dec.parse([sample],dec.design('SOXX'))),1)
        with self.assertRaises(ValueError):
            dec.parse([dict(sample,date='2026-01-01T00:00:00Z')],dec.design('SOXX'))
        with self.assertRaises(ValueError):
            dec.parse([sample,sample],dec.design('SOXX'))
        with self.assertRaises(ValueError):
            dec.design('XLK')
        values,item=score.combine([[.02,.03,np.nan],[np.nan,.05,np.nan]])
        self.assertEqual(item['days'],2)
        self.assertEqual(item['clock_days'],3)
        self.assertTrue(np.isnan(values[-1]))
        self.assertAlmostEqual(item['mean'],.03)

    def test_full_width_and_legacy_rff(self):
        from tickmark import t3_long_wide as wide
        rng=np.random.default_rng(820)
        x=rng.standard_normal((550,34))
        x[:,11]=0.
        y=rng.standard_normal(len(x))
        z=rng.standard_normal((21,34))
        with threadpool_limits(limits=1):
            _,v=wide.grid(x[:,:8],y,z[:,:8])
            ref=wide.rff.predict_grid(wide.rff.fit_grid(x[:,:8],y),z[:,:8])
            for k,p in v.items():
                np.testing.assert_allclose(p,ref[k],rtol=0.,atol=1e-10)
            m,v=wide.grid(x,y,z)
            self.assertEqual(m['standard'].n_features_in_,34)
            self.assertEqual(v['rff_ridge'].shape,(len(z),3))
            self.assertTrue(np.isfinite(v['ridge']).all())
            g=SimpleNamespace(kind='leaf',names={'enhanced':plan.ENHANCED},
                 ok={'enhanced':np.array([1,0,1,0],bool),'peer':np.array([0,1,1,1],bool)},
                 shadow=np.array([0,0,0,1],bool),source=np.array([0,0,3,-1]))
            h=wide.enriched(g)
            np.testing.assert_array_equal(h.ok['enhanced'],[0,0,1,0])
            self.assertTrue(g.ok['enhanced'][0])
            self.assertIs(h,wide.enriched(g))
            self.assertFalse(wide.Full('themes').include('XLP'))
            self.assertFalse(wide.Full('sector').include('XLP'))
            self.assertEqual(wide.Calibration.__mro__[2],wide.blend.Calibrate)

    def test_frozen_probability_and_quantile_metrics(self):
        from tickmark import t3_long_scores as scores
        d=SimpleNamespace(days=['2017-05-15','2017-05-16'])
        g=SimpleNamespace(day=np.array([0,0,1]),own=np.array([.2,-.01,.00005]))
        mask=np.ones(3,bool)
        perfect=np.eye(3)[[2,0,1]]
        prior=np.ones((3,3))/3.
        outcome=scores.probs(d,g,perfect,mask,prior)
        self.assertEqual(outcome['brier'],0.)
        self.assertAlmostEqual(outcome['brier_gain'],2./3.)
        self.assertAlmostEqual(outcome['classes']['flat']['observed'],.5)
        self.assertAlmostEqual(outcome['classes']['up']['observed'],.25)
        self.assertEqual(scores.quantile(d,g,g.own,g.own,mask,.1)['pinball'],0.)
        with self.assertRaises(ValueError):
            scores.probs(d,g,prior*3.,mask)
        perfect[0,1]=np.nan
        with self.assertRaises(ValueError):
            scores.probs(d,g,perfect,mask)
        a,b=scores.interval(d,g,np.array([-.2]*3),np.array([.5]*3),mask),scores.weights(g.day)
        self.assertEqual(a['covered'],1.)
        self.assertAlmostEqual(b.sum(),1.)

    def test_t2_lag_and_compact_aliases(self):
        from tickmark import t3_long_scales as scales,t3_long_rounds as rounds
        day=np.busday_offset('2022-01-03',np.arange(110)).astype(str)
        c={d:d+'T21:05:00+00:00' for d in day}
        v=np.random.default_rng(1).normal(size=(len(c),4))*.01
        names=('XLK','SOXX','IGV','XSD')
        old=list(scales.signals(c,v,names))
        v[87:]=v[87:]*100
        new=list(scales.signals(c,v,names))
        self.assertEqual(new[:88],old[:88])
        self.assertNotEqual(new[88],old[88])
        raw=dict(base_features=np.arange(8),enhanced_features=np.arange(34),
                 rank_predictions={'relative_20':3.})
        features=rounds.vectors(raw,dict(soxx=[1.]*8,extra=[1.]*12,corr=[.1,.4,.3],norm=None))
        self.assertEqual([len(features[k]) for k in ('base','soxx','compact','relative_only','dcc')],[8,16,34,28,34])
        self.assertEqual(features['rolling'][-1],0.)

    def test_downside_cutoff_and_unobserved(self):
        from tickmark import t3_long_downside as dd,storage
        storage.digest(dd.RULES)
        day=np.busday_offset('2024-01-02',np.arange(300)).astype(str)
        d=SimpleNamespace(days=day.tolist(),starts=list(range(0,300,20)),origin=lambda start:day[start]+'T21:05:00+00:00')
        ids=np.arange(300)
        data=np.random.default_rng(42).normal(size=300)*.03
        clock=np.char.add(day,'T21:05:00+00:00')
        maturity=np.roll(clock,-5)
        maturity[-5:]='z'
        data[-5:]=np.nan
        x=dd.prior.Panel(data,np.zeros((300,2)),np.full((300,3),.02),clock,maturity,day,np.array(['q']*300),ids)
        state=dd.material(x,clock[100],100,dd.prior.Recipe())
        self.assertEqual(state['rows'],95)
        self.assertLess(state['last'],clock[100])
        recipe,rounds=dd.optimize(d,x)
        self.assertEqual(len(rounds),5)
        x.own[x.maturity>=dd.LOCK]=.8
        self.assertEqual((recipe,rounds),dd.optimize(d,x))


class RegisteredLongStudy(unittest.TestCase):
    def test_command_stages_and_data_hashes(self):
        import argparse
        from tickmark import t3_long as replay
        parser=argparse.ArgumentParser()
        replay.register(parser.add_subparsers())
        key='a'*64
        opts=parser.parse_args(['t3-long','verify','--cash-supplement',key,'--industry',key,
                                 '--early',key,'--part','review-themes'])
        self.assertEqual(replay.parts(opts.action,opts.part),('review-themes',))
        with self.assertRaises(ValueError):
            replay.parts('train','compare-sector')
        for digest in ('a'*63,'b'*65,'../'+'a'*61,'g'*64):
            with self.assertRaises(ValueError):
                inputs.digest_key(digest)
        self.assertEqual(replay.parts('run','all'),replay.parts('verify','all'))

    def test_zero_increment_is_bound_to_attempt(self):
        import sqlite3
        from contextlib import closing
        import json
        from tickmark import t3_long as replay
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'research_trials.sqlite3'
            key='c'*64
            with closing(sqlite3.connect(db)) as conn,conn:
                conn.execute('CREATE TABLE attempts(id integer,design_id text,status text,result text)')
                for i,n in enumerate([0,1,0]):
                    conn.execute('INSERT INTO attempts VALUES(?,?,?,?)',(i,key,
                       'failed' if i==2 else 'completed',json.dumps(dict(new_fits=0,new_bytes=n))))
            def logs(ix):
                return 'registered '+key+' '+str(ix)+' exploratory_development\n'
            proof=replay.proof(Path(tmp),logs(0))
            self.assertEqual(proof['attempts'],[0])
            for invalid in ('',logs(1),logs(0).replace(key,'a'*64),logs(0)*2,logs(2),logs(3)):
                with self.assertRaises(ValueError):
                    replay.proof(Path(tmp),invalid)

    def test_report_counts_deduplicate_and_omit_missing(self):
        from tickmark import t3_long_report as report,t3_long_tables as tables,t3_long_explanation as notes
        pair=dict(groups=dict(x=dict(baseline=dict(final=2,fits=5),correction=dict(final=0,fits=0))))
        fits=report.census({'z':dict(summary=pair,references=[('intraday-themes','a'),('intraday-themes','b')])})
        self.assertEqual(len(fits),1)
        self.assertEqual(fits[0][-2:],[5,2])
        self.assertEqual(report.estimates(dict(regressors=3,folds=[dict(window='a',regressors=2),
            dict(window='terminal',regressors=1)])),(3,1))
        with self.assertRaises(ValueError):
            report.estimates(dict(regressors=2,folds=[dict(window='a',regressors=2)]))
        self.assertEqual(notes.positive([None,1.,0.,-.1]),'1 / 3')
        self.assertIsNone(notes.floor(dict(lower={'5':1.,'20':2.})))
        self.assertEqual(len(tables.brief({})),len(tables.BRIEF.split()))
        self.assertEqual(tables.cell('=2+2'),"'=2+2")
        with self.assertRaises(ValueError):
            tables.table('a b',[[42]])
        with self.assertRaises(ValueError):
            tables.cell(float('inf'))

    def test_signed_attribution_reconciles(self):
        from tickmark import t3_long_tables as tables
        values=dict(more_earned=20,less_earned=10,loss_avoided=60,more_lost=30)
        top=dict(days=10,gross=4,attribution=dict(all=dict(
                 gross_contributions={k:dict(sum_bps=v) for k,v in values.items()})))
        self.assertEqual(tables.components(top),[2,-1,6,-3])
        top['gross']=3.
        with self.assertRaises(ValueError):
            tables.components(top)

    def test_generation_refuses_stale_material(self):
        from tickmark import t3_long_report as report
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/'index.json').write_bytes(b'{}')
            report.check_files(path,{'index.json':b'{}'})
            with self.assertRaises(ValueError):
                report.check_files(path,{'index.json':b'[]'})
            with self.assertRaises(ValueError):
                report.check_files(path,{})

    def test_distinct_archive_batches_share_clock_only(self):
        from tickmark import t3_long_intraday_metrics as review
        from tools import t3_fund_partitions as parts
        parts.validate()
        self.assertEqual(sorted(parts.PARTS['first']+parts.PARTS['later']),parts.dec.RULES['symbols'])
        def batch(groups,identity='r'):
            common=dict(id=identity,calendar={'2025-12-01':390})
            return (identity,dict(protocol=dict(slots=review.bars.SLOTS,groups=groups)),{},
                         {'shared':(None,common),'themes':(None,dict(common))})
        names=[str(i) for i in range(9)]+['fund_'+str(i) for i in range(27)]
        self.assertEqual(len(review.routes(dict(a=batch(names[:20]),b=batch(names[20:])),'themes')),36)
        for invalid in (batch(names[19:]),batch(names[21:]),batch(names[20:],'other')):
            with self.assertRaises(ValueError):
                review.routes(dict(a=batch(names[:20]),b=invalid),'themes')
        bad=batch(names[20:])
        bad[-1]['themes'][1]['calendar']={}
        with self.assertRaises(ValueError):
            review.routes(dict(a=batch(names[:20]),b=bad),'themes')

    def test_no_unacknowledged_month_or_retroactive_fill(self):
        from tools import t3_fund_partitions as parts
        from unittest.mock import patch
        from tickmark import storage
        with tempfile.TemporaryDirectory() as tmp:
            spec=dict(absent=['SKYY'])
            note=dict(spec=spec,id=storage.digest(spec),attempted='SKYY',reason='provider_rate_limit')
            f=Path(tmp)
            with patch.object(parts,'snapshots',return_value={}),patch.object(parts,'status',return_value=(f,spec)):
                with self.assertRaises(ValueError):
                    parts.verified(None,'first')
                with self.assertRaises(FileNotFoundError):
                    parts.verified(None,'later')
                storage.write(f/'manifest.json',note)
                self.assertEqual(parts.verified(None,'later')[1],spec)
                with patch.object(parts,'status',return_value=(f,dict(absent=['SKYY','IGV']))):
                    with self.assertRaises(ValueError):
                        parts.verified(None,'later')

    def test_terminal_rows_and_input_dictionary(self):
        from tickmark import t3_long_report as report,storage
        cols=list(report.columns())
        self.assertEqual(sum(n=='增强34' for n,*_ in cols),34)
        self.assertEqual(sum(n=='增强34' and kind=='是否可用' for n,_,_,kind in cols),13)
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)/'terminal'
            t.mkdir()
            record=dict(fit='f',terminal=True,origin=inputs.END,stats={
                'XLP/main':dict(rows=242,dates=122,multi=41,last_maturity='2025-12-29',admitted=True)})
            file=t/'receipt.json'
            storage.write(file,record)
            src={'f':dict(references=[('compare-sector','long')],roots={'training':Path(tmp)},
                       summary=dict(folds=[dict(window='terminal',fit_receipt=storage.file_hash(file))]))}
            self.assertEqual(report.training_rows(src)['XLP','long-main']['rows'],242)
            record['stats']['XLP/main']['last_maturity']=inputs.END
            file.write_bytes(storage.encode(record))
            src['f']['summary']['folds'][0]['fit_receipt']=storage.file_hash(file)
            with self.assertRaises(ValueError):
                report.training_rows(src)
