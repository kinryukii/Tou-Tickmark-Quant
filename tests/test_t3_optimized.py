"""Synthetic engineering checks. No research data or external requests."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import t3_execution_probe as fixture
from tickmark import (t3_continuous as api,t3_continuous_compare as base,t3_optimized as fast,
       t3_optimized_compare as compare,t3_optimized_review as review,t3_fold_projection as projection,
       t3_review_selection as top,t3_long_read as read,t3_long_blend as blend,t3_long_metrics as mt)


class Projections(unittest.TestCase):
    def test_subset_and_immutable_evidence(self):
        with ExitStack() as ctx:
            d,g,key,roots,proof=fixture.synthetic_folds(ctx,45,4,3)
            args=d,g,key,roots,['output1','output0']
            old=read.stage(*args,expected=proof,weights=True)
            new=projection.stage(*args,expected=proof,weights=True)
            self.assertEqual(fixture.fingerprint(vars(old)),fixture.fingerprint(vars(new)))
            self.assertGreater(sum(new.reasons.values()),0)
            with self.assertRaises(ValueError):
                projection.stage(*args,expected='0'*64)
            with self.assertRaises(ValueError):
                projection.stage(d,g,key,roots,['not_trained'],expected=proof)
            first=np.flatnonzero(g.trade)[0]
            stamp=g.decision[first]
            g.decision[first]=d.origin(5)
            with self.assertRaisesRegex(ValueError,'Unaligned OOF'):
                projection.stage(*args,expected=proof)
            g.decision[first]=stamp
            payload=roots['results']/g.name/d.days[0]/'oof.parquet'
            with payload.open('ab') as out:
                out.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed receipt or OOF'):
                projection.stage(*args,expected=proof)

    def test_group_order(self):
        d,g,_=fixture.sample(60,3)
        g.day[0]=2
        with self.assertRaisesRegex(ValueError,'Unordered'):
            list(projection.windows(d,g))


class Estimators(unittest.TestCase):
    def test_calibration_exact_release_and_reverse_order(self):
        d,g,z=fixture.calibration_fixture(670,4)
        g.own_mature[g.day<78]=d.origin(180)
        old=fixture.calibration_run(d,g,z,False)
        new=fixture.calibration_run(d,g,z,True)
        self.assertEqual(fixture.fingerprint(old),fixture.fingerprint(new))

    def test_distinct_own_relative_support(self):
        d,g,z=fixture.pool_fixture(670,4)
        g.own[g.day<95]=np.nan
        g.y[(g.day>=95)&(g.day<150)]=np.nan
        g.mature[g.day<41]=d.origin(320)
        old=fixture.pool_run(d,g,z,False)
        new=fixture.pool_run(d,g,z,True)
        self.assertEqual(fixture.fingerprint(old),fixture.fingerprint(new))

    def test_fusion_late_partial_date_ties(self):
        d,g=fixture.fusion_fixture(360,4)
        old=fixture.fusion_run(d,g,False)
        new=fixture.fusion_run(d,g,True)
        self.assertEqual(fixture.fingerprint(old),fixture.fingerprint(new))

    def test_native_fusion_row_and_rejected_maturity(self):
        d,g=fixture.fusion_fixture(360,4)
        model=object.__new__(blend.Fusion)
        model.d=d
        model.layout=None
        # Exercise the reference estimator's actual attachment, including the regime calendar.
        with patch.object(blend,'regimes',return_value=g.states),patch.object(blend,'layers',return_value=g.banks):
            model.attach(g)
        for i,row in g.raw.items():
            other=fast.fusion.Fusion.row(model,g,i)
            self.assertEqual(fixture.fingerprint(row),fixture.fingerprint(other))
        j=np.flatnonzero(g.usable&np.isfinite(g.y))[0]
        g.mature[j]=g.decision[j]
        with self.assertRaisesRegex(ValueError,'maturity'):
            fast.fusion.Fusion.row(model,g,j)


class Decisions(unittest.TestCase):
    def test_ties_empty_book_and_turnover_across_missing_y(self):
        d,g,a,b,mask=fixture.review_fixture(90,7)
        g.asset=g.asset[::-1].copy()
        g.own[::2]=np.nan_to_num(g.y[::2])
        for keep in (mask,np.zeros_like(mask),g.rank<=1):
            old=mt.selection(d,g,a,b,keep)
            new=top.selection(d,g,a,b,keep)
            self.assertEqual(fixture.fingerprint(old),fixture.fingerprint(new))

    def test_preselection_cannot_replace_a_missing_winner(self):
        d,g,a,b,mask=fixture.review_fixture(14,4)
        mask[:]=True
        a[:]=g.rank
        b[:]=-g.rank
        g.y[:]=.02
        g.y[3]=np.nan
        a[20]=5.
        result,path,_=top.selection(d,g,a,b,mask)
        self.assertEqual(result['missing'],1)
        self.assertTrue(np.isnan(path[0]))
        self.assertLess(path[5],0.)
        self.assertEqual(result['switches'],[0,2])

    def test_clock_compares_identical_paths_including_short(self):
        d,g,a,b,mask=fixture.review_fixture(82,6)
        g.trade=mask
        g.coverage=1.-(g.day%9)/10
        g.lag=g.day%4
        g.reason=np.where(mask,'','absent')
        g.ok['minute']=g.day%13>2
        g.eligible_original=len(g.ids)
        g.excluded=0
        arms=sorted({v for pair in base.minutes.PAIRS for v in pair}|{'native'})
        z={k:(a if j%2 else b) for j,k in enumerate(arms)}
        for g.parent,values in [('XLK',z),(base.plan.SHORT,dict(Short=a,native=b))]:
            old=base.minutes.clock(d,g,values,'sector')
            new=review.clock(d,g,values)
            self.assertEqual(fixture.fingerprint(old),fixture.fingerprint(new))
        d.days[-1]='2026-01-01'
        with self.assertRaisesRegex(ValueError,'Off-grid'):
            review.clock(d,g,values)


class Dispatch(unittest.TestCase):
    def test_frozen_routes(self):
        for task in set(base.TASKS)-set(compare.PENDING):
            with patch.object(base,'design',return_value=task) as old:
                self.assertEqual(compare.design(None,None,None,task),task)
                old.assert_called_once()
        for task in compare.PENDING:
            part=next(k for k,v in api.METRICS.items() if v==task)
            with patch.object(compare,'run',return_value={'evaluation':task}) as call:
                self.assertEqual(api.step(1,2,3,part,False),task)
                call.assert_called_once_with(1,2,3,task,verify=False)
        with patch.object(fast,'train') as train:
            api.step(1,2,3,'blend',True)
            train.assert_called_once_with(1,2,3,verify=True)
        with patch.object(base.intraday,'run') as raw:
            api.step(1,2,3,'review-sector',True)
            raw.assert_called_once_with(1,2,3,verify=True)

    def test_inherited_receipts_and_separate_fit_ids(self):
        cat=object.__new__(fast.Catalog)
        self.assertEqual(tuple(fast.KERNELS),base.models.PROBABILITY)
        for name in ('controls','kernel','iterations',*fast.KERNELS):
            original=SimpleNamespace(NAME=name,SPEC={'upstream':{'k':'abc'}},DEPENDENCIES=('original',))
            with patch.object(base.models.Catalog,'method',return_value=original):
                m=cat.method(name)
            if name not in fast.KERNELS:
                self.assertIs(m,original)
                continue
            self.assertIsInstance(m,fast.KERNELS[name][0])
            self.assertEqual(m.SPEC['upstream'],original.SPEC['upstream'])
            self.assertIn(projection.__file__,m.DEPENDENCIES)
            self.assertIn(fast.KERNELS[name][1].__file__,m.DEPENDENCIES)
            self.assertNotIn('execution',original.SPEC)


class Summary(unittest.TestCase):
    def test_probability_gain_and_pick_delta_are_distinct(self):
        from tickmark import t3_continuous_report as report
        stats={k:dict(brier_gain=.000613,rows=97,reference_rows=97)
               for k in ('C_logistic-logistic','C_gam-gam','Pool2Learned-Pool2Equal')}
        stats['C_gam-gam']['brier_gain']=-.000023
        sel={k+'_relative-AB34':dict(days=14,different=3,gross=2.,normal=1.,high=-1.)
             for k in ('F01','F02','F03','F04')}
        sel['Pool2Learned_relative-Pool2Equal_relative']=dict(days=18,high=-35.)
        groups={name:dict(models=dict(selection=sel,probabilities=stats)) for name in report.notes.ORDER}
        lines=report.blend_review(groups)
        self.assertIn('+0.000613',lines)
        self.assertIn('-0.000023',lines)
        self.assertIn('-35.00',lines)
        self.assertIn('F04',lines)
        stats['C_logistic-logistic']['reference_rows']=91
        with self.assertRaisesRegex(ValueError,'Unpaired Brier'):
            report.blend_review(groups)
