"""Synthetic guards for fixed-roster coverage and the current-fold comparator."""
from types import SimpleNamespace
import unittest

import numpy as np

from tickmark import (t3_core_coverage as coverage, t3_sector_evaluate as evaluation,
                      t3_cash_study as sectors)


def sample(segments, scale):
    matrix = np.ones((3, 9))
    matrix[:, 6:8] *= np.array(scale)[:, None]
    matrix[:, 8] = segments
    return SimpleNamespace(days=['a','b','c'], assets={'a':matrix})


class CoverageTests(unittest.TestCase):
    def test_only_link_changes(self):
        before = sample([1, 2, 2], [1, 2, 3])
        after = sample([1, 1, 1], [1, 4, 6])
        self.assertEqual(coverage.check_links(before, after, 1), 1)
        with self.assertRaises(ValueError):
            coverage.check_links(before, after, 2)
        after.assets['a'][0, 1] = 2.
        with self.assertRaises(ValueError):
            coverage.check_links(before, after, 1)

    def test_changed_returns_or_lost_link(self):
        before = sample([1, 2, 2], [1, 2, 3])
        for after in [sample([1, 1, 1], [1, 2, 4]), sample([1, 1, 2], [1, 2, 3])]:
            with self.assertRaises(ValueError):
                coverage.check_links(before, after, 1)
        self.assertTrue(coverage.comparable(None, [1.]))
        self.assertFalse(coverage.comparable([1.], [1. + 1e-14]))
        for new in [None, [1.1]]:
            with self.assertRaises(ValueError):
                coverage.comparable([1.], new)

    def test_equal_fold_weights_and_no_substitution(self):
        self.assertEqual(evaluation.fold_comparator(dict(EN8=1., Tree8=3.)), 2.)
        for missing in [dict(EN8=None, Tree8=2.), dict(EN8=3., Tree8=None)]:
            self.assertIsNone(evaluation.fold_comparator(missing))
        self.assertNotEqual(sectors.PROTOCOL['comparisons']['ab'], sectors.plan.RULES['comparisons']['ab'])
        self.assertEqual(tuple(map(len, (sectors.plan.BASE, sectors.plan.ENHANCED, sectors.plan.ADAPTED))),
                         (8,34,32))
        self.assertEqual(set(sectors.plan.arms('XLP')), {'J'})


class ExpansionTests(unittest.TestCase):
    def test_lag_and_breaks(self):
        from tickmark import t3_core_expansion as study
        days = ['2024-01-%02d' % i for i in range(1, 26)]
        clocks = {d:(None, None, d+'T21:00:00+00:00') for d in days}
        bars = {('XLK', d):[dict(tri_close=50+i, tri_segment=1, published_at=clocks[d][2])]
                for i, d in enumerate(days)}
        market = SimpleNamespace(days=days, sessions=clocks, index={d:i for i,d in enumerate(days)}, get=bars.get)
        etf = {d:dict(adj_close=100+i, strategy_segment=0) for i, d in enumerate(days)}
        day = days[21]

        def run():
            return study.previous_state(market, {'semiconductors':etf}, day, clocks[day][2])

        first = run()
        self.assertAlmostEqual(first['SOXX']['return_20'], .2)
        self.assertAlmostEqual(first['XLK']['return_20'], .4)
        for d in days[21:]:
            bars['XLK',d][0]['tri_close'] = 2.
            etf[d]['adj_close'] = 500.
        self.assertEqual(first, run())
        etf[days[3]]['strategy_segment'] = 2
        bars['XLK',days[3]][0]['published_at'] = clocks[days[-1]][2]
        self.assertIsNone(run()['SOXX']['return_20'])
        self.assertIsNotNone(run()['SOXX']['return_5'])
        self.assertIsNone(run()['XLK']['return_20'])
        with self.assertRaises(ValueError):
            study.previous_state(market, {}, day, clocks[days[-1]][2])

    def test_theme_coverage_is_not_eligibility(self):
        from tickmark import t3_core_expansion as study
        from tickmark import t3_peer_train as training
        entry = dict(study_themes=study.THEMES, anchors=study.policy.ANCHORS)
        roster = study.protocol(entry)['pilots']
        fit = training.fit([], '2023-01-01', roster)
        self.assertEqual(len(fit['support']), 9)
        self.assertFalse(any(s['eligible'] for s in fit['support'].values()))
        self.assertEqual(fit['models'], {})
        self.assertEqual(len(training.fit([], '2023-01-01')['support']), 2)
        with self.assertRaises(ValueError):
            study.protocol(dict(entry, study_themes=roster[:2]))

    def test_empty_themes_never_pass(self):
        from tickmark import t3_core_expansion as study
        from datetime import date, timedelta
        calendar = [str(date(2023,1,1)+timedelta(days=i)) for i in range(130)]
        groups = {k:{} for k in study.THEMES}
        results, picks = study.evaluation.analyze(calendar, groups, dict(totals=groups))
        self.assertFalse(picks)
        self.assertEqual(set(results), set(study.THEMES))
        for leaf in results.values():
            self.assertIsNone(leaf['coverage'])
            self.assertFalse(any(leaf['checks'].values()))
            self.assertEqual(leaf['classification'], 'insufficient_evidence')


class FilingTests(unittest.TestCase):
    def test_prior_only_and_ambiguous_records(self):
        from tickmark.t3_core_industry import witness
        sample = dict(known='2024-03-01',quarter='2023Q4',issuer='11',accession='a',sic='1234')
        self.assertEqual(witness([sample],'2023Q4','2024-02-29'), ('no_exact_filing', {}))
        self.assertEqual(witness([sample],'2023Q3','2024-03-02'), ('no_exact_filing', {}))
        self.assertEqual(witness([sample],'2023Q4','2024-03-01'), ('same_roster', sample))
        self.assertEqual(witness([sample],'2024Q1','2024-03-02'), ('earlier_roster', sample))
        for change in [dict(issuer='22'),dict(sic='4567')]:
            code, item = witness([sample,dict(sample,**change)],'2023Q4','2024-03-01')
            self.assertTrue(code.endswith('conflict'))
            self.assertFalse(item)
        with self.assertRaises(ValueError):
            witness([sample],'2023Q4',sectors.data.HARD_STOP)
