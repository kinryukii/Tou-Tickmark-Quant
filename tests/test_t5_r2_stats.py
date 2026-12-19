"""Deterministic synthetic coverage and paired inference tests."""
import json
import unittest
from datetime import date, timedelta

import numpy as np

from tickmark import t5_r2_stats as stats


def fixture(n=160):
    idx = np.arange(n)
    days = np.array([int((date(2023, 2, 1)+timedelta(days=int(i))).strftime('%Y%m%d'))
                     for i in idx])
    # Independent variability in the two policies ensures all three
    # contrasts have some within-sample variance.
    gen = np.random.default_rng(8)
    full = gen.normal(-.3, 1., n)
    x = np.outer(full, np.arange(5)/4.)
    g = x-x[:, 4, None]
    d = np.minimum(x, 0.)**2
    actions = dict(A2=idx*0+4, B=idx % 2, C=2+idx % 2)
    return dict(day=days, hold=idx, asset=idx%6, phase=idx%3, fold=idx//20,
                flags=32*(idx%2), X=x, G=g, D=d, actions=actions)


class TestEvaluation(unittest.TestCase):
    def call(self, sample):
        out = stats.evaluate(**sample)
        json.dumps(out, allow_nan=False)
        return out

    def test_hierarchical_paired_weights_and_missing(self):
        sample = fixture(7)
        sample['day'] = sample['day'][[0, 0, 0, 1, 1, 2, 6]]
        sample['hold'] = np.array([0, 0, 1, 2, 3, 4, 5])
        sample['fold'][-1] = -1
        sample['actions']['A2'].fill(4)
        sample['actions']['B'].fill(0)
        sample['actions']['C'][4] = -1
        sample['G'][:, 0] = np.array([10, 30, 40, 100, 900, 4, 1000])
        sample['G'][5] = np.nan
        out = self.call(sample)
        self.assertEqual(out['coverage']['common_rows'], 4)
        self.assertEqual(out['coverage']['outer_rows'], 6)
        self.assertEqual(out['methods']['B']['rows'], 5)
        self.assertAlmostEqual(out['comparisons']['B-A2']['delta_g_bp'], 65.)
        self.assertAlmostEqual(out['common']['methods']['B']['g_bp'], 65.)
        self.assertEqual(out['status'], 'insufficient_support')
        self.assertIsNone(out['comparisons']['B-A2']['p_holm'])

    def test_joint_bootstrap_is_reproducible_and_common(self):
        sample = fixture()
        out = self.call(sample)
        self.assertEqual(self.call(sample), out)
        self.assertEqual(out['status'], 'estimated')
        self.assertEqual(out['slices']['clean']['rows'], 80)
        self.assertEqual(out['slices']['unclassified_cash']['rows'], 80)
        self.assertEqual(out['slices']['due']['rows'], 53)
        cmp = out['comparisons']
        self.assertAlmostEqual(cmp['C-A2']['delta_g_bp'],
                               cmp['B-A2']['delta_g_bp'] + cmp['C-B']['delta_g_bp'])
        for label in ('10', '20', '40'):
            self.assertEqual(out['bootstrap'][label]['draws'], 2000)
        for item in cmp.values():
            self.assertGreaterEqual(item['p_holm'], item['p_one_sided'])
            self.assertLessEqual(item['p_holm'], 1.)
            self.assertLess(item['lower95_simultaneous_bp'], item['delta_g_bp'])
            self.assertTrue(item['different']['folds'] >= 3)
        np.testing.assert_allclose(stats._holm(np.array([.4, .015, .01])), [.4, .03, .03])

    def test_sparse_disagreement_and_constant_gains(self):
        sample = fixture()
        sample['actions']['B'][:] = 4
        sample['actions']['C'][:] = 0
        sample['G'][:, 0] = 5.
        result = self.call(sample)
        self.assertEqual(result['comparisons']['B-A2']['inference'], 'identical_actions')
        self.assertEqual(result['comparisons']['C-B']['inference'], 'degenerate_variance')
        self.assertIsNone(result['comparisons']['C-B']['p_holm'])
        sample['actions']['B'][10] = 0
        self.assertEqual(self.call(sample)['comparisons']['B-A2']['inference'],
                         'sparse_action_disagreement')

    def test_excluded_dates_stay_on_calendar_without_zero_returns(self):
        sample = fixture()
        sample['actions']['C'][::2] = -1
        out = self.call(sample)
        self.assertEqual(out['common']['days'], 80)
        self.assertEqual(out['bootstrap']['20']['calendar_days'], 160)
        self.assertAlmostEqual(out['comparisons']['B-A2']['delta_g_bp'],
                               sample['G'][1::2, 1].mean())

    def test_absent_and_bad_inputs(self):
        sample = fixture(9)
        del sample['actions']['A2']
        out = self.call(sample)
        self.assertEqual(out['common']['gaps'], ['no_common_sample'])
        self.assertEqual(out['methods']['A2']['predictions'], 0)
        sample['actions']['B'][0] = -5
        with self.assertRaises(ValueError):
            self.call(sample)
        sample['actions']['B'][0] = 1
        sample['day'][0] = 20260101
        with self.assertRaises(ValueError):
            self.call(sample)
        empty = self.call(fixture(0))
        self.assertEqual(empty['status'], 'insufficient_support')


if __name__ == '__main__':
    unittest.main()
