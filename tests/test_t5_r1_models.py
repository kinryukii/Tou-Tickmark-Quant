"""Synthetic contract tests for T5 V4. No project observations required."""
import os
import pickle
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import ElasticNet, QuantileRegressor
from sklearn.preprocessing import StandardScaler

from tickmark import methods, t5_gam, t5_r1_models as r1


class FiveHeadEstimators(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(417)
        n = 112
        self.X = rng.normal(size=(n, 5))
        self.group = rng.integers(0, 4, n)
        self.weights = rng.uniform(.2, 2., size=n)
        self.weights /= self.weights.sum()
        y = .006 * (rng.normal(size=n) + self.X[:, 0] + self.group / 3.)
        self.Y = np.column_stack((y, 2500 * y + 10., y < 0., np.minimum(y, 0.) ** 2, y ** 2))
        self.Y[:30, -1] = np.nan

    def model(self, name):
        return r1.fit(name, self.X, self.Y, self.weights, self.group)

    def test_shape_bounds_and_serialization(self):
        for name in r1.NAMES:
            with self.subTest(name=name):
                model = self.model(name)
                pred = model.predict(self.X, self.group)
                self.assertEqual(pred.shape, self.Y.shape)
                self.assertEqual(pred.dtype, np.float64)
                np.testing.assert_array_equal(
                    pred, pickle.loads(pickle.dumps(model)).predict(self.X, self.group))
                if name in r1.POOLS or name == 'elastic':
                    self.assertTrue(np.isfinite(pred[:, :2]).all() and np.isnan(pred[:, 2:]).all())
                else:
                    self.assertTrue(np.isfinite(pred).all())
                    if name != 'quantile':
                        self.assertTrue((pred[:, 2:] >= 0.).all() and (pred[:, 2] <= 1.).all())

    def test_mean_uses_own_mature_support_per_target(self):
        out = self.model('mean').predict(self.X, self.group)
        for j, column in enumerate(self.Y.T):
            rows = np.isfinite(column)
            np.testing.assert_allclose(out[:, j], np.average(column[rows], weights=self.weights[rows]))
        self.Y[:, 4] = np.nan
        out2 = self.model('mean').predict(self.X, self.group)
        np.testing.assert_allclose(out2[:, :4], out[:, :4])
        self.assertTrue(np.isnan(out2[:, 4]).all())

    def test_elastic_matches_weighted_sklearn_and_duplicates(self):
        z = StandardScaler().fit(self.X, sample_weight=self.weights).transform(self.X)
        pred = self.model('elastic').predict(self.X, self.group)
        for j in (0, 1):
            column = self.Y[:, j:j+1]
            scaler = StandardScaler().fit(column, sample_weight=self.weights)
            model = ElasticNet(**methods.PARAMS['elastic_net'], tol=1.e-12)
            model.fit(z, scaler.transform(column).ravel(), sample_weight=self.weights.copy())
            ref = scaler.inverse_transform(model.predict(z)[:, None]).ravel()
            np.testing.assert_allclose(pred[:, j], ref, atol=1.e-8)
        self.X[:, 2] = self.X[:, 0]
        model = self.model('elastic')
        np.testing.assert_allclose(model.parts[0].params[0], model.parts[0].params[2], atol=1.e-8)

    def test_gam_reuses_reference_splines_and_drop_constant(self):
        self.X[:, -1] = 0.
        self.weights[:] = 1. / len(self.weights)
        query = self.X * 4.0
        prediction = self.model('gam').predict(query, self.group)
        for j in (0, 1):
            baseline = t5_gam.PenalizedSplineGAM().fit(self.X, self.Y[:, j])
            np.testing.assert_allclose(prediction[:, j], baseline.predict(query), atol=1.e-9)
        self.X[:] = 2.
        pred = self.model('gam').predict(query, self.group)
        np.testing.assert_allclose(pred[:, 1], self.weights @ self.Y[:, 1])

    def test_pool_shrinks_unknown_group_to_population(self):
        self.X[:] = 2.
        self.Y[:, 0] = self.group.astype(float)
        self.weights[:] = 1. / len(self.weights)
        pred = []
        for name in r1.POOLS:
            out = self.model(name).predict(self.X[:5], np.arange(5))[:, 0]
            self.assertAlmostEqual(out[:4].mean(), out[4], places=10)
            pred.append(np.ptp(out[:4]))
        self.assertGreater(pred[0], pred[1])
        self.assertGreater(pred[1], pred[2])

    def test_pinball_objective_matches_unregularized_linear_program(self):
        model = self.model('quantile')
        pred = model.predict(self.X, self.group)
        y = self.Y[:, 0]
        for j, tau in enumerate(r1.TAUS):
            ref = QuantileRegressor(quantile=tau, alpha=0., solver='highs').fit(
                self.X, y, sample_weight=self.weights).predict(self.X)
            def loss(q):
                e = y - q
                return self.weights @ np.maximum(tau * e, (tau - 1.) * e)
            self.assertLess(abs(loss(pred[:, j]) - loss(ref)), 1.e-7)
            self.assertTrue(model.parts[0].checks[j]['converged'])

    def test_pinball_ties_and_constant(self):
        self.X[:] = 1.
        self.Y[:, 0] = 0.
        pred = self.model('quantile').predict(self.X, self.group)
        np.testing.assert_array_equal(pred, np.zeros_like(pred))

    def test_zero_weight_observations_do_not_affect_design(self):
        self.weights[0] = 0.
        for name in ('mean', 'elastic', 'gam', 'pool1', 'quantile'):
            a = self.model(name)
            x = self.X[1:]
            groups = self.group[1:]
            b = r1.fit(name, x, self.Y[1:], self.weights[1:], groups)
            np.testing.assert_allclose(a.predict(x, groups), b.predict(x, groups))

    def test_block_and_thread_equivalence(self):
        for name in ('gam', 'gbr', 'pool01'):
            with patch.dict(os.environ, T5_GBR_THREADS='1'):
                pred = self.model(name).predict(self.X, self.group)
            with patch.object(r1, 'BLOCK', 17), patch.dict(os.environ, T5_GBR_THREADS='3'):
                other = self.model(name).predict(self.X, self.group)
            np.testing.assert_allclose(pred, other, atol=1.e-9)

    def test_invalid_data_rejected(self):
        with self.assertRaises(ValueError):
            self.model('unsupported')
        with patch.dict(os.environ, T5_GBR_THREADS='12'), self.assertRaises(ValueError):
            self.model('gbr')
        self.weights[0] = -1.
        with self.assertRaises(ValueError):
            self.model('mean')
        self.weights[0] = 0.
        self.X[1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.model('gam')


if __name__ == '__main__':
    unittest.main()
