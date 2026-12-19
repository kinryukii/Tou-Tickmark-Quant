"""Synthetic constraints, rowwise action lookups, and exact small-grid oracle."""
from itertools import product
import pickle
import unittest

import numpy as np

from tickmark import t5_r2_tree as tree


def fixture(n=160):
    x = np.repeat(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), n//4, axis=0)
    a = np.broadcast_to(np.array([0, 2, 4]), (n, 3))
    f = np.arange(5) / 4
    y = np.where(x[:, 0] == x[:, 1], -1., 1.)
    g = y[:, None] * (f-1)
    d = (np.minimum(y[:, None], 0) * f)**2
    return [x, g, d, a, np.full(n, 1./n), np.arange(n)//2, np.arange(n)//2+951]


class PolicyTests(unittest.TestCase):
    def test_grid_xor_and_pickle(self):
        args = fixture()
        args[1] *= .02
        models = tree.fit_grid(*args, budget=1)
        self.assertEqual(len(models), 9)
        m = models[2, 0.]
        self.assertEqual(m.depth, 2)
        self.assertEqual(m.n_leaves, 4)
        self.assertAlmostEqual(m.risk, 0.)
        self.assertAlmostEqual(m.gain, .01)
        self.assertEqual(models[2, .05].depth, 0)
        self.assertEqual(models[1, 0.].depth, 0)
        result = pickle.loads(pickle.dumps(m)).predict(args[0])
        np.testing.assert_array_equal(result, np.repeat([0, 2, 2, 0], 40))
        self.assertEqual(m, tree.fit(*args, budget=1, depth=2, gamma=0))

    def test_discrete_budget_and_out_of_sample_mapping(self):
        args = fixture()
        n = len(args[0])
        args[0] = np.ones((n, 1))
        args[1] = np.broadcast_to(np.arange(-4., 1.), (n, 5))
        args[2] = np.broadcast_to(np.arange(5.)**2, (n, 5))
        m = tree.fit(*args, 4., 2, 0.)
        self.assertEqual(m.root, 1)
        self.assertAlmostEqual(m.risk, 4.)
        args[3] = np.broadcast_to([2, 4], (n, 2))
        self.assertIsNone(tree.fit(*args, 3.9, 2, 0.))

    def test_duplicate_mappings_and_preference(self):
        args = fixture()
        n = len(args[0])
        action = np.where(args[1][:, 0] > 0, 0, 4)
        args[3] = np.column_stack((np.zeros(n, int), action, action, action))
        self.assertEqual(tree.fit(*args, 1, 2, 0., reference=1).root, 1)
        self.assertEqual(tree.fit(*args, 1, 2, 0., reference=3).root, 3)
        args[1][:] = args[2][:] = 0.
        args[3] = np.broadcast_to([4, 2, 0], (n, 3))
        self.assertEqual(tree.fit(*args, 0, 2, 0.).root, 0)

    def test_minimum_support_is_distinct(self):
        for j, cap in ((5, 19), (6, 14)):
            args = fixture()
            args[j] = np.arange(len(args[0])) % cap
            self.assertIsNone(tree.fit(*args, 1, 2, 0.))
        # Four quadrants meet the row count but none has 20 distinct dates.
        args = fixture()
        args[5] = np.arange(len(args[0]))//4
        self.assertLess(tree.fit(*args, 1, 2, 0.).depth, 2)

    def test_exhaustive_binary_tree_oracle(self):
        rng = np.random.default_rng(5704)
        args = fixture()
        n = len(args[0])
        args[4] = rng.uniform(.1, .9, n)
        args[4] /= args[4].sum()
        args[1] = rng.normal(size=(n, 5))
        args[2] = rng.uniform(0., 2., (n, 5))
        args[3] = rng.integers(0, 5, size=(n, 3))
        outcomes = []
        for leaves in product(range(3), repeat=4):
            i = np.arange(n)
            q = args[3][i, np.repeat(leaves, n//4)]
            outcomes.append((args[4] @ args[1][i, q], args[4] @ args[2][i, q]))
        for D in (0., .975, 1., 1.025, 1.4):
            out = tree.fit(*args, D, 2, 0.)
            eligible = [g for g, risk in outcomes if risk <= D]
            if not eligible:
                self.assertIsNone(out)
            else:
                self.assertAlmostEqual(out.gain, max(eligible))
                self.assertLessEqual(out.risk, D)

    def test_split_support_against_row_oracle(self):
        rng = np.random.default_rng(118)
        for n in (80, 1200):
            cols = rng.integers(0, 5, n)
            rows = rng.integers(0, 3, n)
            group = rng.integers(0, n//2, n)
            expected = np.empty((2, 4, 4), bool)
            for i, j, k in np.ndindex(expected.shape):
                mask = ((rows > i) == k//2) & ((cols > j) == k%2)
                expected[i, j, k] = len(set(group[mask])) >= tree.MIN_DAYS
            for chunk in (64, 256, 4096):
                result = tree._supported(5*rows+cols, (3, 5), tree._labels(group, n),
                                         tree.MIN_DAYS, chunk)
                np.testing.assert_array_equal(result, expected)

    def test_blocks_do_not_change_economics(self):
        args = fixture(2400)
        rng = np.random.default_rng(100)
        args[0] = rng.normal(size=(2400, 3))
        baseline = tree.fit_grid(*args, .1)
        for size in (64, 128, 256, 512, 1024, 2048):
            self.assertEqual(baseline, tree.fit_grid(*args, .1, group_block=size))

    def test_invalid_inputs(self):
        args = fixture()
        with self.assertRaises(ValueError):
            tree.fit_grid(*args, 1., group_block=1)
        model = tree.fit(*args, 1., 1, 0.)
        with self.assertRaises(ValueError):
            model.predict([[np.nan, 1.]])
        args[2][0, 0] = -1.
        with self.assertRaises(ValueError):
            tree.fit_grid(*args, 1.)
        args[2][0, 0] = 0.
        args[3] = np.full((len(args[0]), 3), 5)
        with self.assertRaises(ValueError):
            tree.fit_grid(*args, 1.)
