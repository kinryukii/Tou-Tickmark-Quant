"""Synthetic checks for causal statistical jump forecasts."""
from unittest import TestCase

import numpy as np

from tickmark.t1_jump import jump_states


class TwoStateStatisticalJumpTests(TestCase):
    def setUp(self):
        self.calm = np.array([2., 1.])
        self.stress = np.array([-2., 3.])
        self.train = np.repeat([self.calm, self.stress, self.calm], 20, axis=0)

    def test_sustained_pressure_and_relative_feature_contributions(self):
        mild_stress = np.array([-.25, 2.125])
        probe = np.array([mild_stress, self.calm] + [mild_stress] * 8 + [self.calm] * 5)
        states, contributions, diagnostics = jump_states(self.train, probe)
        self.assertTrue(diagnostics["identifiable"])
        self.assertTrue(diagnostics["converged"])
        np.testing.assert_allclose(diagnostics["centers"], [self.calm, self.stress])
        self.assertEqual(states[:2].tolist(), [0, 0])
        self.assertEqual(int(states[9]), 1)
        self.assertEqual(int(states[-1]), 0)
        self.assertTrue(np.all(contributions[0] > 0))
        self.assertTrue(np.all(contributions[1] < 0))

    def test_validation_prefix_is_invariant_to_future_shock(self):
        days = np.repeat([self.calm, self.stress], 6, axis=0)
        prefix = jump_states(self.train, days)
        extended = jump_states(self.train, np.r_[days, [[500., 0.], [-500., 90.]]])
        self.assertEqual(prefix[2], extended[2])
        np.testing.assert_array_equal(prefix[0], extended[0][:len(days)])
        np.testing.assert_array_equal(prefix[1], extended[1][:len(days)])

    def test_missing_data_and_degenerate_training(self):
        states, contributions, diagnostics = jump_states(np.ones((4, 2)), [self.stress])
        self.assertFalse(diagnostics["identifiable"])
        self.assertEqual(diagnostics["constant_training_features"], [True, True])
        self.assertEqual(states.tolist(), [0])
        self.assertEqual(contributions.tolist(), [[0., 0.]])
        self.assertEqual(jump_states(self.train, [])[1].shape, (0, 2))
        with self.assertRaises(ValueError):
            jump_states([[0., 1.]], [self.calm])
        with self.assertRaises(ValueError):
            jump_states(self.train, [[0., np.nan]])
        with self.assertRaises(ValueError):
            jump_states(self.train, [self.calm], penalty=-1)
