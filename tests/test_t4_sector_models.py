import unittest

import numpy as np

from tickmark import t4_sector_models as models


class SectorModelsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.x = rng.normal(size=(256, 4))
        self.sectors = np.arange(len(self.x)) % 3
        cost = 3 * np.maximum(self.x[:, 0], 0)
        cost += 3 * (self.sectors == 1) - 3 * (self.sectors == 2)
        fill = 0.01 * self.x[:, 2] - 0.02 * np.maximum(0, -self.x[:, 2])
        self.y = np.column_stack((np.zeros(len(cost)), 0.5 + fill, cost, np.full(len(cost), 0.5)))
        self.weights = np.ones((len(cost), 2))

    def fit(self, batches):
        return models.fit_tabular(lambda: iter(batches), capacity_column=2, remaining_column=3)

    def test_nonlinear_and_sector_paths(self):
        model = self.fit([(self.x, self.y, self.weights, self.sectors)])
        scores = {name: fit.predict(self.x, self.sectors) for name, fit in model.items()}
        np.testing.assert_allclose(scores["ridge_paths"], scores["ridge_delta"], atol=1e-11)
        target = models.advantages(self.y)
        self.assertLess(np.mean((scores["mars"] - target) ** 2),
                        np.mean((scores["ridge_delta"] - target) ** 2))
        known = self.sectors != 0
        self.assertLess(np.mean((scores["mars_sector"][known] - target[known]) ** 2),
                        np.mean((scores["mars"][known] - target[known]) ** 2))
        np.testing.assert_array_equal(scores["mars_sector"][~known], scores["mars"][~known])
        np.testing.assert_array_equal(scores["mars_sector_bias"][~known], scores["mars"][~known])

    def test_batch_and_duplicate_row_invariance_at_fixed_order_mass(self):
        model = self.fit([(self.x, self.y, self.weights, self.sectors)])
        repeated = tuple(np.repeat(data, 2, axis=0)
                         for data in (self.x, self.y, self.weights / 2, self.sectors))
        chunks = [tuple(data[start:start + 71] for data in repeated) for start in range(0, 512, 71)]
        split = self.fit(chunks)
        for arm, original in model.items():
            np.testing.assert_allclose(original.predict(self.x, self.sectors),
                                       split[arm].predict(self.x, self.sectors), atol=1e-9)

    def test_unknown_path_label_cannot_receive_training_weight(self):
        self.y[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "paired path labels"):
            self.fit([(self.x, self.y, self.weights, self.sectors)])
        self.weights[0, 0] = 0
        fit = self.fit([(self.x, self.y, self.weights, self.sectors)])
        self.assertTrue(np.isfinite(fit["mars"].predict(self.x[:1], self.sectors[:1])).all())
