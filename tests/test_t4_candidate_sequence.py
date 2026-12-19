"""Synthetic causal convolution, fold scaling, serialization and lag-control checks."""
from io import BytesIO
from unittest import TestCase

import joblib
import numpy as np
from sklearn.linear_model import Ridge

from tickmark import t4_candidate_sequence as seq


class CandidateSequenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(317)
        cls.S = rng.normal(size=(1030, 30, 3)).astype(np.float32)
        cls.X = rng.normal(size=(1030, 14)).astype(np.float32)
        cls.y = 3 * cls.S[:, -3, 1] - cls.X[:, 0] + 1.3
        cls.models = seq.fit_sequence(cls.S[:1000], cls.y[:1000], cls.X[:1000])

    def test_ridge_matches_same_fold_reference(self):
        model = self.models["lag_ridge"]
        scale = model.scaling
        np.testing.assert_allclose(scale.seq_mean, self.S[:1000].mean(axis=(0, 1), dtype=np.float64))
        s, x = scale.inputs(self.S, self.X)
        inputs = np.column_stack((s.reshape(len(s), -1), x)).astype(np.float64)
        reference = Ridge(alpha=seq.SEQUENCE_PARAMETERS["lag_ridge"]["alpha"])
        reference.fit(inputs[:1000], self.y[:1000])
        predicted = model.predict(self.S[1000:], self.X[1000:])
        np.testing.assert_allclose(predicted, reference.predict(inputs[1000:]), atol=2e-6)

    def test_convolution_weights_learn_and_prefix_is_causal(self):
        import torch
        net = self.models["tcn"].network
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(seq.SEQUENCE_PARAMETERS["tcn"]["seed"])
            initial = seq._network(torch, 3, 14)
            weights = [(a, b) for a, b in zip(net[0].parameters(), initial[0].parameters())
                       if a.ndim == 3]
            self.assertEqual(len(weights), 4)
            for trained, original in weights:
                self.assertGreater(float((trained - original).abs().max()), 1e-6)
            before = torch.tensor(self.S[:8]).transpose(1, 2)
            after = before.clone()
            after[:, :, 19:] += 100
            torch.testing.assert_close(net[0](before)[:, :, :19], net[0](after)[:, :, :19],
                                       rtol=0, atol=0)

    def test_predict_reload_and_batching(self):
        stream = BytesIO()
        joblib.dump(self.models, stream)
        stream.seek(0)
        for name, reloaded in joblib.load(stream).items():
            expected = self.models[name].predict(self.S, self.X)
            actual = reloaded.predict(self.S[-13:], self.X[-13:])
            np.testing.assert_allclose(actual, expected[-13:], rtol=2e-6, atol=1e-6)
            self.assertEqual(reloaded.predict(self.S[:0], self.X[:0]).shape, (0,))

    def test_rejects_bad_shape_and_nonfinite_input(self):
        with self.assertRaisesRegex(ValueError, "30 ordered"):
            seq.fit_sequence(self.S[:, :-1], self.y, self.X)
        with self.assertRaisesRegex(ValueError, "sample|rows"):
            seq.fit_sequence(self.S, self.y, self.X[:-1])
        s = self.S[:3].copy()
        s[1, 4, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            seq.fit_sequence(s, self.y[:3], self.X[:3])
        for model in self.models.values():
            with self.assertRaisesRegex(ValueError, "training fold"):
                model.predict(self.S[:1], self.X[:1, 1:])
            with self.assertRaisesRegex(ValueError, "non-finite"):
                model.predict(s, self.X[:3])
