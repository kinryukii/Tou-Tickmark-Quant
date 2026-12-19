"""Synthetic regression checks for the paired T4 sector sequence models."""
from io import BytesIO
import unittest

import joblib
import numpy as np

from tickmark import t4_research_sequence as sequence_engine
from tickmark import t4_sector_sequence as sector


def _inputs():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(8, len(sector.STATIC_SCALE))).astype(np.float32)
    y = rng.normal(size=(8, 4)).astype(np.float32)
    y[4, 2] = np.nan
    w = np.full((8, 2), np.float32(0.25))
    w[4, 0] = 0
    w[5] = 0
    seq = rng.normal(size=(8, sequence_engine.WINDOW, len(sequence_engine.CHANNELS))).astype(np.float32)
    seq[5] = np.nan
    groups = np.zeros(8, dtype=np.int32)
    return x, y, w, groups, groups, seq


class SectorSequenceTests(unittest.TestCase):
    def test_shared_stream_matches_independent_fit_and_reloads(self):
        data = _inputs()
        x, _, _, _, _, seq = data
        passes = 0

        def batches():
            nonlocal passes
            passes += 1
            yield data

        models = sector.fit_pair(batches)
        self.assertEqual(passes, sequence_engine.EPOCHS)
        for name in sector.METHODS:
            with self.subTest(name=name):
                model = models[name]
                self.assertEqual(model.training_rows, 7)
                self.assertEqual(model.head_counts, (6, 7))
                values = model.predict(x, seq)
                self.assertEqual(values.shape, (8, 2))
                self.assertTrue(np.isnan(values[5]).all())
                self.assertTrue(np.isfinite(np.delete(values, 5, axis=0)).all())
                self.assertTrue((np.abs(np.delete(values[:, 1], 5)) <= 1).all())
                np.testing.assert_array_equal(values, sector.fit(name, batches).predict(x, seq))
                with BytesIO() as stream:
                    joblib.dump(model, stream)
                    stream.seek(0)
                    np.testing.assert_array_equal(values, joblib.load(stream).predict(x, seq))

    def test_duplicate_candidates_can_share_the_original_weight(self):
        data = _inputs()
        x, _, _, _, _, seq = data
        duplicates = tuple(np.repeat(value, 2, axis=0) for value in data)
        duplicates[2][:] *= 0.5
        original = sector.fit("sequence_linear", lambda: iter((data,)))
        divided = sector.fit("sequence_linear", lambda: iter((duplicates,)))
        np.testing.assert_allclose(original.predict(x, seq), divided.predict(x, seq), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
