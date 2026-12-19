"""Synthetic checks for the T4 causal sequence experiment."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace
import unittest

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from tickmark import t4_intraday_data, t4_samples
from tickmark.t4_research_sequence import (
    CHANNELS,
    STATIC_SCALE,
    WINDOW,
    expand_sequence,
    fit_sequence,
    sequence_features,
    sequence_projection,
    sequence_valid,
)


START = datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc)
STEP = timedelta(minutes=1)


def _plan(*, late_slot=None, changed_after=80):
    minutes = []
    for slot in range(80):
        op = 100 + slot / 10
        if slot >= changed_after:
            op += 40
        start = START + slot * STEP
        publish = START + 42 * STEP if slot == late_slot else start + 2 * STEP
        minutes.append({
            "asset": "SYN", "session": "2024-01-03", "status": "observed",
            "start_at": start.isoformat(), "end_at": (start + STEP).isoformat(),
            "published_at": publish.isoformat(), "volume": str(2000 + slot),
            "open": op, "high": op + 0.25, "low": op - 0.2, "close": op + 0.15,
        })
    idx = t4_samples.prepare_minutes(asset="SYN", session_open=START,
                                     session_close=START + len(minutes) * STEP, minutes=minutes)
    return SimpleNamespace(_minutes=idx, _profile_data=t4_intraday_data._profile(idx),
                           first_at=START + 40 * STEP, schedule=np.arange(15))


class SequenceTests(unittest.TestCase):
    def test_sequence_uses_only_admitted_bars(self):
        original, edited = _plan(), _plan(changed_after=39)
        expected = sequence_features(original, [0])[0]
        np.testing.assert_array_equal(sequence_features(edited, [0])[0], expected)
        self.assertGreater(abs(sequence_features(edited, [1])[0, -1, 3] - expected[-1, 3]), 10)
        self.assertEqual(expected.shape, (WINDOW, len(CHANNELS)))
        self.assertAlmostEqual(float(expected[0, 0]), 0)
        self.assertAlmostEqual(float(expected[0, 4]), np.log1p(2009) / 10)

    def test_delayed_internal_bar_blocks_earlier_sequence(self):
        plan = _plan(late_slot=15)
        tape, anchors = sequence_projection(plan)
        np.testing.assert_array_equal(anchors[:3], [-1, -1, 11])
        self.assertEqual(tape.shape, (80, len(CHANNELS)))
        np.testing.assert_array_equal(sequence_valid(plan)[:3], [False, False, True])
        self.assertTrue(np.isnan(sequence_features(plan, [0])[0]).all())
        np.testing.assert_array_equal(expand_sequence(tape, anchors), sequence_features(plan))

    def test_both_models_use_same_rows_and_reload(self):
        rng = np.random.default_rng(9)
        rows = 49
        static = rng.normal(size=(rows, len(STATIC_SCALE))).astype(np.float32)
        static /= STATIC_SCALE
        candles = rng.normal(size=(rows, WINDOW, len(CHANNELS))).astype(np.float32)
        target = rng.normal(size=(rows, 4)).astype(np.float32)
        candles[1] = np.nan
        target[9] = np.nan
        target[0, 0] = target[4, 2] = target[4, 3] = np.nan
        assets = np.zeros(rows, dtype=int)

        def batches():
            yield static[:23], target[:23], assets[:23], candles[:23]
            yield static[23:], target[23:], assets[23:], candles[23:]

        with threadpool_limits(limits=2):
            for method in ("sequence_linear", "tcn"):
                with self.subTest(method=method):
                    model = fit_sequence(method, batches)
                    self.assertEqual(model.training_rows, 47)
                    self.assertEqual(model.head_counts, (46, 47, 46, 46))
                    before = model.predict(static, assets, candles)
                    self.assertTrue(np.isnan(before[1]).all())
                    self.assertTrue(np.isfinite(np.delete(before, 1, axis=0)).all())
                    self.assertTrue(((before[0, 1::2] >= 0) & (before[0, 1::2] <= 1)).all())
                    memory = BytesIO()
                    joblib.dump(model, memory)
                    memory.seek(0)
                    clone = joblib.load(memory)
                    np.testing.assert_array_equal(before, clone.predict(static, assets, candles))


if __name__ == "__main__":
    unittest.main()