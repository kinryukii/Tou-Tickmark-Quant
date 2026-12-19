"""Validate the T4 bulk minute simulator against the authoritative Account ledger."""
from datetime import datetime, timezone
from decimal import Decimal
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

from tickmark import t4_samples
from tickmark.t4_intraday_data import STEP, _plans


ASSET = "X"
DAY = "2025-08-13"
OPEN = datetime(2025, 8, 13, 13, 30, tzinfo=timezone.utc)
CLOSE = OPEN + 390 * STEP


def _case(*, window=5, mixed=False, extreme=False):
    rng = np.random.default_rng(731)
    prices = rng.integers(9100, 10851, 390) / 100
    volumes = rng.choice([1, 7, 140, 2027, 7400, 25000], size=390)
    bars = []
    for i, (px, volume) in enumerate(zip(prices, volumes)):
        status = "observed"
        if mixed and 75 < i < 380:
            if i % 37 == 0:
                continue
            if i % 9 == 0:
                status = "halt"
            elif i % 11 == 0:
                status = "zero"
        if extreme and i in (61, 62):
            px, volume = 401.25, 25000
        row = dict(asset=ASSET, session=DAY, start_at=(OPEN+i*STEP).isoformat(),
                   end_at=(OPEN+(i+1)*STEP).isoformat(),
                   published_at=(OPEN+(i+2)*STEP).isoformat(), status=status,
                   open=float(px), high=float(px), low=float(px), close=float(px),
                   volume=int(volume) if status == "observed" else 0)
        if status == "halt":
            row.update(open=None, high=None, low=None, close=None,
                       halt_evidence="certified synthetic halt")
        bars.append(row)
    index = t4_samples.prepare_minutes(asset=ASSET, session_open=OPEN,
                                      session_close=CLOSE, minutes=bars)
    return _plans(
        ASSET, DAY, OPEN, CLOSE, index, (),
        (Decimal("113.123456"), Decimal("124967.500001")),
        {"window_minutes": window, "participation": "0.05135719",
         "fee_bps": "1.7", "slippage_bps": "5.037"},
        "2026-01-01",
    )


def _ledger(plan, indices, *, stress=False):
    return np.asarray([
        outcome if (outcome := plan._outcome(int(i), stress)) is not None else (np.nan,) * 3
        for i in indices
    ])


class T4BulkOutcomesTests(unittest.TestCase):
    def assert_matching_outcomes(self, actual, expected):
        self.assertEqual(np.shape(actual), expected.shape)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_allclose(actual[:, 0], expected[:, 0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(actual[:, 1], expected[:, 1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual[:, 2], expected[:, 2], atol=1e-8, rtol=0)

    def test_dense_and_mixed_minute_windows_match_the_ledger(self):
        for mixed, window in ((False, 3), (True, 5), (True, 10)):
            for plan in _case(window=window, mixed=mixed):
                # Include all endpoints, permute them, and repeat them to check index alignment.
                candidates = np.arange(len(plan.schedule))
                indices = np.concatenate((candidates[::-1], [0, len(candidates) - 1, 0]))
                for stress in (False, True):
                    with self.subTest(mixed=mixed, window=window, side=plan.side,
                                      quantity=plan.quantity, stress=stress):
                        expected = _ledger(plan, indices, stress=stress)
                        actual = plan.outcomes(indices, stress=stress)
                        self.assert_matching_outcomes(actual, expected)
                        self.assertEqual(np.isnan(expected[:, 0]).any(), mixed)
                        self.assertTrue(np.isfinite(expected[:, 0]).any())

    def test_buying_power_boundary_uses_ledger_fallback(self):
        plan = _case(extreme=True)[0]
        indices = np.array([0, 1, 2, 10, 200])
        self.assertEqual(plan.side, "buy")
        for stress in (False, True):
            with self.subTest(stress=stress):
                expected = _ledger(plan, indices, stress=stress)
                original = type(plan)._outcome
                with patch.object(type(plan), "_outcome", autospec=True, side_effect=original) as fallback:
                    actual = plan.outcomes(indices, stress=stress)
                self.assert_matching_outcomes(actual, expected)
                self.assertTrue(fallback.called)


def _benchmark():
    for mixed in (False, True):
        plans = _case(mixed=mixed)
        timings = {}
        for name, simulate in (("ledger", _ledger), ("bulk", type(plans[0]).outcomes)):
            start = perf_counter()
            count = 0
            for _ in range(5):
                for plan in plans:
                    indices = np.arange(len(plan.schedule))
                    for stress in (False, True):
                        count += len(simulate(plan, indices, stress=stress))
            timings[name] = perf_counter() - start
        print(f"mixed={mixed}, outcomes={count}, ledger={timings['ledger']:.3f}s, "
              f"bulk={timings['bulk']:.3f}s, speedup={timings['ledger']/timings['bulk']:.1f}x")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        _benchmark()
    else:
        unittest.main()

