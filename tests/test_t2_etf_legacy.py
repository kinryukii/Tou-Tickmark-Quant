import unittest
from datetime import date, timedelta

import numpy as np

from tickmark import t2_etf_legacy


class T2LegacyETFBridgeTests(unittest.TestCase):
    def fixture(self):
        sessions = tuple((date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(95))
        calendar = {d: (d+"T14:30:00+00:00", d+"T21:00:00+00:00", d+"T21:05:00+00:00")
                    for d in sessions}
        close = 100.0 * np.exp(np.arange(len(sessions))[:, None] * [.0001, .001])
        archive = {"sessions": sessions, "symbols": ("SPY", "XLK"),
                   "decision_at": tuple(calendar[d][2] for d in sessions),
                   "adjusted_open": close.copy() * .99, "adjusted_close": close,
                   "raw_close": np.full_like(close, 100), "volume": np.full_like(close, 1000),
                   "volume_source": np.ones(close.shape, dtype=np.uint8)}
        return archive, calendar

    def test_target_maturity_and_feature_time(self):
        archive, calendar = self.fixture()
        samples = list(t2_etf_legacy._samples(archive, calendar, "2026-01-01"))
        example = samples[65]
        days = archive["sessions"]
        opened, closed = archive["adjusted_open"], archive["adjusted_close"]
        expected = closed[70, 1] / opened[66, 1] - closed[70, 0] / opened[66, 0]
        self.assertAlmostEqual(example["y"], expected)
        self.assertEqual(example["features_available_at"], calendar[days[65]][0])
        self.assertEqual(example["available_at"], calendar[days[66]][0])
        self.assertEqual(example["end_at"], calendar[days[70]][1])
        self.assertEqual(example["label_available_at"], calendar[days[71]][0])
        self.assertAlmostEqual(example["features"][0], np.exp(.005)-np.exp(.0005))
        self.assertAlmostEqual(example["features"][3], 0)

    def test_future_changes_and_turnover_source_boundary(self):
        archive, calendar = self.fixture()
        create = t2_etf_legacy._samples
        first = list(create(archive, calendar, "2026-01-01"))[65]
        archive["adjusted_close"][70, 1] *= 1.5
        changed = list(create(archive, calendar, "2026-01-01"))[65]
        self.assertEqual(first["features"], changed["features"])
        self.assertNotEqual(first["y"], changed["y"])
        archive["volume_source"][50, 1] = 2
        stopped = list(create(archive, calendar, "2026-01-01"))[65]
        self.assertIsNone(stopped["features"])
        self.assertEqual(stopped["simple_baseline"], first["simple_baseline"])
        self.assertEqual(stopped["y"], changed["y"])

    def test_reject_protected_archive_before_row_construction(self):
        archive, calendar = self.fixture()
        with self.assertRaisesRegex(ValueError, "development sessions"):
            next(t2_etf_legacy._samples(archive, calendar, "2025-01-30"))
