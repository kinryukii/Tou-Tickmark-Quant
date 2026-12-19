"""T4 all-eligible sample projection and causal-teacher coverage."""
from datetime import date, datetime, timezone
import unittest

import numpy as np

from tickmark.t4_intraday import _samples


DAY = "2024-01-03"
SAME_DAY = datetime(2024, 1, 3, 22, tzinfo=timezone.utc)
LATER_DAY = datetime(2024, 1, 4, 1, tzinfo=timezone.utc)


class _Plan:
    side = "buy"

    def __init__(self, outcomes, schedule=None, *, maturity=SAME_DAY):
        self.realtime = np.arange(len(outcomes), dtype=np.float64).reshape(-1, 1)
        self.schedule = np.arange(len(outcomes), dtype=int) if schedule is None else np.array(schedule)
        self.maturity = maturity
        self._values = outcomes

    def outcomes(self, indices):
        return np.array([(np.nan, np.nan, np.nan) if self._values[i] is None
                         else (self._values[i], 1.0, 0.0) for i in indices], dtype=np.float64)

class T4FullSamplesTests(unittest.TestCase):
    def test_all_non_terminal_candidates_enter_first_round_without_teacher(self):
        plan = _Plan([0, 5, 2, 9, 4, 5])
        features, y1, y2 = _samples(DAY, [plan])["buy"]
        np.testing.assert_array_equal(features[:, 0], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(y1, [-5, 3, -7, 5, -1])
        self.assertTrue(np.isnan(y2).all())
        self.assertEqual(features.dtype, np.dtype("float32"))
        self.assertEqual(y1.dtype, np.dtype("float64"))
        self.assertEqual(y2.dtype, np.dtype("float64"))

    def test_either_round_can_supply_an_independently_eligible_label(self):
        plan = _Plan([10, None, 20, 30, None], [1, 1, 3, 3, 4])
        scores = np.array([-1.0, -1.0, 1.0, -1.0, -1.0])
        features, y1, y2 = _samples(DAY, [plan], teachers={0: scores})["buy"]
        np.testing.assert_array_equal(features[:, 0], [0, 2])
        np.testing.assert_array_equal(y1, [np.nan, -10])
        np.testing.assert_array_equal(y2, [-10, np.nan])

    def test_unavailable_features_and_immature_labels_are_excluded(self):
        plan = _Plan([1, 2, 3, 4])
        plan.realtime[1, 0] = np.nan
        late = _Plan([5, 6, 7, 8], maturity=LATER_DAY)
        unknown = _Plan([9, 10, 11, 12], maturity=None)
        features, y1, _ = _samples(DAY, [late, plan, unknown])["buy"]
        np.testing.assert_array_equal(features[:, 0], [0, 2])
        np.testing.assert_array_equal(y1, [-1, -1])

    def test_legacy_grid_retains_calendar_stagger(self):
        plan = _Plan(list(range(55)))
        features, y1, y2 = _samples(DAY, [plan], step=15)["buy"]
        offset = date.fromisoformat(DAY).toordinal() % 15
        np.testing.assert_array_equal(features[:, 0], np.arange(offset, 54, 15))
        np.testing.assert_array_equal(y1, -np.ones(len(features)))
        self.assertTrue(np.isnan(y2).all())


if __name__ == "__main__":
    unittest.main()

