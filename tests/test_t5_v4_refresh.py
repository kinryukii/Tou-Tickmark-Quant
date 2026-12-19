"""Only synthetic fixtures for active T3 forecasts used by T5."""
from datetime import datetime
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import t5_v4_refresh as refresh


class T3RefreshTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(asset="A", benchmark="XLK", sample_id="first",
                        decision_at="2024-03-08T21:05:00+00:00", feature_at="2024-03-08T21:05:00+00:00",
                        available_at="2024-03-11T13:30:00+00:00", end_at="2024-03-15T20:00:00+00:00",
                        EN34=-0.04, EN34_reason=None, Tree34=0.02, Tree34_reason=None)
        self.origin = "2024-03-07T21:05:00+00:00"

    def signal(self, row, check=None):
        return refresh._signal(row, "AB34", dict(EN34=.5, Tree34=.5), "fit", self.origin, check)

    def test_same_asset_nonwinner_and_fresh_only(self):
        score = self.signal(self.row)
        self.assertEqual(score["prediction"], -.01)
        panel = refresh.Panel([score])
        lookup = lambda stamp: panel.lookup(datetime.fromisoformat(stamp), "A", "XLK")
        self.assertIsNone(lookup("2024-03-11T09:29:00-04:00"))
        self.assertEqual(lookup("2024-03-11T09:30:00-04:00"), score)
        self.assertIsNone(lookup(self.row["end_at"]))
        self.assertIsNone(lookup("2024-03-18T14:30:00+00:00"))
        at = datetime.fromisoformat(self.row["available_at"])
        self.assertIsNone(panel.lookup(at, "B", "XLK"))
        self.assertIsNone(panel.lookup(at, "A", "XLI"))
        with self.assertRaises(ValueError):
            lookup("2024-03-11T14:30:00")
        with self.assertRaises(ValueError):
            lookup("2026-01-01T00:00:00+00:00")

    def test_future_change_cannot_revise_prior_review(self):
        earlier = self.signal(self.row)
        new = dict(self.row, decision_at="2024-03-11T20:05:00+00:00", sample_id="second",
                   available_at="2024-03-12T13:30:00+00:00", end_at="2024-03-18T20:00:00+00:00")
        for value in (2., -1.):
            later = self.signal(dict(new, EN34=value))
            panel = refresh.Panel([later, earlier])
            self.assertEqual(panel.lookup(datetime.fromisoformat("2024-03-11T19:00:00+00:00"), "A", "XLK"), earlier)
            self.assertEqual(panel.lookup(datetime.fromisoformat(new["available_at"]), "A", "XLK"), later)
        with self.assertRaises(ValueError):
            refresh.Panel([earlier, earlier])

    def test_missing_arm_no_substitution_and_clocks_fail_closed(self):
        missing = dict(self.row, Tree34=None, Tree34_reason="fit_support")
        self.assertIsNone(self.signal(missing))
        for change in ({"Tree34": None}, {"feature_at": self.row["available_at"]},
                       {"decision_at": "2024-03-06T19:00:00+00:00"},
                       {"end_at": "2026-01-02T21:00:00+00:00"}, {"Tree34": float("inf")}):
            with self.assertRaises(ValueError):
                self.signal(dict(self.row, **change))
        with self.assertRaises(ValueError):
            self.signal(self.row, check=0.4)
        single = refresh._signal(dict(self.row, benchmark="XLP", J=0., J_reason=None), "J",
                                 dict(J=1.), "fit", self.origin, 0.)
        self.assertEqual(single["prediction"], 0.)

    def test_verify_time_bounds_from_footer_before_reading_columns(self):
        def partition(values):
            data = pa.BufferOutputStream()
            pq.write_table(pa.table({k: pa.array([v], type=pa.string()) for k, v in values.items()
                                     if k in refresh.CLOCKS}), data)
            return pq.ParquetFile(pa.BufferReader(data.getvalue()))
        refresh._bounds(partition(self.row))
        refresh._bounds(partition(dict(self.row, feature_at=None)))
        with self.assertRaises(ValueError):
            refresh._bounds(partition(dict(self.row, end_at="2026-01-02T21:00:00+00:00")))
