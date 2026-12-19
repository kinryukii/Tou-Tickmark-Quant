"""No vendor access. Exercise the actual bounded parquet opening projection."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage, t7_open_volume as volume


class OpeningVolumeTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.project = SimpleNamespace(data=Path(temp))
        self.at = datetime(2024, 7, 3, 13, 30, tzinfo=timezone.utc)
        self.day = self.at.date().isoformat()
        self.hours = {self.day: (self.at, self.at + timedelta(minutes=210))}
        self.panel = {"A": {self.day: ("q", 10, None, None, True)}}
        self.event = dict(kind="open", at=self.at.isoformat(), price=10, asset="A", currency="USD",
                          price_basis="as_traded", volume=None, known_at=(self.at + volume.DELAY).isoformat())
        self.row = dict(ts=self.at, session=self.day, cusip="A", quarter="q", source="syncster_archive",
                        open=10, high=11, low=9, close=10, volume=120)
        self.path = Path(temp) / "bars.parquet"
        self.tasks = {}
        self.enterContext(patch.object(volume, "provenance", return_value={}))
        self.enterContext(patch.object(volume, "_sources", return_value=self.tasks))

    def test_additional_minutes_do_not_override_or_sum(self):
        req = ("q", self.at, 10)
        bar = (10,11,9,10,200)
        extra = self.at,bar,"archive"
        item, _ = volume._select({},req,extra)
        self.assertEqual(item["volume"],200)
        self.assertTrue(item["supplemental_volume"])
        current = {"syncster":[((10,11,9,10,120),"original")]}
        self.assertEqual(volume._select(current,req,extra)[0]["volume"],120)
        conflicting = {"finnhub_archive":[(bar,"one"),(bar,"two")]}
        self.assertIsNone(volume._select(conflicting,req,extra)[0])
        self.assertIsNone(volume._select({},("q",self.at,100),extra)[0])
        with self.assertRaises(ValueError):
            volume._select({},req,(self.at+timedelta(minutes=1),bar,"wrong"))

    def project_bars(self, rows, key="cusip"):
        pq.write_table(pa.Table.from_pylist(rows), self.path, row_group_size=1)
        self.tasks[self.path.name] = (self.day, self.day, key, "A", storage.file_hash(self.path),
                                      volume.bars.stamp(self.path))
        return self.attach()

    def attach(self):
        tape = [self.event, dict(self.event, kind="close", at=self.hours[self.day][1].isoformat())]
        return volume.attach(self.project, volume.pipeline.CUTOFF, self.hours, tape, self.panel)

    def test_only_same_opening_and_raw_units(self):
        later = dict(self.row, ts=self.at+timedelta(minutes=1), volume=9999)
        actual, summary = self.project_bars([self.row, later, dict(self.row, cusip="B"),
                                            dict(self.row, quarter="other")])
        self.assertEqual(actual[0]["volume"], 120)
        self.assertEqual(actual[0]["volume_source"], "syncster")
        self.assertEqual(summary["covered"], 1)
        self.assertFalse(summary["paired_execution_eligible"])
        self.assertIsNone(actual[1]["volume"])
        self.assertIsNone(self.event["volume"])
        self.assertIsNone(self.project_bars([later])[0][0]["volume"])

    def test_ambiguous_scale_and_missing_never_imputed(self):
        for rows in ([self.row, self.row], [dict(self.row, open=9)], [dict(self.row, volume=0)],
                     [dict(self.row, volume=0.5)], [dict(self.row, source="unknown")]):
            tape, summary = self.project_bars(rows)
            self.assertIsNone(tape[0]["volume"])
            self.assertEqual(summary["missing"], 1)

    def test_registered_vendor_order_and_supplement_identity(self):
        primary = dict(self.row, source="finnhub_archive", volume=80)
        self.assertEqual(self.project_bars([self.row, primary])[0][0]["volume"], 80)
        row = dict(self.row, holding_cusip="A", traded_cusip="B")
        self.assertIsNone(self.project_bars([row], "holding_cusip")[0][0]["volume"])
        self.assertEqual(self.project_bars([dict(row, traded_cusip="A")], "holding_cusip")[0][0]["volume"], 120)

    def test_reject_premature_clock_wrong_digest_and_mixed_file(self):
        self.project_bars([self.row])
        self.tasks[self.path.name] = (*self.tasks[self.path.name][:4], "wrong", volume.bars.stamp(self.path))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.attach()
        with self.assertRaises(ValueError):
            self.project_bars([self.row, dict(self.row, session="2026-01-01", ts=self.at.replace(year=2026))])
        self.event["known_at"] = self.at.isoformat()
        with self.assertRaisesRegex(ValueError, "premature"):
            self.attach()
