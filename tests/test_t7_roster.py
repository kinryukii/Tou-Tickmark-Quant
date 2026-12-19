"""Synthetic checks for membership release, identity ambiguity and safe projected reads."""
import csv
from datetime import date
from pathlib import Path
import tempfile
import unittest

from tickmark import t7_roster as ro


class T7Roster(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def csv(self, path, fields, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def prep(self, year, q, days):
        lo, hi = ro.YEARS[year]
        path = self.root / "training-input" / "calendar" / f"{lo}_{hi}_{hi}.csv"
        self.csv(path, ["session", "open_at", "close_at"],
                 [dict(session=d, open_at=d+"T14:30:00Z", close_at=d+"T21:00:00Z") for d in days])
        data = []
        for i, ticker in enumerate(("SYN.A", "SYN-A", "OTHER")):
            asset = f"{i:09d}"
            data.append(dict(quarter=q,rank=i+1,cusip=asset,ticker=ticker,security_type="ordinary",
                             public_date=days[0],start=days[0],end=days[-1],source_accessions="synthetic",
                             traded_cusip_at_entry=asset,ticker_at_entry_source="fixture"))
        self.csv(self.root / ro.ROSTER_DIR / str(year) / (q+".csv"), ro.ROSTER_FIELDS, data)
        return data

    def test_release_and_exact_symbols(self):
        days = ["2020-02-18", "2020-02-19"]
        q = "2019Q4"
        rows = self.prep(2020,q,days)
        pieces = [dict(quarter=q,holding_cusip=r["cusip"],start=days[0],end=days[-1],traded_cusip=r["cusip"],
                       traded_ticker=r["ticker"],transition_source="") for r in rows]
        pieces[-1]["traded_ticker"] = pieces[0]["traded_ticker"]
        self.csv(self.root / ro.ROSTER_DIR / ro.SEGMENT_DIR / q / "security_segments.csv", ro.SEGMENT_FIELDS, pieces)
        panel = ro.load(self.root,*days)
        self.assertEqual(panel.sessions[days[0]].exclusion, "disclosure_boundary")
        self.assertEqual(set(panel.members_at(days[-1], days[-1]+"T15:00:00Z")), {"SYN-A"})
        self.assertEqual(len(panel.sessions[days[-1]].unmapped), 2)
        self.assertFalse(panel.members_at(days[-1], days[-1]+"T12:00:00Z"))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            ro.physical_inputs(self.root, days[0], "2026-01-01")

    def test_daily_projection_and_mixed_rowgroup_rejection(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        days = ["2021-02-16","2021-02-17"]
        q = "2020Q4"
        rows = self.prep(2021,q,days)
        path = self.root / ro.DAILY_DIR / "2021" / (q+".parquet")
        path.parent.mkdir(parents=True)
        def make(d, price):
            table = pa.table(dict(quarter=[q],date=[date.fromisoformat(d)],cusip=[rows[0]["cusip"]],
                traded_ticker=["SYN.A"],traded_cusip=[rows[0]["cusip"]],
                full_session_within_disclosure_window=[True], close=[price]))
            pq.write_table(table,path)
        make(days[1],10.)
        original = ro.input_identity(self.root,*days)
        make(days[1],55.)
        self.assertEqual(original,ro.input_identity(self.root,*days))
        panel = ro.load(self.root,*days)
        self.assertEqual(set(panel.sessions[days[-1]].assets), {"SYN.A"})
        self.assertEqual(len(panel.sessions[days[-1]].unmapped),2)
        make("2022-01-01",55.)
        self.assertEqual(ro.input_identity(self.root,*days)[path.relative_to(self.root).as_posix()]["status"],
                         "unproven_physical_date_bounds")
        self.assertFalse(ro.load(self.root,*days).sessions[days[-1]].assets)

