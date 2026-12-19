import csv
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import t3_history


class HistoricalActionBoundaryTest(unittest.TestCase):
    def test_matching_duplicate_preserves_action_evidence_in_either_order(self):
        sessions = {day: (None, None, "") for day in ("2025-01-02", "2025-01-03")}
        for flags in ((False, True), (True, False)):
            with self.subTest(flags=flags):
                panel = t3_history.PricePanel(sessions)
                panel.put("example", "2025-01-02", 10, 10, 1, 0, 1, 2)
                for flag in flags:
                    panel.put("example", "2025-01-03", 5, 5, 1, 0, 1, 2, flag)
                panel.finish()
                self.assertEqual(panel.get(("example", "2025-01-03"))[0]["tri_segment_start"],
                                 "2025-01-03")

    def test_replay_breaks_only_the_unexplained_raw_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            first = date(2025, 1, 2)
            days = [first + timedelta(days=i) for i in range(105)
                    if (first + timedelta(days=i)).weekday() < 5]
            dates = [d.isoformat() for d in days]
            calendar = root / "training-input" / "calendar"
            calendar.mkdir(parents=True)
            with (calendar / f"{dates[0]}_{dates[-1]}_{dates[-1]}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("session", "open_at", "close_at", "decision_at"))
                for d in dates:
                    writer.writerow((d, d+"T14:30:00Z", d+"T21:00:00Z", d+"T21:05:00Z"))

            (root / "T3").mkdir()
            db = sqlite3.connect(root / "T3" / "sector-membership.sqlite3")
            try:
                db.execute("CREATE TABLE candidate_intervals(quarter,cusip,rank,start_utc,end_utc,status,benchmark)")
                for asset in ("no-ratio", "known-ratio"):
                    db.execute("INSERT INTO candidate_intervals VALUES(?,?,?,?,?,?,?)",
                               ("2024Q4", asset, 1, dates[0]+"T00:00:00Z", dates[-1]+"T00:00:00Z",
                                "single_sector", "XLK"))
                db.commit()
            finally:
                db.close()

            def parquet(path, rows):
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(rows), path)

            rows = []
            for asset, factor in (("no-ratio", 1.0), ("known-ratio", 2.0)):
                for i, (price, split) in enumerate(((10., 1.), (5., factor))):
                    rows.append(dict(date=days[i], cusip=asset, traded_cusip=asset,
                                     source="fixture", price_basis="as_traded", open=price, close=price,
                                     volume=100., splitFactor=split, divCash=0., dividend_event_ids="",
                                     split_event_id="event" if i else ""))
            parquet(root / "美股日线" / "2025" / "2024Q4.parquet", rows)
            parquet(root / "T1补充" / "美股ETF日线" / "tiingo-adj-open-close" / "XLK.parquet",
                    [dict(session=first, adj_open=10., adj_close=10.)])
            parquet(root / "T1补充" / "美股ETF企业行动" / "tiingo-eod" / "XLK.parquet",
                    [dict(ex_date=first, cash_per_share_usd=0., split_factor=1.)])

            t3_history.freeze(root)
            panel = t3_history.load(root)[-1]
            unknown = panel.get(("no-ratio", dates[1]))[0]
            confirmed = panel.get(("known-ratio", dates[1]))[0]
            self.assertEqual(unknown["tri_segment_start"], dates[1])
            self.assertEqual(confirmed["tri_segment_start"], dates[0])
            self.assertEqual(confirmed["tri_close"], 10.)
