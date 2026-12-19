import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage, t5_features, t5_history_minutes as hist


class HistoricalMinutesTest(unittest.TestCase):
    def test_equivalent_to_review_projection_with_one_minute_delay(self):
        opened = datetime(2023, 2, 1, 14, 30, tzinfo=timezone.utc)
        stamp = int(opened.timestamp()) // 60
        cal = np.asarray(["2023-02-01"]), np.asarray([stamp]), np.asarray([stamp + 90])
        data = np.asarray([[100+i, 102+i, 99+i, 101+i, 10 if i!=40 else 0] for i in range(90)], dtype=float)
        table = hist._project(cal,"A",data,np.zeros(90,dtype=bool)).to_pylist()
        self.assertTrue(table[0]["missing_reason"])
        self.assertEqual(table[1]["missing_reason"], "")
        rows = []
        for i, (op, hi, lo, close, volume) in enumerate(data):
            a = opened + timedelta(minutes=i)
            rows.append(dict(asset="A", session="2023-02-01", source="finnhub_archive", start_at=a.isoformat(),
                         end_at=(a+timedelta(minutes=1)).isoformat(), published_at=(a+timedelta(minutes=2)).isoformat(),
                         status="observed" if volume else "zero", open=op, high=hi, low=lo, close=close, volume=volume))
        expected = t5_features.minute_projection(asset="A", decision_at=opened+timedelta(hours=1),
                    session_open=opened, session_close=opened+timedelta(minutes=90), bars=rows,
                    source="finnhub_archive", clock_evidence="simulated-end-plus-one-minute",
                    vintage_evidence="synthetic historical replay")
        for field in ("minute_return_30m","minute_dollar_volume_30m"):
            self.assertAlmostEqual(table[1][field], expected[field])
        data[30] = np.nan
        self.assertEqual(hist._project(cal,"A",data,np.zeros(90,dtype=bool)).to_pylist()[1]["missing_reason"], "minute_missing")
        conflict = np.zeros(90,dtype=bool)
        conflict[54] = True
        self.assertEqual(hist._project(cal,"A",data,conflict).to_pylist()[1]["missing_reason"], "conflicting_archive_rows")

    def test_complete_primary_window_suppresses_only_matching_clock(self):
        opened = datetime(2021, 1, 4, 14, 30, tzinfo=timezone.utc)
        stamp = int(opened.timestamp()) // 60
        cal = np.array(["2021-01-04"]), np.array([stamp]), np.array([stamp + 120])
        bars = np.tile([10., 11., 9., 10., 20.], (120, 1))
        table = hist._project(cal, "A", bars, np.zeros(120, dtype=np.uint8))
        reason = np.zeros(120, dtype=np.uint8)
        reason[55] = 2
        self.assertEqual(hist._project(cal, "A", bars, reason).to_pylist()[1]["missing_reason"],
                         "invalid_archive_price_or_volume_units")
        def source(data, plan, item, calendar, matrix, rejected):
            matrix[:] = bars
            return dict(rows=120, rth_rows=120, size=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            share = root / "T5" / "historical-minutes" / "primary"
            share.mkdir(parents=True)
            path = share / "projection.parquet"
            pq.write_table(table.slice(0, 2), path)
            ref = dict(plan="primary", partitions=[dict(year=2021, path=path.name, sha256=storage.file_hash(path))])
            item = dict(year=2021, asset="A")
            found = []
            with patch.object(hist, "_calendar", return_value=cal), patch.object(hist, "_source", side_effect=source):
                summary = hist._compute(root, {"priority_source": ref}, [item], found.append)
            self.assertEqual((summary["priority_covered_rows"], summary["eligible_rows"]), (1, 1))
            self.assertEqual(found[0].to_pylist()[0]["decision_at"], opened + timedelta(minutes=90))

    def test_suffix_year_does_not_authorize_mixed_payload(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "minutes" / "year=2025" / "2025Q4" / "A.parquet"
            path.parent.mkdir(parents=True)
            dates = [datetime(y,1,1,tzinfo=timezone.utc) for y in (2025,2026)]
            rows = [(x,"A","2025Q4",x.date().isoformat()) for x in dates]
            table = pa.table(dict(ts=dates,cusip=["A","A"],quarter=["2025Q4"]*2,session=[r[3] for r in rows],
                             source=["test"]*2, **{k:[1.,1.] for k in ("open","high","low","close","volume")}))
            pq.write_table(table,path)
            item=dict(year=2025,quarter="2025Q4",asset="A",size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
            with patch.object(hist.storage,"file_hash",side_effect=AssertionError("payload read")), self.assertRaisesRegex(ValueError,"row group"):
                hist._source(Path(root),dict(raw_directory="minutes",exclusive_cutoff="2026-01-01"),item,None,None,None)

