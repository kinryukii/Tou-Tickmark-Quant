import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tickmark import data, labels, storage, t1_samples, t6_fixture, t6_samples as t6


class TailSampleTests(unittest.TestCase):
    def test_split_and_first_vintage_reference_and_directional_missingness(self):
        dates = [f"2024-02-{d:02}" for d in range(1, 7)]
        clock = lambda day, hm: day + "T" + hm + ":00+00:00"
        sessions = {d: (clock(d, "14:30"), clock(d, "21:00"), clock(d, "21:05")) for d in dates}
        prices = {}
        for i, d in enumerate(dates):
            bar = dict(close=100 if i == 0 else 50, split_ratio=2 if i == 1 else 1,
                       high=54.5 if i == 1 else 51, low=47 if i == 1 else 49, published_at=clock(d, "21:01"))
            prices["A", d] = [bar]
        prices["A", dates[0]].append(dict(prices["A", dates[0]][0], close=200, published_at=clock(dates[1], "21:02")))
        prices["A", dates[1]].append(dict(prices["A", dates[1]][0], low=1, published_at=clock(dates[2], "21:02")))
        observed, maturity, _ = t6._realized(prices, "A", dates, sessions, 0)
        self.assertAlmostEqual(observed["downside"], -.06)
        self.assertAlmostEqual(observed["upside"], .09)
        self.assertEqual(maturity, clock(dates[-1], "21:01"))
        prices["A", dates[2]][0]["high"] = None
        observed, _, reason = t6._realized(prices, "A", dates, sessions, 0)
        self.assertEqual(set(observed), {"downside"})
        self.assertIn("incomplete", reason)

    def test_historical_baseline_excludes_unreleased_and_future_origins(self):
        def history(i):
            self.assertLessEqual(i, 19)
            return {"downside": -i / 100, "upside": i / 100}, ("later" if i == 19 else "before"), ""
        self.assertIsNone(t6._baselines(history, 24, "current")["downside"])
        values = t6._baselines(history, 24, "later")
        self.assertAlmostEqual(values["downside"], -.171)
        self.assertAlmostEqual(values["upside"], .171)

    def test_partial_day_uses_all_admitted_bars_ignores_gap_and_keeps_uncovered_members(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            t6_fixture._build(root)
            daily = storage.read(root / data.MANIFEST)
            day = daily["first_decision"]
            daily["last_decision"] = day
            part = next(p for p in daily["partitions"] if p["role"] == "prices")
            price_path = root / part["path"]
            with price_path.open(encoding="utf-8", newline="") as f:
                prices = list(csv.DictReader(f))
            for row in prices:
                for field in ("tri_open", "tri_close", "open_volume", "settle_at", "pay_at", "dividend_category",
                              "withholding_rate", "dividend_per_share"):
                    del row[field]
            with price_path.open("w", encoding="utf-8", newline="") as f:
                out = csv.DictWriter(f,fieldnames=prices[0].keys())
                out.writeheader()
                out.writerows(prices)
            part["sha256"] = storage.file_hash(price_path)
            storage.write(root / data.MANIFEST, daily)
            minute_file = root / t1_samples.T1_MINUTES
            manifest = storage.read(minute_file)
            del manifest["cash_basis"]
            manifest["daily_delivery_id"] = data._delivery_id(daily)
            asset = "SYN00"
            entry = next(p for p in manifest["partitions"] if p["asset"] == asset and p["first"] <= day <= p["last"])
            path = root / "美股分钟线" / entry["source"] / ("year="+day[:4]) / entry["quarter"] / (asset+".parquet")
            quotes = pq.ParquetFile(path).read().to_pylist()
            earliest = datetime.fromisoformat(day+"T14:30:00+00:00")
            template = next(q for q in quotes if q["session"] == day)
            for q in quotes:
                if q["session"] == day:
                    q.update(open=100., close=100., low=100., high=100.)
            quotes.append({**template,"ts":earliest,"open":10.,"high":10.,"low":10.,"close":10.})
            pq.write_table(pa.Table.from_pylist(sorted(quotes,key=lambda q:q["ts"])),path)
            entry["sha256"] = storage.file_hash(path)
            storage.write(minute_file, manifest)
            self.assertTrue(t6.preflight(root)["ready"])
            rows = t6.prepare_t6(root,block_size=7)
            row = next(r for r in rows if r["asset"] == asset)
            self.assertEqual((row["minute_window_bars"], row["minute_session_bars"]), (31,390))
            self.assertEqual(row["features"][t6.FEATURES.index("observed_minute_rms_return")],0.)
            self.assertEqual(row["features"][t6.FEATURES.index("minute_session_coverage")],31/390)
            self.assertTrue(any(r["features"] is None and r["downside"] is not None for r in rows))
            manifest["sources"]["syncster"]["publication_delay_seconds"] = 6*60
            storage.write(minute_file,manifest)
            delayed = next(r for r in t6.prepare_t6(root) if r["asset"]==asset)
            self.assertEqual(delayed["minute_window_bars"],30)
            manifest["sources"]["syncster"]["source_label"] = "incorrect feed"
            storage.write(minute_file,manifest)
            with self.assertRaisesRegex(ValueError,"source label"):
                t6.prepare_t6(root)

    def test_mixed_minute_partition_rejected_before_payload(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            t6_fixture._build(root)
            manifest = storage.read(root / t1_samples.T1_MINUTES)
            manifest["partitions"][0]["last_knowledge_date"] = "2026-01-01"
            storage.write(root / t1_samples.T1_MINUTES,manifest)
            with patch.object(t1_samples, "_verify_minute", side_effect=AssertionError("opened mixed partition")):
                with self.assertRaisesRegex(ValueError, "mixed-boundary"):
                    t6.prepare_t6(root)
