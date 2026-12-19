"""Synthetic release-chain, daily merge and A2 source-admission tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import daily_supplements as daily, storage, t6_a2_sources as a2


Q = "2014Q1"
DAY = "2014-05-16"


def bar(symbol, **overrides):
    return dict(dict(quarter=Q, date=DAY, end=DAY, holding_cusip=symbol,
                     traded_cusip=symbol, source="Yahoo Finance",
                     price_basis="vendor_split_adjusted", whole_day_membership_proven=True,
                     open=10.0, high=11.0, low=9.0, close=10.0, volume=50.0,
                     divCash=0.0, splitFactor=1.0), **overrides)


class DailySupplements(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base = self.root / "历史扩展"
        self.native = self.base / Q / "美股日线" / "全部来源日线.parquet"
        self.native.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([bar("A")]), self.native)
        self.missing = 20

    def release(self, rows, previous=None, tag="Yahoo代码沿革-v1"):
        folder = self.base / ("开发期日线补数-" + tag)
        path = folder / Q / "日线补充.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=pq.read_schema(self.native)), path)
        receipt = dict(
            schema="historical-raw-daily-supplement-v1", exclusive_market_session_cutoff="2026-01-01",
            historical_availability_certified=False, price_basis_certified=False,
            first_session=DAY, last_session=DAY, source=rows[0]["source"],
            inputs={Q: dict(native_daily=storage.file_hash(self.native))},
            outputs=[dict(path=path.relative_to(folder).as_posix(), rows=len(rows),
                          sha256=storage.file_hash(path))],
            result=dict(daily_expected=40, missing_before=self.missing, daily_added=len(rows),
                        missing_after=self.missing-len(rows)))
        self.missing -= len(rows)
        if previous:
            receipt["previous_release"] = dict(path=previous.relative_to(self.base).as_posix(),
                                                sha256=storage.file_hash(previous))
        receipt["delivery_id"] = storage.digest(receipt)
        output = folder / "补数验收.json"
        storage.write(output, receipt)
        return output

    def test_native_and_ordered_supplements_without_copying_or_promoting(self):
        self.assertEqual(daily.inventory(self.root), {Q: []})
        (self.base / ".开发期日线补数-Tiingo-v1.pending").mkdir()
        a = self.release([bar("B", whole_day_membership_proven=False)])
        first = daily.inventory(self.root)[Q]
        self.release([bar("C", source="Tiingo EOD", price_basis="source_ohlcv_basis_unconfirmed")],
                     previous=a, tag="Tiingo-v1")
        with self.assertRaisesRegex(ValueError, "changed after registration"):
            list(daily.merged_rows(self.root, Q, first))
        current = daily.inventory(self.root)[Q]
        rows = list(daily.merged_rows(self.root, Q, current))
        self.assertEqual([r["holding_cusip"] for r in rows], ["A", "B", "C"])
        self.assertIsNone(rows[0]["supplement_delivery_id"])
        self.assertFalse(rows[1]["whole_day_membership_proven"])
        self.assertEqual(rows[2]["price_basis"], "source_ohlcv_basis_unconfirmed")
        self.assertEqual([r["supplement_delivery_id"] for r in rows[1:]],
                         [item["delivery_id"] for item in current])
        keys = list(daily.merged_rows(self.root, Q, columns=["date"]))
        self.assertEqual(set(keys[0]), {"date", "supplement_delivery_id"})
        self.assertEqual(pq.ParquetFile(self.native).metadata.num_rows, 1)

    def test_conflict_rejected_before_first_row(self):
        self.release([bar("B"), bar("C", traded_cusip="A")])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            next(daily.merged_rows(self.root, Q, columns=["close"]))

    def test_cutoff_precedes_any_payload_access(self):
        self.release([bar("C", end="2015-02-03")])
        with patch.object(daily, "_project", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "cutoff"):
                next(daily.merged_rows(self.root, Q, cutoff="2015-01-01"))
            with self.assertRaisesRegex(ValueError, "cutoff"):
                daily.inventory(self.root, "2026-01-02")

    def test_receipt_predecessor_and_native_content_are_pinned(self):
        first = self.release([bar("B")])
        self.release([bar("C")], previous=first, tag="Yahoo代码沿革-v2")
        raw = first.read_bytes()
        first.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "predecessor"):
            daily.inventory(self.root)
        first.write_bytes(raw)
        pq.write_table(pa.Table.from_pylist([bar("A", open=9.5)]), self.native)
        with self.assertRaisesRegex(ValueError, "file changed"):
            next(daily.merged_rows(self.root, Q))

    def test_no_silent_invalid_basis_or_corrupted_payload(self):
        first = self.release([bar("B", price_basis="as_traded")])
        with self.assertRaisesRegex(ValueError, "price basis"):
            next(daily.merged_rows(self.root, Q))
        pq.write_table(pa.Table.from_pylist([bar("D")]), first.parent / Q / "日线补充.parquet")
        with self.assertRaisesRegex(ValueError, "file changed"):
            next(daily.merged_rows(self.root, Q))

    def test_real_a2_reader_on_synthetic_price_parts_preserves_frozen_input(self):
        first = self.release([bar("B", divCash=None, splitFactor=None),
                              bar("C", whole_day_membership_proven=False), bar("D")])
        self.release([bar("E", source="Tiingo EOD", price_basis="source_ohlcv_basis_unconfirmed")],
                     previous=first, tag="Tiingo-v1")
        part = dict(q=Q, kind="extension", name=self.native.relative_to(self.root).as_posix(),
                    actions=[], sha=storage.file_hash(self.native))
        assets = {name: i for i, name in enumerate("ABCDE")}
        days = [DAY]
        events = {(k, k): [(DAY, DAY, set())] for k in assets}
        spec = dict(files=[part], boundary_proofs={})
        args = (spec, days, assets, {Q: {k: i+1 for k, i in assets.items()}}, {DAY: Q})
        with patch.object(a2, "ROOT", self.root), patch.object(a2.early, "action_windows", return_value=events):
            old = a2.stock_panel(*args)
            self.assertEqual(old["status"][:, 0].tolist(), [6, 0, 0, 0, 0])
            # Supply only synthetic price parts to the real reader. No live
            # registry or production observation is needed to test its gates.
            extra = daily.inventory(self.root)[Q]
            rows = list(daily.merged_rows(self.root, Q, extra))
            self.assertEqual(len(rows), 5)
            added = [dict(part, name=p["path"], sha=p["sha256"]) for p in extra]
            raw = dict(spec, files=spec["files"] + added)
            current = a2.stock_panel(raw, *args[1:])
            self.assertEqual(current["status"][:, 0].tolist(), [6, 4, 0, 6, 3])
            self.assertEqual(current["cl"][0, 0], old["cl"][0, 0])
            self.assertEqual(a2.stock_panel(*args)["status"][:, 0].tolist(), [6, 0, 0, 0, 0])
            added[0]["sha"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Changed source"):
                a2.stock_panel(raw, *args[1:])
