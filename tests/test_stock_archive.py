"""Small synthetic tests of the shared, read-only stock archive and T4 admission."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import minute_supplements as ms, stock_archive as archive, storage, t4_wide_bars as t4

DAY = "2025-01-02"
ID = "123456789"
Q = "2024Q3"


class StockArchiveTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        parent = self.root / "美股分钟线" / "开发期分钟补数-2025-Tiingo全年核对-v1"
        self.receipt = parent / "补数验收.json"
        self.path = parent / "year=2025" / "日内一分钟行情.parquet"
        self.path.parent.mkdir(parents=True)
        self.bar = dict(session=DAY, quarter=Q, holding_cusip=ID, traded_cusip=ID, open=10.,
                        high=11., low=9., close=10., volume=30, ts=datetime(2025, 1, 2, 14, 30, tzinfo=timezone.utc),
                        source="Tiingo 24x5 consolidated intraday")
        self.encode([self.bar])

    def encode(self, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.path)
        self.obj = dict(schema=ms.FULL, delivery_id="synthetic", first_session=DAY, last_session=DAY,
                        exclusive_market_session_cutoff="2026-01-01",
                        outputs=[dict(path="year=2025\\日内一分钟行情.parquet", rows=len(rows),
                                      sha256=storage.file_hash(self.path))])
        storage.write(self.receipt, self.obj)

    def test_t4_real_loader_alias_and_no_splicing(self):
        files, receipts = ms.discover(self.root)
        self.assertEqual(receipts, [self.receipt])
        f = self.path
        entry = [f.relative_to(self.root).as_posix(), DAY, DAY, "holding_cusip", None,
                 files[f], t4.stamp(f), True]
        out, counts = {}, Counter()
        with mock.patch.object(t4.w, "LAYOUT", data=self.root):
            t4.load_source(5, entry, [DAY], {(DAY, ID): (0, Q, "X")}, {
                DAY: (int(self.bar["ts"].timestamp()) * 1000000, 390)}, {ID}, out, counts)
        self.assertEqual(t4.VENDORS[out[0][1]], "tiingo_24x5")
        self.assertEqual(out[0][2], 5)
        extra = archive._files_by_day(self.root, files, {})
        base = extra[archive.KEY].assign(minutes=1, minute_file="existing", minute_source="syncster")
        self.assertEqual(archive._select(base, extra).minute_file.item(), "existing")
        base["minutes"] = 0
        self.assertEqual(archive._select(base, extra).minute_source.item(), "tiingo_24x5")

    def test_damaged_receipt_and_future_rejected_before_read(self):
        self.obj["outputs"][0]["sha256"] = "a" * 64
        storage.write(self.receipt, self.obj)
        with self.assertRaisesRegex(ValueError, "supplier receipt"):
            ms.discover(self.root)
        self.encode([dict(self.bar, ts=datetime(2026, 1, 1, tzinfo=timezone.utc))])
        with mock.patch.object(ms.hashlib, "file_digest") as digest:
            with self.assertRaisesRegex(ValueError, "outside receipt"):
                ms.discover(self.root)
            digest.assert_not_called()
        self.encode([self.bar, self.bar])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            archive._files_by_day(self.root, ms.discover(self.root)[0], {})

    def test_stock_lookup_preserves_shared_pointer_and_validates_raw(self):
        shared = self.root / archive.BASE
        shared.mkdir()
        parent = shared / "parent.json"
        storage.write(parent, {"synthetic": True})
        original = dict(path=parent.relative_to(self.root).as_posix(), sha256=storage.file_hash(parent))
        pointer = shared / archive.INDEX
        storage.write(pointer, dict(schema="tickmark-shared-data-index-v1", current=original))
        daily = self.root / "daily.parquet"
        pq.write_table(pa.Table.from_pylist([dict(date=datetime.fromisoformat(DAY).date(),
            quarter=Q, cusip=ID, traded_cusip=ID, close=11.)]), daily)
        rel = self.path.relative_to(self.root).as_posix()
        row = dict(quarter=Q, session=DAY, holding_cusip=ID, traded_cusip=ID, daily_file=daily.name,
                   minute_file=rel, minutes=1, expected=390, whole_day=True, minute_source="tiingo_24x5")
        meta = dict(schema=archive.SCHEMA, cutoff=archive.CUTOFF, counts=dict(stock_days=1),
                    sources={daily.name: storage.file_hash(daily), rel: storage.file_hash(self.path)})
        table = pd.DataFrame([row])
        key, new = archive.publish(self.root, meta, table)
        self.assertTrue(new)
        self.assertEqual(archive.publish(self.root, meta, table), (key, False))
        self.assertEqual(storage.read(pointer)["current"], original)
        reader = archive.StockArchive(self.root)
        result, price, bars = reader.day(DAY, ID)
        self.assertEqual((result, price.num_rows, bars.num_rows), (row, 1, 1))
        with self.assertRaises(ValueError):
            reader.day("2026-01-01", ID)
        self.encode([dict(self.bar, volume=9)])
        with self.assertRaisesRegex(ValueError, "Changed archive payload"):
            reader.day(DAY, ID)
