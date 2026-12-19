"""Synthetic regression for T5's confirmed add-on opening reference."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage, t5_holding_features as holding


class AddOnOpeningTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.open = datetime(2025, 1, 8, 14, 30, tzinfo=timezone.utc)
        self.minute = int(self.open.timestamp()) // 60
        self.project = SimpleNamespace(data=self.root)
        self.plans = {}

    def source(self, version, bars):
        quarter = "quarter" + version
        folder = self.root / "raw" / "year=2025" / quarter
        folder.mkdir(parents=True)
        file = folder / "asset.parquet"
        rows = [dict(ts=at, session=at.date().isoformat(), cusip="asset", quarter=quarter,
                     source="synthetic", open=price, high=price + 3, low=price - 1,
                     close=price + 2, volume=40) for at, price in bars]
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, file, row_group_size=1)
        item = dict(asset="asset", quarter=quarter, year=2025,
                    size=file.stat().st_size, mtime_ns=file.stat().st_mtime_ns)
        plan = dict(source="syncster", raw_directory="raw", exclusive_cutoff="2026-01-01", files=[item])
        receipt = folder / "receipt.json"
        storage.write(receipt, dict(plan=version, year=2025, sources=[dict(item, sha256=storage.file_hash(file))]))
        self.plans[version] = plan, {2025: (receipt, storage.file_hash(receipt))}

    def prints(self):
        return holding._price_map(self.project, self.plans, 2025, {"asset": {self.minute}}, opening=True)

    def proof(self, quantity, basis):
        current = dict(quantity=str(quantity), cost_basis_usd=str(basis),
                       known_at=(self.open + timedelta(minutes=30)).isoformat())
        proof, gap = holding._fallback_proof(current, 2, (Decimal(10), Decimal(500)), self.open)
        self.assertEqual(gap, "")
        self.assertEqual(proof[0], "confirmed_add_on_open")
        return proof

    def test_positive_unique_open_and_account_receipt(self):
        self.source("a", [(self.open, 100.)])
        self.source("b", [(self.open, 100.), (self.open + timedelta(minutes=1), 700.)])
        candidates = self.prints()["asset", self.minute]
        self.assertEqual(candidates, {100.})
        # The candidate must be the opening price. The same minute's close differs.
        basis = Decimal(500) + Decimal(3) * Decimal(100) * Decimal("1.0005") * Decimal("1.00132")
        _, changes, observed, known = self.proof(13, basis)
        self.assertEqual((observed, known), (self.open, self.open + timedelta(minutes=30)))
        self.assertEqual(holding._confirmed_addition(candidates, changes), (100., ""))

    def test_disagreeing_frozen_opens_are_ambiguous(self):
        self.source("a", [(self.open, 100.)])
        self.source("b", [(self.open, 100.5)])
        value, gap = holding._confirmed_addition(self.prints()["asset", self.minute],
                                                 (Decimal(3), Decimal(300)))
        self.assertIsNone(value)
        self.assertEqual(gap, "add_on_opening_print_missing_or_ambiguous")

    def test_later_prints_cannot_supply_a_missing_open(self):
        self.source("a", [(self.open + timedelta(minutes=1), 100.),
                          (self.open + timedelta(minutes=389), 101.)])
        self.assertEqual(self.prints(), {})
        self.assertIsNone(holding._confirmed_addition(None, (Decimal(3), Decimal(300)))[0])

    def test_entire_mixed_cutoff_partition_is_refused(self):
        self.source("a", [(self.open, 100.), (self.open.replace(year=2026), 100.)])
        with self.assertRaisesRegex(ValueError, "out-of-bound"):
            self.prints()

    def test_inconsistent_share_or_cost_change_is_refused(self):
        expected = Decimal(3) * Decimal(100) * Decimal("1.0005") * Decimal("1.00132")
        for quantity, basis in [(12, Decimal(500) + expected),
                                (13, Decimal(500) + expected + 1),
                                (9, Decimal(500) + expected)]:
            with self.subTest(quantity=quantity, basis=basis):
                _, changes, _, _ = self.proof(quantity, basis)
                value, gap = holding._confirmed_addition({100.}, changes)
                self.assertIsNone(value)
                self.assertEqual(gap, "add_on_opening_price_or_share_conversion_not_corroborated")
