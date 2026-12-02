import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import data
from tickmark.fixture import write_fixture


class DataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = write_fixture(Path(cls.tmp.name) / "source")
        cls.rows, cls.tape = data.prepare_t3(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def changed(self, role, transform):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "delivery"
        shutil.copytree(self.base, root)
        manifest = json.loads((root / data.MANIFEST).read_text())
        part = next(p for p in manifest["partitions"] if p["role"] == role)
        where = root / part["path"]
        with where.open(newline="") as handle:
            source = csv.DictReader(handle)
            fields, rows = source.fieldnames, list(source)
        updated = transform(rows)
        fields = list(dict.fromkeys([*fields, *(k for row in updated for k in row)]))
        with where.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(updated)
        if role == "universe":
            part["last_knowledge_date"] = max(r["published_at"][:10] for r in updated)
        part["sha256"] = hashlib.sha256(where.read_bytes()).hexdigest()
        (root / data.MANIFEST).write_text(json.dumps(manifest))
        return root

    def test_manifest_only_and_cutoff_guard(self):
        with patch.object(data, "_rows", side_effect=AssertionError):
            self.assertTrue(data.preflight(self.base)["ready"])
            self.assertFalse(data.preflight(self.base, cutoff="2024-09-01")["ready"])
        with self.assertRaises(ValueError):
            data.preflight(self.base, cutoff="2027-01-01")
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(data.preflight(empty)["status"], "waiting_for_data")

    def test_chunk_and_calendar_reference(self):
        other = data.build_t3(self.base, block_size=1)
        self.assertEqual(other, self.rows)
        self.assertEqual(len(other), 175 * 8)
        self.assertTrue(all(len(row["features"]) == 8 for row in other))
        first = other[0]
        peers = [r for r in self.tape if r["asset"] == "SYN_TECH"]
        stock = [r for r in self.tape if r["asset"] == first["asset"]]
        def reference(tape):
            buy = next(r["price"] for r in tape if r["at"] == first["available_at"])
            sell = next(r["price"] for r in tape if r["at"] == first["end_at"])
            return sell / buy - 1
        self.assertAlmostEqual(first["y"], reference(stock) - reference(peers))
        after_decision = [r for r in stock if first["decision_at"] < r["at"] <= first["end_at"]]
        self.assertEqual(sum(r["kind"] == "open" for r in after_decision), 5)
        self.assertGreater(first["label_available_at"], first["end_at"])
        self.assertTrue(any(not r["trade_eligible"] for r in other))
        self.assertTrue({"SPY", "QQQ"}.issubset({r["asset"] for r in self.tape}))

    def test_future_outage_retains_decision(self):
        sample = self.rows[0]
        asset, end = sample["asset"], sample["end_at"][:10]
        root = self.changed("prices", lambda rows: [
            r for r in rows if (r["asset"], r["session"]) != (asset, end)])
        before = data.build_t3(root)[0]
        self.assertEqual(sample["sample_id"], before["sample_id"])
        self.assertEqual(sample["features"], before["features"])
        self.assertIsNone(before["missing_reason"])
        self.assertIsNone(before["y"])
        self.assertIn("missing realized price", before["label_missing_reason"])

    def test_late_revision_and_membership(self):
        sample = self.rows[0]
        def revise(rows):
            original = next(r for r in rows if r["asset"] == sample["asset"]
                            and r["session"] == sample["decision_at"][:10])
            late = dict(original, published_at=original["session"] + "T22:00:00+00:00",
                        tri_close=str(float(original["tri_close"]) * 1.1),
                        close=str(float(original["close"]) * 1.1))
            return rows + [late]
        root = self.changed("prices", revise)
        revised = data.build_t3(root)
        self.assertEqual(sample["features"], revised[0]["features"])
        self.assertNotEqual(self.rows[8]["features"], revised[8]["features"])
        later = self.changed("universe", lambda rows: [
            dict(r, published_at=sample["decision_at"][:10] + "T22:00:00+00:00")
            if r["asset"] == sample["asset"] else r for r in rows])
        result = data.build_t3(later)
        self.assertNotIn(sample["sample_id"], {r["sample_id"] for r in result})
        self.assertIn(self.rows[8]["sample_id"], {r["sample_id"] for r in result})

    def test_unknown_adjustment_blocks_account(self):
        def bad(rows):
            rows[0]["price_basis"] = "vendor_split_adjusted"
            return rows
        root = self.changed("prices", bad)
        with self.assertRaisesRegex(ValueError, "execution prices"):
            data.prepare_t3(root)

    def test_native_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = json.loads((self.base / data.MANIFEST).read_text())
            native_bar, native_members = [], []
            for part in manifest["partitions"]:
                role = part["role"]
                parent = root / "training-input" / role
                parent.mkdir(parents=True)
                name = "_".join(part[k] for k in ("first", "last", "last_knowledge_date")) + ".csv"
                with (self.base / part["path"]).open(newline="") as src:
                    rows = list(csv.DictReader(src))
                if role == "universe":
                    for r in rows:
                        r["native_quarter"] = "SYN"
                        native_members.append(dict(quarter="SYN", cusip=r["asset"], start=r["valid_from"],
                                                   end=r["valid_to"], rank=r["rank"], public_date=r["valid_from"]))
                if role == "prices":
                    for r in rows:
                        r["native_quarter"] = "SYN"
                        native_bar.append(dict(quarter="SYN", cusip=r["asset"], date=r["session"],
                                               open=r.pop("open"), close=r.pop("close"),
                                               volume=r.pop("volume"), price_basis="as_traded"))
                with (parent / name).open("w", newline="") as out:
                    w = csv.DictWriter(out, fieldnames=rows[0].keys())
                    w.writeheader()
                    w.writerows(rows)
            for role, rows in (("native_daily", native_bar), ("native_roster", native_members)):
                dest = root / "training-input" / role
                dest.mkdir()
                with (dest / "2024-01-02_2024-12-31_2024-12-31.csv").open("w", newline="") as out:
                    w = csv.DictWriter(out, fieldnames=rows[0].keys())
                    w.writeheader()
                    w.writerows(rows)
            data.freeze_delivery(root, first_decision=manifest["first_decision"],
                                 last_decision=manifest["last_decision"], cutoff="2025-01-01",
                                 version="adapter-roundtrip")
            joined, tape = data.prepare_t3(root)
            self.assertEqual([r["y"] for r in joined], [r["y"] for r in self.rows])
            self.assertEqual(tape, self.tape)

    def test_action_reconciliation(self):
        sample = self.rows[0]
        event_day = sample["available_at"][:10]
        def split_and_dividend(rows):
            first = next(r for r in rows if r["asset"] == sample["asset"] and r["session"] == event_day)
            price_after_split = float(first["open"]) / 2
            gross = 1 + 1 / price_after_split
            for r in rows:
                if r["asset"] == sample["asset"] and r["session"] >= event_day:
                    r["open"] = str(float(r["open"]) / 2)
                    r["close"] = str(float(r["close"]) / 2)
                    r["tri_open"] = str(float(r["tri_open"]) * gross)
                    r["tri_close"] = str(float(r["tri_close"]) * gross)
                    if r["session"] == event_day:
                        r.update(split_ratio="2", dividend_per_share="1", ex_at=sample["available_at"],
                                 pay_at=sample["end_at"], dividend_category="ordinary_us", withholding_rate="0.10")
            return rows
        root = self.changed("prices", split_and_dividend)
        rows, tape = data.prepare_t3(root)
        self.assertAlmostEqual(rows[0]["y"], sample["y"])
        event = next(e for e in tape if e["at"] == sample["available_at"] and e["asset"] == sample["asset"])
        self.assertEqual((event["split_ratio"], event["dividend_per_share"], event["withholding_rate"]),
                         (2, 1, .1))
        self.assertAlmostEqual(event["price"], sample["execution_price"] / 2)
        def wrong(rows):
            rows = split_and_dividend(rows)
            next(r for r in rows if r["asset"] == sample["asset"] and r["session"] == event_day)["split_ratio"] = "1"
            return rows
        with self.assertRaisesRegex(ValueError, "total return"):
            data.prepare_t3(self.changed("prices", wrong))

    def test_bounded_minute_statuses(self):
        from datetime import datetime, timedelta
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tickmark.minutes import read_minutes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "syncster" / "year=2024" / "2023Q4"
            dest.mkdir(parents=True)
            clock = datetime.fromisoformat("2024-01-02T14:30:00+00:00")
            bars = []
            for offset, volume in ((1, 120), (2, 0), (5, 20)):
                bars.append(dict(ts=clock+timedelta(minutes=offset), session="2024-01-02", cusip="ABC",
                                 quarter="2023Q4", source="fixture", open=10., high=11., low=9., close=10., volume=volume))
            pq.write_table(pa.Table.from_pylist(bars), dest / "ABC.parquet", row_group_size=2)
            last = (clock+timedelta(minutes=5)).isoformat()
            args = dict(source="syncster", quarter="2023Q4", asset="ABC",
                        start=clock.isoformat(), end=last, bar_label="end", clock_evidence="fixture",
                        sessions={"2024-01-02":{"open_at":clock.isoformat(), "close_at":last}},
                        halt_intervals=[((clock+timedelta(minutes=3)).isoformat(),
                                         (clock+timedelta(minutes=4)).isoformat(), "test exchange notice")])
            stream = list(read_minutes(root, **args, block_size=1))
            self.assertEqual(stream, list(read_minutes(root, **args, block_size=8)))
            self.assertEqual([r["status"] for r in stream], ["observed", "zero", "missing", "halt", "observed"])
            self.assertIsNone(stream[2]["volume"])
            self.assertIsNone(stream[0]["published_at"])
            with self.assertRaisesRegex(ValueError, "minute window"):
                list(read_minutes(root, **args, cutoff="2024-01-02"))
            with self.assertRaisesRegex(ValueError, "evidence"):
                list(read_minutes(root, **{**args, "clock_evidence": None}))

    def test_false_manifest_dates_rejected_before_payload(self):
        paths = ["美股日线/2026/2025Q3.csv", "syncster/year=2026/2025Q3/ABC.parquet",
                 "training-input/prices/2024-01-02_2025-02-01_2025-02-01.csv"]
        for path in paths:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "copy"
                shutil.copytree(self.base, root)
                m = json.loads((root / data.MANIFEST).read_text())
                part = next(p for p in m["partitions"] if p["role"] == "prices")
                part["path"] = path
                dest = root / path
                dest.parent.mkdir(parents=True)
                dest.touch()
                (root / data.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
                with patch.object(data, "_rows", side_effect=AssertionError("payload opened")):
                    self.assertFalse(data.preflight(root)["ready"])
                    with self.assertRaisesRegex(ValueError, "physical"):
                        data.build_t3(root)
        data._check_location(Path("美股日线/2024/2023Q4.parquet"), part, "2025-01-01")

    def test_derive_contiguous_tri_and_stop_on_gap(self):
        def raw_only(rows):
            for r in rows:
                if r["asset"] == "SYN00":
                    r.update(tri_open="", tri_close="", price_source="same unadjusted feed")
            return rows
        actual = data.build_t3(self.changed("prices", raw_only))
        self.assertEqual(len(actual), len(self.rows))
        for a, b in zip(actual, self.rows):
            self.assertAlmostEqual(a["y"], b["y"], places=11)
        def drop(rows):
            rows = raw_only(rows)
            return [r for r in rows if (r["asset"], r["session"]) != ("SYN00", self.rows[0]["available_at"][:10])]
        with self.assertRaisesRegex(ValueError, "anchor required"):
            data.build_t3(self.changed("prices", drop))
        def invalid_tax(rows):
            r = rows[0]
            r.update(dividend_per_share="1", ex_at=r["session"] + "T14:30:00+00:00",
                     pay_at=r["session"] + "T22:00:00+00:00", dividend_category="us_ordinary_treaty",
                     withholding_rate=".30")
            return rows
        with self.assertRaisesRegex(ValueError, "withholding must equal"):
            data.build_t3(self.changed("prices", invalid_tax))
