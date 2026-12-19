"""Synthetic checks for the T1 shared daily/minute adapter."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tickmark import data, storage, t1_samples
from tickmark.t1_fixture import write_t1_fixture


class T1SampleTests(unittest.TestCase):
    def test_dual_frequency_windows_and_chunk_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = write_t1_fixture(Path(temporary) / "fixture", 3)
            self.assertTrue(t1_samples.preflight(root)["ready"])
            parts = t1_samples.preflight(root)["minute_partitions"]
            with patch.object(t1_samples.minutes, "_quotes", wraps=t1_samples.minutes._quotes) as scans, \
                    patch.object(t1_samples, "_verify_minute", wraps=t1_samples._verify_minute) as digests:
                rows = t1_samples.prepare_t1(root, block_size=7)
                self.assertEqual((scans.call_count, digests.call_count), (parts, parts))
            self.assertEqual(rows, t1_samples.prepare_t1(root, block_size=31))
            self.assertEqual(len(rows), 12)
            first_day = {r["asset"]: r for r in rows[:4]}
            self.assertEqual(set(first_day), {"SPY", "QQQ", "SYN_TECH", "SYN_OTHER"})
            market = first_day["SPY"]
            self.assertEqual((market["member_count"], market["minute_member_count"]), (8, 2))
            self.assertEqual(first_day["SYN_TECH"]["minute_member_count"], 1)
            self.assertEqual(market["features"][-1], .25)
            self.assertEqual(len(market["features"]), len(t1_samples.FEATURES))
            self.assertGreater(market["features"][-2], 0)
            self.assertLessEqual(market["features_available_at"], market["decision_at"])
            self.assertLessEqual(market["end_at"], market["label_available_at"])
            own, relative = [list(t1_samples.output_rows(rows, key))[0] for key in t1_samples.OUTPUTS]
            self.assertEqual(own["y"], relative["y"])
            self.assertNotEqual(own["label_version"], relative["label_version"])
            _, _, sessions, _, prices = data._load(root, data.HARD_STOP)
            days = sorted(sessions)
            expected = (prices[own["asset"], days[65]][0]["tri_close"] /
                        prices[own["asset"], days[61]][0]["tri_open"] - 1)
            self.assertAlmostEqual(own["y"], expected)

    def test_delayed_minutes_keep_the_row_and_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = write_t1_fixture(Path(temporary) / "fixture", 1)
            path = root / t1_samples.T1_MINUTES
            receipt = storage.read(path)
            receipt["sources"]["syncster"]["publication_delay_seconds"] = 360
            storage.write(path, receipt)
            rows = t1_samples.prepare_t1(root)
            self.assertTrue(all(r["features"] is None and r["own_return"] is not None for r in rows))
            self.assertTrue(all("last-30-minute" in r["missing_reason"] for r in rows))

    def test_mixed_boundary_rejected_before_payload_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = write_t1_fixture(Path(temporary) / "fixture", 1)
            path = root / t1_samples.T1_MINUTES
            receipt = storage.read(path)
            receipt["partitions"][0]["last_knowledge_date"] = data.HARD_STOP
            storage.write(path, receipt)
            with patch.object(data, "_load", side_effect=AssertionError), patch.object(storage, "file_hash", side_effect=AssertionError):
                self.assertFalse(t1_samples.preflight(root)["ready"])
                with self.assertRaisesRegex(ValueError, "mixed-boundary"):
                    t1_samples.prepare_t1(root)

    def test_additional_provider_requires_pit_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = write_t1_fixture(Path(temporary) / "fixture", 1)
            path = root / t1_samples.T1_MINUTES
            receipt = storage.read(path)
            (root / "美股分钟线" / "syncster").rename(root / "美股分钟线" / "tiingo_consolidated")
            profile = receipt["sources"].pop("syncster")
            receipt["sources"]["tiingo_consolidated"] = profile
            for part in receipt["partitions"]:
                part["source"] = "tiingo_consolidated"
            storage.write(path, receipt)
            self.assertTrue(all(r["features"] for r in t1_samples.prepare_t1(root)))
            profile["vintage_evidence"] = ""
            storage.write(path, receipt)
            with patch.object(data, "_load", side_effect=AssertionError):
                self.assertFalse(t1_samples.preflight(root)["ready"])
                with self.assertRaisesRegex(ValueError, "vintage"):
                    t1_samples.prepare_t1(root)

    def test_gross_labels_skip_account_fields_and_still_verify_actions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = write_t1_fixture(Path(temporary) / "fixture", 1)
            original = data._rows
            invalidate_action = False

            def projected(path, part, fields=None):
                if part["role"] == "prices":
                    self.assertFalse(data.ACCOUNT_PRICE_FIELDS.intersection(fields))
                for row in original(path, part, fields):
                    if invalidate_action and part["role"] == "prices":
                        row["split_ratio"] = 2
                        row["ex_at"] = row["published_at"]  # Too late for the effective open.
                    yield row

            with patch.object(data, "_rows", side_effect=projected):
                rows = t1_samples.prepare_t1(root)
                self.assertTrue(all(r["own_return"] is not None for r in rows))
                invalidate_action = True
                with self.assertRaisesRegex(ValueError, "ex-event time"):
                    t1_samples.prepare_t1(root)

    def test_wrong_feed_or_digest_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = write_t1_fixture(Path(temporary) / "fixture", 1)
            path = root / t1_samples.T1_MINUTES
            receipt = storage.read(path)
            receipt["sources"]["syncster"]["source_label"] = "another synthetic feed"
            storage.write(path, receipt)
            with self.assertRaisesRegex(ValueError, "row feed differs"):
                t1_samples.prepare_t1(root)
            receipt["partitions"][0]["sha256"] = "0"*64
            storage.write(path, receipt)
            with self.assertRaisesRegex(ValueError, "frozen digest"):
                t1_samples.prepare_t1(root)
