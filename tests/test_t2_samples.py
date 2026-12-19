"""Synthetic checks for industry hierarchy, shared minute scans and five-session labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tickmark import data, minutes, storage, t1_samples, t2_samples
from tickmark.t1_fixture import write_t1_fixture


def write_t2_fixture(root, decision_days=55):
    root = write_t1_fixture(root, decision_days=decision_days)
    daily = storage.read(root / data.MANIFEST)
    book = dict(schema=1, daily_delivery_id=data._delivery_id(daily), version="synthetic-sector-book-v1",
                published_at=daily["first_decision"] + "T00:00:00Z", evidence="artificial taxonomy",
                tech_sector="SYN_TECH", sectors={
                    name: dict(market="US", level="sector", parent="SPY")
                    for name in ("SYN_TECH", "SYN_OTHER")})
    storage.write(root / t2_samples.HIERARCHY, book)
    return root


class T2SamplesTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = write_t2_fixture(Path(temporary.name) / "fixture", decision_days=3)

    def test_hand_label_cutoff_and_block_invariance(self):
        pf = t2_samples.preflight(self.root)
        self.assertTrue(pf["ready"])
        rows = t2_samples.prepare_t2(self.root, block_size=7)
        self.assertEqual(rows, t2_samples.prepare_t2(self.root, block_size=32))
        self.assertEqual(len(rows), 6)
        _, _, sessions, _, prices = data._load(self.root, data.HARD_STOP)
        days = sorted(sessions)
        for row in rows:
            i = days.index(row["decision_at"][:10])
            obj, parent = row["asset"], row["benchmark"]
            self.assertEqual(parent, "SPY")
            own = prices[obj, days[i+5]][0]["tri_close"] / prices[obj, days[i+1]][0]["tri_open"] - 1
            benchmark = prices[parent, days[i+5]][0]["tri_close"] / prices[parent, days[i+1]][0]["tri_open"] - 1
            self.assertAlmostEqual(row["y"], own - benchmark)
            self.assertAlmostEqual(row["own_return"], own)
            self.assertAlmostEqual(row["parent_return"], benchmark)
            score = (prices[obj, days[i]][0]["tri_close"] / prices[obj, days[i-20]][0]["tri_close"]
                     - prices[parent, days[i]][0]["tri_close"] / prices[parent, days[i-20]][0]["tri_close"])
            self.assertAlmostEqual(row["simple_baseline"], score)
            features = dict(zip(pf["feature_names"], row["features"], strict=True))
            self.assertAlmostEqual(features["relative_return_20"], score)
            self.assertEqual(features["sector_" + obj], 1.)
            self.assertAlmostEqual(features["minute_member_coverage"], .25)
            self.assertLessEqual(row["features_available_at"], row["decision_at"])
            self.assertLessEqual(row["end_at"], row["label_available_at"])
            self.assertEqual(row["delivery_id"], pf["delivery_id"])

    def test_one_scan_per_partition_including_tech_parent(self):
        path = self.root / t2_samples.HIERARCHY
        book = storage.read(path)
        book["sectors"]["SYN_OTHER"].update(level="tech_subindustry", parent="SYN_TECH")
        storage.write(path, book)
        with patch.object(minutes, "_quotes", wraps=minutes._quotes) as scan:
            rows = t2_samples.prepare_t2(self.root)
        expected = t2_samples.preflight(self.root)["minute_partitions"]
        self.assertEqual(scan.call_count, expected)
        self.assertLess(scan.call_count, sum(row["minute_member_count"] for row in rows))
        day = {row["asset"]: row for row in rows[:2]}
        self.assertEqual(day["SYN_OTHER"]["benchmark"], "SYN_TECH")
        self.assertEqual(day["SYN_TECH"]["member_count"], 8)
        self.assertEqual(day["SYN_TECH"]["minute_member_count"], 2)
        self.assertEqual(day["SYN_OTHER"]["minute_member_count"], 1)
        t1 = next(row for row in t1_samples.prepare_t1(self.root) if row["asset"] == "SPY")
        self.assertEqual(t1["member_count"], day["SYN_TECH"]["member_count"])
        for actual, expected in zip(day["SYN_TECH"]["features"][4:10], t1["features"][-6:], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_standalone_hierarchy_uses_eligible_intersection_and_checks_explicit_links(self):
        path = self.root / t2_samples.HIERARCHY
        book = storage.read(path)
        del book["daily_delivery_id"]
        _, _, sessions, _, _ = data._load(self.root, data.HARD_STOP)
        all_rows = t2_samples.prepare_t2(self.root)
        decision_days = sorted({row["decision_at"][:10] for row in all_rows})
        book["effective_at"] = sessions[decision_days[1]][2]
        storage.write(path, book)
        pf = t2_samples.preflight(self.root)
        self.assertTrue(pf["ready"])
        self.assertEqual(pf["hierarchy_available_at"], book["effective_at"])
        rows = t2_samples.prepare_t2(self.root)
        self.assertEqual([row["sample_id"] for row in rows],
                         [row["sample_id"] for row in all_rows if row["decision_at"] >= book["effective_at"]])
        self.assertEqual(len(rows), 4)
        for link in (None, "another-frozen-daily-version"):
            storage.write(path, {**book, "daily_delivery_id": link})
            with patch.object(data, "_load", side_effect=AssertionError("observation read")):
                self.assertFalse(t2_samples.preflight(self.root)["ready"])
                with self.assertRaisesRegex(ValueError, "link does not match"):
                    t2_samples.prepare_t2(self.root)

    def test_late_minutes_leave_baseline_and_label(self):
        path = self.root / t1_samples.T1_MINUTES
        receipt = storage.read(path)
        receipt.pop("cash_basis")
        receipt["sources"]["syncster"]["publication_delay_seconds"] = 600
        storage.write(path, receipt)
        self.assertTrue(t2_samples.preflight(self.root)["ready"])
        rows = t2_samples.prepare_t2(self.root)
        self.assertTrue(all(row["features"] is None and row["simple_baseline"] is not None
                            and row["y"] is not None for row in rows))

    def test_reject_future_book_and_mismatched_parent_before_read(self):
        path = self.root / t2_samples.HIERARCHY
        book = storage.read(path)
        with patch.object(data, "_load", side_effect=AssertionError("observation read")):
            for update, error in (({"published_at": "2026-01-01T00:00:00Z"}, "eligible T2 decision"),
                                  ({"sectors": {"SYN_TECH": {"market": "US", "level": "sector",
                                                            "parent": "QQQ"}}}, "parent")):
                storage.write(path, {**book, **update})
                self.assertFalse(t2_samples.preflight(self.root)["ready"])
                with self.assertRaisesRegex(ValueError, error):
                    t2_samples.prepare_t2(self.root)
