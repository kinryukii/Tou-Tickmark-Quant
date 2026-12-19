"""T7 checks use deterministic artificial bars, a frozen early cutoff and PIT clocks."""
import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import data, t4_data, t4_fixture, t7_samples
from tickmark.fixture import _sessions


class T7SamplesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with patch.object(t4_fixture, "_sessions", return_value=_sessions(4)):
            t4_fixture._build(self.root)
        self.manifest = json.loads((self.root / data.MANIFEST).read_text(encoding="utf8"))
        self.spec = self.manifest["t4"]
        self.sidecar = self.root / "T7" / data.MANIFEST
        self.sidecar.parent.mkdir()

    def rows(self):
        gate = t7_samples.preflight(self.root)
        self.assertTrue(gate["ready"], gate["missing"])
        return list(t7_samples.iter_samples(self.root, delivery_id=gate["delivery_id"]))

    def test_complete_grid_and_prior_day(self):
        rows = self.rows()
        self.assertEqual(len(rows), 3 * 1 * 2)
        self.assertEqual([(r["decision_at"], r["asset"]) for r in rows],
                         sorted((r["decision_at"], r["asset"]) for r in rows))
        r = rows[0]
        self.assertEqual(r["volume_status"], "observed")
        self.assertEqual(r["asset_type"], "unknown")
        self.assertEqual(r["session_segment"], "opening")
        self.assertEqual(r["simple_baseline"], sum(1400 + i * 13 for i in range(30, 40)))
        self.assertEqual(r["y"], r["simple_baseline"] + 10 * 17)
        self.assertAlmostEqual(r["features"][0], math.log1p(sum(1400 + i * 13 for i in range(50))))
        self.assertEqual(r["features"][7], 30)
        self.assertEqual(r["decision_at"][11:16], "15:00")
        for row in rows:
            self.assertLessEqual(row["features_available_at"], row["decision_at"])
            self.assertLessEqual(row["baseline_available_at"], row["decision_at"])
            self.assertGreaterEqual(row["label_available_at"], row["end_at"])

    def test_future_shock_and_delayed_publication(self):
        self.spec["publication_delay_seconds"] = 60
        self.sidecar.write_text(json.dumps({**self.manifest, "t7": self.spec}), encoding="utf8")
        reference = self.rows()
        original = t4_data._session_bars
        def shock(*args, **kwargs):
            bars = original(*args, **kwargs)
            if bars and bars[0]["session"] == reference[0]["session"]:
                for bar in bars[30:40]:
                    bar["volume"] *= 4
            return bars
        with patch.object(t4_data, "_session_bars", side_effect=shock):
            changed = self.rows()
        r, other = reference[0], changed[0]
        self.assertEqual(r["features"][7], 29)
        self.assertEqual(r["features"], other["features"])
        self.assertEqual(r["simple_baseline"], other["simple_baseline"])
        self.assertEqual(4 * r["y"], other["y"])
        self.assertGreater(r["label_available_at"], r["end_at"])

    def test_zero_halt_missing_and_immaturity(self):
        pub = "2024-01-03T15:01:00+00:00"
        bars = [dict(status="zero", volume=0, published_at=pub) for _ in range(10)]
        label = t7_samples._label
        limit = "2024-01-04T00:00:00+00:00"
        self.assertEqual(label(bars, limit)[:2], (0, "zero"))
        for bar in bars:
            bar["status"] = "halt"
        self.assertEqual(label(bars, limit)[:2], (0, "halt"))
        bars[-1].update(status="observed", volume=17)
        self.assertEqual(label(bars, limit)[:2], (17, "observed"))
        self.assertIsNone(label(bars, pub)[0])
        bars[-1].update(status="missing", volume=None, published_at=None)
        self.assertEqual(label(bars, limit)[:2], (None, "missing"))
        self.assertIsNone(label([], limit)[0])

    def test_overlay_and_earlier_freeze_fail_before_observations(self):
        self.spec = {**self.spec, "execution": {"participation": .02}}
        overlay = dict(shared_delivery_id=data._delivery_id(self.manifest), t7=self.spec)
        self.sidecar.write_text(json.dumps(overlay), encoding="utf8")
        with patch.object(t4_data, "_tables", side_effect=AssertionError("read payload")):
            gate = t7_samples.preflight(self.root)
            self.assertEqual(gate["execution"], {"participation": .02})
            self.assertFalse(t7_samples.preflight(self.root, cutoff=self.manifest["last_decision"])["ready"])
            with self.assertRaisesRegex(ValueError, "changed"):
                next(t7_samples.iter_samples(self.root, delivery_id="stale"))
            overlay["shared_delivery_id"] = "bad"
            self.sidecar.write_text(json.dumps(overlay), encoding="utf8")
            self.assertFalse(t7_samples.preflight(self.root)["ready"])


    def test_reuse_digest_checks_daily_and_minute_dependencies(self):
        gate = t7_samples.preflight(self.root)
        with patch.object(t4_data, "_tables", side_effect=AssertionError("decoded rows")):
            self.assertEqual(t7_samples.verify_delivery(self.root, delivery_id=gate["delivery_id"]), gate["delivery_id"])
            daily = self.root / self.manifest["partitions"][0]["path"]
            original = daily.read_bytes()
            daily.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "digest"):
                t7_samples.verify_delivery(self.root, delivery_id=gate["delivery_id"])
            daily.write_bytes(original)
            self.spec["minute_parts"][0]["sha256"] = "0" * 64
            self.sidecar.write_text(json.dumps({**self.manifest, "t7": self.spec}), encoding="utf8")
            changed = t7_samples.preflight(self.root)
            with self.assertRaisesRegex(ValueError, "minute digest"):
                t7_samples.verify_delivery(self.root, delivery_id=changed["delivery_id"])

    def test_halt_notice_not_yet_published(self):
        feed = t7_samples._Session([dict(status="halt", volume=0, published_at="2024-01-03T15:12:00+00:00"),
                                    dict(status="observed", volume=9, published_at="2024-01-03T15:10:00+00:00")])
        self.assertEqual(feed.advance("2024-01-03T15:11:00+00:00"), "2024-01-03T15:10:00+00:00")
        self.assertEqual((feed.known, feed.volume), (1, 9))
        feed.advance("2024-01-03T15:12:00+00:00")
        self.assertEqual((feed.known, feed.volume), (2, 9))

    def test_disk_index_revisions_duplicates_and_cleanup(self):
        gate = t7_samples.preflight(self.root)
        day = self.manifest["first_decision"]
        original = t4_data._rows
        def revisions(path, part, columns):
            for row in original(path, part, columns):
                yield row
                if part["role"] == "prices" and row["asset"] == "SYNA" and row["session"] < day:
                    early = {**row, "published_at": day + "T14:59:00+00:00", "volume": 55}
                    yield early
                    yield {**early, "published_at": day + "T15:01:00+00:00", "volume": 99}
        def duplicates(path, part, columns):
            for row in original(path, part, columns):
                yield row
                if part["role"] == "prices":
                    yield row
        db = sqlite3.connect(self.root / "synthetic-scratch.sqlite")
        self.addCleanup(db.close)
        with patch.object(t4_data, "_rows", side_effect=revisions):
            rows = list(t7_samples.iter_samples(self.root, delivery_id=gate["delivery_id"], scratch_db=db))
        self.assertAlmostEqual(rows[0]["features"][0], math.log1p(55))
        self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='t7_daily'").fetchone())
        with patch.object(t4_data, "_rows", side_effect=duplicates):
            with self.assertRaisesRegex(ValueError, "duplicate daily vintage"):
                list(t7_samples.iter_samples(self.root, delivery_id=gate["delivery_id"], scratch_db=db))
        self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='t7_daily'").fetchone())
