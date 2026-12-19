"""Check historical T4 clocks, sparse eligibility and the fitted public entry."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import pipeline, storage, t4, t4_data
from tickmark.data import MANIFEST
from tickmark.layout import Layout
from tickmark.resources import JobMeter
from tickmark.t4_fixture import write_fixture


class HistoricalReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.layout = Layout(*(base / k for k in ("source", "data", "training", "results", "analysis", "formal")))
        self.enterContext(patch.object(pipeline, "LAYOUT", self.layout))
        self.root = write_fixture(self.layout.path("training", "engineering", "fixtures", "t4-replay"))
        self.spec = storage.read(self.root / MANIFEST)
        rules = self.spec["t4"]
        rules["evidence_mode"] = "historical_bar_proxy"
        rules["historical_rules"] = {k: "synthetic replay convention" for k in t4_data.HISTORICAL_RULES}
        rules["evidence"] = {k: rules["evidence"][k] for k in ("complete_exchange_calendar","pit_13f_identity_membership")}
        self.replay = self.root / "T4" / t4_data.REPLAY_MANIFEST
        self.replay.parent.mkdir()
        self.save()

    def save(self):
        storage.write(self.replay, self.spec)

    def test_uncertified_manifest_cannot_enter_strict_research(self):
        storage.write(self.root / MANIFEST, self.spec)
        self.assertFalse(t4_data.preflight(self.root)["ready"])
        self.assertTrue(t4_data.preflight(self.root, historical_replay=True)["ready"])
        del self.spec["t4"]["historical_rules"]["minute_revisions"]
        self.save()
        self.assertFalse(t4_data.preflight(self.root, historical_replay=True)["ready"])

    def test_guard_and_cutoff(self):
        self.spec["t4"]["publication_delay_seconds"] = 60
        self.save()
        pair = next(t4_data.iter_pairs(self.root, historical_replay=True))
        # First review follows only 30 observed minutes. With a one-minute lag only 29 are public.
        self.assertIsNone(pair[0]["features"])
        self.assertIsNotNone(pair[0]["y"])
        self.assertEqual(pair[0]["evidence"], "historical_bar_proxy")
        with self.assertRaises(ValueError):
            t4_data.preflight(self.root,"2026-01-02",historical_replay=True)

    def test_projection_resumes_after_a_month_is_published(self):
        gate = t4_data.preflight(self.root, historical_replay=True)
        training = self.layout.path("training", "engineering", "t4")
        work = training / "unused"
        args = (self.root, gate, training, work, ("buy", "sell"), 2048, True)
        completed_month = gate["first_decision"][:7]
        original_iter = t4_data.iter_pairs

        def interrupted(*args, **kwargs):
            if kwargs["decision_month"] != completed_month:
                raise RuntimeError("simulated interruption")
            return original_iter(*args, **kwargs)

        with patch.object(t4_data, "iter_pairs", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                t4._projection(*args)

        def must_reuse_first_month(*args, **kwargs):
            if kwargs["decision_month"] == completed_month:
                raise AssertionError("published month was recomputed")
            return original_iter(*args, **kwargs)

        with patch.object(t4_data, "iter_pairs", side_effect=must_reuse_first_month):
            paths, dates, rows, _, coverage_paths = t4._projection(*args)
        self.assertEqual(sum(dates.values()), 110)
        self.assertGreater(len(coverage_paths), 1)
        self.assertEqual(sum(1 for _ in t4._lines(paths["buy"])), rows)

    def test_sparse_roster_fit_and_reuse(self):
        self.spec["t4"]["minute_parts"].pop()
        self.save()
        gate = t4_data.preflight(self.root, historical_replay=True)
        full = list(t4_data.iter_pairs(self.root, historical_replay=True))
        self.assertEqual(len(full),110)
        result = t4._fit("engineering",self.root,gate,JobMeter())
        report = storage.read(result["report"])
        self.assertEqual(report["evidence_mode"],"historical_bar_proxy")
        self.assertEqual(report["availability_per_side"], dict(all_candidates=110, with_features=55,
                         with_labels=55, paired_complete=55))
        by_clock = storage.read_lines(report["coverage_by_clock"])
        self.assertEqual(len(by_clock),55)
        self.assertTrue(all(r["orders_per_side"]==2 and r["features_and_labels_per_side"]==1 for r in by_clock))
        for side in ("buy","sell"):
            self.assertEqual(report["by_side"][side]["counts"]["orders"],50)
            self.assertEqual(report["by_side"][side]["counts"]["paired"],25)
            self.assertEqual(report["models"][side]["train_rows"],55)
        with patch.object(t4_data,"iter_pairs",side_effect=AssertionError("read of reusable projection")):
            repeat=t4._fit("engineering",self.root,gate,JobMeter())
        self.assertEqual(repeat["new_fits"],0)
        self.assertFalse(repeat["new_report"])

