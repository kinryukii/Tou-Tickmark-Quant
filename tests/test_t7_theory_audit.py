"""Exercise the audit through the actual synthetic T8 comparison and M4 ledger."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tickmark import pipeline, storage, t7_theory_audit, t8_portfolio
from tickmark.layout import Layout


class TheoryAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        project = Layout(*(Path(temp.name) / name for name in
                           ("source", "data", "training", "results", "analysis", "sealed")))
        self.enterContext(patch.object(pipeline, "LAYOUT", project))
        self.project = project
        root = t8_portfolio._engineering_registration(project)
        self.spec = storage.read(root / t8_portfolio.MANIFEST)

    def report(self):
        releases = t8_portfolio._settings(self.project, self.spec, "engineering")
        return t8_portfolio._run(self.project, "engineering", self.spec, releases)["report_path"]

    def test_opening_inventory_cash_and_replay_integrity(self):
        path = self.report()
        coverage = {"action_gaps": {"2025-02-05": ["A", "B", "C"], "2025-02-06": ["A", "B", "C"]}}
        summary = t7_theory_audit.audit(path, coverage)
        self.assertTrue(summary["all_branches_traded"])
        self.assertFalse(summary["economic_acceptance"])
        self.assertIn("held_action_gaps", summary["blockers"])
        for row in summary["branches"].values():
            self.assertTrue(row["ledger_verified"] and row["cash_reconciled"])
            self.assertEqual(list(row["held_action_gaps"]), ["2025-02-06"])
            self.assertEqual(row["held_action_gap_count"], row["buy_fills"])
            self.assertEqual(row["orders"], row["filled_legs"])
            self.assertGreater(row["nav_gross"], row["nav_after_cost"])
        storage.encode(summary)
        journal = Path(storage.read(path)["branches"]["full"]["paths"]["journal"])
        with journal.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "integrity"):
            t7_theory_audit.audit(path, coverage)

    def test_no_trades_cannot_pass(self):
        bundle = self.project.path("results", "engineering", "execution_inputs", self.spec["execution_inputs"])
        rows = storage.read_lines(bundle / "roster.jsonl")
        tape = storage.read_lines(bundle / "tape.jsonl")
        for bar in tape:
            bar["volume"] = 0
        self.spec["execution_inputs"], _ = pipeline._bundle(
            "engineering", rows, tape, admission=storage.read(bundle / "manifest.json")["admission"])
        summary = t7_theory_audit.audit(self.report(), {"action_gaps": {}})
        self.assertFalse(summary["all_branches_traded"])
        self.assertIn("no_fills", summary["blockers"])
        self.assertFalse(summary["economic_acceptance"])

    def test_cash_mismatch_detected_even_when_rehashed(self):
        path = self.report()
        curve = Path(storage.read(path)["branches"]["full"]["paths"]["curve"])
        points = storage.read_lines(curve)
        points[0]["cash"] += 1
        storage.write_lines(curve, points)
        manifest = storage.read(curve.parent / "manifest.json")
        manifest["files"][curve.name] = storage.file_hash(curve)
        storage.write(curve.parent / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "cash"):
            t7_theory_audit.audit(path, {"action_gaps": {}})

    def test_forbidden_scope(self):
        with self.assertRaises(ValueError):
            t7_theory_audit.audit(self.project.formal / "formal" / "t8_portfolio" / "x" / "report.json", {})
        self.assertFalse(self.project.formal.exists())
