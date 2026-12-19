"""Receipt regression for pauses, including days with unavailable joint signals."""
from pathlib import Path
import tempfile
import unittest

from tickmark import storage, t7_hierarchy
from tickmark.resources import JobMeter


class HierarchyPauseTests(unittest.TestCase):
    def test_receipt_counts_pauses_from_each_variants_published_targets(self):
        sessions = []
        for i, (market, scores) in enumerate([
            (0.01, {"A": 1.0}), (0.01, {"A": 1.0}), (0.01, {}),
            (0.0, {}), (None, {"A": 1.0}), (0.005, {"A": 1.0}),
        ], start=1):
            date = f"2025-02-{i:02d}"
            sessions.append(dict(
                decision_at=date + "T15:30:00Z", entry_at=date + "T16:00:00Z",
                end_at=date + "T21:00:00Z", market=market,
                sectors={"Tech": 0.0}, universe={"A": "Tech"}, scores=scores,
                returns={"A": 0.01}, joint_signal=market is not None and bool(scores),
            ))
        recipe = dict(first_train_dates=1, fold_dates=2, cutoff="2026-01-01")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            t7_hierarchy._build(path, recipe, "synthetic", sessions, JobMeter())
            receipt = t7_hierarchy._verified(path, "synthetic")
            targets = list(storage.read_lines(path / "targets.jsonl"))
            for variant in ("baseline", "optimized"):
                statuses = [row["allocation_status"] for row in targets if row["variant"] == variant]
                self.assertEqual(statuses, ["allocated", "missing_stocks", "allocated",
                                            "missing_market", "allocated"])
                self.assertEqual(receipt["comparisons"][f"oos_{variant}_pauses"], 2)
            paired = list(storage.read_lines(path / "paired_returns.jsonl"))
            self.assertEqual(sum(row["allocation_status"] == "joint_signal_unavailable"
                                 for row in paired), 3)
