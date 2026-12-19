"""Producer-side wire example and synthetic checks for the frozen T5 reader."""
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from tickmark import storage, t5_data
from tickmark.t5_fixture import write_fixture


class T5DataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_projection_and_calendar(self):
        write_fixture(self.root)
        meta = t5_data.preflight(self.root)
        rows = list(t5_data.iter_t5(self.root, delivery_id=meta["delivery_id"]))
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["features"], [0.0, 0.03, 0., 20000., 0., 0., 0., 10., 1000., 100., 20.])
        self.assertEqual(rows[0]["y"], -1)
        self.assertEqual(rows[-1]["end_at"][:10], "2024-01-15")
        self.assertEqual(rows[0]["simple_baseline"], 0)
        self.assertEqual(rows[2]["simple_baseline"], 1)
        self.assertEqual(len({r["sample_id"] for r in rows}), 10)
        self.assertEqual(meta["cutoff"], "2025-01-01")
        with self.assertRaisesRegex(ValueError, "changed after preflight"):
            list(t5_data.iter_t5(self.root, delivery_id="changed"))

    def test_missing_is_preserved(self):
        def remove(rows):
            rows[0].update(minute=None, missing_reason="source_outage")
            rows[-1].update(paths=None, label_missing_reason="no_executable_quantity")
        write_fixture(self.root, mutate=remove)
        rows = list(t5_data.iter_t5(self.root))
        self.assertIsNone(rows[0]["features"])
        self.assertIsNone(rows[-1]["y"])
        self.assertIsNotNone(rows[-1]["features"])

    def test_reject_bad_replay_oof_or_minute(self):
        changes = [
            (lambda r: r["paths"]["sell"].update(account_state="other"), "replay"),
            (lambda r: r["paths"]["hold"].update(sell_review_at=r["decision_at"]), "replay"),
            (lambda r: r["oof"]["T2"].update(subject="wrong"), "OOF"),
            (lambda r: r["oof"]["T1"].update(train_labels_through=r["decision_at"]), "OOF"),
            (lambda r: r["minute"].update(vintage_evidence="unverified"), "minute"),
            (lambda r: r["minute"].update(known_at=r["paths"]["hold"]["end_at"]), "late"),
        ]
        for change, error in changes:
            with self.subTest(error=error):
                write_fixture(self.root, mutate=lambda rows: change(rows[0]))
                with self.assertRaisesRegex(ValueError, error):
                    list(t5_data.iter_t5(self.root))

    def test_intermediate_fixed_exit_and_stable_account_identity(self):
        def intermediate(rows):
            state = rows[0]["state"]
            state["fixed_exit_at"] = "2024-01-08T16:00:00+00:00"
            for replay in rows[0]["paths"].values():
                replay["account_state"] = storage.digest(state)
        write_fixture(self.root)
        original = next(t5_data.iter_t5(self.root))
        write_fixture(self.root, mutate=intermediate)
        changed = next(t5_data.iter_t5(self.root))
        self.assertEqual(original["sample_id"], changed["sample_id"])
        self.assertIsNone(changed["simple_baseline"])
        self.assertIsNotNone(changed["y"])
        self.assertIsNotNone(changed["features"])

    def test_same_local_clock_across_dst_and_shifted_open(self):
        # Friday NY 10:00 EST -> Monday NY 10:00 EDT; Monday's recorded
        # session opens 15 minutes late. The end remains 10:00.
        def late_open(calendar):
            first = datetime.fromisoformat(calendar[1]["open_at"]) + timedelta(minutes=15)
            calendar[1]["open_at"] = first.isoformat()
        write_fixture(self.root, count=1, start_date=(2024, 3, 8), calendar_mutate=late_open)
        row = next(t5_data.iter_t5(self.root))
        self.assertEqual(row["decision_at"], "2024-03-08T15:00:00+00:00")
        self.assertEqual(row["end_at"], "2024-03-11T14:00:00+00:00")

    def test_next_clock_outside_regular_session(self):
        def short_session(calendar):
            calendar[-1]["close_at"] = "2024-01-09T15:00:00+00:00"
        def no_pair(rows):
            for row in rows:
                row.update(paths=None, label_missing_reason="outside_next_session")
        write_fixture(self.root, count=1, calendar_mutate=short_session)
        with self.assertRaisesRegex(ValueError, "no common executable"):
            list(t5_data.iter_t5(self.root))
        write_fixture(self.root, count=1, calendar_mutate=short_session, mutate=no_pair)
        self.assertEqual(next(t5_data.iter_t5(self.root))["label_missing_reason"], "outside_next_session")

    def test_buffer_and_stream_agree_and_reject_tampering_before_projection(self):
        manifest = write_fixture(self.root)
        with patch.object(t5_data, "SMALL_PARTITION_BYTES", 4 * 1024 * 1024):
            expected = list(t5_data.iter_t5(self.root))
        with patch.object(t5_data, "SMALL_PARTITION_BYTES", 0):
            self.assertEqual(list(t5_data.iter_t5(self.root)), expected)
        path = self.root / manifest["partitions"][1]["path"]
        with path.open("ab") as stream:
            stream.write(b" ")
        for cap in (0, 4 * 1024 * 1024):
            with self.subTest(cap=cap), patch.object(t5_data, "SMALL_PARTITION_BYTES", cap):
                with patch.object(t5_data, "_project", side_effect=AssertionError("unverified review")) as project:
                    with self.assertRaisesRegex(ValueError, "digest mismatch"):
                        next(t5_data.iter_t5(self.root))
                    project.assert_not_called()

    def test_no_payload_access_across_freeze(self):
        m = write_fixture(self.root)
        with patch("tickmark.t5_data.hashlib.file_digest", side_effect=AssertionError("opened payload before admission")):
            meta = t5_data.preflight(self.root, cutoff="2024-01-12")
            self.assertFalse(meta["ready"])
            with self.assertRaisesRegex(ValueError, "mixed-boundary"):
                list(t5_data.iter_t5(self.root, cutoff="2024-01-12"))
        self.assertTrue(t5_data.preflight(self.root)["ready"])
        part = self.root / m["partitions"][1]["path"]
        with part.open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            list(t5_data.iter_t5(self.root))
