"""Shared-source T5 clocks, normal reading and cutoff refusals."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import storage, t5_data, t5_fixture, t5_reconstruct
from tickmark.layout import Layout


class SharedT5CalendarTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.project = Layout(**{s: folder / s for s in ("source", "data", "training", "results", "analysis", "formal")})
        self.root = self.project.data / "T5"
        book = t5_fixture.write_fixture(self.root, count=5)
        part = next(p for p in book["partitions"] if p["role"] == "t5_calendar")
        rows = storage.read_lines(self.root / part["path"])
        first, last = rows[0]["session"], rows[-1]["session"]
        path = self.project.data / "training-input" / "calendar" / f"{first}_{last}_{last}.csv"
        path.parent.mkdir(parents=True)
        with path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, ["session", "open_at", "close_at"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        shared = dict(path=path.relative_to(self.project.data).as_posix(), first=first, last=last,
                      last_knowledge_date=last, sessions=len(rows), sha256=storage.file_hash(path))
        evidence = self.project.data / "T4" / "sources.json"
        evidence.parent.mkdir()
        storage.write(evidence, dict(development_end_exclusive=book["exclusive_cutoff"], shared_calendar={"parts": [shared]}))
        self.assertEqual(t5_reconstruct.prepare_calendar(self.project, "2026-01-01")["sessions"], 6)
        ref = storage.read(self.root / "calendar-reference.json")
        clock = storage.read(self.root / ref["path"])
        book["sources"]["calendar"] = clock["source_identity"]
        book["shared_calendar"] = clock["shared_calendar"]
        book["partitions"] = [p for p in book["partitions"] if p["role"] != "t5_calendar"]
        storage.write(self.root / t5_data.MANIFEST, book)
        self.path = path

    def test_shared_calendar_matches_the_normal_fit_reader(self):
        state = t5_data.preflight(self.root, shared_root=self.project.data)
        self.assertTrue(state["ready"])
        self.assertEqual(len(list(t5_data.iter_t5(self.root, shared_root=self.project.data,
                                                  delivery_id=state["delivery_id"]))), 10)
        self.assertFalse(t5_data.preflight(self.root)["ready"])

    def test_reject_mixed_partition_and_changed_calendar(self):
        self.assertFalse(t5_data.preflight(self.root, cutoff="2024-01-10", shared_root=self.project.data)["ready"])
        with self.path.open("ab") as out:
            out.write(b" ")
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            list(t5_data.iter_t5(self.root, shared_root=self.project.data))
