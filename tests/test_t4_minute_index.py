"""Synthetic tests for lossless T4 minute storage. No historical files are read."""

from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import t4_minute_index as mi, t4_wide_frames as frames, t4_tech_project as project


class MinuteIndexTests(unittest.TestCase):
    def setUp(self):
        self.owner = "a" * 64
        self.key = "2020-10"
        self.day = "2020-10-01"
        self.times = {self.day: ["2020-10-01T13:30:00+00:00", "2020-10-01T17:00:00+00:00"]}
        self.index = mi.MinuteIndex.__new__(mi.MinuteIndex)
        self.index.hours = mi._hours(self.times)
        self.index.files = {"3": ["美股分钟线/fixture.parquet", self.day, self.day, "cusip",
                                 None, "0" * 64, [1, 2, 3], False]}
        self.values = np.full((210, 5), np.nan, dtype="<f8")
        self.values[1] = (10, 12, 9, 11, 150)
        self.raw = self.values.tobytes()
        self.item = dict(row=7, vendor=0, source_id=3, n=1, first=1)
        self.record = dict(**self.item, ordinal=0, session=self.day, asset="SYN", quarter="2020Q2", sector="synthetic",
                           tape_sha256=sha256(self.raw).digest(),
                           bitmap=np.packbits(np.isfinite(self.values[:, 4]), bitorder="little").tobytes())

    def test_grid_rejects_future_and_changed_session(self):
        for date, end in (("2026-01-02", "17:00"), (self.day, "16:30")):
            with self.assertRaises(ValueError):
                mi._hours({date: [date + "T13:30:00+00:00", date + "T" + end + ":00+00:00"]})
        with self.assertRaises(ValueError):
            self.index.replay(self.owner, "2026-01")

    def test_loader_rejects_unbounded_and_missing_files(self):
        entry = self.index.files["3"].copy()
        entry[2] = "2026-01-01"
        with patch.object(mi.bars, "load_source") as read:
            with self.assertRaises(ValueError):
                list(mi._source(3, entry, [self.record], self.index.hours))
            read.assert_not_called()
        bad = Path("nonexistent/synthetic/2020-10")
        with patch.object(mi.w, "verify", return_value={"files": {}}):
            with self.assertRaises(ValueError):
                mi.verified_payload(bad, "unused", "bars.parquet")

    def test_reconstruct_and_fail_on_changed_source_or_receipt(self):
        def load(fid, entry, dates, allowed, hours, names, output, audit):
            output[7] = (None, 0, fid, self.values)

        for name, stream in (("bars.parquet", "base"), ("changes.parquet", "xlk_open30")):
            data = pa.BufferOutputStream()
            opts = dict(use_dictionary=False, row_group_size=256, compression_level=2) if stream == "base" else {}
            pq.write_table(pa.Table.from_pylist([dict(**self.item, tape=self.raw)], schema=mi.bars.COLUMNS),
                           data, compression="zstd", **opts)
            digest = sha256(data.getvalue()).hexdigest()
            member = dict(receipt="bound", file=name, rows=1, stream=stream, sha256=digest)
            self.index.meta = {"members": {self.owner + "/" + self.key: member}}
            buf = pa.BufferOutputStream()
            pq.write_table(pa.Table.from_pylist([dict(**self.record, stream=stream)]), buf)
            payload = buf.getvalue()
            with patch.object(self.index, "_part", side_effect=lambda k: pa.BufferReader(payload)), \
                    patch.object(mi, "safe_child", return_value=Path("synthetic")), \
                    patch.object(mi, "_checked"), patch.object(mi.bars, "stamp", return_value=[1, 2, 3]), \
                    patch.object(mi.bars, "load_source", side_effect=load):
                self.assertEqual(sha256(self.index.replay(self.owner, self.key).read()).hexdigest(), digest)
                with self.assertRaises(ValueError):
                    self.index.replay(self.owner, self.key, receipt="substituted")
                self.values[1, 0] = 11
                with self.assertRaises(ValueError):
                    self.index.replay(self.owner, self.key)
                self.values[1, 0] = 10
                member["sha256"] = "f" * 64
                with self.assertRaises(ValueError):
                    self.index.replay(self.owner, self.key)

    def test_regular_inputs_and_both_migrated_callers(self):
        folder = Path("synthetic") / self.owner / self.key
        commitment = {"months": {self.key: "receipt"}, "owners": {self.key: self.owner}}
        with patch.object(mi.w, "path", return_value=folder), \
                patch.object(mi.storage, "file_hash", return_value="receipt"), \
                patch.object(mi.w, "verify") as verify, patch.object(mi, "MinuteIndex") as index, \
                patch.object(Path, "exists", return_value=True) as exists:
            verify.return_value = {"month": self.key, "files": {"bars.parquet": "digest"}}
            native, _ = frames.verified_tape(commitment, self.key)
            self.assertEqual(native, folder.absolute() / "bars.parquet")
            index.assert_not_called()
            exists.return_value = False
            index.return_value.replay.return_value = "restored"
            self.assertEqual(frames.verified_tape(commitment, self.key)[0], "restored")
            verify.return_value = dict(month=self.key, files={"changes.parquet": "digest"},
                                       coverage=dict(changed=1, changed_ids=0))
            data = pa.BufferOutputStream()
            pq.write_table(pa.Table.from_pylist([dict(**self.item, tape=self.raw)], schema=mi.bars.COLUMNS), data)
            index.return_value.replay.return_value = pa.BufferReader(data.getvalue())
            changed, links = project.changes(self.owner, commitment, self.key)
            self.assertEqual(changed[7]["tape"], self.raw)
            self.assertIsNone(links)
            verify.return_value = dict(month=self.key, files={}, coverage=dict(changed=0, changed_ids=0))
            self.assertEqual(project.changes(self.owner, commitment, self.key), ({}, None))
