"""Synthetic regressions for the historical one-minute replay projection."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import t1_history_minutes as replay


ASSET = "123456789"
DAY = "2025-11-28"
CLOCKS = (DAY+"T14:30:00+00:00", DAY+"T18:00:00+00:00", DAY+"T18:05:00+00:00")


def partition(root, name, *, count=30, first_price=100.0, off_grid=False, day=DAY):
    path = root / "美股分钟线" / name / "year=2025" / "2025Q3" / (ASSET + ".parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    start = datetime.fromisoformat(day+"T17:30:00+00:00")
    rows = [dict(cusip=ASSET, session=day, source=name, ts=start+timedelta(minutes=i),
                 open=first_price, close=first_price + i, quarter="2025Q3") for i in range(count)]
    if off_grid:
        rows[-1]["ts"] = rows[-2]["ts"]
    rows.insert(0,{**rows[0], "open":-1.0, "ts":start-timedelta(hours=4)})
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=13)
    return path


class HistoricalMinuteTest(unittest.TestCase):
    def test_complete_single_source_short_session_and_sector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            partition(root,"syncster",first_price=200.0)
            partition(root,"finnhub_archive",first_price=100.0)
            paths=replay.inventory(root)
            pinned=replay.fingerprint(root,paths)["sha256"]
            def get():
                return replay.aggregate(root,[DAY],{DAY:CLOCKS},{DAY:{ASSET:"XLK"}},
                                        paths=paths,expected_sha256=pinned)
            result, counts=get()
            self.assertEqual(result[(DAY,None)], result[(DAY,"XLK")])
            self.assertAlmostEqual(result[(DAY,None)][0],.29)
            self.assertEqual(counts["source_member_days"],{"finnhub_archive":1})
            partition(root,"finnhub_archive",off_grid=True)
            with self.assertRaisesRegex(ValueError,"identity changed"):
                get()
            result, counts=replay.aggregate(root,[DAY],{DAY:CLOCKS},{DAY:{ASSET:None}},paths=paths)
            self.assertAlmostEqual(result[(DAY,None)][0],29/200)
            self.assertEqual(counts["source_member_days"],{"syncster":1})
            self.assertEqual(counts["off_grid_source_windows"],1)

    def test_per_file_freeze_rejects_changed_pending_source_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            partition(root, "finnhub_archive")
            paths = replay.inventory(root)
            frozen = replay.fingerprint(root, paths, include_files=True)
            self.assertEqual(set(frozen["per_file_sha256"]), {paths[0].relative_to(root).as_posix()})
            partition(root, "finnhub_archive", first_price=500.0)
            with patch.object(replay, "_observe") as decode:
                with self.assertRaisesRegex(ValueError, "identity changed before projection"):
                    replay.aggregate(root, [DAY], {DAY:CLOCKS}, {DAY:{ASSET:None}}, paths=paths,
                                     expected_sha256=frozen["sha256"], per_file_sha256=frozen["per_file_sha256"])
                decode.assert_not_called()

    def test_replacement_retains_open_version_and_does_not_reopen_consumed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = partition(root, "finnhub_archive")
            second = partition(root, "syncster")
            paths = replay.inventory(root)
            frozen = replay.fingerprint(root, paths, include_files=True)
            replacement = partition(root/"staging", "finnhub_archive", first_price=500.0)
            consume = replay._observe
            visited = []

            def during_read(stream, *args):
                current = Path(stream.name)
                visited.append(current)
                if current == first:
                    first.rename(first.with_suffix(".retired"))
                    replacement.rename(first)
                if current == second:
                    # The first source was already fully consumed and closed.
                    partition(root, "finnhub_archive", first_price=700.0)
                return consume(stream, *args)

            with patch.object(replay, "_observe", side_effect=during_read):
                values, audit = replay.aggregate(root, [DAY], {DAY:CLOCKS}, {DAY:{ASSET:None}}, paths=paths,
                    expected_sha256=frozen["sha256"], per_file_sha256=frozen["per_file_sha256"])
            self.assertEqual(visited, [first, second])
            self.assertAlmostEqual(values[(DAY,None)][0], .29)
            self.assertEqual(audit["candidate_sha256"], frozen["sha256"])

    def test_supplement_is_receipt_bound_and_only_fills_incomplete_native(self):
        from tickmark import storage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = partition(root, "finnhub_archive", first_price=100.0)
            supplement = root / "美股分钟线" / "开发期分钟补数-2021至2025-v2" / "year=2025" / "新增一分钟行情.parquet"
            supplement.parent.mkdir(parents=True)
            recorded = partition(root, "tiingo_24x5", first_price=200.0)
            recorded.replace(supplement)
            storage.write(supplement.parent.parent / "补数验收.json", {
                "schema": "raw-minute-inventory-supplement-v2", "delivery_id": "engineering",
                "exclusive_observation_cutoff": "2026-01-01",
                "outputs": [{"path": "year=2025/新增一分钟行情.parquet", "rows": 31,
                             "sha256": storage.file_hash(supplement)}],
            })
            declared, receipts = replay.supplements(root, "2026-01-01")
            self.assertEqual(len(receipts), 1)
            self.assertEqual(list(declared), [supplement])
            def score():
                return replay.aggregate(root, [DAY], {DAY: CLOCKS}, {DAY: {ASSET: "XLK"}},
                                        paths=[valid, supplement], supplement_sha256=declared)
            rows, _ = score()
            self.assertAlmostEqual(rows[(DAY, None)][0], .29)
            partition(root, "finnhub_archive", count=29)
            rows, audit = score()
            self.assertAlmostEqual(rows[(DAY, None)][0], 29 / 200)
            self.assertEqual(audit["source_member_days"], {"supplement:tiingo_24x5": 1})
            partition(root, "tiingo_24x5", first_price=300.0).replace(supplement)
            with self.assertRaisesRegex(ValueError, "supplier receipt"):
                score()

    def test_row_group_pruning_keeps_the_same_exact_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = partition(root, "finnhub_archive")
            data = pq.read_table(source)
            pq.write_table(data, source, row_group_size=1)
            options = (root, [DAY], {DAY: CLOCKS}, {DAY: {ASSET: "XLK"}})
            _, _, _, groups = replay._bounds(source, "2026-01-01", include_groups=True)
            windows = replay._calendar(options[1], options[2], options[3])
            selected = replay._intersecting_groups([DAY], windows, groups)
            self.assertEqual(selected, list(range(1, 31)))
            with patch.object(replay, "_intersecting_groups", return_value=list(range(31))):
                old = replay.aggregate(*options, paths=[source])
            self.assertEqual(replay.aggregate(*options, paths=[source]), old)

    def test_late_and_unlisted_member_and_cross_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            partition(root,"syncster")
            late=(*CLOCKS[:2],DAY+"T18:00:30+00:00")
            for clock, members in ((late,{ASSET:"XLK"}),(CLOCKS,{"222222222":None})):
                rows, counts=replay.aggregate(root,[DAY],{DAY:clock},{DAY:members})
                self.assertFalse(rows)
                self.assertEqual(counts["complete_member_days"],0)
            partition(root,"syncster",day="2026-01-05")
            with self.assertRaisesRegex(ValueError,"out-of-scope"):
                replay.inventory(root)
