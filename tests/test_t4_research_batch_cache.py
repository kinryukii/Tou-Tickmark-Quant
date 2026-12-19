"""Synthetic parity and timing checks for the T4 date-column cache."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

import numpy as np

from tickmark import storage, t4_research as frozen
from tickmark.t4_research_batch_cache import BatchCache


def _write_day(root, day, rng, *, plans, minutes, teachers):
    path = root / day
    path.mkdir()
    candidate_count = plans * minutes
    seq_sources = (plans + 3) // 4
    owners = np.repeat(np.arange(plans, dtype=np.int32), minutes)
    clock = np.tile(np.arange(minutes, dtype=np.int16), plans)
    outcomes = rng.normal(size=(plans, minutes, 4))
    outcomes[..., 2] = rng.integers(0, 2, size=(plans, minutes))
    outcomes[..., 1] = rng.uniform(size=(plans, minutes))
    outcomes[::2, ::4, 0] = np.nan
    outcomes[::3, ::5, 0] = np.nan
    seq = rng.uniform(90, 110, size=(seq_sources, 390, 5))
    seq[..., 4] = rng.integers(0, 10000, size=seq[..., 4].shape)
    anchors = clock.copy()
    anchors[::7] = -1
    np.savez_compressed(
        path / "block.npz",
        x=rng.normal(size=(candidate_count, 14)).astype(np.float32),
        plan=owners, minute=clock, anchor=anchors, seq=seq,
        plan_assets=np.arange(plans, dtype=np.int64) + 100,
        plan_seq=np.arange(plans, dtype=np.int32) // 4,
        side=np.arange(plans, dtype=np.int8) % 2,
        trade=np.arange(plans) % 3 == 0,
        schedule=np.tile(np.arange(minutes, dtype=np.int16), (plans, 1)),
        outcomes=outcomes,
    )
    frozen._manifest(path, ("block.npz",), {"day": day})
    if teachers:
        target = path / "teachers"
        target.mkdir()
        np.savez_compressed(target / "teachers.npz", **{
            arm: np.minimum(clock + delay, minutes - 1)
            for delay, arm in enumerate(sorted(teachers), 1)
        })
        frozen._manifest(target, ("teachers.npz",), {"day": day})
    return path


def _cases(root, *, plans=12, minutes=35, days=4):
    rng = np.random.default_rng(239)
    selected = {"ridge", "hist_gbdt", *frozen.SEQUENCE_ARMS}
    return [
        _write_day(root, (date(2025, 5, 10) + timedelta(days=pos)).isoformat(), rng,
                   plans=plans if pos != 2 else 0, minutes=minutes,
                   teachers=selected if pos == 0 else selected - {"ridge"} if pos == 3 else set())
        for pos in range(days)
    ]


def _equal(actual, expected):
    assert len(actual) == len(expected)
    for candidate, original in zip(actual, expected, strict=True):
        assert len(candidate) == len(original)
        for a, b in zip(candidate, original, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


class T4CacheTests(unittest.TestCase):
    def test_original_stream_under_cache_pressure_and_two_readers(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            root = Path(scratch)
            days = _cases(root)
            sequence_arm = sorted(frozen.SEQUENCE_ARMS)[0]
            cases = [(arm, side, stage, details)
                     for arm in ("ridge", sequence_arm)
                     for side in (0, 1) for stage in (1, 2) for details in (False, True)]
            baseline = [list(frozen._batches(days, arm, side, stage, feature_data=details))
                        for arm, side, stage, details in cases]
            for max_bytes, ram_bytes in ((0, 0), (24_000, 9_000), (3_000_000, 0)):
                cache = BatchCache(root, max_bytes, ram_bytes=ram_bytes)

                def collect(case):
                    arm, side, stage, details = case
                    return list(cache.batches(days, arm, side, stage, feature_data=details))

                with ThreadPoolExecutor(max_workers=2) as workers:
                    for actual, expected in zip(workers.map(collect, cases), baseline, strict=True):
                        _equal(actual, expected)
                self.assertLessEqual(sum(path.stat().st_size for path in cache._root.iterdir()), max_bytes)
                self.assertLessEqual(cache._ram_used, ram_bytes)
                cache.close()

    def test_changed_source_is_rejected_even_after_cache_hit(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            root = Path(scratch)
            days = _cases(root, days=1)
            cache = BatchCache(root, 2_000_000)
            list(cache.batches(days, "ridge", 0, 1))
            with (days[0] / "block.npz").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed after verification"):
                list(cache.batches(days, "ridge", 0, 1))
            cache.close()


def _benchmark():
    with TemporaryDirectory(dir=Path(__file__).parent) as scratch:
        root = Path(scratch)
        days = _cases(root, plans=120, minutes=105)
        requests = [("ridge", side, stage, detail) for stage in (1, 2)
                    for detail in (False, True) for side in (0, 1)]

        def run(reader, repeats):
            start = perf_counter()
            count = 0
            for _ in range(repeats):
                for arm, side, stage, detail in requests:
                    for batch in reader(days, arm, side, stage, feature_data=detail):
                        count += len(batch[1])
            return perf_counter() - start, count

        baseline, expected = run(frozen._batches, 4)
        for name, scratch_bytes, ram_bytes in (("disk", 64_000_000, 0),
                                                ("RAM plus disk", 64_000_000, 2_000_000),
                                                ("partially fitting", 400_000, 200_000)):
            with BatchCache(root, scratch_bytes, ram_bytes=ram_bytes) as cache:
                first, first_count = run(cache.batches, 1)
                warmed, warm_count = run(cache.batches, 3)
                assert first_count + warm_count == expected
                print(f"{name}: {expected} rows; original={baseline:.3f}s, cold={first:.3f}s, "
                      f"three warm passes={warmed:.3f}s, speedup={baseline/(first+warmed):.2f}x")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        _benchmark()
    else:
        unittest.main()

