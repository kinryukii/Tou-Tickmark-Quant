"""Keep immutable projected columns shared by adjacent T4 fittings."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
import hashlib
import json
import statistics

from . import pipeline, storage
from . import t4_research as research
from . import t4_research_resume as resume
from .t4_research_batch_cache import BatchCache, _date_path


class _RollingCache(BatchCache):
    def __init__(self, folder, disk_bytes, ram_bytes):
        super().__init__(folder, disk_bytes, ram_bytes=ram_bytes)
        self._first_request = False
        self._rotate_lock = Lock()

    def next_block(self):
        self._first_request = True

    def _rotate(self, paths):
        with self._rotate_lock:
            if not self._first_request:
                return
            self._first_request = False
            earliest = paths[0].name if paths else ""
            with self._lock:
                if self._requests:
                    raise RuntimeError("Cannot rotate overlapping active T4 fitting blocks")
                for key in tuple(self._entries):
                    if _date_path(key[0]).name < earliest:
                        self._evict(key)
                for path in tuple(self._verified):
                    if _date_path(path).name < earliest:
                        del self._verified[path]

    def batches(self, paths, *args, **kwargs):
        paths = tuple(paths)
        self._rotate(paths)
        yield from super().batches(paths, *args, **kwargs)


class AdjacentCache:
    """Keep one bounded cache for a single sequential study coordinator."""

    def __init__(self, disk_bytes=resume.CACHE_BYTES, ram_bytes=resume.CACHE_RAM):
        self.stack = ExitStack()
        self.cache = None
        self.disk_bytes = disk_bytes
        self.ram_bytes = ram_bytes
        self._parent = None

    def __enter__(self):
        return self

    def __exit__(self, *errors):
        self.stack.close()

    @contextmanager
    def context(self, parent):
        parent = Path(parent).resolve()
        if self.cache is None:
            parent.mkdir(parents=True, exist_ok=True)
            folder = self.stack.enter_context(TemporaryDirectory(prefix=".adjacent-", dir=parent))
            self.cache = self.stack.enter_context(_RollingCache(folder, self.disk_bytes, self.ram_bytes))
            self._parent = parent
        if self._parent != parent:
            raise ValueError("T4 cache owner changed during the continuation")
        self.cache.next_block()
        with resume._use_batch_cache(self.cache):
            yield


def benchmark():
    fixture = pipeline.LAYOUT.path("training", "engineering", "fixtures",
                                  "t4-" + storage.file_hash(research.t4_fixture.__file__)[:16])
    gate = research.t4_data.preflight(fixture, pipeline.CUTOFF)
    identity, design = resume._frozen(gate, mode="engineering")
    root = pipeline.LAYOUT.path("training", "engineering", "t4", "research", identity)
    scratch = pipeline.LAYOUT.path("training", "engineering", "t4", "research-execution", "ten-benchmarks")
    days = resume._admitted_dates(fixture, gate, design["protocol"])
    paths = [root / "dates" / day for day in days]
    slices = (paths[:30], paths[20:50], paths[25:55])

    def consume(context):
        digest = hashlib.sha256()
        count = 0
        start = perf_counter()
        for dates in slices:
            with context(scratch):
                for arm, side, detail in (("ridge", 0, True), ("ridge", 1, False),
                                          ("str", 0, True), ("tcn", 1, True)):
                    for batch in research._batches(dates, arm, side, 1, feature_data=detail):
                        count += len(batch[0])
                        for arr in batch:
                            digest.update(str((arr.shape, arr.dtype.str)).encode("ascii"))
                            digest.update(arr.tobytes())
        return perf_counter() - start, count, digest.hexdigest()

    before, after = [], []
    for i in range(3):
        with AdjacentCache() as alternate:
            if i % 2 == 0:
                baseline, candidate = consume(resume._working_cache), consume(alternate.context)
            else:
                candidate, baseline = consume(alternate.context), consume(resume._working_cache)
        before.append(baseline)
        after.append(candidate)
    a = statistics.median(x[0] for x in before)
    b = statistics.median(x[0] for x in after)
    same = all(left[1:] == right[1:] and left[1] > 0 for left, right in zip(before, after))
    return {"round": 10, "name": "reuse cached columns across adjacent fit windows",
            "baseline_s": a, "candidate_s": b, "parity": same, "rows_per_run": before[0][1],
            "decision": "accept" if same and a >= 1.05 * b else "reject",
            "reason": "identical chronological batches; retain overlapping cache entries only"
                      if same and a >= 1.05 * b else "no material equivalent improvement on the fixture"}


if __name__ == "__main__":
    print(json.dumps(benchmark(), ensure_ascii=False), flush=True)
