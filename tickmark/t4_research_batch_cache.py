"""Bounded, disposable reads of immutable T4 training projections."""
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import mkdtemp, mkstemp
from threading import Lock
from zipfile import ZipFile
import os

import numpy as np

from . import storage, t4_research as frozen


@dataclass
class _Entry:
    path: Path | None
    size: int
    array: np.ndarray
    readers: int = 0


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def _date_path(archive_path):
    return archive_path.parent.parent if archive_path.name == "teachers.npz" else archive_path.parent


class BatchCache:
    """Lease read-only column maps, retaining at most max_bytes of scratch files.

    Source manifests remain authoritative. The caller owns the enclosing scratch
    directory and must keep it until all batch generators have stopped.
    """

    def __init__(self, scratch: Path, max_bytes: int, *, ram_bytes: int = 0):
        if any(type(size) is not int or size < 0 for size in (max_bytes, ram_bytes)):
            raise ValueError("T4 cache budgets must be nonnegative byte counts")
        scratch = Path(scratch).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        self._root = Path(mkdtemp(prefix="t4-array-cache-", dir=scratch))
        self._max_bytes = max_bytes
        self._bytes = 0
        self._ram_bytes = ram_bytes
        self._ram_used = 0
        self._disk_files = 0
        self._requests = {}
        self._verified = {}
        self._entries = OrderedDict()
        self._lock = Lock()
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        """Release retained mappings before the owner removes its temp directory."""
        with self._lock:
            if self._requests or any(entry.readers for entry in self._entries.values()):
                raise RuntimeError("T4 batch generators must stop before closing the cache")
            for key in tuple(self._entries):
                self._evict(key)
            self._closed = True

    @contextmanager
    def _archive(self, path, day):
        manifest = path.with_name("manifest.json")
        identity = _stamp(manifest), _stamp(path)
        with self._lock:
            if self._closed:
                raise RuntimeError("T4 batch cache has been closed")
            old = self._verified.get(path)
            if old is None:
                state = storage.read(manifest)
                if state["day"] != day or storage.file_hash(path) != state["sha256"][path.name]:
                    raise ValueError(f"T4 cache source does not match the frozen manifest: {path}")
                if (_stamp(manifest), _stamp(path)) != identity:
                    raise ValueError(f"T4 cache source changed during verification: {path}")
                self._verified[path] = identity
            elif old != identity:
                raise ValueError(f"T4 cache source changed after verification: {path}")
        try:
            with ZipFile(path) as archive:
                yield archive
        finally:
            if (_stamp(manifest), _stamp(path)) != identity:
                raise ValueError(f"T4 cache source changed while in use: {path}")

    @contextmanager
    def _requested(self, paths):
        request = object()
        paths = tuple(map(Path, paths))
        with self._lock:
            if self._closed:
                raise RuntimeError("T4 batch cache has been closed")
            self._requests[request] = frozenset(paths)
        try:
            yield paths
        finally:
            with self._lock:
                del self._requests[request]

    def _evict(self, key):
        entry = self._entries.pop(key)
        if entry.path is None:
            self._ram_used -= entry.size
        else:
            entry.array._mmap.close()
            entry.path.unlink()
            self._bytes -= entry.size
            self._disk_files -= 1

    def _make_room(self, size):
        if size > self._max_bytes:
            return False
        while self._bytes + size > self._max_bytes or self._disk_files >= 1024:
            protect = frozenset().union(*self._requests.values())
            victim = next((
                key for key, entry in self._entries.items()
                if entry.path is not None and not entry.readers and _date_path(key[0]) not in protect
            ), None)
            if victim is None:
                return False
            self._evict(victim)
        return True

    def _extract(self, archive, member):
        fd, filename = mkstemp(prefix="column-", suffix=".npy", dir=self._root)
        mapped = Path(filename)
        try:
            with os.fdopen(fd, "wb") as output, archive.open(member) as source:
                copyfileobj(source, output, 1024 * 1024)
            if mapped.stat().st_size != member.file_size:
                raise ValueError(f"T4 cache projection has a truncated column: {member.filename}")
            array = np.load(mapped, mmap_mode="r", allow_pickle=False)
        except BaseException:
            mapped.unlink(missing_ok=True)
            raise
        return _Entry(mapped, member.file_size, array)

    @contextmanager
    def _array(self, archive, path, name):
        member = archive.getinfo(name + ".npy")
        key = path, name
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                if member.file_size <= self._ram_bytes - self._ram_used:
                    with archive.open(member) as source:
                        array = np.lib.format.read_array(source, allow_pickle=False)
                    array.flags.writeable = False
                    entry = _Entry(None, member.file_size, array)
                    self._ram_used += entry.size
                elif self._make_room(member.file_size):
                    entry = self._extract(archive, member)
                    self._bytes += entry.size
                    self._disk_files += 1
                if entry is not None:
                    self._entries[key] = entry
            if entry is not None:
                entry.readers += 1
                self._entries.move_to_end(key)
        if entry is None:
            with archive.open(member) as source:
                yield np.lib.format.read_array(source, allow_pickle=False)
            return

        try:
            yield entry.array
        finally:
            with self._lock:
                entry.readers -= 1

    def _waits(self, path, arm, rows):
        filename = path / "teachers" / "teachers.npz"
        if not filename.is_file():
            with self._lock:
                if filename in self._verified:
                    raise ValueError(f"T4 cache source disappeared after verification: {filename}")
            return None
        with self._archive(filename, path.name) as archive:
            if arm + ".npy" not in archive.namelist():
                return None
            with self._array(archive, filename, arm) as column:
                return column[rows]

    def batches(self, paths, arm, side, round_number, *, feature_data=True):
        """Yield the frozen batches in their original date, row, and chunk order."""
        with self._requested(paths) as requested:
            yield from self._batches(requested, arm, side, round_number, feature_data)

    def _batches(self, paths, arm, side, round_number, feature_data):
        sequence_arm = arm in frozen.SEQUENCE_ARMS
        for path in paths:
            source = path / "block.npz"
            with self._archive(source, path.name) as archive, ExitStack() as leases:
                block = {}

                def load(name):
                    block[name] = leases.enter_context(self._array(archive, source, name))

                load("plan")
                if not len(block["plan"]):
                    continue
                for name in ("minute", "schedule", "side"):
                    load(name)
                if sequence_arm:
                    load("anchor")
                rows = frozen._sample_rows(block, arm, side)
                if not len(rows):
                    continue
                if round_number == 1:
                    waits = block["schedule"][block["plan"][rows], block["minute"][rows] + 1]
                else:
                    waits = self._waits(path, arm, rows)
                    if waits is None:
                        continue
                load("outcomes")
                for offset in range(0, len(rows), frozen.CHUNK):
                    part = rows[offset:offset + frozen.CHUNK]
                    y = frozen._targets(block, part, waits[offset:offset + frozen.CHUNK])
                    keep = np.isfinite(y).any(axis=1)
                    if not keep.any():
                        continue
                    part = part[keep]
                    if "x" not in block:
                        load("x")
                        load("plan_assets")
                        if feature_data and sequence_arm:
                            load("seq")
                            load("plan_seq")
                    prefix = block["x"][part], y[keep], block["plan_assets"][block["plan"][part]]
                    yield (*prefix, frozen._sequences(block, part)) if feature_data and sequence_arm else prefix

