"""Verified T4 stock minute access from an explicitly bound development delivery."""

from collections import Counter, defaultdict
from datetime import date, datetime
from hashlib import sha256
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import storage, t4_wide as w, t4_wide_bars as bars
from .layout import safe_child

NAME = "stock-minute-index-v1"


def _checked(path, expected):
    if storage.file_hash(path) != expected:
        raise ValueError(f"Changed T4 minute dependency: {path.name}")
    return path


def _hours(calendar):
    hours = {}
    for day, clocks in calendar.items():
        if date.fromisoformat(day).isoformat() != day or day >= w.END:
            raise ValueError("T4 minute calendar outside development")
        start, end = (datetime.fromisoformat(s) for s in clocks[:2])
        seconds = (end - start).total_seconds()
        if (not start.tzinfo or not end.tzinfo or start.date().isoformat() != day or
                end.date() != start.date() or seconds not in (210 * 60, 390 * 60)):
            raise ValueError("Invalid T4 minute session")
        hours[day] = int(start.timestamp() * 1_000_000), int(seconds // 60)
    return hours


def _source(fid, entry, rows, hours):
    rel, lo, hi, key, hint, digest, stamp, _ = entry
    if (not "2013-01-01" <= lo <= hi < w.END or key not in ("holding_cusip", "cusip")
            or rel.split("/")[0] not in ("美股分钟线", "历史扩展") or not rel.endswith(".parquet")):
        raise ValueError("Unbounded T4 minute source")
    path = safe_child(w.LAYOUT.data, *rel.split("/"))
    if bars.stamp(path) != stamp:
        raise ValueError("Changed T4 minute file signature")
    _checked(path, digest)
    allowed = {}
    for r in rows:
        d, asset = r["session"], r["asset"]
        if (not lo <= d <= hi or d not in hours or (hint and hint != asset)
                or r["source_id"] != fid or (d, asset) in allowed):
            raise ValueError("Invalid T4 minute lookup")
        allowed[d, asset] = r["row"], r["quarter"], r["sector"]
    # A single registered file per security-day. No reranking across feeds.
    output = {}
    bars.load_source(fid, entry, sorted({d for d, _ in allowed}), allowed, hours,
                     {a for _, a in allowed}, output, Counter())
    if len(output) != len(rows):
        raise ValueError("Missing T4 minute source row")
    for r in rows:
        _, vendor, file_id, values = output.pop(r["row"])
        mask = np.isfinite(values[:, 4])
        payload = values.astype("<f8", copy=False).tobytes()
        if (vendor != r["vendor"] or file_id != fid or mask.sum() != r["n"]
                or int(mask.argmax()) != r["first"]
                or np.packbits(mask, bitorder="little").tobytes() != r["bitmap"]
                or sha256(payload).digest() != r["tape_sha256"]):
            raise ValueError("T4 minute vendor, grid or values changed")
        yield r["ordinal"], dict(row=r["row"], vendor=vendor, source_id=fid,
                                 n=r["n"], first=r["first"], tape=payload)


def _encode(rows, name, commitment):
    """Restore the original physical encoding, including its row order and hash."""
    if name not in ("bars.parquet", "changes.parquet"):
        raise ValueError("Unsupported T4 minute payload")
    options = dict(row_group_size=256, use_dictionary=False, compression_level=2)
    buf = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=bars.COLUMNS), buf, compression="zstd",
                   **(options if name == "bars.parquet" else {}))
    data = buf.getvalue()
    if sha256(data).hexdigest() != commitment:
        raise ValueError("T4 minute replay differs from original Parquet receipt")
    return pa.BufferReader(data)


class MinuteIndex:
    """Read the released source index, with no dependency on a model or label."""

    def __init__(self):
        base = safe_child(w.LAYOUT.data, "T4", NAME)
        pointer = storage.read(safe_child(base, "index.json"))
        if (pointer["dataset"] != NAME or pointer["cutoff"] != w.END or
                not re.fullmatch("[0-9a-f]{64}", pointer["id"])):
            raise ValueError("Invalid T4 minute index binding")
        self.root = safe_child(base, pointer["id"])
        manifest = _checked(safe_child(self.root, "manifest.json"), pointer["manifest_sha256"])
        self.meta = storage.read(manifest)
        spec = self.meta["identity"]
        if (self.meta["cutoff"] != w.END or spec["cutoff"] != w.END or
                spec["scope"] != "development" or spec["dataset"] != NAME or
                spec["vendor_order"] != list(bars.VENDORS) or
                self.meta["id"] != pointer["id"] or storage.digest(spec) != pointer["id"] or
                storage.digest(self.meta["members"]) != spec["content_sha256"]):
            raise ValueError("Changed T4 minute delivery contract")
        self.files = storage.read(self._part("files.json"))
        calendar = storage.read(self._part("calendar.json"))
        if storage.digest(calendar) != spec["calendar_sha256"]:
            raise ValueError("Changed T4 calendar")
        self.hours = _hours(calendar)

    def _part(self, key):
        return _checked(safe_child(self.root, *key.split("/")), self.meta["files"][key])

    def replay(self, owner, month, *, receipt=None, name=None, expected=None):
        if (not re.fullmatch("[0-9a-f]{64}", owner) or not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", month)
                or month >= w.END[:7]):
            raise ValueError("Invalid T4 minute month or owner")
        record = self.meta["members"].get(owner + "/" + month)
        if not record:
            raise ValueError("Unregistered T4 minute month")
        if any(x is not None and x != record[key] for key, x in (
                ("receipt", receipt), ("file", name), ("sha256", expected))):
            raise ValueError("T4 minute month does not match the requested receipt")
        path = self._part("months/" + month + ".parquet")
        table = pq.ParquetFile(path, page_checksum_verification=True).read(use_threads=False)
        rows = table.filter(pc.equal(table["stream"], record["stream"])).to_pylist()
        if len(rows) != record["rows"] or len({r["row"] for r in rows}) != len(rows):
            raise ValueError("Invalid T4 minute coverage")
        groups = defaultdict(list)
        for j, row in enumerate(rows):
            if row["ordinal"] != j or row["session"][:7] != month:
                raise ValueError("Changed T4 minute order or session")
            groups[row["source_id"]].append(row)
        ordered = [None] * len(rows)
        for fid, subset in groups.items():
            for pos, result in _source(fid, self.files[str(fid)], subset, self.hours):
                ordered[pos] = result
        return _encode(ordered, record["file"], record["sha256"])


def verified_payload(folder, identity, name):
    """A normal payload wins. Only a matching published retirement can replace it."""
    path = safe_child(folder, name)
    if path.exists():
        return path, w.verify(folder, identity)
    info = w.verify(folder, identity, all_files=False)
    if name not in info["files"]:
        if name != "changes.parquet" or info["coverage"]["changed"]:
            raise ValueError("Missing registered T4 minute payload")
        return path, w.verify(folder, identity)
    if set(info["files"]) != {name} or folder.name != info["month"]:
        raise ValueError("Unexpected T4 minute members")
    original = storage.file_hash(safe_child(folder, "manifest.json"))
    return MinuteIndex().replay(folder.parent.name, folder.name, receipt=original,
                                name=name, expected=info["files"][name]), info
