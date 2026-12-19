"""Stock archive for data maintenance only. Full-session choices are never decision inputs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import daily_supplements as daily, data, minute_supplements as minutes, storage
from .layout import safe_child
from .t1_history_daily import _bounds

SCHEMA = "tickmark-stock-history-v1"
KEY = ["quarter", "holding_cusip", "traded_cusip", "session"]
BASE = "共享供数"
INDEX = "索引.json"
CUTOFF = data.HARD_STOP
START = "2013-08-16"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _clock(pf):
    """Bound every physical group before touching any payload bytes."""
    fields = pf.schema_arrow
    key = "holding_cusip" if "holding_cusip" in fields.names else "cusip"
    required = {key, "session", "ts", "quarter", "open", "high", "low", "close", "volume", "source"}
    _require(required <= set(fields.names) and getattr(fields.field("ts").type, "tz", None) == "UTC",
             "Unrecognized minute schema")
    for n in range(pf.num_row_groups):
        group = pf.metadata.row_group(n)
        for col in ("session", "ts"):
            s = group.column(fields.get_field_index(col)).statistics
            _require(s and s.has_min_max and s.num_values == group.num_rows and
                     START <= str(s.min)[:10] <= str(s.max)[:10] < CUTOFF, "Unbounded minute group")
    return key


def _files_by_day(root, files, refs):
    """Read only identities and time labels, never construct a bar by joining sources."""
    day_parts = []
    for path, digest in files.items():
        rel = path.relative_to(root).as_posix()
        refs[rel] = digest
        if path.name.startswith("开盘"):
            continue  # Available to opening-specific callers only.
        pf = pq.ParquetFile(path)
        _clock(pf)
        bars = pf.read(columns=KEY + ["ts", "source", "volume"]).to_pandas()
        _require(not bars.duplicated(KEY + ["ts"]).any() and not bars.isna().any().any() and
                 (bars.volume > 0).all() and bars.ts.dt.floor("min").equals(bars.ts),
                 "Duplicate, incomplete or off-grid supplemental minute")
        bars["source"] = bars.source.replace(minutes.SOURCE_ALIAS)
        _require(bars.source.isin(minutes.SOURCES).all(), "Unknown minute provider")
        grouped = bars.groupby(KEY + ["source"], sort=False).size().reset_index(name="n")
        _require(not grouped.duplicated(KEY).any(), "Mixed feeds in a security-day")
        grouped["file"] = rel
        day_parts.append(grouped)
    if not day_parts:
        return pd.DataFrame(columns=KEY + ["source", "n", "file"])
    rows = pd.concat(day_parts, ignore_index=True)
    # Equal counts retain the preceding delivery. A file always wins or loses as a whole.
    return rows.sort_values("n", ascending=False, kind="stable").drop_duplicates(KEY)


def _select(base, extra):
    _require(not base.duplicated(KEY).any(), "Repeated security-day in native index")
    if extra.empty:
        return base
    cur = base.merge(extra, how="outer", on=KEY, validate="1:1", indicator=True)
    _require((cur["_merge"] != "right_only").all(), "Minute supplement outside the active roster")
    better = cur.n > cur.minutes
    for dest, src in (("minutes", "n"), ("minute_file", "file"), ("minute_source", "source")):
        cur.loc[better, dest] = cur.loc[better, src]
    cur["minutes"] = cur.minutes.astype("int32")
    return cur[list(base.columns)]


def _quarter(root, q, parts, refs):
    base = safe_child(root, "历史扩展", q)
    src = safe_child(base, "美股分钟线", "全部来源实际覆盖.csv")
    native = safe_child(base, "美股日线", "全部来源日线.parquet")
    refs[src.relative_to(root).as_posix()] = storage.file_hash(src)
    base_rel = native.relative_to(root).as_posix()
    refs[base_rel] = storage.file_hash(native)
    by_id = {}
    for item in parts:
        refs[item["path"]] = item["sha256"]
        refs[item["receipt"]] = item["receipt_sha256"]
        by_id[item["delivery_id"]] = item["path"]
    cols = ["date", "quarter", "holding_cusip", "traded_cusip", "whole_day_membership_proven"]
    dates = pd.DataFrame.from_records(daily.merged_rows(root, q, parts, columns=cols))
    dates["daily_file"] = dates.supplement_delivery_id.map(by_id).fillna(base_rel)
    dates.rename(columns={"date": "session", "whole_day_membership_proven": "whole_day"}, inplace=True)
    _require(dates.quarter.eq(q).all(), "Mismatched daily quarter")
    fields = ["date", *KEY[:3], "scheduled_minutes", "unique_minutes_combined", "preferred_source", "preferred_path"]
    coverage = pd.read_csv(src, usecols=fields, dtype=str, keep_default_na=False)
    _require(coverage.quarter.eq(q).all(), "Mismatched historical coverage")
    coverage["minutes"] = coverage.unique_minutes_combined.astype("int32")
    coverage["expected"] = coverage.scheduled_minutes.astype("int32")
    coverage["minute_source"] = coverage.preferred_source.replace(minutes.SOURCE_ALIAS)
    coverage["minute_file"] = ""
    mask = coverage.minutes > 0
    rel = coverage.loc[mask, "preferred_path"].str.replace("\\", "/", regex=False)
    _require(rel.str.fullmatch(r"美股分钟线/(?:独立来源补充/)?20(?:1[3-9]|2[01])-\d\d[.]parquet").all(),
             "Unexpected historical minute reference")
    coverage.loc[mask, "minute_file"] = "历史扩展/" + q + "/" + rel
    return _join(coverage.rename(columns={"date": "session"}), dates)


def _join(coverage, dates):
    block = coverage[KEY + ["minute_file", "minute_source", "minutes", "expected"]].merge(
        dates[KEY + ["daily_file", "whole_day"]], on=KEY, how="outer", validate="1:1")
    _require(block.session.between(START, "2025-12-31").all() and block.minutes.notna().all() and
             block.minutes.between(0, block.expected).all() and
             not block.duplicated(["holding_cusip", "session"]).any() and
             not block.duplicated(["traded_cusip", "session"]).any(), "Inconsistent stock coverage")
    block["daily_file"] = block.daily_file.fillna("")
    block["whole_day"] = block.whole_day.eq(True)
    block.loc[block.minutes == 0, ["minute_file", "minute_source"]] = ""
    return block.sort_values(["session", "holding_cusip"]).reset_index(drop=True)


def _year(root, year, extra, refs):
    base = safe_child(root, "美股日线", year)
    dates = []
    for path in sorted(base.glob("20??Q?.parquet")):
        path = safe_child(base, path.name)
        lo, hi = _bounds(path, "date")
        _require(lo[:4] == hi[:4] == year and hi < CUTOFF, "Mixed annual EOD period")
        rel = path.relative_to(root).as_posix()
        refs[rel] = storage.file_hash(path)
        fields = ["quarter", "cusip", "traded_cusip", "date", "full_session_within_disclosure_window",
                  "volume", "open", "high", "low", "close"]
        frame = pq.ParquetFile(path).read(columns=fields).to_pandas()
        # Retain the original file. A zero-volume placeholder is not a price observation.
        valid = ((frame.volume > 0) & (frame.low > 0) & frame.open.between(frame.low, frame.high)
                 & frame.close.between(frame.low, frame.high))
        frame["daily_file"] = rel
        frame["session"] = frame.date.astype(str)
        dates.append(frame[valid].rename(columns={"cusip": "holding_cusip",
                     "full_session_within_disclosure_window": "whole_day"}))
    src = safe_child(root, "美股分钟线", "分钟覆盖_交易日", "year=" + year, "交易日覆盖.parquet")
    lo, hi = _bounds(src, "session")
    _require(lo[:4] == hi[:4] == year and hi < CUTOFF, "Mixed annual minute coverage")
    refs[src.relative_to(root).as_posix()] = storage.file_hash(src)
    base = pq.ParquetFile(src).read(columns=KEY + ["expected_1m", "observed_1m", "source_1m"]).to_pandas()
    base = base.loc[base.expected_1m > 0].rename(columns={"expected_1m": "expected",
                "observed_1m": "minutes", "source_1m": "minute_source"})
    base["minute_file"] = ("美股分钟线/" + base.minute_source.fillna("") + "/year=" + year + "/" +
                           base.quarter + "/" + base.holding_cusip + ".parquet")
    return _join(_select(base, extra[extra.session.str.startswith(year)]), pd.concat(dates, ignore_index=True))


def _verify_source(root, task):
    rel, expected = task
    path = safe_child(root, rel)
    with path.open("rb") as stream:
        pf = pq.ParquetFile(stream)
        asset = _clock(pf)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # Check the actual stock/session populations, not just file existence.
        table = pf.read(columns=[asset, "session", "quarter"], use_threads=False)
        actual = table.group_by([asset, "session", "quarter"], use_threads=False).aggregate(
            [("session", "count")])
        counts = dict(zip(zip(*(actual[name].to_pylist() for name in (asset, "session", "quarter"))),
                          actual["session_count"].to_pylist()))
        for key, n in expected:
            if counts.get(key) != n:
                raise ValueError(f"Minute count/identity mismatch: {rel} {key} {n} vs {counts.get(key)}")
    return rel, digest


def build(root, *, progress=None):
    """Bind one compact, retrospective lookup. Reference all payloads in their existing locations."""
    root = safe_child(root)
    files, receipts = minutes.discover(root, CUTOFF, include_opening=True)
    refs = {p.relative_to(root).as_posix(): storage.file_hash(p) for p in receipts}
    extra = _files_by_day(root, files, refs)
    groups = daily.inventory(root)
    _require(len(groups) == 30, "Incomplete historical stock roster")
    blocks = {}
    for q, parts in groups.items():
        blocks[q] = _quarter(root, q, parts, refs)
    for year in range(2021, int(CUTOFF[:4])):
        blocks[str(year)] = _year(root, str(year), extra, refs)
    summary = Counter()
    periods = {}
    previous = ""
    for period, block in blocks.items():
        first, last = block.session.min(), block.session.max()
        _require(previous < first <= last < CUTOFF, "Overlapping archive periods")
        previous = last
        counts = dict(stock_days=len(block), daily=int(block.daily_file.ne("").sum()),
                      minutes=int(block.minutes.sum()), expected=int(block.expected.sum()),
                      no_minutes=int(block.minutes.eq(0).sum()))
        summary.update(counts)
        periods[period] = dict(first=first, last=last, **counts)
        if progress:
            progress(period, counts)
    index = pd.concat(blocks.values(), ignore_index=True)
    del blocks
    targets = index.loc[index.minutes > 0]
    def tasks():
        for rel, group in targets.groupby("minute_file", sort=True):
            cols = ["holding_cusip", "session", "quarter", "minutes"]
            yield rel, [((a, s, q), n) for a, s, q, n in group[cols].itertuples(index=False, name=None)]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for i, (rel, digest) in enumerate(workers.map(lambda item: _verify_source(root, item), tasks()), 1):
            _require(refs.get(rel, digest) == digest, "Source changed during reconciliation")
            refs[rel] = digest
            if progress and i % 1000 == 0:
                progress("minute_files", i)
    _require(set(index.daily_file) - {""} <= refs.keys(), "Unbound daily partition")
    meta = dict(schema=SCHEMA, cutoff=CUTOFF, first=periods["2013Q2"]["first"], last=previous,
                scope="retrospective archive only, never a decision-time ranking",
                periods=periods, counts=dict(summary), sources=refs,
                external_opening_windows=[p.relative_to(root).as_posix() for p in files
                                          if p.name.startswith("开盘")],
                readers={Path(x).name: storage.file_hash(x) for x in
                         (__file__, minutes.__file__, daily.__file__)})
    return meta, index


def publish(root, meta, index):
    """Add a content-addressed stock view without replacing the original shared delivery."""
    root = safe_child(root)
    base = safe_child(root, BASE)
    pointer = safe_child(base, INDEX)
    original = storage.read(pointer)
    _require(original.get("schema") == "tickmark-shared-data-index-v1" and
             storage.file_hash(safe_child(root, original["current"]["path"])) == original["current"]["sha256"],
             "Unverified parent shared-data delivery")
    _require(meta["schema"] == SCHEMA and meta["cutoff"] == CUTOFF and
             len(index) == meta["counts"]["stock_days"], "Incomplete stock lookup")
    identity = storage.digest(meta)
    folder = safe_child(base, identity)
    def write(tmp):
        path = tmp / "security-days.parquet"
        table = pa.Table.from_pandas(index, preserve_index=False).replace_schema_metadata(None)
        pq.write_table(table, path, compression="zstd", row_group_size=8192)
        _require(pq.ParquetFile(path).read().equals(table), "Index round trip failed")
        storage.write(tmp / "receipt.json", dict(identity=identity, inputs=meta,
                      lookup=dict(path=path.name, sha256=storage.file_hash(path))))
    created = storage.publish(folder, write)
    receipt = safe_child(folder, "receipt.json")
    link = dict(path=receipt.relative_to(root).as_posix(), sha256=storage.file_hash(receipt))
    checked = StockArchive(root, link=link)
    _require(checked.meta == meta, "Conflicting published stock delivery")
    if original.get("stock_history") != link:
        _require(storage.read(pointer) == original, "Shared index changed, retry with new binding")
        storage.atomic_write(pointer, dict(original, stock_history=link))
    _require(StockArchive(root).identity == identity, "Published reference not readable")
    return identity, created


class StockArchive:
    """Read a specific raw stock-day. The same source and file serve the entire minute window."""
    def __init__(self, root, *, link=None):
        self.root = safe_child(root)
        if link is None:
            link = storage.read(safe_child(root, BASE, INDEX))["stock_history"]
        _require(re.fullmatch(BASE + "/[a-f0-9]{64}/receipt[.]json", link["path"]), "Bad stock binding")
        receipt = safe_child(root, link["path"])
        _require(storage.file_hash(receipt) == link["sha256"], "Changed stock delivery")
        obj = storage.read(receipt)
        self.meta = obj["inputs"]
        self.identity = obj["identity"]
        _require(self.meta["schema"] == SCHEMA and self.meta["cutoff"] == CUTOFF and
                 self.identity == receipt.parent.name == storage.digest(self.meta), "Unverified stock identity")
        self.path = safe_child(receipt.parent, "security-days.parquet")
        _require(storage.file_hash(self.path) == obj["lookup"]["sha256"], "Changed stock-day lookup")
        lo, hi = _bounds(self.path, "session")
        _require(START <= lo <= hi < CUTOFF, "Stock-day lookup outside development")

    def day(self, session, holding_cusip):
        """Return coverage plus the daily row and single-source minutes as Arrow tables or None."""
        import pyarrow.dataset as ds
        _require(START <= data._day(session) < CUTOFF, "Outside development archive")
        rows = ds.dataset(str(self.path), format="parquet").to_table(filter=(
            (ds.field("session") == session) & (ds.field("holding_cusip") == holding_cusip)))
        if not rows.num_rows:
            raise KeyError((session, holding_cusip))
        _require(rows.num_rows == 1, "Ambiguous stock-day")
        record = rows.to_pylist()[0]
        def read(role):
            rel = record[role + "_file"]
            if not rel:
                return None
            path = safe_child(self.root, rel)
            with path.open("rb") as stream:
                pf = pq.ParquetFile(stream)
                if role == "minute":
                    asset, field = _clock(pf), "session"
                else:
                    first, last = _bounds(path, "date")
                    _require(START <= first <= last < CUTOFF, "Out-of-scope daily file")
                    asset = "holding_cusip" if "holding_cusip" in pf.schema.names else "cusip"
                    field = "date"
                stream.seek(0)
                _require(hashlib.file_digest(stream, "sha256").hexdigest() == self.meta["sources"][rel],
                         "Changed archive payload")
                stream.seek(0)
                day = pa.scalar(session).cast(pf.schema_arrow.field(field).type).as_py()
                predicate = ((ds.field(field) == day) & (ds.field(asset) == holding_cusip)
                             & (ds.field("quarter") == record["quarter"]))
                if "traded_cusip" in pf.schema.names:
                    predicate &= ds.field("traded_cusip") == record["traded_cusip"]
                fragment = ds.ParquetFileFormat().make_fragment(stream)
                result = fragment.to_table(filter=predicate, use_threads=False)
            _require(result.num_rows == (record["minutes"] if role == "minute" else 1),
                     "Unexpected stock-day payload size")
            if role == "minute":
                _require(pc.count_distinct(result["ts"]).as_py() == result.num_rows and
                         all(minutes.SOURCE_ALIAS.get(v, v) == record["minute_source"]
                             for v in result["source"].unique().to_pylist()), "Ambiguous minute tape")
                result = result.sort_by("ts")
            return result
        return record, read("daily"), read("minute")
