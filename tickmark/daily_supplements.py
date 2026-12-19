"""Receipt-bound historical EOD overlays. Raw coverage and research admission are separate."""
import hashlib
import json
import re

from . import data, storage
from .layout import safe_child
from .t1_history_daily import _bounds

_QUARTER = re.compile(r"20[0-9]{2}Q[1-4]")
_RELEASE = re.compile(r"开发期日线补数-(?:Yahoo代码沿革|Tiingo)-v[1-9][0-9]*")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_KEYS = ("date", "quarter", "holding_cusip", "traded_cusip")
_BASIS = {"Yahoo Finance": "vendor_split_adjusted", "Tiingo EOD": "source_ohlcv_basis_unconfirmed"}


def _check_quarter(q):
    if not _QUARTER.fullmatch(q) or not "2013Q2" <= q <= "2020Q3":
        raise ValueError("Not a development history quarter")


def _native(root, q):
    _check_quarter(q)
    return safe_child(root, "历史扩展", q, "美股日线", "全部来源日线.parquet")


def _releases(base):
    """Check the complete release chain before resolving any observation file."""
    remaining = {}
    for directory in sorted(base.glob("开发期日线补数-*")):
        if not _RELEASE.fullmatch(directory.name):
            continue
        file = safe_child(base, directory.name, "补数验收.json")
        content = file.read_bytes()
        r = json.loads(content)
        identity = r.pop("delivery_id")
        if (r["schema"] != "historical-raw-daily-supplement-v1"
                or r["source"] not in _BASIS or r["price_basis_certified"] is not False
                or r["historical_availability_certified"] is not False
                or not (data._day(r["first_session"]) <= data._day(r["last_session"])
                        < data._day(r["exclusive_market_session_cutoff"]) <= data.HARD_STOP)
                or storage.digest(r) != identity):
            raise ValueError("Invalid historical daily receipt: " + directory.name)
        outputs, result = r["outputs"], r["result"]
        if (not outputs or len({e["path"] for e in outputs}) != len(outputs)
                or sum(e["rows"] for e in outputs) != result["daily_added"]
                or result["missing_before"] - result["daily_added"] != result["missing_after"]
                or not 0 <= result["missing_after"] < result["missing_before"] <= result["daily_expected"]):
            raise ValueError("Inconsistent daily release counts")
        link = dict(path=file.relative_to(base).as_posix(), sha256=hashlib.sha256(content).hexdigest())
        remaining[directory.name] = r, identity, link

    previous = counts = None
    while remaining:
        choices = [name for name, (r, _, _) in remaining.items() if r.get("previous_release") == previous]
        if len(choices) != 1:
            raise ValueError("Missing, changed or ambiguous daily predecessor")
        name = choices[0]
        r, identity, previous = remaining.pop(name)
        result = r["result"]
        if counts and counts != (result["daily_expected"], result["missing_before"]):
            raise ValueError("Discontinuous daily coverage chain")
        counts = result["daily_expected"], result["missing_after"]
        yield name, r, identity, previous


def _period(path, cutoff):
    lo, hi = _bounds(path, "date")
    if lo >= cutoff:
        return None
    if hi >= cutoff or _bounds(path, "end")[1] >= cutoff:
        raise ValueError("Split historical daily partition at the earlier cutoff")
    return lo, hi


def inventory(root, cutoff=data.HARD_STOP, *, quarters=None):
    """Bind by quarter using only receipts and footers, never an observation payload."""
    import pyarrow.parquet as pq

    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Historical daily cutoff exceeds development")
    base = safe_child(root, "历史扩展")
    all_quarters = quarters is None
    if all_quarters:
        quarters = [p.name for p in base.glob("20??Q?") if "2013Q2" <= p.name <= "2020Q3"]
    root = safe_child(root)
    wanted = set(quarters)
    catalog = {}
    for q in sorted(wanted):
        if _period(_native(root, q), cutoff):
            catalog[q] = []
    for name, receipt, identity, link in _releases(base):
        for entry in receipt["outputs"]:
            q = entry["path"].split("/")[0]
            _check_quarter(q)
            if (entry["path"] != q + "/日线补充.parquet" or entry["rows"] < 1
                    or not _DIGEST.fullmatch(entry["sha256"])):
                raise ValueError("Invalid historical daily output")
            if q not in wanted:
                if not all_quarters:
                    continue
                raise ValueError("Missing historical daily base")
            path = safe_child(base, name, q, "日线补充.parquet")
            period = _period(path, cutoff)
            if not period:
                continue
            first, last = period
            if (q not in catalog or not receipt["first_session"] <= first <= last <= receipt["last_session"]
                    or pq.ParquetFile(path).metadata.num_rows != entry["rows"]):
                raise ValueError("Historical daily receipt does not match its partition")
            digest = receipt["inputs"][q]["native_daily"]
            if not _DIGEST.fullmatch(digest) or any(p["base_sha256"] != digest for p in catalog[q]):
                raise ValueError("Conflicting historical daily bases")
            catalog[q].append(dict(path=path.relative_to(root).as_posix(), first=first, last=last,
                                   sha256=entry["sha256"], rows=entry["rows"], base_sha256=digest,
                                   source=receipt["source"], delivery_id=identity,
                                   receipt="历史扩展/" + link["path"], receipt_sha256=link["sha256"]))
    return catalog


def _project(path, columns, digest):
    import pyarrow.parquet as pq

    with path.open("rb") as stream:
        if digest:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Historical daily file changed: " + str(path))
            stream.seek(0)
        table = pq.ParquetFile(stream).read(columns=columns, use_threads=False)
    if columns and not set(columns) <= set(table.column_names):
        raise ValueError("Incomplete historical daily projection")
    return table


def merged_rows(root, quarter, partitions=None, *, cutoff=data.HARD_STOP, columns=None):
    """Stream a checked quarter of raw prices. Never overwrite an existing holding or traded day.

    An explicit partitions list pins this quarter's receipts. No raw row is promoted to
    an executable quote. The caller may request just identifiers for a coverage check.
    """
    root = safe_child(root)
    current = inventory(root, cutoff, quarters=[quarter]).get(quarter)
    if current is None or (partitions is not None and partitions != current):
        raise ValueError("Historical daily sources outside cutoff or changed after registration")
    wanted = None if columns is None else list(columns)
    fields = list(dict.fromkeys([*_KEYS, "source", "price_basis", "whole_day_membership_proven",
                                 *(wanted or [])])) if wanted is not None else None
    native = _native(root, quarter)
    base_hash = current[0]["base_sha256"] if current else None
    tables = [(None, _project(native, fields, base_hash))]
    for part in current:
        path = safe_child(root, part["path"])
        tables.append((part, _project(path, fields, part["sha256"])))

    # Preflight all keys before yielding anything, even with a narrow price-only projection.
    holding, traded = set(), set()
    for part, table in tables:
        for row in table.select(_KEYS).to_pylist():
            d, q, h, t = (row[k] for k in _KEYS)
            if q != quarter or not h or not t or data._day(str(d)) >= cutoff:
                raise ValueError("Historical daily identity mismatch")
            if (h, d) in holding or (t, d) in traded:
                raise ValueError("Duplicate historical security-day")
            holding.add((h, d))
            traded.add((t, d))
        if part and (table["source"].unique().to_pylist() != [part["source"]]
                     or table["price_basis"].unique().to_pylist() != [_BASIS[part["source"]]]):
            raise ValueError("Invalid raw daily source or price basis")

    for part, table in tables:
        view = table if wanted is None else table.select(wanted)
        for batch in view.to_batches(max_chunksize=2048):
            for row in batch.to_pylist():
                row["supplement_delivery_id"] = part["delivery_id"] if part else None
                yield row
