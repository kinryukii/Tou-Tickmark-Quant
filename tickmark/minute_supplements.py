"""Receipt-bound development minute archives. Discovery never projects market values."""
import hashlib
import re

from . import data, storage
from .layout import safe_child

SOURCE_ALIAS = {"syncster_archive": "syncster",
                "Tiingo 24x5 consolidated intraday": "tiingo_24x5"}
SOURCES = ("finnhub_archive", "tiingo_24x5", "alpaca_archive")
LEGACY = ("开发期分钟补数-2021至2025-v1", "开发期分钟补数-2021至2025-v2")
FULL = "raw-minute-opening-and-full-session-supplement-v1"
_SESSION = re.compile(r"year=(202[1-5])/(?:(?:新增|日内|整场|开盘窗口)一分钟|开盘十分钟)行情[.]parquet")
_OPEN = ("开盘十分钟行情.parquet", "开盘窗口一分钟行情.parquet")
_YEARLY = re.compile(r"开发期分钟补数-2025-Tiingo全年核对-v([1-9][0-9]*)")


def _check_file(path, spec, first, last, *, legacy):
    import pyarrow.parquet as pq
    rows, checksum = spec.get("rows"), spec.get("sha256")
    if type(rows) is not int or rows < 1 or not re.fullmatch("[a-f0-9]{64}", checksum or ""):
        raise ValueError(f"Invalid historical minute supplement partition: {path}")
    # Both clocks must be bounded before hashing or decoding a single data page.
    with path.open("rb") as stream:
        reader = pq.ParquetFile(stream)
        schema = reader.schema_arrow
        key = "holding_cusip" if "holding_cusip" in schema.names else "cusip"
        fields = {key, "session", "ts", "quarter", "source", "open", "close"}
        if not legacy:
            fields.update(("holding_cusip", "traded_cusip", "high", "low", "volume"))
        if (not fields.issubset(schema.names) or getattr(schema.field("ts").type, "tz", None) != "UTC"
                or reader.metadata.num_rows != rows):
            raise ValueError(f"Unverified minute supplement schema or row count: {path}")
        for i in range(reader.num_row_groups):
            group = reader.metadata.row_group(i)
            clocks = []
            for name in ("session", "ts"):
                stats = group.column(schema.get_field_index(name)).statistics
                if not stats or not stats.has_min_max or stats.num_values != group.num_rows:
                    raise ValueError(f"Unbounded minute supplement: {path}")
                clocks.append((data._day(str(stats.min)[:10]), data._day(str(stats.max)[:10])))
            lo, hi = clocks[0]
            if clocks[1] != clocks[0] or not first <= lo <= hi <= last:
                raise ValueError(f"Minute supplement outside receipt or cutoff: {path}")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Minute supplement differs from supplier receipt: {path}")
    return checksum


def discover(root, cutoff=data.HARD_STOP, *, include_opening=False, legacy_only=False):
    """Return one verified file map and the supplying manifests, without any .pending data.

    Some 2021–24 batches were published under a fixed year=2025 directory.
    Their receipt interval and both physical clocks govern admission.
    """
    from datetime import date, timedelta
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Minute supplements cross the development boundary")
    base = safe_child(root, "美股分钟线")
    files, manifests = {}, []
    folders = [safe_child(base, name) for name in LEGACY]
    if not legacy_only:
        folders.extend(safe_child(base, p.name) for p in sorted(base.glob("开发期分钟补数-202[1-5]*"))
                       if p.name not in LEGACY)
    for folder in folders:
        manifest = safe_child(folder, "补数验收.json")
        if not manifest.is_file():
            continue
        legacy = folder.name in LEGACY
        if not legacy and folder.name.split("-")[1][:4] + "-01-01" >= cutoff:
            continue
        entry = storage.read(manifest)
        schema = entry.get("schema", "")
        if folder.name == LEGACY[0]:
            valid = entry.get("kind") == "inventory_backfill"
        elif folder.name == LEGACY[1]:
            valid = schema == "raw-minute-inventory-supplement-v2"
        else:
            valid = schema == FULL or re.fullmatch(r"raw-minute-inventory-supplement-year-end-v[123]", schema)
        exclusive = entry.get("exclusive_market_session_cutoff", entry.get("exclusive_observation_cutoff"))
        if (not valid or not entry.get("delivery_id") or not exclusive or data._day(exclusive) > data.HARD_STOP
                or not isinstance(entry.get("outputs"), list)):
            raise ValueError(f"Unverified historical minute supplement receipt: {manifest}")
        until = (date.fromisoformat(min(cutoff, exclusive)) - timedelta(days=1)).isoformat()
        if not legacy:
            first, last = data._day(entry["first_session"]), data._day(entry["last_session"])
            if not "2021-01-01" <= first <= last < exclusive:
                raise ValueError(f"Invalid minute receipt dates: {manifest}")
            if first > until:
                continue
            last = min(last, until)
        version = _YEARLY.fullmatch(folder.name)
        if version and int(version[1]) > 1:
            prior = folder.name.rsplit("v", 1)[0] + "v" + str(int(version[1]) - 1)
            link = entry.get("inputs", {}).get("previous_yearly_receipt") or {}
            previous = safe_child(base, prior, "补数验收.json")
            if (link.get("path") != prior + "/补数验收.json" or not previous.is_file()
                    or storage.file_hash(previous) != link.get("sha256")):
                raise ValueError(f"Unverified prior minute release: {manifest}")
        before = len(files)
        for item in entry["outputs"]:
            rel = item["path"].replace("\\", "/")
            if not rel.endswith("行情.parquet"):
                continue
            match = _SESSION.fullmatch(rel)
            if not match or (legacy and not rel.endswith("/新增一分钟行情.parquet")):
                raise ValueError(f"Unexpected minute supplement file: {rel}")
            if not include_opening and rel.endswith(_OPEN):
                continue
            if legacy:
                first = match[1] + "-01-01"
                last = min(match[1] + "-12-31", until)
                if first > last:
                    continue
            elif match[1] != "2025" and (first[:4] != match[1] or last[:4] != match[1]):
                raise ValueError(f"Minute receipt year mismatch: {rel}")
            path = safe_child(folder, *rel.split("/"))
            if path in files:
                raise ValueError(f"Duplicate minute supplement partition: {path}")
            files[path] = _check_file(path, item, first, last, legacy=legacy)
        if legacy or len(files) > before:
            manifests.append(manifest)
    return files, manifests
