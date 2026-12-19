"""Publish bounded, lagged per-session T6 features from verified month-archive comparisons."""
import csv
import hashlib
import json
import os
import tempfile
import struct
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from tickmark import storage, t6_samples
from tickmark.layout import safe_child


FEATURES = ["mean_observed_log_return", "observed_rms_log_return", "observed_volume_hhi", "regular_session_coverage"]
OHLCV = ["open", "high", "low", "close", "volume"]


def _digest(rows):
    h = hashlib.sha256()
    for stamp, values in sorted(rows.items()):
        h.update(struct.pack(">qddddQ", int(stamp.timestamp()), *values))
    return h.hexdigest()


def _symbol_rows(root, check, item, calendar):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    source = safe_child(root, *Path(item["native_path"]).parts)
    year_dir, quarter = source.parts[-3:-1]
    if (source.stem != item["cusip"] or year_dir != "year=" + check["month"][:4]
            or source.parts[-5:-3] != ("美股分钟线", "finnhub_archive")):
        raise ValueError("unexpected verified native path")
    if check["month_public_since_utc"][:10] >= "2026-01-01":
        raise ValueError("monthly file was not publicly available in development")
    pf = pq.ParquetFile(source)
    ix = pf.schema.names.index("ts")
    for i in range(pf.num_row_groups):
        bounds = pf.metadata.row_group(i).column(ix).statistics
        if not bounds or not bounds.has_min_max or not (str(bounds.min.year)==str(bounds.max.year)==year_dir[5:]):
            raise ValueError("unproven physical year before hashing native payload")
    if storage.file_hash(source) != item["local_sha256"]:
        raise ValueError("verified native payload changed")
    days = sorted(item["local_dates"])
    all_rows = {}
    dates = set(days)
    predicate = ds.field("session").isin([datetime.fromisoformat(d).date() for d in days]
        if str(pf.schema_arrow.field("session").type).startswith("date") else days)
    for batch in ds.dataset(source,format="parquet").to_batches(
            columns=["ts", "session", "source", "source_symbol", "cusip", "quarter", *OHLCV], filter=predicate,
            batch_size=2048, use_threads=False):
        for r in batch.to_pylist():
            stamp = r["ts"]
            day = str(r["session"])
            if not (day in dates and day.startswith(check["month"]) and stamp.date().isoformat()==day
                    and calendar[day][0]<=stamp<calendar[day][1] and stamp.second==stamp.microsecond==0
                    and r["source"]=="finnhub_archive" and r["source_symbol"]==item["symbol"]
                    and r["cusip"]==source.stem and r["quarter"]==quarter and stamp not in all_rows):
                raise ValueError("source identity, minute or date differs from verified comparison")
            all_rows[stamp] = tuple(float(r[k]) for k in OHLCV[:4]) + (int(r["volume"]),)
    if _digest(all_rows)!=item["normalized_local_sha256"]:
        raise ValueError("normalized native data differs from compared version")
    by_day = defaultdict(dict)
    for stamp, vals in sorted(all_rows.items()):
        by_day[stamp.date().isoformat()][stamp] = vals
    for day, values in by_day.items():
        yield day_feature(item["cusip"], item["symbol"], day, values, calendar[day], check,
                          "finnhub_archive", day in item["days_with_difference"])


def day_feature(asset, symbol, day, values, session, check, source, mismatch=False):
    op, close = session
    expected = int((close - op).total_seconds() // 60)
    quotes = ((stamp, dict(zip(OHLCV, value), source=source)) for stamp, value in sorted(values.items()))
    daily, count, reason = t6_samples._observed_features(quotes, expected, source)
    volume = sum(value[-1] for value in values.values())
    valid = daily is not None and volume > 0 and not mismatch
    feature = None
    if valid:
        hhi = sum(value[-1] ** 2 for value in values.values()) / volume ** 2
        feature = [daily[0], daily[1], hhi, daily[3]]
    elif mismatch:
        reason = "upstream_native_mismatch"
    elif volume == 0:
        reason = "zero_observed_share_volume"
    return dict(asset=asset, source_symbol=symbol, observation_session=day,
                available_at_utc=check["month_public_since_utc"], minute_count=count, expected_minutes=expected,
                features=feature, missing_reason="" if valid else reason, source=source, tape_sha256=_digest(values),
                upstream_lfs_sha256=check["upstream_lfs_sha256"])


def chunk_name(check):
    return f"{check['month']}-g{check['remote_row_group']:03}{check.get('chunk_suffix', '')}.jsonl"


def publish_chunk(folder, check, rows):
    name = chunk_name(check)
    path = safe_child(folder, name)
    rows = sorted(rows, key=lambda r: (r["asset"], r["observation_session"]))
    if not rows or len({(r["asset"], r["observation_session"]) for r in rows}) != len(rows):
        raise ValueError("duplicate or empty published security-day")
    payload = b"".join(storage.encode(r) + b"\n" for r in rows)
    digest = hashlib.sha256(payload).hexdigest()
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".minute-chunk-", delete=False) as f:
            temp = Path(f.name)
            f.write(payload)
        try:
            if os.name == "nt":
                temp.rename(path)
            else:
                os.link(temp, path)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    if storage.file_hash(path) != digest:
        raise ValueError("conflicting immutable minute feature chunk")
    return {"path": name, "sha256": digest, "rows": len(rows), "usable_rows": sum(r["features"] is not None for r in rows),
            "minute_count": sum(r["minute_count"] for r in rows), "assets": len({r["asset"] for r in rows}),
            "available_at_utc": check["month_public_since_utc"]}


def publish(root):
    root = safe_child(root)
    index_path = safe_child(root,"T6","minute-source-index-v1.json")
    index = storage.read(index_path)
    folder = safe_child(root,"T6","lagged-minute-features-v1")
    folder.mkdir(exist_ok=True)
    manifest_path = safe_child(folder,"manifest.json")
    prior = storage.read(manifest_path) if manifest_path.exists() else {}
    chunks = {c["path"]:c for c in prior.get("chunks",[])}
    for check in index.get("row_level_verifications",[]):
        name = chunk_name(check)
        path = safe_child(folder,name)
        if name in chunks:
            if storage.file_hash(path)!=chunks[name]["sha256"]:
                raise ValueError("previously published minute features changed")
            continue
        calendar_path = safe_child(root,*Path(check["window_source"]).parts)
        with calendar_path.open(encoding="utf-8-sig",newline="") as f:
            calendar = {r["session"]:tuple(datetime.fromisoformat(r[k]) for k in ("open_at","close_at"))
                        for r in csv.DictReader(f) if r["session"].startswith(check["month"])}
        rows = sorted((row for item in check["candidates"] for row in _symbol_rows(root,check,item,calendar)),
                      key=lambda r:(r["asset"],r["observation_session"]))
        chunks[name] = publish_chunk(folder,check,rows)
    for check in index.get("publisher_feature_verifications", []):
        chunk = check["chunk"]
        path = safe_child(folder, chunk_name(check))
        if chunk["path"] != path.name or storage.file_hash(path) != chunk["sha256"]:
            raise ValueError("publisher minute feature chunk differs from release evidence")
        chunks[path.name] = chunk
    out = {"schema":"t6-lagged-minute-features-v1","kind":"real","cutoff_exclusive":"2026-01-01",
           "feature_names":FEATURES,"source_evidence":"../minute-source-index-v1.json",
           "minimum_observed_minutes":t6_samples.MIN_MINUTE_BARS,
           "join":"Filter available_at_utc <= decision_at and observation_session <= decision session for the same asset. The consumer applies its registered lookback; missing features remain missing.",
           "chunks":[chunks[k] for k in sorted(chunks)]}
    if prior != out:
        storage.atomic_write(manifest_path,out)
    return out


if __name__=="__main__":
    from tickmark.pipeline import LAYOUT
    result = publish(LAYOUT.data)
    print(json.dumps({"chunks":len(result["chunks"]),"rows":sum(c["rows"] for c in result["chunks"]),
                      "usable":sum(c["usable_rows"] for c in result["chunks"]),"minutes":sum(c["minute_count"] for c in result["chunks"])}))
