"""Build T5's compact, historical half-hour minute-feature projections from a frozen plan."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import pipeline, storage, t5_data
from .layout import safe_child
from .resources import JobMeter

MINUTE_US = 60_000_000
FIELDS = ("ts", "session", "cusip", "quarter", "source", "open", "high", "low", "close", "volume")
SCHEMA = pa.schema([("asset", pa.string()), ("session", pa.string()), ("decision_at", pa.timestamp("us", tz="UTC")),
                    ("minute_return_30m", pa.float64()), ("minute_dollar_volume_30m", pa.float64()),
                    ("missing_reason", pa.string())])


def _calendar(data_root, plan, year):
    t5 = safe_child(data_root, "T5")
    ref = plan["calendar"]
    path = safe_child(t5, *Path(ref["path"]).parts)
    if storage.file_hash(path) != ref["sha256"]:
        raise ValueError("T5 calendar reference changed")
    cal = storage.read(path)
    parts = t5_data.shared_calendar_parts(data_root, cal["shared_calendar"], plan["exclusive_cutoff"])
    sessions, _ = t5_data._calendar(parts, cal["source_identity"])
    days = [d for d in sorted(sessions) if d.startswith(str(year) + "-")]
    opens, closes = (np.asarray([int(sessions[d][i].timestamp()) // 60 for d in days]) for i in (0, 1))
    if not days:
        raise ValueError("Missing shared calendar for input year")
    return np.asarray(days), opens, closes


def _source(data, plan, item, cal, matrix, bad):
    root = safe_child(data, *Path(plan["raw_directory"]).parts)
    year, quarter, asset = (item[k] for k in ("year", "quarter", "asset"))
    path = safe_child(root, f"year={year}", quarter, asset + ".parquet")
    lo = datetime(year, 1, 1, tzinfo=timezone.utc)
    hi = min(datetime(year + 1, 1, 1, tzinfo=timezone.utc),
             datetime.fromisoformat(plan["exclusive_cutoff"]).replace(tzinfo=timezone.utc))
    if "sha256" in item:
        if not item["first"] <= item["last"] <= item["last_knowledge_date"] < plan["exclusive_cutoff"]:
            raise ValueError("T4 normalized partition exceeds the frozen knowledge boundary")
        lo = max(lo, datetime.fromisoformat(item["first"]).replace(tzinfo=timezone.utc))
        hi = min(hi, datetime.fromisoformat(item["last"]).replace(tzinfo=timezone.utc) + timedelta(days=1))
    def check_version():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item["size"], item["mtime_ns"]):
            raise ValueError("Frozen minute input changed: " + path.name)
    check_version()
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    if not set(FIELDS) <= set(schema.names) or getattr(schema.field("ts").type, "tz", None) != "UTC":
        raise ValueError("Unknown minute schema or UTC clock")
    tcol = parquet.schema.names.index("ts")
    # Authorize *every* row group before opening, hashing or decoding any payload.
    for i in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(i)
        stats = group.column(tcol).statistics
        if not stats or not stats.has_min_max or stats.null_count != 0 or not lo <= stats.min <= stats.max < hi:
            raise ValueError(f"Unproven or mixed minute row group: {item['year']}/{quarter}/{asset}/{i}")
    sha = storage.file_hash(path)
    if "sha256" in item and sha != item["sha256"]:
        raise ValueError("T4 normalized input differs from the frozen source")
    days, opens, closes = cal
    width = int(np.max(closes - opens))
    total = duplicates = conflicts = rth = invalid = 0
    last = None
    labels = set()
    for batch in parquet.iter_batches(batch_size=32768, columns=FIELDS, use_threads=False):
        raw = dict(zip(batch.schema.names, batch.columns))
        if any(x.null_count for x in raw.values()):
            raise ValueError("Null in minute identity/OHLCV")
        if not pc.all(pc.equal(raw["cusip"], asset)).as_py() or not pc.all(pc.equal(raw["quarter"], quarter)).as_py():
            raise ValueError("Wrong security or report-quarter identity")
        row_labels = pc.unique(raw["source"]).to_pylist()
        if not all(isinstance(v, str) and v.strip() for v in row_labels):
            raise ValueError("Missing source attribution")
        labels.update(row_labels)
        # Parse repeated session strings once per dictionary, then validate with integer UTC days.
        us = pc.cast(pc.cast(raw["ts"], pa.timestamp("us", tz="UTC"), safe=True), pa.int64()).to_numpy()
        sessions = raw["session"].dictionary_encode()
        days = pc.cast(pc.cast(sessions.dictionary, pa.date32()), pa.int32()).to_numpy()
        if np.any(days[sessions.indices.to_numpy()] != us // (MINUTE_US * 1440)):
            raise ValueError("Session/date mismatch")
        if np.any(us % MINUTE_US) or np.any(np.diff(us) <= 0) or (last is not None and us[0] <= last):
            raise ValueError("Off-grid or non-monotone minute timestamps")
        last = us[-1]
        ts = us // MINUTE_US
        ix = np.searchsorted(opens, ts, side="right") - 1
        inside = (ix >= 0) & (ts < closes[np.maximum(ix, 0)])
        total += len(ts)
        if not np.any(inside):
            continue
        ix, ts = ix[inside], ts[inside]
        pos = ix * width + ts - opens[ix]
        vals = np.column_stack([raw[k].to_numpy()[inside] for k in ("open", "high", "low", "close", "volume")])
        op, high, low, close, vol = vals.T
        rejected = (~np.isfinite(vals).all(axis=1) | (low <= 0) | (vol < 0) | (vol != np.floor(vol))
                    | (high < np.maximum(op, close)) | (low > np.minimum(op, close)))
        invalid += int(rejected.sum())
        bad[pos[rejected]] = 2
        # Keep the visit on the covered-session grid even if its only quote is unusable.
        vals[rejected] = 0.0
        rth += len(pos)
        seen = ~np.isnan(matrix[pos, 0])
        if np.any(seen):
            dup = pos[seen]
            conflict = np.any(matrix[dup] != vals[seen], axis=1)
            bad[dup[conflict]] = np.maximum(bad[dup[conflict]], 1)
            duplicates += len(dup)
            conflicts += int(conflict.sum())
        matrix[pos[~seen]] = vals[~seen]
    check_version()
    return {**item, "sha256": sha, "source_labels": sorted(labels), "rows": total, "rth_rows": rth,
            "overlapping_rows": duplicates, "conflicting_rows": conflicts, "invalid_price_or_volume_rows": invalid}


def _project(cal, asset, matrix, bad):
    days, opens, closes = cal
    width = int(np.max(closes - opens))
    observed_days = np.flatnonzero((~np.isnan(matrix[:, 0])).reshape(-1, width).any(axis=1))
    day_ix = np.repeat(observed_days, (closes[observed_days] - opens[observed_days] - 1) // 30)
    offsets = np.tile(np.arange(30, width, 30), len(observed_days))
    day_mask = np.repeat(closes[observed_days] - opens[observed_days], len(np.arange(30, width, 30)))
    offsets = offsets[offsets < day_mask]
    reason = np.full(len(day_ix), "", dtype=object)
    returns, amount = (np.full(len(day_ix), np.nan) for _ in range(2))
    first = offsets == 30
    reason[first] = "insufficient_published_minutes_since_open"
    valid = np.flatnonzero(~first)
    if len(valid):
        win = (day_ix[valid] * width + offsets[valid] - 31)[:, None] + np.arange(30)
        values = matrix[win]
        complete = ~np.isnan(values[:, :, 0]).any(axis=1)
        conflicted = (bad[win] == 1).any(axis=1)
        rejected = (bad[win] == 2).any(axis=1)
        traded = (values[:, 0, 4] > 0) & (values[:, -1, 4] > 0)
        reason[valid[~complete]] = "minute_missing"
        reason[valid[complete & ~traded]] = "no_trade_at_window_endpoint"
        reason[valid[conflicted]] = "conflicting_archive_rows"
        reason[valid[rejected]] = "invalid_archive_price_or_volume_units"
        eligible = complete & ~conflicted & ~rejected & traded
        indices = valid[eligible]
        returns[indices] = values[eligible, -1, 3] / values[eligible, 0, 0] - 1
        amount[indices] = (values[eligible, :, 3] * values[eligible, :, 4]).sum(axis=1)
    return pa.Table.from_arrays([pa.array([asset] * len(day_ix)), pa.array(days[day_ix]),
                  pa.array((opens[day_ix] + offsets) * MINUTE_US, type=SCHEMA.field("decision_at").type),
                  pa.array(returns, mask=reason != ""), pa.array(amount, mask=reason != ""), pa.array(reason)], schema=SCHEMA)


def _priority_windows(data, priority, year):
    """Read only clock, identity and eligibility from the frozen higher-priority source."""
    part, = [p for p in priority["partitions"] if p["year"] == year]
    path = safe_child(data, "T5", "historical-minutes", priority["plan"], *Path(part["path"]).parts)
    parquet = pq.ParquetFile(path)
    index = parquet.schema.names.index("decision_at")
    for group in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(group).column(index).statistics
        if not stats or not stats.has_min_max or stats.min.year != year or stats.max.year != year or year >= 2026:
            raise ValueError("Unbounded priority-source feature times")
    if storage.file_hash(path) != part["sha256"]:
        raise ValueError("Priority projection failed integrity check")
    groups = defaultdict(list)
    for batch in parquet.iter_batches(batch_size=32768, columns=["asset", "decision_at", "missing_reason"], use_threads=False):
        eligible = pc.equal(batch.column(2), "")
        active = batch.filter(eligible)
        if active.num_rows:
            assets = active.column(0).dictionary_encode()
            codes = assets.indices.to_numpy()
            times = pc.cast(active.column(1), pa.int64()).to_numpy()
            for code, name in enumerate(assets.dictionary.to_pylist()):
                groups[name].append(times[codes == code])
    return {k: np.concatenate(v) for k, v in groups.items()}


def _compute(data, plan, items, write=None):
    year = items[0]["year"]
    cal = _calendar(data, plan, year)
    width = int(np.max(cal[2] - cal[1]))
    by_asset = defaultdict(list)
    for item in items:
        by_asset[item["asset"]].append(item)
    reasons, sources = Counter(), []
    prior = [plan["priority_source"]] if "priority_source" in plan else plan.get("priority_sources", [])
    active = [p for p in prior if any(part["year"] == year for part in p["partitions"])]
    priority = None
    if active:
        combined = defaultdict(list)
        for p in active:
            for asset, times in _priority_windows(data, p, year).items():
                combined[asset].append(times)
        priority = {asset: np.unique(np.concatenate(clocks)) for asset, clocks in combined.items()}
    suppressed = 0
    for asset, files in sorted(by_asset.items()):
        matrix = np.full((len(cal[0]) * width, 5), np.nan)
        bad = np.zeros(len(matrix), dtype=np.uint8)
        for item in files:
            sources.append(_source(data, plan, item, cal, matrix, bad))
        projected = _project(cal, asset, matrix, bad)
        reasons.update(projected["missing_reason"].to_pylist())
        if priority is not None:
            complete = pc.equal(projected["missing_reason"], "").to_numpy()
            times = pc.cast(projected["decision_at"], pa.int64()).to_numpy()
            overlap = np.isin(times, priority.get(asset, ()), assume_unique=True)
            suppressed += int(np.count_nonzero(complete & overlap))
            projected = projected.filter(pa.array(complete & ~overlap))
        if write and projected.num_rows:
            write(projected)
    scheduled = sum(reasons.values())
    eligible = reasons.pop("", 0) - suppressed
    return {"year": year, "asset_count": len(by_asset), "input_rows": sum(s["rows"] for s in sources),
            "rth_input_rows": sum(s["rth_rows"] for s in sources), "source_bytes": sum(s["size"] for s in sources),
            "review_rows": scheduled if priority is None else eligible, "eligible_rows": eligible,
            "candidate_reviews": scheduled, "priority_covered_rows": suppressed,
            "missing_reasons": dict(reasons), "sources": sources}


def execute(run_id, stage):
    if not re.fullmatch("[0-9a-f]{64}", run_id):
        raise ValueError("Invalid T5 historical plan")
    meter = JobMeter()
    started = perf_counter()
    data = pipeline.LAYOUT.data
    out = safe_child(data, "T5", "historical-minutes", run_id)
    plan = storage.read(safe_child(out, "plan.json"))
    if (storage.digest(plan) != run_id or plan["source"] not in ("finnhub_archive", "syncster") or
            not plan["raw_directory"].endswith("/" + plan["source"]) or
            plan["exclusive_cutoff"] > pipeline.CUTOFF or plan["paired_execution_eligible"] is not False):
        raise ValueError("T5 frozen historical plan mismatch")
    files = plan["files"]
    evidence = plan["clock_evidence"]
    if storage.file_hash(safe_child(data, *Path(evidence["path"]).parts)) != evidence["sha256"]:
        raise ValueError("T5 minute source evidence changed since registration")
    version = storage.file_hash(Path(__file__))
    complete = safe_child(out, "result.json")
    if stage == "build" and complete.is_file():
        prior = storage.read(complete)
        if prior["plan"] != run_id:
            raise ValueError("T5 completed projection references another plan")
        for part in prior["partitions"]:
            if storage.file_hash(safe_child(out, *Path(part["path"]).parts)) != part["sha256"]:
                raise ValueError("T5 completed projection failed checksum validation")
        return prior
    if stage == "pilot":
        representative = [f for f in files if (f["year"], f["quarter"]) == (files[0]["year"], files[0]["quarter"])]
        result = _compute(data, plan, representative)
        result.pop("sources")
        result.update(first_security=files[0]["asset"], quarter=files[0]["quarter"],
                      file_count=len(representative), runtime_s=perf_counter()-started, resources=meter.snapshot(),
                      plan=run_id, implementation=version)
        if result["resources"].get("process_peak_working_set_bytes", 2**63) > plan["resource_guard"]["peak_working_set_bytes"]:
            raise ValueError("Representative quarter exceeds RAM budget")
        storage.atomic_write(safe_child(out, "pilot.json"), result)
        return result
    pilot = storage.read(safe_child(out, "pilot.json"))
    if pilot["plan"] != run_id or pilot["implementation"] != version or not pilot["eligible_rows"]:
        raise ValueError("Missing matching representative-quarter measurement")
    years = sorted({f["year"] for f in files})
    parts = []
    for year in years:
        year_dir = safe_child(out, f"year={year}")
        def build(staging):
            path = staging / "projection.parquet"
            with pq.ParquetWriter(path, SCHEMA, compression="zstd", use_dictionary=["asset","session","missing_reason"]) as writer:
                result = _compute(data, plan, [f for f in files if f["year"] == year], writer.write_table)
            result.update(implementation=version, plan=run_id, sha256=storage.file_hash(path),
                          payload_bytes=path.stat().st_size, resources=meter.snapshot())
            if result["resources"]["process_peak_working_set_bytes"] > plan["resource_guard"]["peak_working_set_bytes"]:
                raise ValueError("T5 year exceeds measured RAM budget")
            storage.write(staging / "receipt.json", result)
        storage.publish(year_dir, build)
        receipt = storage.read(safe_child(year_dir, "receipt.json"))
        file = safe_child(year_dir, "projection.parquet")
        if receipt["implementation"] != version or receipt["plan"] != run_id or storage.file_hash(file) != receipt["sha256"]:
            raise ValueError("T5 historical year changed; freeze a revised plan")
        parts.append({k: receipt[k] for k in ("year","asset_count","review_rows","eligible_rows","input_rows",
                                               "rth_input_rows","payload_bytes","sha256")} | {"path": file.relative_to(out).as_posix()})
        if sum(p["payload_bytes"] for p in parts) > plan["resource_guard"]["output_bytes"]:
            raise ValueError("T5 projection exceeds registered output budget")
    summary = dict(plan=run_id, implementation=version, kind="historical_provider_bar_proxy", partitions=parts,
                   source_files=len(files), source_bytes=sum(f["size"] for f in files),
                   unique_assets=len({f["asset"] for f in files}), pilot=pilot["quarter"],
                   resources=meter.snapshot(), elapsed_s=perf_counter()-started,
                   **{k:sum(p[k] for p in parts) for k in ("review_rows","eligible_rows","input_rows","rth_input_rows","payload_bytes")})
    storage.atomic_write(safe_child(out,"result.json"), summary)
    return summary


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["pilot", "build"])
    arg.add_argument("run_id")
    args = arg.parse_args()
    print(json.dumps(execute(args.run_id, args.stage), ensure_ascii=True, indent=2))

