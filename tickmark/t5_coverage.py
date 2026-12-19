"""Count unique T5 dual-frequency review keys without copying either feature table."""
import argparse
import hashlib
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import pipeline, storage, t5_data, t5_publish, t5_reconstruct
from .layout import safe_child
from .resources import JobMeter


def _version(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid frozen projection identity")
    return value


def _batches(path, digest, year, cutoff, *, minutes, values=()):
    names = ["asset", "session", "missing_reason"]
    if minutes:
        names.append("decision_at")
    names.extend(values)
    with path.open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        for g in range(parquet.num_row_groups):
            for col in (("session","decision_at") if minutes else ("session",)):
                stats = parquet.metadata.row_group(g).column(parquet.schema.names.index(col)).statistics
                if not stats or not stats.has_min_max:
                    raise ValueError("T5 projection has no physical time boundaries")
                low, high = str(stats.min)[:10], str(stats.max)[:10]
                if low[:4] != str(year) or high[:4] != str(year) or high >= cutoff:
                    raise ValueError("T5 projection exceeds its registered year or cutoff")
        handle.seek(0)
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError("T5 projection changed")
        for batch in parquet.iter_batches(batch_size=16384, columns=names, use_threads=False):
            table = pa.Table.from_batches([batch]).filter(pc.equal(batch.column("missing_reason"), ""))
            if len(table):
                yield table


def measure(project, daily, minute_runs):
    root = safe_child(project.data, "T5")
    day_dir = safe_child(root, "historical-daily", _version(daily), "features")
    day_ref = storage.read(safe_child(day_dir,"receipt.json"))
    sources = []
    for identity in minute_runs:
        loc = safe_child(root, "historical-minutes", _version(identity))
        info = storage.read(safe_child(loc,"result.json"))
        if info["plan"] != identity:
            raise ValueError("Unexpected minute projection identity")
        sources.append((loc,info))
    if not sources or len(set(minute_runs)) != len(minute_runs):
        raise ValueError("Missing or duplicate minute projection")
    clock = t5_publish.calendar_receipt(root)
    limit = min(clock["exclusive_cutoff"], pipeline.CUTOFF)
    parts = t5_data.shared_calendar_parts(project.data, clock["shared_calendar"], limit)
    sessions, successors = t5_data._calendar(parts, clock["source_identity"])
    dates = sorted(sessions)
    epoch = date(1970,1,1)
    days = np.asarray([(date.fromisoformat(d)-epoch).days for d in dates])
    opens = np.asarray([int(sessions[d][0].timestamp()) for d in dates])
    slot_ok = np.zeros((len(dates),16), dtype=np.bool_)
    pair_ok = np.zeros_like(slot_ok)
    day_indices = {d:i for i,d in enumerate(dates)}
    for day,t,_,reason in t5_reconstruct.clock_pairs(sessions,successors):
        idx = day_indices[day]
        slot = (int(t.timestamp())-opens[idx])//1800
        slot_ok[idx,slot] = True
        pair_ok[idx,slot] = not reason
    spec = dict(target="T5", stage="historical_dual_frequency_coverage", calendar_id=clock["source_identity"],
                daily=daily, minutes=list(minute_runs), cutoff=limit,
                filter="nonmissing daily and minute features, same holding CUSIP / NY session",
                unit="one security and one half-hour review", implementation=storage.file_hash(Path(__file__)))
    folder = safe_child(root, "reconstruction", storage.digest(spec), "coverage")
    storage.publish(safe_child(folder,"recipe"),lambda stage:storage.write(stage/"plan.json",spec))
    met = JobMeter()
    years = sorted({int(p["year"]) for _,r in sources for p in r["partitions"]})
    totals = Counter()
    all_matched = set()
    annual = {}
    for year in years:
        daily_seen, minute_seen, stocks = {}, {}, set()
        lo=int(np.searchsorted(days,(date(year,1,1)-epoch).days))
        hi=int(np.searchsorted(days,(date(year+1,1,1)-epoch).days))
        stats=Counter()
        def keys(table, minute):
            raw = table["session"].combine_chunks().cast(pa.date32()).cast(pa.int32()).to_numpy()
            ix = np.searchsorted(days,raw)
            if np.any(ix<lo) or np.any(ix>=hi) or np.any(days[ix]!=raw):
                raise ValueError("Unknown T5 feature session")
            codes = table["asset"].combine_chunks().dictionary_encode()
            assets=codes.dictionary.to_pylist()
            if minute:
                ts=table["decision_at"].combine_chunks().cast(pa.timestamp("us",tz="UTC")).cast(pa.int64()).to_numpy()
                delta=ts-opens[ix]*1_000_000
                slot=delta//1_800_000_000
                if (np.any(delta%1_800_000_000) or np.any(slot<1) or np.any(slot>=16) or not slot_ok[ix,slot].all()):
                    raise ValueError("Minute projection not on the frozen review grid")
            for i,asset in enumerate(assets):
                mask=codes.indices.to_numpy()==i
                dd=ix[mask]-lo
                yield asset, dd, slot[mask] if minute else None
        name=str(year)+".parquet"
        if name in day_ref["files"]:
            for table in _batches(safe_child(day_dir,name),day_ref["files"][name],year,limit,minutes=False):
                for asset,dd,_ in keys(table, False):
                    found=daily_seen.setdefault(asset,np.zeros(hi-lo,dtype=np.bool_))
                    if found[dd].any() or len(np.unique(dd))!=len(dd):
                        raise ValueError("Duplicate eligible T5 daily feature")
                    found[dd]=True
                    stats["daily_security_days"]+=len(dd)
        for loc,info in sources:
            for part in info["partitions"]:
                if int(part["year"])!=year:
                    continue
                file=safe_child(loc,part["path"])
                for table in _batches(file,part["sha256"],year,limit,minutes=True):
                    for asset,dd,slots in keys(table,True):
                        offsets=dd*16+slots
                        seen=minute_seen.setdefault(asset,np.zeros((hi-lo)*16,dtype=np.bool_))
                        if seen[offsets].any() or len(np.unique(offsets))!=len(offsets):
                            raise ValueError("Duplicate eligible minute projection across sources")
                        seen[offsets]=True
                        stats["minute_security_reviews"]+=len(dd)
                        if asset in daily_seen:
                            joined=daily_seen[asset][dd]
                            if joined.any():
                                stocks.add(asset)
                                stats["dual_frequency_reviews"]+=int(joined.sum())
                                stats["dual_frequency_with_next_clock"]+=int((joined & pair_ok[dd+lo,slots]).sum())
        totals.update(stats)
        all_matched.update(stocks)
        annual[str(year)]={**stats,"matched_assets":len(stocks)}
    record={**spec,"annual":annual,"totals":dict(totals),"matched_assets":len(all_matched),
            "evaluation":"feature availability only, before portfolio, upstream OOF and tax-label matching"}
    target=safe_child(folder,"verified")
    storage.publish(target,lambda stage:storage.write(stage/"counts.json",record))
    path=safe_child(target,"counts.json")
    if storage.read(path)!=record:
        raise ValueError("Conflicting T5 historical coverage")
    ref={"path":path.relative_to(root).as_posix(),"sha256":storage.file_hash(path),"totals":dict(totals),
         "matched_assets":len(all_matched)}
    pointer=safe_child(root,"coverage-reference.json")
    if not pointer.exists() or storage.read(pointer)!=ref:
        storage.atomic_write(pointer,ref)
    return {**ref,"resources":met.snapshot()}


if __name__ == "__main__":
    options=argparse.ArgumentParser()
    options.add_argument("--daily",required=True)
    options.add_argument("--minutes",nargs="+",required=True)
    args=options.parse_args()
    print(json.dumps(measure(pipeline.LAYOUT,args.daily,args.minutes),indent=2))
