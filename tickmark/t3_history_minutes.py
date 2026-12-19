"""Bounded minute projections for the historical, bar-clock T3 development experiment."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
import time

from . import data, labels, storage, t1_history_minutes as history
from .layout import safe_child

NATIVE_SOURCES = ("finnhub_archive", "syncster", "tiingo_consolidated", "tiingo_iex", "yahoo")
# Feed ordinals are persisted in T3 review projections. Never renumber the native feeds.
SOURCES = tuple(dict.fromkeys(NATIVE_SOURCES + history.SUPPLEMENT_SOURCES))
SECTORS = set("XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY VAW VOX VDE VFH VIS VGT VDC VNQ VPU VHT VCR".split())
FEATURES = ("path_since_observed_open", "last_completed_minute_same_clock_relative_volume",
            "peer_relative_path")
RULE = {"features":FEATURES, "bar_clock":"UTC interval start; completed bar available at its end (assumed)",
        "vintage":"historical source snapshot; original publication and later revisions unverified",
        "origin":"positive-volume minute open at review divided by same-source first RTH minute open",
        "path":"last observed positive-volume close available by review, relative to the same feed RTH open",
        "volume":"actual immediately preceding minute shares versus previous session's same clock and same source",
        "sources":SOURCES,"supplement_sources":history.SUPPLEMENT_SOURCES,
        "source_aliases":dict(history.SOURCE_ALIAS),
        "supplements":"receipt-bound historical proxy only, one file per session window, native file first on feed ties",
        "population":"archived asset and benchmark date ranges; omitted ranges counted",
        "quality":"invalid rows and ambiguous minute timestamps are absent; later anomalies never remove earlier inputs",
        "price_basis":"intraday ratios use one source/session per name; stock and peer may use different sources"}


def source_labels(supplement):
    allowed = history.SUPPLEMENT_SOURCES if supplement else NATIVE_SOURCES
    return [*allowed, *(name for name, feed in history.SOURCE_ALIAS.items() if feed in allowed)]


def inventory(root, cutoff):
    """Freeze the file universe using physical date bounds; do not decode a quote before study registration."""
    import pyarrow.parquet as pq
    root = safe_child(root)
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Historical minute input crosses the development cutoff")
    addon = safe_child(root,"T3","sector-etf-minutes","美股分钟线")
    extra = []
    for source in NATIVE_SOURCES:
        for year in range(2019,int(cutoff[:4])+1):
            if f"{year}-01-01" >= cutoff:
                continue
            directory = safe_child(addon,source,"year="+str(year))
            for path in sorted((*directory.glob("*/*.parquet"),*directory.glob("*/*/*.parquet"))):
                relative=path.relative_to(directory)
                path=safe_child(directory,*relative.parts)
                companion=safe_child(path.parent,path.stem+".source.json")
                if not companion.is_file():
                    continue  # Acquisition publishes the evidence last.
                meta=storage.read(companion)
                if meta["asset"]!=path.stem or meta["source"] != source or meta["quarter"]!=relative.parts[0]:
                    raise ValueError("Minute archive evidence and named partition disagree")
                extra.append((path,path.stem,meta["sha256"]))
    def bounded(path,hint,expected):
        a,b,key,_=history._bounds(path,cutoff)
        if a is None:
            return None
        file=pq.ParquetFile(path)
        if not {"volume","open","close"}<=set(file.schema.names):
            raise ValueError("Historical minute partition lacks prices or actual share volume")
        col=file.schema.names.index("session")
        for i in range(file.num_row_groups):
            g=file.metadata.row_group(i)
            st=g.column(col).statistics
            if (not st or not st.has_min_max or st.num_values!=g.num_rows
                    or not a<=str(st.min)[:10]<=str(st.max)[:10]<=b):
                raise ValueError("Cannot certify historical minute session bounds: "+str(path))
        stat=path.stat()
        return (path,hint,a,b,key,expected,stat.st_size,stat.st_mtime_ns)
    dedicated=[r for p,a,d in extra if (r:=bounded(p,a,d)) is not None]
    peers=[r for r in dedicated if r[1] in SECTORS]
    if not peers:
        raise ValueError("No physically bounded sector ETF minute archive")
    first=min(r[2] for r in peers)
    last=max(r[3] for r in peers)
    output=list(dedicated)
    for path in history._files(root,cutoff):
        # A last-30-only file cannot supply an observed opening-minute anchor.
        if path.name=="last30.parquet":
            continue
        path=safe_child(root,*path.relative_to(root).parts)
        if any(part.startswith("year=") and not first[:4]<=part[5:]<=last[:4] for part in path.parts):
            continue
        rec=bounded(path,history._asset_hint(path,root),None)
        if rec and first<=rec[3] and rec[2]<=last:
            output.append(rec)
    supplements, _ = history.supplements(root, cutoff)
    for path, checksum in supplements.items():
        # Directory years are not authoritative for some earlier full-session deliveries.
        rec = bounded(path, None, checksum)
        if rec and first <= rec[3] and rec[2] <= last:
            output.append(rec)
    return sorted(output, key=lambda r: (history.is_supplement(r[0]), str(r[0])))


def version(root,paths):
    files = [(p.relative_to(root).as_posix(),a,lo,hi,key,sha,size,modified)
             for p,a,lo,hi,key,sha,size,modified in paths]
    receipts = {safe_child(p.parent.parent, "补数验收.json") for p, *_ in paths if history.is_supplement(p)}
    if not receipts:
        return storage.digest(files)
    return storage.digest({"files": files, "supplements": history.supplement_identity(root, receipts)})


class _Day:
    def __init__(self, duration):
        import numpy as np
        slots=(duration+29)//30
        self.seen=np.zeros(duration,bool)
        self.close=np.zeros(duration)
        self.entry=np.zeros(slots)
        self.volume=np.full(slots,-1.)
        self.duration=duration
        self.conflicted = np.zeros(duration, dtype=bool)

    def add(self, offset, op, close, volume):
        import numpy as np
        valid = (np.isfinite(op) & np.isfinite(close) & np.isfinite(volume) &
                 (op > 0) & (close > 0) & (volume >= 0) & (volume == np.floor(volume)))
        invalid = len(offset) - int(valid.sum())
        if invalid:
            offset, op, close, volume = (values[valid] for values in (offset, op, close, volume))
        unique, repetitions = np.unique(offset, return_counts=True)
        duplicates = unique[(repetitions > 1) | self.seen[unique]]
        new_conflicts = int((~self.conflicted[duplicates]).sum())
        if duplicates.size:
            self.conflicted[duplicates] = True
            self.close[duplicates] = 0.
            clean = ~self.conflicted[offset]
            offset, op, close, volume = (values[clean] for values in (offset, op, close, volume))
        self.seen[unique] = True
        positive = volume > 0
        self.close[offset[positive]] = close[positive]
        anchors=(offset%30==0)&(volume>0)
        self.entry[offset[anchors]//30]=op[anchors]
        ends=offset%30==29
        self.volume[offset[ends]//30]=volume[ends]
        return invalid, new_conflicts

    def emit(self, source, asset, day, op, fileid):
        import numpy as np
        opening=self.entry[0]
        if self.conflicted[0] or not opening:
            return
        last_valid = np.maximum.accumulate(np.where(self.close > 0, np.arange(self.duration), -1))
        for slot in range(30,self.duration,30):
            ix=slot//30
            last = last_valid[slot - 1]
            if last < 0:
                continue
            vol=self.volume[ix-1]
            yield (asset,day,slot,source,SOURCES.index(source),fileid,float(self.close[last])/opening-1,
                   float(vol) if vol >= 0 and not self.conflicted[slot - 1] else None,
                   (op + timedelta(minutes=int(last) + 1)).isoformat(),
                   float(self.entry[ix]) / opening if self.entry[ix] > 0 and not self.conflicted[slot] else None)


def _scan_file(stream, key, hint, windows, selected, group_bounds, block_size, db, fileid, counts,
               *, match_traded_identity=False, supplement=False):
    """Fold each admitted batch into review summaries without retaining a raw price partition."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    fragment = ds.ParquetFileFormat().make_fragment(stream)
    selected_days = sorted(selected)
    clocks = {}
    for day in selected_days:
        opened, duration = windows[day]
        clocks[day] = opened, opened + duration * history.STEP
    row_groups = history._intersecting_groups(selected_days, clocks, group_bounds)
    if not row_groups:
        return
    if len(row_groups) < len(group_bounds):
        fragment = fragment.subset(row_group_ids=row_groups)
    dates = pa.array(selected_days).cast(fragment.physical_schema.field("session").type)
    predicate = ds.field("session").isin(dates) & ds.field(key).is_valid() & ds.field("ts").is_valid()
    predicate &= ds.field("source").isin(source_labels(supplement))
    if hint:
        predicate &= ds.field(key) == hint
    if match_traded_identity or (supplement and key == "holding_cusip"):
        predicate &= ds.field(key) == ds.field("traded_cusip")
    columns = [key, "session", "source", "ts", "open", "close", "volume"]
    batches = fragment.to_batches(columns=columns, filter=predicate, batch_size=block_size,
                                  use_threads=False, batch_readahead=0, fragment_readahead=0)
    groups = {}
    for batch in batches:
        if not batch.num_rows:
            continue
        codes = [pc.dictionary_encode(pc.cast(batch.column(i), pa.string())) for i in range(3)]
        width = [len(column.dictionary) for column in codes]
        ids = [column.indices.to_numpy(zero_copy_only=False).astype("int64", copy=False) for column in codes]
        packed = (ids[0] * width[1] + ids[1]) * width[2] + ids[2]
        order = np.argsort(packed, kind="stable")
        boundaries = np.flatnonzero(np.diff(packed[order])) + 1
        ts = pc.cast(pc.cast(batch.column(3), pa.timestamp("us", tz="UTC"), safe=True),
                     pa.int64()).to_numpy()
        op, close, vol = [batch.column(i).to_numpy(zero_copy_only=False) for i in (4, 5, 6)]
        for ix in np.split(order, boundaries):
            a, rem = divmod(int(packed[ix[0]]), width[1] * width[2])
            d, s = divmod(rem, width[2])
            asset = codes[0].dictionary[a].as_py()
            day = codes[1].dictionary[d].as_py()
            vendor = codes[2].dictionary[s].as_py()
            vendor = history.SOURCE_ALIAS.get(vendor, vendor)
            if asset not in selected[day]:
                continue
            opened, duration = windows[day]
            delta = ts[ix] - int(opened.timestamp()) * 1_000_000
            mask = (delta >= 0) & (delta < duration * 60_000_000)
            if not mask.any():
                continue
            ix, delta = ix[mask], delta[mask]
            if (delta % 60_000_000).any():
                raise ValueError("Historical minute timestamp off grid")
            gkey = (asset, day, vendor)
            if gkey not in groups:
                groups[gkey] = _Day(duration)
            invalid, conflicts = groups[gkey].add(delta // 60_000_000, op[ix], close[ix], vol[ix])
            counts["invalid_rth_minute_rows"] += invalid
            counts["ambiguous_rth_minute_timestamps"] += conflicts
    for (asset, day, vendor), values in groups.items():
        db.executemany("INSERT INTO hist VALUES(?,?,?,?,?,?,?,?,?,?)",
                       values.emit(vendor, asset, day, windows[day][0], fileid))


def project(root,db,paths,loaded,indices,block_size,checkpoint=None, *, expanded=False):
    """Predeclare available archive spans, count the broader classified panel and retain all scoped origins."""
    _,cutoff,sessions,members,_=loaded
    days=sorted(sessions)
    peers=defaultdict(set)
    member_files=defaultdict(set)
    general=set()
    for path,asset,a,b,*_ in paths:
        dates=days[bisect_left(days,a):bisect_right(days,b)]
        if asset is None:
            general.update(dates)
        else:
            target=peers if asset in SECTORS else member_files
            for day in dates:
                target[day].add(asset)
    candidate=defaultdict(set)
    allow=defaultdict(set)
    selected=defaultdict(set)
    counts=Counter()
    windows={}
    # Resolve membership at actual clocks in the sampler; range overlap only routes the file reads.
    for asset, records in members.items():
        for r in records:
            peer=r["benchmark"]
            for i in range(max(indices.start,bisect_left(days,r["valid_from"])),
                           min(indices.stop,bisect_right(days,r["valid_to"]))):
                day=days[i]
                candidate[day].add(asset)
                if peer not in peers[day] or day not in general and asset not in member_files[day]:
                    continue
                allow[day].add(asset)
                selected[day].update((asset,peer))
                selected[days[i-1]].add(asset)
    counts["classified_candidate_asset_days"]=sum(map(len,candidate.values()))
    counts["archive_supported_asset_days"]=sum(map(len,allow.values()))
    # Denominator counts use broad classified intervals (point-in-time membership is reapplied per review).
    for day,names in candidate.items():
        op,cl=map(labels.timestamp,sessions[day][:2])
        num=((cl-op)//history.STEP-1)//30
        counts["classified_candidate_review_slots"]+=len(names)*num
        counts["archive_supported_review_slots"]+=len(allow[day])*num
    counts["outside_minute_archive_review_slots"]=(counts["classified_candidate_review_slots"]-
                                                   counts["archive_supported_review_slots"])
    selected_days = sorted(selected)
    if expanded:
        years = Counter()
        for day, names in allow.items():
            op, cl = map(labels.timestamp, sessions[day][:2])
            years[day[:4]] += len(names) * (((cl - op) // history.STEP - 1) // 30)
        counts["archive_supported_review_slots_by_year"] = dict(years)
    for day in selected_days:
        op,cl=map(labels.timestamp,sessions[day][:2])
        windows[day]=(op,(cl-op)//history.STEP)
    db.execute("""CREATE TABLE hist(asset,day,slot,source,priority,fileid,path,volume,release,entry_ratio,
               PRIMARY KEY(asset,day,slot,priority,fileid)) WITHOUT ROWID""")
    digest=hashlib.sha256()
    last_check=time.monotonic()
    for fileid,(p,hint,a,b,key,expected,size,modified) in enumerate(paths):
        span = {day: selected[day] for day in selected_days[bisect_left(selected_days, a):
                                                            bisect_right(selected_days, b)]
                if hint is None or hint in selected[day]}
        if not span:
            continue
        if p.stat().st_size != size or p.stat().st_mtime_ns != modified:
            raise ValueError("Historical minute file changed after registration")
        with history._verified_version(p, cutoff) as (stream, bounds, sha, pinned_size):
            first, last, pinned_key, groups = bounds
            if (first, last, pinned_key, pinned_size) != (a, b, key, size):
                raise ValueError("Historical minute input bounds changed after registration")
            if expected and sha != expected:
                raise ValueError("Historical minute receipt checksum mismatch")
            supplement = history.is_supplement(p)
            if supplement and not expected:
                raise ValueError("Historical minute supplement requires a supplier receipt")
            _scan_file(stream, key, hint, windows, span, groups, block_size, db, fileid, counts,
                       match_traded_identity=expanded and p.relative_to(root).parts[0] == "历史扩展",
                       supplement=supplement)
        if p.stat().st_size != size or p.stat().st_mtime_ns != modified:
            raise ValueError("Historical minute partition changed during projection")
        digest.update(storage.encode([p.relative_to(root).as_posix(),sha])+b"\n")
        counts["scanned_minute_files"]+=1
        counts["scanned_minute_file_bytes"]+=size
        if checkpoint and (counts["scanned_minute_files"] == 1 or time.monotonic()-last_check>=55):
            checkpoint(dict(counts))
            last_check=time.monotonic()
    db.commit()
    counts["projected_source_review_rows"]=db.execute("SELECT COUNT(*) FROM hist").fetchone()[0]
    return allow,dict(counts),digest.hexdigest()


def observations(db, asset, peer, day, previous, slot, *, want_features=True):
    def anchor(name):
        row=db.execute("SELECT entry_ratio FROM hist WHERE asset=? AND day=? AND slot=? "
                       "AND entry_ratio IS NOT NULL ORDER BY priority,fileid LIMIT 1",(name,day,slot)).fetchone()
        return row[0] if row else None
    if not want_features:
        return None,anchor(asset),anchor(peer)
    own=db.execute("""SELECT c.path,c.volume,p.volume,c.release,p.release FROM hist c JOIN hist p
               ON p.asset=c.asset AND p.source=c.source AND p.day=? AND p.slot=c.slot AND p.volume>0
               WHERE c.asset=? AND c.day=? AND c.slot=? AND c.volume IS NOT NULL
               ORDER BY c.priority,c.fileid,p.fileid LIMIT 1""",(previous,asset,day,slot)).fetchone()
    other=db.execute("SELECT path,release FROM hist WHERE asset=? AND day=? AND slot=? "
                     "ORDER BY priority,fileid LIMIT 1",(peer,day,slot)).fetchone()
    values=[own[0],own[1]/own[2]-1,own[0]-other[0]] if own and other else None
    return values,anchor(asset),anchor(peer)

