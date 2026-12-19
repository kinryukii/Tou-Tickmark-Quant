"""T7 historical opening-minute capacity proxy. No daily volume or same-day lookahead."""
from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
from math import isfinite
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import (account, pipeline, replay, storage, t1_history_minutes as feed, t4_minute_index as index,
               t4_wide_bars as bars, t5_v4_expand as expand, t5_v4_inputs as inputs)
from .layout import safe_child


FIRST = "2021-02-17"
DELAY = timedelta(minutes=2)
EVIDENCE = "historical_provider_bar_proxy"


def provenance(project, cutoff):
    """Bind only approved development metadata before T7 registers the projection."""
    base = storage.read(project.path("training", "development", "t5", "protocols", expand.BASE, "protocol.json"))
    root = safe_child(project.data, "T4", index.NAME)
    pointer = storage.read(safe_child(root, "index.json"))
    qualification = safe_child(project.data, "T7", "source-qualification.json")
    if (cutoff != pipeline.CUTOFF or storage.digest(base) != expand.BASE or base["scope"] != "development"
            or base["cutoff"] != cutoff or base["formal_test"] is not False or base["fit"] is not False
            or pointer["dataset"] != index.NAME or pointer["cutoff"] != cutoff
            or storage.read(qualification)["cutoff_exclusive"] != cutoff):
        raise ValueError("Invalid T7 development minute scope")
    return dict(schema="t7-scheduled-opening-volume-v1", scope="development", first=FIRST, cutoff=cutoff,
                parent=expand.BASE, minutes=base["minutes"], stock_minute_index=pointer,
                qualification_sha256=storage.file_hash(qualification), evidence_mode=EVIDENCE,
                execution_admission=False, paired_execution_eligible=False, original_publication_verified=False,
                venue_and_share_basis_verified=False, priority=list(bars.VENDORS),
                window="Opening stamp only, 1 minute. Assume interval start and availability at stamp + 2min.",
                price="Compare opening price with same-CUSIP same-quarter USD raw open. No closing gate.",
                tolerance=inputs.TOLERANCE, missing="No fill evidence. Do not impute volume, splice or add feeds.",
                implementation={Path(f).name: storage.file_hash(f) for f in
                                (__file__, bars.__file__, index.__file__, feed.__file__, inputs.__file__,
                                 bars.original.__file__)})


def _requests(sessions, timeline, panel, cutoff):
    needed, gaps = {}, Counter()
    seen = set()
    for row in timeline:
        if row["kind"] != "open":
            continue
        at, asset = replay._utc(row["at"]), row["asset"]
        day = at.date().isoformat()
        key = asset, day
        if (key in seen or not FIRST <= day < cutoff or sessions[day][0] != at
                or row["price_basis"] != "as_traded" or row["currency"] != "USD"
                or row.get("volume") is not None or replay._utc(row["known_at"]) < at + DELAY):
            raise ValueError("Wrong opening window, units, duplicate or premature volume admission")
        seen.add(key)
        if row["price"] is None:
            gaps["no_open_price"] += 1
            continue
        native = panel.get(asset, {}).get(day)
        if (not native or not native[0] or native[3] == "conflicting_identity"
                or not (native[4] or row.get("carry_only"))):
            gaps["no_quarter_identity"] += 1
            continue
        needed[key] = (native[0], at, float(account.positive(row["price"])))
    return needed, gaps


def _sources(project, meta, needed):
    """Use inventory identities, never the T4 vendor choice based on later bars."""
    if bars.w.LAYOUT.data != project.data:
        raise ValueError("Unmatched T4 project root")
    inventory = index.MinuteIndex()
    if inventory.meta["id"] != meta["stock_minute_index"]["id"]:
        raise ValueError("Changed T4 inventory")
    grouped = defaultdict(set)
    for (asset, day), (quarter, _, _) in needed.items():
        grouped[asset, int(day[:4]), quarter].add(day)
    tasks = {}
    for key in meta["minutes"]:
        plan = inputs.protocol(project.data, "historical-minutes", key)
        if (plan["source"] not in ("syncster", "finnhub_archive")
                or plan["exclusive_cutoff"] != meta["cutoff"] or plan["qualified_name"] != EVIDENCE
                or plan["paired_execution_eligible"] is not False):
            raise ValueError("Unregistered historical minute proxy")
        for item in plan["files"]:
            a, year, q = item["asset"], item["year"], item["quarter"]
            days = grouped.get((a, year, q))
            if not days:
                continue
            lo, hi = item.get("first", f"{year}-01-01"), item.get("last", f"{year}-12-31")
            if not lo <= hi <= item.get("last_knowledge_date", hi) < meta["cutoff"]:
                raise ValueError("T5 minute source exceeds its knowledge boundary")
            if min(days) > hi or max(days) < lo:
                continue
            rel = Path(plan["raw_directory"], f"year={year}", q, a + ".parquet").as_posix()
            tasks[rel] = (lo, hi, "cusip", a, item.get("sha256"), [item["size"], item["mtime_ns"]])
    assets = {a for a, _ in needed}
    if not assets:
        return {}
    start, end = min(d for _, d in needed), max(d for _, d in needed)
    for rel, lo, hi, key, hint, sha, stamp, _ in inventory.files.values():
        if hi < start or lo > end or hint and hint not in assets:
            continue
        if not lo <= hi < meta["cutoff"] or Path(rel).parts[0] != feed.SUPPLEMENT_ROOT:
            raise ValueError("Out-of-scope T4 minute partition")
        if rel in tasks:
            prior = tasks[rel]
            if (not prior[0] <= lo <= hi <= prior[1] or prior[3] != hint or prior[5] != stamp[:2]
                    or prior[4] and prior[4] != sha):
                raise ValueError("T4 and T5 disagree on a shared minute partition")
        tasks[rel] = lo, hi, key, hint, sha, stamp
    return tasks


def _read(path, task, targets):
    """Check all row-group bounds before hashing. Decode only the requested opening stamps."""
    lo, hi, key, _, sha, stamp = task
    if bars.stamp(path)[:len(stamp)] != stamp:
        raise ValueError("Minute file metadata changed")
    with open(path, "rb", opener=feed._open_version) as stream:
        stat = feed._stat_signature(stream)
        pf = pq.ParquetFile(stream)
        bounds = bars.bounds(pf)
        if not bounds or bounds[2] != key or not lo <= bounds[0] <= bounds[1] <= hi:
            raise ValueError("Unproven opening-minute file bounds")
        stream.seek(0)
        proof = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha and sha != proof:
            raise ValueError("Minute fingerprint mismatch")
        stream.seek(0)
        fields = [key, "ts", "session", "quarter", "source", *bars.BARS]
        stamps = pa.array(sorted({v[1] for v in targets.values()}), type=pf.schema_arrow.field("ts").type)
        predicate = ds.field("ts").isin(stamps) & ds.field(key).isin(sorted({a for a, _ in targets}))
        if key == "holding_cusip":
            predicate = predicate & (ds.field("traded_cusip") == ds.field(key))
        fragment = ds.ParquetFileFormat().make_fragment(stream)
        out = []
        for batch in fragment.to_batches(columns=fields, filter=predicate, batch_size=8192, use_threads=False,
                                         batch_readahead=0, fragment_readahead=0):
            for row in batch.to_pylist():
                pair = row[key], str(row["session"])[:10]
                request = targets.get(pair)
                if not request or row["quarter"] != request[0] or row["ts"] != request[1]:
                    continue
                vendor = feed.SOURCE_ALIAS.get(row["source"], row["source"])
                if vendor in bars.VENDORS:
                    out.append((pair, vendor, tuple(row[k] for k in bars.BARS)))
        if feed._stat_signature(stream) != stat:
            raise ValueError("Minute archive changed while projecting")
    return proof, out


def _choose(candidates, anchor):
    """One source per open. The anchor and first bar are the only market inputs."""
    reason = "missing_first_minute"
    for vendor in bars.VENDORS:
        group = candidates.get(vendor)
        if not group:
            continue
        if len(group) != 1:
            reason = "duplicate_first_minute"
            continue
        values, proof = group[0]
        if not all(v is not None and isfinite(v) for v in values):
            reason = "invalid_bar"
            continue
        op, high, low, close, volume = values
        if not (0 < low <= min(op, close) <= max(op, close) <= high and 0 < volume == int(volume)):
            reason = "invalid_bar"
            continue
        if not inputs.open_matches(values, False, anchor):
            reason = "opening_scale_mismatch"
            continue
        return dict(volume=int(volume), volume_source=vendor, volume_evidence=proof), None
    return None, reason


def _archive(project, ref, daily):
    """Use immutable monthly manifests, never a directory listing or a vendor fallback at replay."""
    from . import t7_minute_repair as source
    import re
    if not re.fullmatch("[a-f0-9]{64}/[a-f0-9]{64}", ref):
        raise ValueError("Invalid minute supplement reference")
    key, release = ref.split("/")
    reg = project.path("training","development","t7","protocols",key)
    root = source._root(project,key)
    design = storage.read(safe_child(reg,"protocol.json"))
    manifest = storage.read(safe_child(root,"releases",release,"manifest.json"))
    if (storage.digest(design)!=key or storage.digest(manifest)!=release or manifest["protocol"]!=key
            or design["daily"]!=daily or design!=source._design(project,design["parent"])
            or not manifest["parts"] or any(not re.fullmatch(r"202[1-5]-(0[1-9]|1[0-2])",m)
                                            for m in manifest["parts"])):
        raise ValueError("Unregistered or out-of-scope opening supplement")
    return reg, root, design, manifest


def supplement(project, ref, daily):
    _, _, design, manifest = _archive(project,ref,daily)
    return dict(source=ref, parent=design["parent"], daily=daily, months=len(manifest["parts"]),
                rows=sum(x["rows"] for x in manifest["parts"].values()), execution_admission=False)


def _additional(project, binding):
    reg, root, design, manifest = _archive(project,binding["source"],binding["daily"])
    windows = storage.read(safe_child(reg,"windows.json"))
    if storage.digest(windows["windows"])!=windows["identity"]:
        raise ValueError("Missing opening commitments")
    observations = {}
    for m, part in manifest["parts"].items():
        path = safe_child(root,m,"bars.json")
        if storage.file_hash(path)!=part["sha256"]:
            raise ValueError("Altered historical minute archive")
        batch = storage.read(path)
        tasks = windows["windows"][m]
        if (batch["month"]!=m or batch["windows"]!=storage.digest(tasks)
                or batch["design"]!=manifest["protocol"] or len(batch["values"])!=part["rows"]
                or batch["source"]["url"]!=design["provider"]+m+".parquet"):
            raise ValueError("Different requested historical window")
        requested = {(at,asset) for at,_,asset in tasks}
        for at, asset, bar in batch["values"]:
            key = (asset,at[:10])
            if at[:7]!=m or (at,asset) not in requested or key in observations or len(bar)!=5:
                raise ValueError("Unmatched archive opening")
            observations[key] = replay._utc(at), bar, part["sha256"]
    return observations


def _select(candidates, request, extra):
    """The same scale test applies to both feeds. Never overwrite a present Finnhub observation."""
    _, at, anchor = request
    item, reason = _choose(candidates,anchor)
    if not item and extra and not candidates.get("finnhub_archive"):
        stamp, bar, proof = extra
        if stamp != at:
            raise ValueError("Unexpected minute in opening supplement")
        item, reason = _choose({"finnhub_archive":[(bar,proof)]},anchor)
        if item:
            item["supplemental_volume"] = True
    return item, reason


def attach(project, cutoff, sessions, timeline, panel, *, archive=None):
    """Project once per T7 release. The verified M4 tape is also the reusable cache."""
    meta = provenance(project, cutoff)
    needed, gaps = _requests(sessions, timeline, panel, cutoff)
    tasks = _sources(project, meta, needed)
    grouped, matches = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for pair, request in needed.items():
        grouped[pair[0]][pair] = request
    proofs, volume_sources = {}, Counter()
    for rel, task in sorted(tasks.items()):
        lo, hi, _, hint, _, _ = task
        rows = grouped[hint] if hint else needed
        targets = {k: v for k,v in rows.items() if lo <= k[1] <= hi}
        if not targets:
            continue
        path = safe_child(project.data, *Path(rel).parts)
        proofs[rel], observations = _read(path, task, targets)
        for pair, vendor, values in observations:
            matches[pair][vendor].append((values, proofs[rel]))
    additions = _additional(project,archive) if archive else {}
    supplemental = 0
    output = []
    for row in timeline:
        pair = row["asset"], replay._utc(row["at"]).date().isoformat()
        if row["kind"] == "open" and pair in needed:
            item, reason = _select(matches[pair], needed[pair], additions.get(pair))
            if item:
                row = dict(row, **item, volume_admission=False)
                volume_sources[item["volume_source"]] += 1
                supplemental += bool(item.get("supplemental_volume"))
            else:
                gaps[reason] += 1
        output.append(row)
    return output, dict(evidence_mode=EVIDENCE, paired_execution_eligible=False, execution_admission=False,
                        original_publication_verified=False, venue_and_share_basis_verified=False,
                        files=len(proofs), bytes_scanned=sum(tasks[k][5][0] for k in proofs),
                        source_digest=storage.digest(proofs), by_source=dict(volume_sources),
                        covered=volume_sources.total(), gaps=dict(gaps), missing=gaps.total(),
                        supplemental_covered=supplemental, supplemental_source=archive,
                        opening_events=volume_sources.total() + gaps.total())
