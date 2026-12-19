"""Admit and join the real T6 vintage delivery and its accepted producer supplements."""
from calendar import monthrange
from collections import Counter, defaultdict
import hashlib
import json
import re

from . import data, pipeline, storage, t6_roster, t6_vintage
from .layout import safe_child


DAILY = "daily-vintage-v1"
MINUTE = "lagged-minute-features-v1"
MINUTE_FEATURES = ["mean_observed_log_return", "observed_rms_log_return", "observed_volume_hhi",
                   "regular_session_coverage"]
CHUNK = re.compile(r"(2025-(?:0[1-9]|1[0-2]))-g([0-9]+)(?:-(?:q20[0-9]{2}Q[1-4]|publisher))*[.]jsonl")
HEX = re.compile(r"[a-fA-F0-9]{64}")
PRICE_FIELDS = "asset session published_at open high low close volume split_ratio source_revision basis_evidence".split()
PEER_FIELDS = "asset valid_from valid_to published_at sector benchmark source_accession".split()
SUPPLEMENT_RECEIPT = "补数验收.json"
SUPPLEMENTS = (
    ("t6-2025-additive-published-inputs-v1",
     ("新增日线历史版本.parquet", PRICE_FIELDS), ("新增当时行业归属.parquet", PEER_FIELDS)),
    ("t6-2025-benchmark-supplement-v2", ("新增行业基准日线历史版本.parquet", PRICE_FIELDS)),
    ("t6-2025-price-and-sector-supplement-v3",
     ("新增个股日线历史版本.parquet", PRICE_FIELDS), ("新增历史行业归属.parquet", PEER_FIELDS)),
    ("t6-2025-joint-minute-and-daily-supplement-v4",
     ("新增个股日线历史版本.parquet", PRICE_FIELDS), ("新增历史行业归属.parquet", PEER_FIELDS)),
)


def _read_manifest(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _digest(value):
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError("Expected a SHA256 content identity")
    return value.lower()


def _parquet_bounds(path, item, fields, *, cutoff=None):
    """Check physical Parquet metadata before hashing or reading observations."""
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(path)
    day_fields = ("session",) if fields is PRICE_FIELDS else ("valid_from", "valid_to")
    if not set(fields) <= set(handle.schema.names) or handle.metadata.num_rows != item["rows"]:
        raise ValueError("Parquet schema or row count disagrees with declaration: " + path.name)
    if not handle.num_row_groups or not item["rows"]:
        raise ValueError("Empty T6 daily partition: " + path.name)
    first, last, last_knowledge_date = None, None, None
    for i in range(handle.num_row_groups):
        group = handle.metadata.row_group(i)
        for field in (*day_fields, "published_at"):
            stats = group.column(handle.schema.names.index(field)).statistics
            if not stats or not stats.has_min_max:
                raise ValueError("Missing physical date bounds: " + path.name + "/" + field)
            if field == "published_at":
                latest = data._stamp(stats.max)[:10]
                last_knowledge_date = max(last_knowledge_date or latest, latest)
            else:
                lo, hi = (data._day(str(x)[:10]) for x in (stats.min, stats.max))
                first, last = min(first or lo, lo), max(last or hi, hi)
    if cutoff is not None:
        if max(last, last_knowledge_date) >= cutoff:
            raise ValueError("Physically split T6 supplement at the development cutoff: " + path.name)
        return dict(item, first=first, last=last, last_knowledge_date=last_knowledge_date)
    if last_knowledge_date > item["last_knowledge_date"]:
        raise ValueError("Physical publication exceeds declared knowledge window")
    if first < item["first"] or last > item["last"]:
        raise ValueError("Physical observations exceed declared window")
    return item


def _minute_proofs(risk, minute, chunks):
    if minute.get("source_evidence") != "../minute-source-index-v1.json":
        raise ValueError("Unexpected minute source evidence route")
    evidence = storage.read(safe_child(risk, "minute-source-index-v1.json"))
    proofs = {}
    for name, chunk in chunks.items():
        marker = CHUNK.fullmatch(name)
        month, group = marker[1], int(marker[2])
        suffix = name[marker.end(2):-len(".jsonl")]
        collection = "publisher_feature_verifications" if suffix == "-publisher" else "row_level_verifications"
        found = [p for p in evidence.get(collection, []) if p["month"] == month
                 and p["remote_row_group"] == group and (p.get("chunk_suffix") or "") == suffix
                 and data._stamp(p["month_public_since_utc"]) == data._stamp(chunk["available_at_utc"])]
        if not found:
            raise ValueError("Missing historical publication proof for minute chunk " + name)
        bindings = {}
        for proof in found:
            upstream = _digest(proof["upstream_lfs_sha256"])
            if not re.fullmatch("[a-fA-F0-9]{40}", proof["source_commit"]):
                raise ValueError("Invalid historical minute source commit")
            for c in proof["candidates"]:
                # Only the selected group and historical source identities enter this design.
                entry = dict(cusip=c["cusip"], symbol=c["symbol"], first=c["first_day"], last=c["last_day"],
                             upstream=upstream, commit=proof["source_commit"],
                             verified=storage.digest(c))
                if (not c.get("normalized_upstream_sha256") or not entry["cusip"] or not entry["symbol"]
                        or entry["first"][:7] != month or entry["last"][:7] != month):
                    raise ValueError("Incomplete candidate minute source evidence in " + name)
                previous = bindings.get(entry["cusip"])
                if previous and previous != entry:
                    raise ValueError("Conflicting proof for " + name + "/" + entry["cusip"])
                bindings[entry["cusip"]] = entry
        proofs[name] = bindings
    return proofs


def _supplement_minutes(risk, folder, manifest, limit):
    declared = {item["path"]: item for item in manifest["minute_input_files"]}
    chunks, proofs = {}, {}
    for month in ("2025-05", "2025-06", "2025-07"):
        name, receipt_name = month+"-分钟特征.jsonl", month+"-分钟核验.json"
        receipt, fingerprint = _read_manifest(safe_child(risk, folder, receipt_name))
        item = declared[name]
        release = data._stamp(receipt["public_since_utc"])
        if (fingerprint != _digest(declared[receipt_name]["sha256"])
                or receipt["month"] != month
                or month+f"-{monthrange(int(month[:4]), int(month[5:]))[1]:02}" >= limit
                or release[:10] >= limit
                or receipt["chunks"] != [item]
                or not re.fullmatch(r"[a-fA-F0-9]{40}", receipt["source_commit"])):
            raise ValueError("Invalid supplement minute source receipt: " + receipt_name)
        upstream = _digest(receipt["upstream_lfs_sha256"])
        bindings = {}
        for candidate in receipt["assets"]:
            asset = candidate["asset"]
            first, last = map(data._day, (candidate["first_day"], candidate["last_day"]))
            _digest(candidate["normalized_upstream_sha256"])
            if (not asset or not candidate["source_symbol"] or asset in bindings
                    or not month+"-01" <= first <= last < limit or last[:7] != month
                    or not 0 < candidate["days"] <= candidate["minutes"]):
                raise ValueError("Invalid supplement minute identity or bounds: " + name)
            bindings[asset] = dict(symbol=candidate["source_symbol"], first=first, last=last,
                                   upstream=upstream, days=candidate["days"], bars=candidate["minutes"])
        _digest(item["sha256"])
        if (not safe_child(risk, folder, name).is_file() or not bindings
                or sum(p["days"] for p in bindings.values()) != item["rows"]):
            raise ValueError("Missing or inconsistent supplement minute chunk: " + name)
        chunks[name] = dict(item, folder=folder, month=month, available_at_utc=release,
                            assets=len(bindings), minute_count=sum(p["bars"] for p in bindings.values()))
        proofs[name] = bindings
    if len(declared) != 2*len(chunks):
        raise ValueError("Unexpected T6 supplement minute files")
    return chunks, proofs


def _supplements(risk, base_id, limit, *, early_cohort=None):
    """Bind only accepted input payloads, excluding acceptance output and source staging."""
    files, receipts, receipt_ids = {}, [], []
    for version, (schema, *allowed) in enumerate(SUPPLEMENTS, start=1):
        folder = f"补数-2025-v{version}"
        receipt, fingerprint = _read_manifest(safe_child(risk, folder, SUPPLEMENT_RECEIPT))
        if (receipt["schema"] != schema or receipt["base_delivery_id"] != base_id
                or not limit <= data._day(receipt["cutoff_exclusive"]) <= data.HARD_STOP):
            raise ValueError("Wrong base, schema, or cutoff for T6 supplement: " + folder)
        manifests = {item["path"]: item for item in receipt["outputs"]}
        if len(manifests) != len(receipt["outputs"]):
            raise ValueError("Duplicate declared files in T6 supplement: " + folder)
        for name, fields in allowed:
            item = manifests[name]
            _digest(item["sha256"])
            files[folder, name] = _parquet_bounds(safe_child(risk, folder, name), item, fields, cutoff=limit)
            files[folder, name]["fields"] = fields
        receipts.append(receipt)
        receipt_ids.append(fingerprint)
    _, second, third, fourth = receipts
    if (_digest(second["prior_supplement"]["sha256"]) != receipt_ids[0]
            or _digest(third["v2_delivery_id"]) != _digest(second["delivery_id"])
            or _digest(fourth["reference_v3_delivery_id"]) != _digest(third["delivery_id"])):
        raise ValueError("T6 supplement acceptance chain does not match")
    if early_cohort is not None:
        certified = {path.replace("\\", "/"): hash_value
                     for path, hash_value in fourth["native_identity_files"].items()}
        if _digest(certified.get(early_cohort["path"])) != _digest(early_cohort["sha256"]):
            raise ValueError("Early T6 roster differs from the certified supplemental native identity")
    chunks, proofs = _supplement_minutes(risk, folder, fourth, limit)
    count_fields = ("candidates", "minute_ready", "both_features", "both_with_both_mature",
                    "both_mature_security_count")
    counts = {field: fourth["after"][field] for field in count_fields}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("Invalid T6 supplement acceptance counts")
    return files, chunks, proofs, receipt_ids, counts


def _snapshot(root, cutoff, *, expanded=False, earlier_roster=False):
    if earlier_roster and not expanded:
        raise ValueError("The earlier T6 roster requires admitted supplemental daily vintages")
    root = pipeline.LAYOUT.delivery_path(root)
    if root != pipeline.LAYOUT.data or data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T6 vintage requires the configured DATA root and development cutoff")
    risk = safe_child(root, "T6")
    daily, daily_sha = _read_manifest(safe_child(risk, DAILY, "manifest.json"))
    minute, minute_sha = _read_manifest(safe_child(risk, MINUTE, "manifest.json"))
    if (daily.get("schema") != 1 or daily.get("kind") != "real"
            or minute.get("schema") != "t6-lagged-minute-features-v1" or minute.get("kind") != "real"
            or minute.get("feature_names") != MINUTE_FEATURES or minute.get("minimum_observed_minutes") != 30):
        raise ValueError("Unsupported T6 vintage producer or minute feature specification")
    limit = min(cutoff, data._day(daily["exclusive_cutoff"]), data._day(minute["cutoff_exclusive"]))
    roster = (t6_roster.inventory(root, limit, earlier_roster=True) if earlier_roster
              else t6_roster.inventory(root, limit))
    early_cohort = None
    comparison_roster = roster
    if earlier_roster:
        early_cohort, *later_cohorts = roster["quarters"]
        if early_cohort["path"] != t6_roster.EARLY_COHORT_PARTITION or len(later_cohorts) != 3:
            raise ValueError("Early T6 roster is missing the certified quarter chronology")
        comparison_roster = {**roster, "quarters": later_cohorts}
    limit = min(limit, roster["cutoff"])
    files = {}
    for item in daily["files"]:
        if not isinstance(item,dict) or item["path"] not in {"prices.parquet","peer_membership.parquet"}:
            raise ValueError("Unexpected daily vintage artifact")
        name = item["path"]
        if name in files or not (data._day(item["first"]) <= data._day(item["last"]) < limit
                                 and data._day(item["last_knowledge_date"]) < limit):
            raise ValueError("Duplicate or mixed-boundary daily vintage artifact")
        _digest(item["sha256"])
        fields = PRICE_FIELDS if name == "prices.parquet" else PEER_FIELDS
        _parquet_bounds(safe_child(risk, DAILY, name), item, fields)
        files[name] = dict(item, fields=fields)
    if set(files) != {"prices.parquet", "peer_membership.parquet"}:
        raise ValueError("Missing prices or historical sector membership")
    chunks = {}
    for item in minute["chunks"]:
        name = item["path"]
        match = CHUNK.fullmatch(name)
        if not match or name in chunks:
            raise ValueError("Invalid or repeated named minute chunk: " + str(name))
        month = match[1]
        released = data._stamp(item["available_at_utc"])
        if month+"-01" >= limit or released[:10] >= limit:
            continue
        if month+f"-{monthrange(int(month[:4]), int(month[5:]))[1]:02}" >= limit:
            raise ValueError("Physically split the mixed-boundary minute month first")
        if not (0 <= item["usable_rows"] <= item["rows"] and item["minute_count"] >= 0 and item["assets"] > 0):
            raise ValueError("Invalid minute chunk counts")
        _digest(item["sha256"])
        if not safe_child(risk, MINUTE, name).is_file():
            raise FileNotFoundError("Missing immutable minute chunk: " + name)
        chunks[name] = item
    if not chunks:
        raise ValueError("No pre-cutoff published minute chunks")
    proofs = _minute_proofs(risk, minute, chunks)
    calendar = t6_roster.read_calendar(root, roster)
    days = sorted(d for d in calendar if d < limit)
    if early_cohort is not None:
        early_first, early_last = early_cohort["first"], early_cohort["last"]
        regular_first = comparison_roster["quarters"][0]["first"]
        if (early_first not in calendar or early_last not in calendar or regular_first not in calendar
                or days.index(early_last) + 1 != days.index(regular_first)):
            raise ValueError("Early T6 roster does not align with the certified disclosure and session calendar")
    earliest = min(data._stamp(item["available_at_utc"]) for item in chunks.values())
    eligible = [d for d in days[:-5] if "2025-07-14" <= d <= "2025-12-23" and calendar[d][2] >= earliest]
    if not eligible:
        raise ValueError("No admitted 2025 decisions with five calendar sessions before cutoff")
    identity = {"schema":"t6-as-published-join-v1","daily_manifest_sha256":daily_sha,
                "minute_manifest_sha256":minute_sha, "source_proofs_sha256":storage.digest(proofs),"roster":comparison_roster,"cutoff":limit,
                "first_decision":eligible[0],"last_decision":eligible[-1]}
    if expanded:
        new_files, new_chunks, new_proofs, receipts, counts = _supplements(
            risk, storage.digest(identity), limit, early_cohort=early_cohort)
        files.update(new_files)
        chunks.update(new_chunks)
        proofs.update(new_proofs)
        daily_first = min(part["first"] for part in comparison_roster["quarters"])
        if daily_first not in calendar or daily_first > eligible[0]:
            raise ValueError("Missing admitted first daily training session")
        identity = {**identity, "schema": "t6-as-published-supplemented-join-v1",
                    "supplement_receipt_sha256": receipts, "supplement_minute_proofs_sha256": storage.digest(new_proofs),
                    "daily_training_first_decision": daily_first}
    if early_cohort is not None:
        comparison_delivery_id = storage.digest(identity)
        daily_first = early_cohort["first"]
        identity = {**identity, "schema": "t6-as-published-supplemented-early-roster-v1",
                    "roster": roster, "daily_training_first_decision": daily_first,
                    "comparison_delivery_id": comparison_delivery_id}
    state = {"ready":True,"status":"manifest_ready","kind":"real","input_clock":"as_published",
             "delivery_id":storage.digest(identity),"cutoff":limit,"first_decision":eligible[0],
             "last_decision":eligible[-1],"minute_chunks":len(chunks),
             "daily_price_rows":sum(item["rows"] for item in files.values() if item["fields"] is PRICE_FIELDS),
             "missing":[],"row_validation":"pending"}
    if expanded:
        state["supplement_receipt_sha256"] = receipts
        state["acceptance_counts"] = counts
        state["daily_training_first_decision"] = daily_first
    if early_cohort is not None:
        state["comparison_delivery_id"] = comparison_delivery_id
    return state, roster, files, chunks, proofs


def preflight(root, *, cutoff=data.HARD_STOP, expanded=False, earlier_roster=False):
    try:
        return _snapshot(root, cutoff, expanded=expanded, earlier_roster=earlier_roster)[0]
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        return {"ready":False,"status":"waiting_for_data","kind":"real","input_clock":"as_published",
                "cutoff":cutoff,"missing":[str(exc)],"row_validation":"pending"}


def _verified(handle, item):
    if hashlib.file_digest(handle, "sha256").hexdigest() != _digest(item["sha256"]):
        raise ValueError("T6 immutable input changed: " + item["path"])
    handle.seek(0)


def _daily_rows(path, item, fields):
    import pyarrow.parquet as pq

    with path.open("rb") as handle:
        _verified(handle, item)
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=8192, columns=fields, use_threads=False):
            for r in batch.to_pylist():
                r["published_at"] = data._stamp(r["published_at"])
                if r["published_at"][:10] > item["last_knowledge_date"]:
                    raise ValueError("Daily row exceeds declared knowledge window")
                for field in (("session",) if "session" in r else ("valid_from","valid_to")):
                    r[field] = data._day(str(r[field])[:10])
                    if not item["first"] <= r[field] <= item["last"]:
                        raise ValueError("Daily row outside the eligible date partition")
                if not r["asset"]:
                    raise ValueError("Missing permanent security or benchmark identity")
                yield r


def _minutes(risk, chunks, proofs):
    summaries, origins = defaultdict(list), {}
    for name, item in chunks.items():
        month = item["month"] if "month" in item else CHUNK.fullmatch(name)[1]
        released = data._stamp(item["available_at_utc"])
        supplement = "folder" in item
        n = usable = bars = 0
        days_by_asset, bars_by_asset = Counter(), Counter()
        seen = set()
        with safe_child(risk, item.get("folder", MINUTE), name).open("rb") as handle:
            _verified(handle, item)
            for line in handle:
                r = json.loads(line)
                asset, day = r["asset"], data._day(r["observation_session"])
                key = asset, day, released
                if (not asset or day[:7] != month or data._stamp(r["available_at_utc"]) != released
                        or key in seen or not r.get("source")):
                    raise ValueError("Duplicated or unbounded minute summary: " + name)
                proof = proofs[name].get(asset)
                if (not proof or proof["symbol"] != r["source_symbol"]
                        or proof["upstream"] != _digest(r["upstream_lfs_sha256"])
                        or not proof["first"] <= day <= proof["last"]):
                    raise ValueError("Minute row differs from its certified source vintage: " + name)
                _digest(r["tape_sha256"])
                prior = origins.get((asset, day))
                if prior is not None and (not supplement or (prior[0] == released and prior[1] != r)):
                    raise ValueError("Conflicting minute summary across deliveries: " + name)
                if prior is None or prior[0] != released:
                    summaries[asset].append(r)
                    origins[asset, day] = released, r
                seen.add(key)
                days_by_asset[asset] += 1
                bars_by_asset[asset] += r["minute_count"]
                n += 1
                bars += r["minute_count"]
                usable += r["features"] is not None
        if (n, bars, len(days_by_asset)) != (item["rows"], item["minute_count"], item["assets"]):
            raise ValueError("Minute chunk payload disagrees with declared coverage")
        if supplement:
            for asset, proof in proofs[name].items():
                if (days_by_asset[asset], bars_by_asset[asset]) != (proof["days"], proof["bars"]):
                    raise ValueError("Minute chunk disagrees with certified security totals: " + name)
        elif usable != item["usable_rows"]:
            raise ValueError("Minute chunk payload disagrees with declared usable rows")
    return summaries



def load_daily(risk, files, *, expanded, include_peers=True):
    """Read manifest-certified daily vintages once from their projected source columns."""
    prices, peer = defaultdict(list), defaultdict(list)
    published = {}
    for key, item in files.items():
        folder, name = key if isinstance(key, tuple) else (DAILY, key)
        fields = item["fields"]
        if fields is not PRICE_FIELDS and not include_peers:
            continue
        for row in _daily_rows(safe_child(risk, folder, name), item, fields):
            if fields is PRICE_FIELDS:
                if not row["basis_evidence"] or not row["source_revision"]:
                    raise ValueError("Daily bar lacks its source vintage or price basis evidence")
                asset, day, release = row["asset"], row["session"], row["published_at"]
                if expanded:
                    values = tuple(row[field] for field in ("open", "high", "low", "close", "volume", "split_ratio"))
                    vintage_key = (asset, day, release)
                    if vintage_key in published:
                        if published[vintage_key] != values:
                            raise ValueError("Conflicting prices at the same published vintage: " + name)
                        continue
                    published[vintage_key] = values
                prices[asset, day].append(row)
            else:
                if (row["valid_to"] < row["valid_from"] or not row["source_accession"]
                        or not row["sector"] or not row["benchmark"]):
                    raise ValueError("Missing evidence or invalid sector benchmark interval")
                peer[row["asset"]].append(row)
    for versions in prices.values():
        versions.sort(key=lambda row: row["published_at"])
    return prices, peer


def prepare_t6(root, *, cutoff=data.HARD_STOP, expected_delivery_id=None, expanded=False, study_features=False,
               include_minutes=True, earlier_roster=False):
    root = pipeline.LAYOUT.delivery_path(root)
    state, roster, files, chunks, proofs = _snapshot(root, cutoff, expanded=expanded, earlier_roster=earlier_roster)
    if expected_delivery_id is not None and state["delivery_id"] != expected_delivery_id:
        raise ValueError("T6 vintage delivery changed after registration")
    risk = safe_child(root, "T6")
    sessions, members = t6_roster.read(root, roster, state["cutoff"])
    prices, peer = load_daily(risk, files, expanded=expanded)
    summaries = _minutes(risk, chunks, proofs) if include_minutes else {}
    options = {"study_features": True} if study_features else {}
    first_decision = state.get("daily_training_first_decision", state["first_decision"])
    rows = t6_vintage.prepare_vintage(sessions, members, prices, summaries, peer_members=peer,
            first_decision=first_decision,last_decision=state["last_decision"],
            cutoff=state["cutoff"],delivery_id=state["delivery_id"], **options)
    if _snapshot(root, cutoff, expanded=expanded, earlier_roster=earlier_roster)[0]["delivery_id"] != state["delivery_id"]:
        raise ValueError("T6 vintage producer manifest changed during preparation; retry under the new identity")
    return rows
