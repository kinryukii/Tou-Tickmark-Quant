"""T4 input uses the existing delivery manifest and its bounded calendar, universe and
prices partitions. Universe.native_quarter routes its permanent asset ID to minutes.
The prices table supplies as-traded open/close/volume and actual daily release. A native_daily-only
physical delivery needs a point-in-time prices projection from the data producer.

Real T4 producers may publish T4/tickmark-delivery-v1.json under the DATA root.
A full declaration references shared training-input tables and, when necessary,
T4/training-input tables, all paths relative to DATA. A compact overlay may instead
contain just shared_delivery_id and t4, binding the canonical shared manifest hash.
A further provider may use its own slug (e.g. nasdaq-itch) in a frozen T4 sidecar:
minute_root must be within DATA/T4, with normalized source/year/quarter/asset files,
the actual source labels, and the same release, revision, venue and digest evidence.
T4/sources.json is a discovery index and is never accepted as a training declaration.

The producer freezes a t4 object with version, minute_root (relative), source (single
certified feed), source_labels (the allowed vendor labels in rows), bar_label,
publication_delay_seconds, execution, evidence, session_dates_sha256, and minute_parts.
Each minute part has year, quarter, asset, first, last, last_knowledge_date, sha256
and refers to minute_root/source/year=YYYY/quarter/asset.parquet. Dates attest the
entire immutable file and its vintage. An absent entry means no admitted minutes.
The calendar digest commits the newline-joined sorted ISO session dates (no trailing
newline) to the producer's complete exchange schedule. Evidence keys are given below;
their values identify the producer's versioned evidence for the declared semantics.
"""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from .data import HARD_STOP, MANIFEST, _asof, _day, _delivery_id, _flag, _insert
from .data import _manifest, _membership, _rows, _stamp
from .labels import number, positive, timestamp
from .layout import safe_child
from .minutes import FIELDS, NATIVE_SOURCES, STEP, _normalized_minutes, _provider_slug, read_minutes

REPLAY_MANIFEST = "tickmark-historical-bar-replay-v1.json"
HISTORICAL_RULES = ("minute_timestamp", "minute_delay", "minute_revisions", "daily_availability",
                    "daily_revisions", "price_scale", "volume_scope")

EVIDENCE = ("complete_exchange_calendar", "pit_13f_identity_membership", "daily_versions",
            "minute_clock", "minute_first_publication_and_revisions", "minute_delay",
            "trading_venues", "as_traded_prices", "actual_volume_shares")
COLUMNS = {"calendar": ("session", "open_at", "close_at"),
           "universe": ("asset", "membership_id", "native_quarter", "valid_from", "valid_to",
                        "published_at", "currency", "trade_eligible", "source", "asset_type"),
           "prices": ("asset", "session", "published_at", "currency", "price_basis", "open", "close", "volume")}
EXECUTION = ("quantity", "participation", "fee_bps", "window_minutes", "slippage_bps",
             "fixed_delay_minutes")


def _calendar_digest(days):
    return hashlib.sha256("\n".join(days).encode("ascii")).hexdigest()


def _digest_string(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def _halt_intervals(item):
    intervals = item.get("halt_intervals", ())
    prior_end = None
    for interval in intervals:
        if len(interval) != 4 or not isinstance(interval[2], str) or not interval[2].strip():
            raise ValueError("T7 halt requires start, end, evidence and notice time")
        start, end, notice = (timestamp(interval[i]) for i in (0, 1, 3))
        if (not item["first"] <= start.date().isoformat() <= end.date().isoformat() <= item["last"]
                or notice.date().isoformat() > item["last_knowledge_date"]
                or start >= end or (prior_end is not None and start < prior_end)):
            raise ValueError("invalid or overlapping certified halt")
        prior_end = end
    return intervals


def _delivery(root, cutoff, *, target="t4", historical_replay=False):
    shared = safe_child(root, MANIFEST)
    declaration = None
    if target not in {"t4", "t7"}:
        raise ValueError("unknown intraday delivery target")
    if historical_replay and target != "t4":
        raise ValueError("Historical replay is scoped to T4")
    sidecar = safe_child(root, target.upper(), REPLAY_MANIFEST if historical_replay else MANIFEST)
    if historical_replay and not sidecar.is_file():
        raise ValueError("Missing T4 historical replay declaration")
    if sidecar.is_file():
        declaration = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        if "shared_delivery_id" in declaration:
            if set(declaration) != {"shared_delivery_id", target}:
                raise ValueError(f"{target.upper()} overlay must identify just the shared delivery and minute certificate")
            base = json.loads(shared.read_text(encoding="utf-8-sig"))
            if _delivery_id(base) != declaration["shared_delivery_id"]:
                raise ValueError(f"{target.upper()} overlay references a different shared delivery")
            declaration = {**base, target: declaration[target]}
    manifest, parts, limit = _manifest(root, cutoff, declaration=declaration)
    key = target if target in manifest else "t4"
    if key not in manifest:
        raise ValueError(f"missing {target.upper()} minute and clock certificate in frozen delivery")
    spec = manifest[key]
    if not (manifest["first_decision"] <= _day(manifest["last_decision"]) < limit):
        raise ValueError("T4 decision window must end before the effective cutoff")
    evidence = spec["evidence"]
    mode = spec.get("evidence_mode", "source_verified")
    if historical_replay:
        if mode != "historical_bar_proxy":
            raise ValueError("Historical input must declare historical_bar_proxy")
        bases = spec.get("daily_price_bases", ["as_traded"])
        if not isinstance(bases, list) or not bases or not set(bases) <= {"as_traded", "vendor_split_adjusted"}:
            raise ValueError("Unsupported historical daily feature price scale")
        rules = spec["historical_rules"]
        if any(not isinstance(rules.get(k), str) or not rules[k].strip() for k in HISTORICAL_RULES):
            raise ValueError("Incomplete T4 historical source, vintage and clock rules")
    elif mode != "source_verified" or "historical_rules" in spec:
        raise ValueError("Certified development input cannot use historical clock assumptions")
    required = ("complete_exchange_calendar", "pit_13f_identity_membership") if historical_replay else EVIDENCE
    missing = [k for k in required if not isinstance(evidence.get(k), str) or not evidence[k].strip()]
    if missing:
        raise ValueError("missing T4 evidence: " + ", ".join(missing))
    if (not isinstance(spec["version"], str) or not spec["version"].strip()
            or not _digest_string(spec["session_dates_sha256"])):
        raise ValueError("missing feed version or complete exchange calendar digest")
    delay = spec["publication_delay_seconds"]
    if isinstance(delay, bool) or not math.isfinite(delay) or delay < 0 or delay >= 86400:
        raise ValueError("invalid certified publication delay")
    directory = safe_child(root, spec["minute_root"])
    archived_finnhub = (historical_replay and spec["source"] == "finnhub_archive"
                        and directory == root / "美股分钟线")
    if spec["source"] not in NATIVE_SOURCES and not archived_finnhub and not (
            target == "t4" and sidecar.is_file() and directory.is_relative_to(sidecar.parent)
            and _provider_slug(spec["source"])):
        raise ValueError("additional minute provider requires a frozen T4-domain feed and a safe source slug")
    if spec["bar_label"] not in {"start", "end"}:
        raise ValueError("unsupported source or minute clock")
    if (not isinstance(spec["source_labels"], list) or not spec["source_labels"]
            or any(not isinstance(s, str) or not s.strip() for s in spec["source_labels"])):
        raise ValueError("missing certified source labels")
    execution = {key: spec["execution"][key] for key in (EXECUTION if target == "t4" else ("participation",))}
    if not 0 < number(execution["participation"]) <= 1 or isinstance(execution["participation"], bool):
        raise ValueError("invalid frozen participation rate")
    if target == "t4" and (positive(execution["quantity"]) <= 0
            or min(number(execution["fee_bps"]), number(execution["slippage_bps"])) < 0
            or type(execution["window_minutes"]) is not int or not 1 <= execution["window_minutes"] < 390
            or execution["fixed_delay_minutes"] != 10):
        raise ValueError("invalid T4 paired execution specification")
    # Recheck component identity before relying on declarations or reading a payload.
    for part, actual in parts:
        named = safe_child(root, part["path"])
        bounded_dirs = {root / "training-input" / part["role"]}
        if target == "t4" and sidecar.is_file():
            bounded_dirs.add(root / "T4" / "training-input" / part["role"])
        if manifest["kind"] == "real" and part["role"] in COLUMNS and named.parent not in bounded_dirs:
            raise ValueError("T4 daily roles require a physically bounded training-input partition")
        if named != actual or not _digest_string(part["sha256"]):
            raise ValueError("invalid physical partition or digest")
    index = {}
    for item in spec["minute_parts"]:
        first, last, known = (_day(item[k]) for k in ("first", "last", "last_knowledge_date"))
        if first > last or known < last:
            raise ValueError("invalid minute declaration dates")
        if first >= limit:
            continue
        if known >= limit:
            raise ValueError("split mixed-boundary minute partition before reading")
        if target == "t7":
            _halt_intervals(item)
        year, quarter, asset = item["year"], item["quarter"], item["asset"]
        if (str(year) != first[:4] or first[:4] != last[:4]
                or not re.fullmatch(r"\d{4}Q[1-4]", quarter)
                or not re.fullmatch(r"[A-Z0-9]{1,12}", asset) or not _digest_string(item["sha256"])):
            raise ValueError("invalid minute partition identity or digest")
        physical_root = directory
        if "minute_root" in item:
            if not historical_replay or item["minute_root"] != "T4/normalized-minutes":
                raise ValueError("Minute partition origin override outside T4 normalization domain")
            physical_root = safe_child(root, item["minute_root"])
        path = safe_child(physical_root, spec["source"], "year=" + str(year), quarter, asset + ".parquet")
        if not path.is_file():
            raise ValueError("frozen minute file no longer exists: " + str(path))
        _insert(index, (int(year), quarter, asset), (item, path))
    if not index:
        raise ValueError("no frozen development minute partitions")
    return manifest, parts, limit, spec, directory, index, execution


def preflight(root, cutoff=HARD_STOP, *, target="t4", historical_replay=False):
    """Inspect declarations and file existence only; hashes and bars require a registered trial."""
    if _day(cutoff) > HARD_STOP:
        raise ValueError("development read boundary exceeds 2026-01-01")
    root = safe_child(Path(root).absolute())
    report = dict(ready=False, status="waiting_for_data", missing=[], delivery_id=None,
                  cutoff=cutoff, kind=None, execution=None, version=None,
                  first_decision=None, last_decision=None)
    if target not in {"t4", "t7"}:
        raise ValueError("unknown intraday delivery target")
    if historical_replay and target != "t4":
        raise ValueError("Historical replay is scoped to T4")
    if historical_replay and not safe_child(root, "T4", REPLAY_MANIFEST).is_file():
        report["missing"] = ["T4/" + REPLAY_MANIFEST]
        return report
    if not historical_replay and not safe_child(root, MANIFEST).is_file() and not safe_child(root, target.upper(), MANIFEST).is_file():
        report["missing"] = [MANIFEST, f"{target.upper()} frozen daily and minute partitions with historical release, revision, clock, venue and volume evidence"]
        return report
    try:
        m, _, limit, spec, _, index, execution = _delivery(root, cutoff, target=target, historical_replay=historical_replay)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        report["missing"] = [str(exc)]
        return report
    report.update(ready=True, status="manifest_ready", delivery_id=_delivery_id(m), cutoff=limit,
                  kind=m["kind"], execution=execution, version=spec["version"],
                  first_decision=m["first_decision"], last_decision=m["last_decision"],
                  minute_partitions=len(index))
    if target == "t4":
        report["evidence_mode"] = spec.get("evidence_mode", "source_verified")
        if historical_replay:
            report["historical_rules"] = spec["historical_rules"]
            report["preregistered_protocol"] = spec.get("preregistered_protocol")
            report["source"] = spec["source"]
            report["bar_label"] = spec["bar_label"]
            report["daily_price_bases"] = spec.get("daily_price_bases", ["as_traded"])
            report["publication_delay_seconds"] = spec["publication_delay_seconds"]
    return report


def _tables(parts, spec, *, daily_sink=None, include_prices=True):
    sessions, members, prices = {}, defaultdict(list), defaultdict(list)
    vintages = set()
    price_count = 0
    calendar_checked = False
    roles = {"calendar", "universe", "prices"} if include_prices else {"calendar", "universe"}
    for part, path in sorted(parts, key=lambda pair: pair[0]["role"] == "prices"):
        role = part["role"]
        if role not in roles:
            continue
        if role == "prices" and not calendar_checked:
            if _calendar_digest(sorted(sessions)) != spec["session_dates_sha256"]:
                raise ValueError("incomplete or incorrect exchange calendar")
            calendar_checked = True
        for row in _rows(path, part, COLUMNS[role]):
            if role == "prices" and row["asset"] not in members:
                continue
            day = _day(str(row["valid_from"] if role == "universe" else row["session"])[:10])
            if not part["first"] <= day <= part["last"]:
                raise ValueError("observation outside declared T4 partition")
            if role == "calendar":
                op, cl = _stamp(row["open_at"]), _stamp(row["close_at"])
                if op[:10] != day or cl[:10] != day or op >= cl:
                    raise ValueError("invalid exchange calendar session")
                _insert(sessions, day, dict(open_at=op, close_at=cl))
                continue
            known, asset = _stamp(row["published_at"]), row["asset"]
            if known[:10] > part["last_knowledge_date"] or not re.fullmatch(r"[A-Z0-9]{1,12}", asset):
                raise ValueError("invalid T4 knowledge date or asset")
            row["published_at"] = known
            if role == "universe":
                row["valid_from"] = day
                row["valid_to"] = _day(str(row["valid_to"]))
                if (not day <= row["valid_to"] <= part["last"] or not re.fullmatch(r"\d{4}Q[1-4]", row["native_quarter"])
                        or row["currency"] != "USD" or not row["source"]):
                    raise ValueError("invalid point-in-time membership")
                row["trade_eligible"] = _flag(row["trade_eligible"])
                members[asset].append(row)
            else:
                allowed_bases = (spec.get("daily_price_bases", ["as_traded"])
                                 if spec.get("evidence_mode") == "historical_bar_proxy" else ("as_traded",))
                if row["price_basis"] not in allowed_bases or row["currency"] != "USD":
                    raise ValueError("T4 requires certified as-traded USD daily prices")
                row.update(open=positive(row["open"]), close=positive(row["close"]), volume=number(row["volume"]))
                if row["volume"] < 0 or (row["price_basis"] == "as_traded" and not row["volume"].is_integer()):
                    raise ValueError("daily volume must be actual nonnegative shares")
                if day not in sessions or known < sessions[day]["close_at"]:
                    raise ValueError("daily release precedes close or belongs to missing session")
                if daily_sink is None:
                    key = (asset, day, known)
                    if key in vintages:
                        raise ValueError("duplicate daily vintage")
                    vintages.add(key)
                    prices[asset, day].append(row)
                else:
                    daily_sink(asset, day, known, row)
                price_count += 1
    for revisions in prices.values():
        revisions.sort(key=lambda r: r["published_at"])
    if not include_prices and _calendar_digest(sorted(sessions)) != spec["session_dates_sha256"]:
        raise ValueError("incomplete or incorrect exchange calendar")
    if not sessions or not members or (include_prices and not price_count):
        raise ValueError("empty T4 daily, membership or calendar table")
    return sessions, members, prices


def _verify_minutes(path, item, delay):
    """Check every timestamp row group *before* opening the whole file for SHA-256."""
    import pyarrow.parquet as pq
    file = pq.ParquetFile(path)
    if not set(FIELDS) <= set(file.schema.names) or getattr(file.schema_arrow.field("ts").type, "tz", None) != "UTC":
        raise ValueError("invalid certified minute schema or timezone")
    col = file.schema.names.index("ts")
    for i in range(file.num_row_groups):
        group = file.metadata.row_group(i)
        stat = group.column(col).statistics
        if not stat or not stat.has_min_max or stat.num_values != group.num_rows:
            raise ValueError("cannot prove complete minute partition bounds before digest")
        lo, hi = map(_stamp, (stat.min, stat.max))
        if not item["first"] <= lo[:10] <= hi[:10] <= item["last"]:
            raise ValueError("minute partition crosses attested tenure before digest")
        session_stats = group.column(file.schema.names.index("session")).statistics
        if (not session_stats or not session_stats.has_min_max
                or session_stats.num_values != group.num_rows):
            raise ValueError("cannot prove complete session bounds before digest")
        session_lo, session_hi = (_day(str(value)) for value in (session_stats.min, session_stats.max))
        if not item["first"] <= session_lo <= session_hi <= item["last"]:
            raise ValueError("minute session crosses attested tenure before digest")
        if (timestamp(hi) + delay).date().isoformat() > item["last_knowledge_date"]:
            raise ValueError("minute publication outside knowledge bound")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != item["sha256"]:
            raise ValueError("frozen minute digest mismatch")


def _session_bars(part, directory, spec, asset, quarter, day, session, limit, block_size,
                  verified, raw_to_public, *, halt_intervals=()):
    """Read one certified member-session once, after verifying the physical partition."""
    if not part or not part[0]["first"] <= day <= part[0]["last"]:
        return []
    item, path = part
    stat = path.stat()
    fingerprint = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    if path not in verified:
        _verify_minutes(path, item, raw_to_public)
        verified[path] = fingerprint
    if fingerprint != verified[path]:
        raise ValueError("minute file changed during use")
    # A non-native feed reaches this point only through the scoped T4 declaration and digest check.
    reader = read_minutes if spec["source"] in NATIVE_SOURCES else _normalized_minutes
    replay_rules = spec.get("historical_rules")
    clock_basis = replay_rules["minute_timestamp"] if replay_rules else spec["evidence"]["minute_clock"]
    revision_basis = None if replay_rules else spec["evidence"]["minute_first_publication_and_revisions"]
    bars = list(reader(path.parents[3], source=spec["source"], quarter=quarter, asset=asset,
                             sessions={day: session}, start=session["open_at"], end=session["close_at"],
                             bar_label=spec["bar_label"], clock_evidence=clock_basis,
                             cutoff=limit, publication_delay_seconds=spec["publication_delay_seconds"],
                             vintage_evidence=revision_basis,
                             halt_intervals=halt_intervals, block_size=block_size))
    if any(b["source_label"] not in spec["source_labels"] for b in bars if b["open"] is not None):
        raise ValueError("minute record has an uncertified source label")
    return bars


def iter_pairs(root, cutoff=HARD_STOP, *, block_size=2048, expected_delivery_id=None, historical_replay=False, coverage=None, decision_month=None):
    """Yield complete decision cross sections in clock/asset order, one session at a time."""
    from .t4_samples import prepare_minutes, sample_pair
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("positive minute block size required")
    if decision_month is not None and (not historical_replay or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", decision_month)):
        raise ValueError("Decision month is available only for bounded historical replay")
    root = safe_child(Path(root).absolute())
    m, parts, limit, spec, directory, index, execution = _delivery(root, cutoff, historical_replay=historical_replay)
    if expected_delivery_id is not None and _delivery_id(m) != expected_delivery_id:
        raise ValueError("T4 delivery changed after trial registration")
    sessions, members, prices = _tables(parts, spec)
    days = sorted(sessions)
    if m["first_decision"] not in sessions or m["last_decision"] not in sessions:
        raise ValueError("decision bounds outside certified exchange calendar")
    delay = timedelta(seconds=spec["publication_delay_seconds"])
    raw_to_public = delay + (STEP if spec["bar_label"] == "start" else timedelta(0))
    verified = {}
    execution = {k: v for k, v in execution.items() if k != "fixed_delay_minutes"}
    for i, day in enumerate(days):
        if not m["first_decision"] <= day <= m["last_decision"]:
            continue
        if decision_month is not None and not day.startswith(decision_month):
            continue
        session = sessions[day]
        op, cl = timestamp(session["open_at"]), timestamp(session["close_at"])
        decision = op + 30 * STEP
        by_time = {}
        while decision + (10 + execution["window_minutes"]) * STEP <= cl:
            by_time[decision] = []
            decision += 30 * STEP
        skipped = {clock: Counter() for clock in by_time}
        anchors = {}
        def omit(clock, key, asset, pair=None):
            skipped[clock][key] += 1
            if clock not in anchors:
                if pair is None:
                    pair = sample_pair(asset=asset, decision_at=clock, session_open=op, session_close=cl,
                                       prior_daily=None, minutes=(), **execution)
                anchors[clock] = pair

        for asset in sorted(members):
            histories = members[asset]
            if not any(r["valid_from"] <= day <= r["valid_to"] for r in histories):
                continue
            by_quarter = {}
            # A session without intraday membership updates has one valid as-of lookup.
            session_stable = not any(op.isoformat() < r["published_at"] <= cl.isoformat() for r in histories)
            fixed_member = _membership(histories, day, op.isoformat()) if session_stable else None
            for clock, pairs in by_time.items():
                known = clock.isoformat()
                member = fixed_member if session_stable else _membership(histories, day, known)
                if member is None:
                    continue
                quarter = member["native_quarter"]
                if quarter not in by_quarter:
                    part = index.get((int(day[:4]), quarter, asset))
                    if coverage is not None and (not part or not part[0]["first"] <= day <= part[0]["last"]):
                        by_quarter[quarter] = None
                    else:
                        bars = _session_bars(part, directory, spec, asset, quarter, day, session,
                                         limit, block_size, verified, raw_to_public)
                        by_quarter[quarter] = (None if coverage is not None and not any(
                            r["open"] is not None for r in bars) else prepare_minutes(
                            asset=asset, session_open=op, session_close=cl, minutes=bars))
                        del bars
                if coverage is not None and by_quarter[quarter] is None:
                    omit(clock, ("no_published_intraday_reference", "decision_reference_unavailable"), asset)
                    continue
                try:
                    prior = _asof(prices, asset, days[i-1], known) if i else None
                except LookupError:
                    prior = None
                pair = sample_pair(asset=asset, decision_at=clock, session_open=op, session_close=cl,
                                   prior_daily=prior, minutes=by_quarter[quarter],
                                   historical_daily_basis=(prior["price_basis"] if historical_replay and prior else None),
                                   availability_for_missing_features=coverage is not None,
                                   **execution)
                for row in pair:
                    row["trade_eligible"] = member["trade_eligible"]
                    if historical_replay:
                        row["evidence"] = "historical_bar_proxy"
                    if row["features_available_at"]:
                        row["features_available_at"] = max(row["features_available_at"], member["published_at"])
                if coverage is not None and pair[0]["features"] is None:
                    if (pair[1]["features"] is not None
                            or pair[0]["missing_reason"] != pair[1]["missing_reason"]
                            or pair[0]["label_missing_reason"] != pair[1]["label_missing_reason"]):
                        raise ValueError("T4 paired availability must agree before coverage compaction")
                    omit(clock, (pair[0]["missing_reason"], pair[0]["label_missing_reason"]), asset, pair)
                else:
                    pairs.append(pair)
        for clock, cross_section in by_time.items():
            if coverage is not None:
                label_failures = Counter(pair[0]["label_missing_reason"] for pair in cross_section
                                         if pair[0]["y"] is None)
                coverage(day, clock.isoformat(), skipped[clock], len(cross_section), label_failures, anchors.get(clock))
            yield from cross_section
