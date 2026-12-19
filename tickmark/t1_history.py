"""T1 retrospective reconstruction from bounded development archives."""
import csv
import hashlib
from collections import Counter
from time import perf_counter

from . import data, labels, layout, storage, t1_history_minutes, t1_samples


MODE = "historical_bar_proxy"
OBJECTS = ("SPY", "QQQ", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK",
           "XLP", "XLRE", "XLU", "XLV", "XLY")
RULES = {
    "evidence_mode": MODE, "eligible_for_certified_pit_or_live_use": False,
    "scope": "T1 USD, pre-2026 development only; no 2026 observations or outcomes",
    "daily_clock": "At session close+5min use the previous complete regular-session daily bar. "
                   "Model a historical daily version as known at the next session open.",
    "daily_values": "Same-source 21-session dollar-volume comparison; use matched adjusted price "
                    "ratios for ETF returns. Historical adjustments and revisions may differ from first broadcast.",
    "minute_clock": "30 regular one-minute labels preceding actual session close; model start labels "
                    "and one further minute after bar end. Select one complete provider window per member-day.",
    "minute_source_order": list(t1_history_minutes.SOURCES),
    "universe": "Use effective published 13F eligibility; sector factors use unique positive evidence "
                "from then-public eligible holdings files. Retain unmapped members in market coverage.",
    "feature_sample": "All 13 objects on all calendar decisions after daily warm-up; keep exclusion reasons.",
    "outputs": "Next session open to fifth session close, tax-before-cost total return; labelled as mature "
               "at the following session open. USD zero-interest proxy. No forward or back fill.",
    "comparisons": ["object matured historical mean", "previous-session trailing five-session return"],
    "fit": "Shared Ridge, per-fold StandardScaler, fixed alpha from registry, expanding chronological folds; "
           "reuse fitted parameters for identical zero-cash targets.",
}
FEATURE_VERSION = "t1-historical-previous-daily-last30-v1"
FULL_FEATURE_VERSION = "t1-historical-previous-daily-last30-v2"
PREVIOUS_FULL_RULES = {**RULES,
    "feature_sample": "Keep all 13 objects on all calendar decisions with in-bound label horizons; "
                      "the first 61 dates can supply labels to the expanding mean but have no dual-frequency vector.",
    "additional_minute_sources": "Use receipt-bound v1 and v2 backfills only when native sources "
                                 "provide no complete window. Within backfill prefer Finnhub then Tiingo 24x5; "
                                 "prefer v1 over v2 within source. No cross-source stitching.",
}

FULL_RULES = {**PREVIOUS_FULL_RULES,
    "additional_minute_sources": "When a native window is unavailable, use receipt-bound incremental, "
                                 "full-session or intraday files. Require 30 consecutive bars from one file, "
                                 "one feed, and a matching traded identity for holding records. "
                                 "Break ties within a feed by path. Historical proxy only.",
    "supplement_source_order": list(t1_history_minutes.SUPPLEMENT_SOURCES),
    "supplement_aliases": dict(t1_history_minutes.SOURCE_ALIAS),
}


def _cal_files(root, cutoff):
    parts = []
    folder = layout.safe_child(root, "training-input", "calendar")
    for p in sorted(folder.glob("*.csv")):
        m = data.PARTITION_NAME.fullmatch(p.stem)
        if m is None:
            raise ValueError("Unbounded calendar filename: " + p.name)
        first, last, knowledge = m.groups()[:3]
        if first >= cutoff:
            continue
        if first > last or max(last, knowledge) >= cutoff:
            raise ValueError("Split calendar at the historical cutoff: " + p.name)
        parts.append(layout.safe_child(folder, p.name))
    return parts


def _inventory_id(root, files):
    h = hashlib.sha256()
    for path in sorted(set(p for group in files.values() for p in group)):
        stat = path.stat()
        h.update(storage.encode([path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns]) + b"\n")
    return h.hexdigest()


def preflight(root, cutoff, *, rules=RULES):
    from . import t1_history_daily as daily, t1_history_members as memberships, t1_history_minutes as minutes
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T1 historical cutoff crosses the development boundary")
    files = {"calendar": _cal_files(root, cutoff), "daily": daily.inventory(root, cutoff),
             "members": memberships.inventory(root, cutoff), "minutes": minutes.inventory(root, cutoff)}
    if rules == FULL_RULES:
        extra, manifests = minutes.supplements(root, cutoff)
        files["minutes"].extend(extra)
        files["minute_supplement_receipts"] = manifests
    elif rules != RULES:
        raise ValueError("Unknown T1 historical rules")
    missing = [role for role, paths in files.items() if not paths and role != "minute_supplement_receipts"]
    role_ids = {role: minutes.supplement_identity(root, group) if role == "minute_supplement_receipts"
                else _inventory_id(root, {role: group}) for role, group in files.items()}
    inventory_id = storage.digest(role_ids)
    identity = storage.digest([MODE, rules, cutoff, inventory_id])
    return {"target": "T1", "scope": "development", "kind": "real", "ready": not missing,
            "status": "historical_archive_ready" if not missing else "waiting_for_historical_archive",
            "cutoff": cutoff, "delivery_id": identity, "evidence_mode": MODE, "missing": missing,
            "input_inventory_id": inventory_id, "role_ids": role_ids, "minute_partitions": len(files["minutes"]),
            "files_per_role": {role: len(paths) for role, paths in files.items()}}, files


def _calendar(paths, cutoff):
    calendar = {}
    for path in paths:
        lo, hi, _ = data.PARTITION_NAME.fullmatch(path.stem).groups()[:3]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream):
                day = data._day(record["session"])
                times = tuple(data._stamp(record[k]) for k in ("open_at", "close_at", "decision_at"))
                if (not lo <= day <= hi or max(times)[:10] >= cutoff or not times[0] < times[1] < times[2]
                        or any(v[:10] != day for v in times) or day in calendar):
                    raise ValueError("Invalid or duplicate T1 calendar session")
                calendar[day] = times
    return calendar


def _assemble(calendar, etf, members, daily_stats, minute_stats, identity, *, expanded=False):
    days = sorted(calendar)
    projected = {}
    for i, day in enumerate(days[:-1]):
        for obj in OBJECTS:
            bar = etf.get((obj, day))
            if bar:
                projected[obj, day] = ({**bar, "published_at": calendar[days[i+1]][0]},)
    rows = []
    # One complete session of lag in daily features; six future sessions for label release.
    feature_version = FULL_FEATURE_VERSION if expanded else FEATURE_VERSION
    for i in range(0 if expanded else 61, len(days)-6):
        day = days[i]
        panel = members.get(day, {})
        sizes = Counter(s for s in panel.values() if s in OBJECTS)
        for obj in OBJECTS:
            group = None if obj in ("SPY", "QQQ") else obj
            size = len(panel) if group is None else sizes[group]
            row = {"asset": obj, "sample_id": f"T1|{MODE}|{obj}|{day}", "target": "T1", "unit": "return",
                   "clock": "historical_bar_proxy_close_plus_5", "horizon": "5_sessions", "delivery_id": identity,
                   "feature_version": feature_version, "cash_basis": t1_samples.CASH_BASIS, "decision_at": calendar[day][2],
                   "available_at": calendar[days[i+1]][0], "end_at": calendar[days[i+5]][1],
                   "features": None, "features_available_at": None, "simple_baseline": None,
                   "missing_reason": "", "own_return": None, "cash_relative": None,
                   "label_missing_reason": "", "label_available_at": None, "member_count": size}
            try:
                if i < 61:
                    raise LookupError("insufficient 60-session history")
                own, _, _ = data._features(projected, obj, obj, days, i-1, row["decision_at"])
                row["simple_baseline"] = own[1]
                if len({etf[obj, d]["turnover_source"] for d in days[i-21:i]}) != 1:
                    raise LookupError("incomparable historical turnover sources")
                dstat, mstat = daily_stats.get((day, group)), minute_stats.get((day, group))
                if not size:
                    raise LookupError("no eligible historical members")
                if not dstat or not dstat[2]:
                    raise LookupError("no comparable previous-session member returns")
                if not mstat or not mstat[2]:
                    raise LookupError("no complete member minute window")
                if max(dstat[2], mstat[2]) > size:
                    raise ValueError("Duplicate eligible member in historical coverage")
                row.update(features=[*own[:4], *own[5:], dstat[0], dstat[1], dstat[2]/size,
                                     mstat[0], mstat[1], mstat[2]/size], features_available_at=row["decision_at"])
            except LookupError as exc:
                text = str(exc)
                row["missing_reason"] = "missing ETF daily history" if text.startswith("missing point-in-time price") else text
            start = etf.get((obj, days[i+1]))
            end = etf.get((obj, days[i+5]))
            if start and end:
                row.update(labels.market_return(start["tri_open"], end["tri_close"], 0.0),
                           label_available_at=calendar[days[i+6]][0])
            else:
                row["label_missing_reason"] = "missing or rejected ETF endpoint"
            rows.append(row)
    return rows


def prepare(root, state, files, meter, *, rules=RULES):
    from . import t1_history_daily as daily, t1_history_members as memberships, t1_history_minutes as minutes
    start = perf_counter()
    expanded = rules == FULL_RULES
    if not expanded and rules != RULES:
        raise ValueError("Unknown T1 historical rules")
    calendar_start = _inventory_id(root, {"calendar": files["calendar"]})
    calendar = _calendar(files["calendar"], state["cutoff"])
    if _inventory_id(root, {"calendar": files["calendar"]}) != calendar_start:
        raise ValueError("Calendar changed during the historical calendar read")
    days = sorted(calendar)
    member_audit = {}
    member_start = _inventory_id(root, {"members": files["members"]})
    members = memberships.load_members(root, days[61:-6], calendar, cutoff=state["cutoff"], audit=member_audit)
    if _inventory_id(root, {"members": files["members"]}) != member_start:
        raise ValueError("Historical membership sources changed while resolving the decision universe")
    member_audit["effective_membership_sha256"] = storage.digest(
        [(day, storage.digest(sorted(mapping.items()))) for day, mapping in sorted(members.items())])
    membership_end = perf_counter()
    daily_start = _inventory_id(root, {"daily": files["daily"]})
    etf, daily_stats, daily_audit = daily.load_daily(root, calendar, members, cutoff=state["cutoff"])
    if _inventory_id(root, {"daily": files["daily"]}) != daily_start:
        raise ValueError("Daily source changed during daily sample extraction")
    daily_audit["read_inventory_sha256"] = daily_start
    daily_audit["calendar_sha256"] = storage.digest(calendar)
    daily_end = perf_counter()
    daily_resources = meter.snapshot()
    supplement_sha256 = {}
    if expanded:
        supplement_sha256, manifests = minutes.supplements(root, state["cutoff"])
        if (manifests != files["minute_supplement_receipts"] or not set(supplement_sha256) <= set(files["minutes"])
                or minutes.supplement_identity(root, manifests) != state["role_ids"]["minute_supplement_receipts"]):
            raise ValueError("T1 minute supplement receipt inventory changed")
    pin = minutes.fingerprint(root, files["minutes"], state["cutoff"], include_files=True)
    minute_stats, minute_audit = minutes.aggregate(
        root, days[61:-6], calendar, members, cutoff=state["cutoff"], paths=files["minutes"],
        per_file_sha256=pin["per_file_sha256"], expected_sha256=pin["sha256"],
        supplement_sha256=supplement_sha256)
    if expanded:
        minute_audit["supplement_files"] = len(supplement_sha256)
    minute_audit["frozen_input_bytes"] = pin["bytes"]
    minute_end = perf_counter()
    rows = _assemble(calendar, etf, members, daily_stats, minute_stats, state["delivery_id"], expanded=expanded)
    return rows, {"members": member_audit, "daily": daily_audit, "minutes": minute_audit,
                  "seconds": {"membership": round(membership_end-start, 3), "daily": round(daily_end-membership_end, 3),
                              "minutes": round(minute_end-daily_end, 3)},
                  "after_daily": daily_resources, "after_sample_construction": meter.snapshot()}
