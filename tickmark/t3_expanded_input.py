"""Extend the frozen historical T3 proxy only where the source evidence supports it."""
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path

from . import data, storage, t3_history
from .layout import safe_child
from .t1_history_daily import _batches, _bounds


PROTOCOL = "t3-completed-bar-extension-v1"
OLDER_THAN = "2021-01-01"
QUARTERS = ("2019Q2", "2019Q3", "2019Q4", "2020Q1", "2020Q2", "2020Q3")
PRICE_FIELDS = (
    "date", "quarter", "holding_cusip", "traded_cusip", "source", "price_basis",
    "whole_day_membership_proven", "open", "close", "volume", "divCash", "splitFactor",
)
ACTION_KEY = ("holding_cusip", "traded_cusip", "start", "end")


def _source(root, quarter, *parts):
    return safe_child(root, "历史扩展", quarter, *parts)


def _stamp(root, path):
    info = path.stat()
    return dict(path=path.relative_to(root).as_posix(), size=info.st_size,
                modified_ns=info.st_mtime_ns)


def inventory(root, cutoff=data.HARD_STOP):
    """Describe date-bounded files using only paths, file metadata and Parquet footers."""
    root = safe_child(root)
    delivery = t3_history.identity(root, cutoff)
    parts = []
    for quarter in QUARTERS:
        price = _source(root, quarter, "美股日线", "日线.parquet")
        coverage = _source(root, quarter, "公司行动", "来源覆盖.csv")
        candidates = _source(root, quarter, "公司行动", "完整候选.csv")
        marked = _source(root, quarter, "公司行动", "行情日期标注.csv")
        if not all(path.is_file() for path in (price, coverage, candidates, marked)):
            parts.append(dict(quarter=quarter, status="missing_price_or_action_evidence"))
            continue
        first, last = _bounds(price, "date")
        if not "2019-01-01" <= first <= last < min(cutoff, data.HARD_STOP):
            raise ValueError("Unbounded T3 extension price partition: " + str(price))
        parts.append(dict(quarter=quarter, status="available", first=first, last=last,
                          sources=[_stamp(root, path) for path in (price, coverage, candidates, marked)]))
    return dict(protocol=PROTOCOL, native_delivery=delivery, cutoff=cutoff, partitions=parts)


def _actions(quarter, coverage, candidates, marked, limit, fingerprint):
    """Check that each interval's candidate count reconciles and retain event boundaries."""
    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[name] for name in ACTION_KEY)
                if row["quarter"] != quarter or not "2019-01-01" <= key[2] <= key[3] < limit:
                    raise ValueError("Unexpected time or roster in extension action evidence: " + str(path))
                yield key, row

    observed = Counter()
    dates = defaultdict(set)
    bad = set()
    for key, row in rows(candidates):
        observed[key] += 1
        day = row["ex_or_effective_date"]
        if not key[2] <= day <= key[3]:
            bad.add(key)
        else:
            dates[key].add(data._day(day))
    for key, row in rows(marked):
        # Older producer schemas recorded only the marked date. Later receipts
        # can also carry the independently corrected split trading date.
        for day in (row["date"], row.get("correct_split_trading_date", "")):
            if key[2] <= day <= key[3]:
                dates[key].add(data._day(day))
    checked = defaultdict(list)
    for key, row in rows(coverage):
        statuses = tuple(row[name] for name in ("Yahoo_actions", "dividend_Dolt", "split_Dolt"))
        okay = (key not in bad and int(row["observed_candidates"]) == observed[key]
                and statuses == ("checked", "checked", "checked"))
        days = sorted(dates[key])
        fingerprint.update(storage.encode((key, okay, days)) + b"\n")
        if okay:
            checked[key[:2]].append((key[2], key[3], set(days)))
    return checked


class _HistoricalPrices:
    """Cover the earlier sessions without splicing differently sourced price segments."""
    def __init__(self, legacy, extension):
        self.legacy = legacy
        self.extension = extension
        self.days = legacy.days
        self.index = legacy.index
        self.sessions = legacy.sessions
        self.counts = legacy.counts + extension.counts

    def get(self, key, default=None):
        asset, day = key
        if day < OLDER_THAN and asset not in t3_history.ETFS:
            rows = self.extension.get(key)
            if rows is not None:
                return tuple(dict(row, tri_segment=("early", row["tri_segment"])) for row in rows)
        return self.legacy.get(key, default)


def load(root, cutoff=data.HARD_STOP, *, expected_inventory=None, include_unclassified=False):
    """Return the normal T3 loaded input and the added source/coverage audit."""
    root = safe_child(root)
    registered = inventory(root, cutoff)
    if expected_inventory is not None and registered != expected_inventory:
        raise ValueError("T3 extension input changed after registration")
    options = {'include_unclassified': True} if include_unclassified else {}
    native, limit, sessions, members, legacy_prices = t3_history.load(root, cutoff, **options)
    recent_assets = set(members)
    extension = t3_history.PricePanel({day: clocks for day, clocks in sessions.items() if day < OLDER_THAN})
    audit = Counter()
    projected = []
    first_decision = next((day for day in extension.days if any(
        record and record["benchmark"]
        for records in members.values()
        if (record := data._membership(records, day, sessions[day][2])) is not None
    )), native["first_decision"])
    for part in registered["partitions"]:
        if part["status"] != "available":
            audit[part["status"]] += 1
            continue
        price, coverage, candidates, marked = [safe_child(root, item["path"]) for item in part["sources"]]
        last = min(part["last"], "2020-12-31")
        if part["first"] > last:
            continue
        fingerprint = hashlib.sha256()
        checked = _actions(part["quarter"], coverage, candidates, marked, limit, fingerprint)
        for row in _batches(price, "date", list(PRICE_FIELDS), part["first"], last):
            day = str(row["date"])[:10]
            asset, traded = row["holding_cusip"], row["traded_cusip"]
            audit["examined_asset_days"] += 1
            if row["quarter"] != part["quarter"] or day not in extension.sessions:
                audit["out_of_session_or_quarter"] += 1
                continue
            if asset not in recent_assets or asset != traded or row["whole_day_membership_proven"] is not True:
                audit["unmatched_identity_or_disclosure_window"] += 1
                continue
            if (row["source"], row["price_basis"]) != ("Yahoo Finance", "vendor_split_adjusted"):
                audit["unverified_price_basis"] += 1
                continue
            resolved = [dates for begin, end, dates in checked.get((asset, traded), ()) if begin <= day <= end]
            if len(resolved) != 1 or any(row[name] is None or not math.isfinite(row[name])
                                         for name in ("divCash", "splitFactor")):
                audit["unreconciled_action_evidence"] += 1
                continue
            cash, split = row["divCash"], row["splitFactor"]
            action = day in resolved[0] or cash != 0 or split != 1
            if action:
                audit["disconnected_event_boundaries"] += 1
            values = (asset, day, row["open"], row["close"], row["volume"], 0, 1, 1, action)
            fingerprint.update(storage.encode(values) + b"\n")
            extension.put(*values)
        projected.append((part["quarter"], part["first"], last, fingerprint.hexdigest()))
    if inventory(root, cutoff) != registered:
        raise ValueError("T3 extension input changed during load")
    extension.finish()
    accepted = extension.counts["vendor_split_adjusted_ratios"]
    prices = _HistoricalPrices(legacy_prices, extension)
    provenance = dict(protocol=PROTOCOL, native=native["version"], projected=projected)
    if include_unclassified:
        provenance["roster"] = "all_frozen_candidates"
    identity = storage.digest(provenance)
    manifest = dict(native, version=identity, first_decision=first_decision if accepted else native["first_decision"])
    receipt = dict(protocol=PROTOCOL, base_delivery_id=native["version"], delivery_id=identity,
                   cutoff=limit, first_decision=manifest["first_decision"], last_decision=manifest["last_decision"],
                   frozen_calendar_first=min(sessions), earliest_classified_decision=first_decision,
                   admitted_extension_asset_days=accepted, coverage=dict(audit), prices=dict(extension.counts),
                   excluded_earlier_observations="No matching dated sector membership before first classified decision.",
                   input_inventory=registered, projected_digests=projected)
    return (manifest, limit, sessions, members, prices), receipt
