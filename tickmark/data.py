"""Point-in-time delivery reader for ticket 001. No automatic training or vendor I/O."""
import csv
import hashlib
import json
import math
import statistics
import re
import tempfile
import os
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from .labels import number, positive, t3_return, timestamp, total_return

HARD_STOP = "2026-01-01"
MANIFEST = "tickmark-delivery-v1.json"
PARTITION_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})(?:__[A-Za-z0-9.-]+)?")
FEATURES = ("ret_1", "ret_5", "ret_20", "ret_60", "relative_5", "volatility_20",
            "dollar_volume_change_20", "overnight_total_return_gap")
REQUIRED = {"calendar", "universe", "prices"}
ROLES = REQUIRED | {"native_daily", "native_roster"}
CERTIFICATES = ("permanent_identity", "pit_membership", "industry_history", "calendar",
                "actions_and_delistings", "total_return_levels", "raw_execution_basis",
                "point_in_time_versions", "clock_and_coverage")
NATIVE = {"13F名单": "13F名单/季度索引.csv", "美股日线": "美股日线/分区索引.csv",
          "美股分钟线": "美股分钟线/数据说明.md"}


def _day(value):
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("invalid date: " + value)
    return value


def _stamp(value):
    raw = value if isinstance(value, str) else value.isoformat()
    fraction = re.search(r"\d{2}:\d{2}:\d{2}[.,]\d{6}(\d+)", raw)
    if fraction and any(digit != "0" for digit in fraction.group(1)):
        raise ValueError("timestamp precision finer than one microsecond")
    return timestamp(raw).isoformat()


def _flag(value):
    if value not in (True, False, "1", "0", "true", "false"):
        raise ValueError("invalid Boolean: " + str(value))
    return value in (True, "true", "1")


def _check_location(path, part, limit):
    dirs = path.parts[:-1]
    for i, segment in enumerate(dirs):
        if segment.casefold() == "training-input":
            match = PARTITION_NAME.fullmatch(path.stem)
            bounds = tuple(part[k] for k in ("first", "last", "last_knowledge_date"))
            if (len(dirs) != i + 2 or dirs[-1] != part["role"] or match is None
                    or match.groups() != bounds):
                raise ValueError("manifest contradicts physical training-input partition: " + part["path"])
        match = re.fullmatch(r"year=(\d{4})", segment, flags=re.IGNORECASE)
        if not match and i and dirs[i-1] in {"美股日线", "13F名单"}:
            match = re.fullmatch(r"(\d{4})", segment)
        if match:
            year = int(match.group(1))
            if year >= int(limit[:4]):
                raise ValueError("physical year is forbidden or not split at the earlier freeze: " + part["path"])


def _manifest(root, cutoff, *, declaration=None):
    cutoff = _day(cutoff)
    if cutoff > HARD_STOP:
        raise ValueError("development read boundary exceeds 2026-01-01")
    manifest_path = root / MANIFEST
    if not manifest_path.resolve().is_relative_to(root):
        raise ValueError("manifest outside root")
    manifest = declaration if declaration is not None else json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest["schema"] != 1 or manifest["kind"] not in ("real", "synthetic"):
        raise ValueError("unsupported delivery")
    limit = min(cutoff, _day(manifest["exclusive_cutoff"]), HARD_STOP)
    parts = []
    seen = set()
    for part in manifest["partitions"]:
        first, last = _day(part["first"]), _day(part["last"])
        if first > last or part["role"] not in ROLES:
            raise ValueError("invalid partition declaration")
        if first >= limit:
            continue
        if max(last, _day(part["last_knowledge_date"])) >= limit:
            raise ValueError("mixed-boundary partition must be physically split: " + part["path"])
        named = root / part["path"]
        path = named.resolve()
        _check_location(named, part, limit)
        if path != named:
            _check_location(path, part, limit)
        if not path.is_relative_to(root) or not path.is_file() or path in seen:
            raise ValueError("invalid or duplicate partition: " + part["path"])
        if len(part["sha256"]) != 64 or path.suffix.lower() not in (".csv", ".parquet"):
            raise ValueError("missing digest or unsupported file: " + part["path"])
        seen.add(path)
        parts.append((part, path))
    missing = REQUIRED - {p["role"] for p, _ in parts}
    if missing:
        raise ValueError("missing partitions: " + ", ".join(sorted(missing)))
    start = _day(manifest["first_decision"])
    if start >= limit:
        raise ValueError("first decision is outside development boundary")
    return manifest, parts, limit


def _delivery_id(manifest):
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def preflight(root, *, cutoff=HARD_STOP):
    """Inspect manifests and file metadata only. Row validation belongs to build_t3."""
    cutoff = _day(cutoff)
    if cutoff > HARD_STOP:
        raise ValueError("development read boundary exceeds 2026-01-01")
    root = Path(root).resolve()
    native = {k: (root / p).is_file() for k, p in NATIVE.items()}
    report = {"ready": False, "status": "waiting_for_data", "native_layout": native,
              "cutoff": cutoff, "missing": [], "row_validation": "pending"}
    if not (root / MANIFEST).is_file():
        report["missing"] = [MANIFEST]
        report["required_evidence"] = list(CERTIFICATES)
        return report
    try:
        m, parts, limit = _manifest(root, cutoff)
    except (KeyError, TypeError, ValueError, OSError) as error:
        report["missing"] = [str(error)]
        return report
    report.update(ready=True, status="manifest_ready", kind=m["kind"], cutoff=limit,
                  partitions=len(parts), version=m["version"], delivery_id=_delivery_id(m))
    return report


COLUMNS = {
    "calendar": "session open_at close_at decision_at",
    "universe": "asset membership_id valid_from valid_to published_at rank sector benchmark trade_eligible currency source native_quarter native_release_at",
    "prices": "asset session published_at price_source open close volume open_volume tri_open tri_close currency price_basis action_source split_ratio dividend_per_share ex_at pay_at dividend_category withholding_rate settle_at native_quarter",
    "native_daily": "quarter cusip date open close volume price_basis source",
    "native_roster": "quarter cusip start end rank public_date",
}
COLUMNS = {role: fields.split() for role, fields in COLUMNS.items()}


def _rows(path, part, fields=None):
    if fields is None:
        fields = COLUMNS[part["role"]]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != part["sha256"]:
            raise ValueError("delivery digest mismatch: " + part["path"])
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                yield {k: row[k] for k in fields if k in row}
    else:
        import pyarrow.parquet as parquet
        source = parquet.ParquetFile(path)
        columns = [k for k in fields if k in source.schema.names]
        for batch in source.iter_batches(batch_size=16384, columns=columns):
            yield from batch.to_pylist()


def _insert(mapping, key, value):
    if key in mapping:
        raise ValueError("duplicate market, calendar or identity key: " + str(key))
    mapping[key] = value


# The risk target uses price excursions and split-aligned price returns. It needs
# raw extrema, but no settlement, distribution tax fields or total-return levels.
RISK_PRICE_FIELDS = ("asset session published_at price_source open high low close volume currency "
                     "price_basis action_source split_ratio ex_at native_quarter").split()


ACCOUNT_PRICE_FIELDS = {"open_volume", "pay_at", "dividend_category", "withholding_rate", "settle_at"}
GROSS_PRICE_FIELDS = [name for name in COLUMNS["prices"] if name not in ACCOUNT_PRICE_FIELDS]


def _load(root, cutoff, *, risk_prices=False, account_fields=True):
    root = Path(root).resolve()
    m, parts, limit = _manifest(root, cutoff)
    # Shared market clocks repeat across securities. Limit retained strings to this delivery.
    stamp_text = lru_cache(maxsize=1024)(_stamp)

    def stamp(value):
        return stamp_text(value if isinstance(value, str) else value.isoformat())

    def records(role):
        for p, path in parts:
            if p["role"] != role:
                continue
            fields = None
            if risk_prices and role == "prices":
                fields = RISK_PRICE_FIELDS
            elif not account_fields and role == "prices":
                fields = GROSS_PRICE_FIELDS
            elif risk_prices and role == "native_daily":
                fields = [*COLUMNS["native_daily"], "high", "low"]
            for row in _rows(path, p, fields):
                if role == "native_roster":
                    obs = str(row["start"])[:10]
                    known = str(row["public_date"])[:10]
                    if str(row["end"])[:10] > p["last"]:
                        raise ValueError("native roster validity crosses declared boundary")
                elif role == "native_daily":
                    obs = known = str(row["date"])[:10]
                else:
                    obs = str(row["valid_from"] if role == "universe" else row["session"])[:10]
                    known = stamp(row["published_at"])[:10] if row.get("published_at") else obs
                if not (p["first"] <= _day(obs) <= p["last"] and _day(known) <= p["last_knowledge_date"]):
                    raise ValueError("row outside attested partition: " + p["path"])
                yield row

    sessions = {}
    for r in records("calendar"):
        d = _day(r["session"])
        o, c, decision = map(_stamp, (r["open_at"], r["close_at"], r["decision_at"]))
        if not (o[:10] == d == c[:10] and o < c < decision and decision[:10] == d
                and timestamp(decision) - timestamp(c) == timedelta(minutes=5)):
            raise ValueError("invalid US equity session clocks")
        _insert(sessions, d, (o, c, decision))
    raw = {}
    for r in records("native_daily"):
        _insert(raw, (r["quarter"], r["cusip"], str(r["date"])[:10]), r)
    rosters = {}
    for r in records("native_roster"):
        _insert(rosters, (r["quarter"], r["cusip"]), r)
    members = defaultdict(list)
    for r in records("universe"):
        a, start, end = r["asset"], _day(r["valid_from"]), _day(r["valid_to"])
        r["published_at"] = stamp(r["published_at"])
        r["rank"] = int(r["rank"])
        r["trade_eligible"] = _flag(r["trade_eligible"])
        if not a or not r["sector"] or not r["benchmark"] or r["currency"] != "USD" or not r["source"] or start > end or r["rank"] < 1:
            raise ValueError("invalid US/USD membership or benchmark")
        if r.get("native_quarter"):
            n = rosters[(r["native_quarter"], a)]
            pub_day = _day(str(n["public_date"])[:10])
            if pub_day >= start:
                release = stamp(r["native_release_at"]) if r.get("native_release_at") else None
                if (not release or release[:10] != pub_day or start not in sessions or
                        release >= sessions[start][0] or release > r["published_at"]):
                    raise ValueError("same-day 13F activation requires a verified release before the session open")
            if (int(n["rank"]) != r["rank"] or str(n["start"])[:10] > start
                    or str(n["end"])[:10] < end or str(n["public_date"])[:10] > r["published_at"][:10]):
                raise ValueError("native 13F membership mismatch")
        members[a].append(r)
    del rosters
    prices = defaultdict(list)
    for r in records("prices"):
        a, d = r["asset"], _day(r["session"])
        if not a or d not in sessions or r["currency"] != "USD":
            raise ValueError("unsupported currency, identity or session")
        known = stamp(r["published_at"])
        if known < sessions[d][1] or known[:10] >= limit:
            raise ValueError("daily bar published before its close or beyond cutoff")
        if r.get("native_quarter"):
            n = raw[(r["native_quarter"], a, d)]
            if n["price_basis"] != "as_traded":
                raise ValueError("native adjusted execution price needs independently sourced raw prices")
            r.update(open=n["open"], close=n["close"], volume=n["volume"],
                     price_source=n.get("source") or r.get("price_source"))
            if risk_prices:
                r.update(high=n.get("high"), low=n.get("low"))
        if r["price_basis"] != "as_traded" or not r["action_source"]:
            raise ValueError("execution prices and corporate actions must be verified")
        r["published_at"] = known
        if risk_prices:
            if not str(r.get("price_source") or "").strip():
                raise ValueError("T6 requires the daily as-traded price source")
            for field in ("open", "close", "split_ratio"):
                r[field] = positive(r[field])
            r["volume"] = number(r["volume"])
            if r["volume"] < 0 or not r["volume"].is_integer():
                raise ValueError("invalid daily share volume")
            for field in ("high", "low"):
                r[field] = None if r.get(field) in (None, "") else positive(r[field])
            if ((r["low"] is not None and r["low"] > min(r["open"], r["close"]))
                    or (r["high"] is not None and r["high"] < max(r["open"], r["close"]))):
                raise ValueError("daily high/low outside OHLC order")
            if r["split_ratio"] != 1 and stamp(r["ex_at"]) != sessions[d][0]:
                raise ValueError("T6 split effective clock must equal the session open")
            prices[(a, d)].append(r)
            continue
        supplied = [r.get(k) not in (None, "") for k in ("tri_open", "tri_close")]
        if supplied[0] != supplied[1]:
            raise ValueError("incomplete total-return anchor")
        if supplied[0]:
            for k in ("tri_open", "tri_close"):
                r[k] = positive(r[k])
        for field in ("open", "close", "split_ratio"):
            r[field] = positive(r[field])
        for field in ("volume", "dividend_per_share"):
            r[field] = number(r[field])
        if min(r["volume"], r["dividend_per_share"]) < 0:
            raise ValueError("negative volume or distribution")
        if r["dividend_per_share"] > 0 or r["split_ratio"] != 1:
            if stamp(r["ex_at"]) != sessions[d][0]:
                raise ValueError("unsupported or unverified ex-event time")
        if account_fields:
            r["open_volume"] = None if r.get("open_volume") in (None, "") else number(r["open_volume"])
            if r["open_volume"] is not None and r["open_volume"] < 0:
                raise ValueError("negative opening volume")
            if r["dividend_per_share"] > 0 and stamp(r["pay_at"]) < stamp(r["ex_at"]):
                raise ValueError("invalid dividend pay time")
            if r["dividend_per_share"] > 0:
                if not r.get("dividend_category"):
                    raise ValueError("dividend category and applicable withholding required")
                r["withholding_rate"] = number(r["withholding_rate"])
                if r["dividend_category"] == "us_ordinary_treaty" and not math.isclose(r["withholding_rate"], .10):
                    raise ValueError("us_ordinary_treaty withholding must equal 0.10")
                if not 0 <= r["withholding_rate"] <= 1:
                    raise ValueError("withholding outside [0,1]")
            r["settle_at"] = stamp(r["settle_at"])
            if r["settle_at"] < sessions[d][0]:
                raise ValueError("settlement before execution")
        prices[(a, d)].append(r)
    del raw
    if not members or not sessions or not prices:
        raise ValueError("empty delivery")
    for (asset, day), versions in prices.items():
        if len(versions) > 1:
            versions.sort(key=lambda r: r["published_at"])
            for previous, current in pairwise(versions):
                if previous["published_at"] == current["published_at"]:
                    raise ValueError("duplicate vintage for " + str((asset, day, current["published_at"])))
    if risk_prices:
        return m, limit, sessions, members, prices
    # Gross TRI reinvests on the ex-open. Compare raw cash/share economics, using
    # only a contiguous prior session. Vendors may normalize the level per asset.
    ordered = sorted(sessions)
    previous = dict(zip(ordered[1:], ordered))
    def agrees(observed, expected):
        return math.isclose(observed, expected, rel_tol=2e-5, abs_tol=2e-7)
    seen_assets = set()
    for asset, d in sorted(prices):
        versions = prices[asset, d]
        earlier = prices.get((asset, previous.get(d)))
        for revision, r in enumerate(versions):
            if r.get("tri_open") not in (None, ""):
                continue
            if revision or not r.get("price_source") or r["published_at"] > sessions[d][2]:
                raise ValueError("PIT total-return anchor required for missing source, late or revised bar: " + asset + "/" + d)
            if asset not in seen_assets:
                r["tri_open"] = r["open"]
            else:
                prior_known = [p for p in earlier or () if p["published_at"] <= r["published_at"]]
                if (len(prior_known) != 1 or prior_known[0].get("price_source") != r["price_source"]
                        or prior_known[0]["published_at"] > sessions[previous[d]][2]):
                    raise ValueError("explicit comparable TRI anchor required after gap, revision or source change: " + asset + "/" + d)
                prior = prior_known[0]
                r["tri_open"] = positive(prior["tri_close"] * r["split_ratio"] *
                                         (r["open"] + r["dividend_per_share"]) / prior["close"])
            r["tri_close"] = positive(r["tri_open"] * r["close"] / r["open"])
        seen_assets.add(asset)
        for r in versions:
            if not agrees(r["tri_close"] / r["tri_open"], r["close"] / r["open"]):
                raise ValueError("intraday TRI and raw as-traded prices disagree: " + asset + "/" + d)
        if earlier:
            r, prev = versions[0], earlier[0]
            overnight = r["split_ratio"] * (r["open"] + r["dividend_per_share"]) / prev["close"]
            if not agrees(r["tri_open"] / prev["tri_close"], overnight):
                raise ValueError("overnight total return, split or cash distribution mismatch: " + asset + "/" + d)
    return m, limit, sessions, members, prices

def _asof(prices, asset, d, knowledge):
    matches = prices.get((asset, d), ())
    for row in reversed(matches):
        if row["published_at"] <= knowledge:
            return row
    raise LookupError("missing point-in-time price: " + asset + "/" + d)


def _initial(prices, asset, d):
    rows = prices.get((asset, d))
    if not rows:
        raise LookupError("missing realized price: " + asset + "/" + d)
    return rows[0]


def _features(prices, a, b, days, i, clock):
    if i < 60:
        raise LookupError("insufficient 60-session history")
    input_releases = []
    def bar(asset, lag):
        row = _asof(prices, asset, days[i - lag], clock)
        input_releases.append(row["published_at"])
        return row
    own = [bar(a, lag) for lag in range(21)]
    current = own[0]
    if days[i-60] < current.get("tri_segment_start", ""):
        raise LookupError("incomplete continuous stock return history")
    history = [total_return(bar(a, n)["tri_close"], current["tri_close"]) for n in (1, 5, 20, 60)]
    peer_row = bar(b, 0)
    if days[i-20] < peer_row.get("tri_segment_start", ""):
        raise LookupError("incomplete continuous benchmark return history")
    peer = peer_row["tri_close"]
    peer_5 = total_return(bar(b, 5)["tri_close"], peer)
    peer_20 = total_return(bar(b, 20)["tri_close"], peer)
    daily_returns = [total_return(y["tri_close"], x["tri_close"]) for x, y in zip(own, own[1:])]
    turnover = [r["close"] * r["volume"] for r in own]
    previous_mean = statistics.mean(turnover[1:])
    if previous_mean == 0:
        raise LookupError("zero historical dollar-volume denominator")
    extra = (history[1] - peer_5, statistics.pstdev(daily_returns),
             turnover[0] / previous_mean - 1, total_return(own[1]["tri_close"], current["tri_open"]))
    return history + list(extra), history[2] - peer_20, max(input_releases)


def _membership(records, session, clock):
    # Resolve revisions before checking effective dates. Otherwise shortening the
    # interval can resurrect its earlier, superseded membership after the new end.
    versions = {}
    for r in records:
        if r["published_at"] > clock:
            continue
        key = r.get("membership_id") or r["valid_from"]
        old = versions.get(key)
        if old is not None and old["published_at"] == r["published_at"]:
            raise ValueError("conflicting PIT classifications at identical release instant")
        if old is None or old["published_at"] < r["published_at"]:
            versions[key] = r
    active = [r for r in versions.values() if r["valid_from"] <= session <= r["valid_to"]
              and (not r.get("valid_until_at") or clock < r["valid_until_at"])]
    if not active:
        return None
    active.sort(key=lambda r: (r["valid_from"], r["published_at"]))
    if len(active) > 1 and all(active[-1][k] == active[-2][k] for k in ("valid_from", "published_at")):
        raise ValueError("ambiguous effective classification")
    return active[-1]


def iter_t3(root, *, cutoff=HARD_STOP, block_size=32):
    """Cross-sections never split by a chunk; all lookbacks and forward labels retain context."""
    yield from _iter_loaded(_load(root, cutoff), block_size)


def _own_stock_outcome(prices, asset, day, clock, first, last, limit, row):
    """Project the stock-only label and next-open gap; keep them outside model features."""
    row.update(own_label_available_at=None, own_label_missing_reason=None, pre_entry_gap_own=None)
    try:
        entry = _initial(prices, asset, first)
        row["execution_price"] = entry["open"]
        prior = _asof(prices, asset, day, clock)
        if entry.get("tri_segment") == prior.get("tri_segment") and entry["published_at"][:10] < limit:
            row["pre_entry_gap_own"] = total_return(prior["tri_close"], entry["tri_open"])
    except LookupError:
        pass
    try:
        entry = _initial(prices, asset, first)
        exit = _initial(prices, asset, last)
        row["mark_price"] = exit["close"]
        if entry.get("tri_segment") != exit.get("tri_segment"):
            raise LookupError("stock gross-return series breaks inside label interval")
        maturity = max(entry["published_at"], exit["published_at"])
        if maturity[:10] >= limit:
            raise LookupError("stock label immature at cutoff")
        row["own_return"] = total_return(entry["tri_open"], exit["tri_close"])
        row["own_label_available_at"] = maturity
    except LookupError as exc:
        row["own_label_missing_reason"] = str(exc)
        return None
    return entry, exit


def _iter_loaded(loaded, block_size, *, member_items=None, independent_own=False):
    if block_size < 1:
        raise ValueError("block_size must be positive")
    m, limit, sessions, members, prices = loaded
    days = sorted(sessions)
    if m["first_decision"] not in sessions:
        raise ValueError("missing calendar for scheduled first decision")
    end = m.get("last_decision")
    if end and end < limit and (end not in sessions or len(days) < 6 or end > days[-6]):
        raise ValueError("calendar does not cover the frozen final decision and its five-session horizon")
    digest = _delivery_id(m)
    all_members = sorted(members.items())
    if member_items is None:
        member_items = lambda day: all_members
    for chunk in range(0, len(days) - 5, block_size):
        for i in range(chunk, min(chunk + block_size, len(days) - 5)):
            day = days[i]
            if day < m["first_decision"] or day > m.get("last_decision", days[-1]):
                continue
            first, last = days[i + 1], days[i + 5]
            clock = sessions[day][2]
            count = 0
            for a, records in member_items(day):
                record = _membership(records, day, clock)
                if record is None:
                    continue
                count += 1
                b = record["benchmark"]
                feature_error = None
                label_error = None
                row = dict(sample_id=f"T3|{a}|{clock}|{b}", asset=a, decision_at=clock,
                           available_at=sessions[first][0], end_at=sessions[last][1],
                           benchmark=b, target="T3", unit="return", features=[None]*len(FEATURES),
                           y=None, own_return=None, benchmark_return=None, baseline=None,
                           market="US", sector=record["sector"], trade_eligible=record["trade_eligible"],
                           rank=record["rank"], label_available_at=None, execution_price=None, mark_price=None, delivery_id=digest,
                           features_available_at=None, feature_version="t3-eod-v1.1")
                if independent_own:
                    own_endpoints = _own_stock_outcome(prices, a, day, clock, first, last, limit, row)
                    row["pre_entry_gap_industry"] = None
                    if b:
                        try:
                            prior = _asof(prices, b, day, clock)
                            entry = _initial(prices, b, first)
                            if entry.get("tri_segment") == prior.get("tri_segment") and entry["published_at"][:10] < limit:
                                row["pre_entry_gap_industry"] = total_return(prior["tri_close"], entry["tri_open"])
                        except LookupError:
                            pass
                if b is None:
                    row.update(missing_reason="missing_admissible_industry",
                               label_missing_reason="missing_admissible_industry")
                    yield row
                    continue
                try:
                    row["features"], row["baseline"], last_input = _features(prices, a, b, days, i, clock)
                    row["features_available_at"] = max(last_input, record["published_at"])
                except LookupError as exc:
                    feature_error = str(exc)
                try:
                    if independent_own:
                        if own_endpoints is None:
                            raise LookupError(row["own_label_missing_reason"])
                        asset_in, asset_out = own_endpoints
                    else:
                        asset_in = _initial(prices, a, first)
                        row["execution_price"] = asset_in["open"]
                        asset_out = _initial(prices, a, last)
                        row["mark_price"] = asset_out["close"]
                    peer_in, peer_out = _initial(prices, b, first), _initial(prices, b, last)
                    if (asset_in.get("tri_segment") != asset_out.get("tri_segment") or
                            peer_in.get("tri_segment") != peer_out.get("tri_segment")):
                        raise LookupError("noncomparable gross-return segments across the five-session label")
                    maturity = max(r["published_at"] for r in (asset_in, asset_out, peer_in, peer_out))
                    row["label_available_at"] = maturity
                    if maturity[:10] >= limit:
                        raise LookupError("label immature at cutoff")
                    row.update(t3_return(asset_in["tri_open"], asset_out["tri_close"],
                                         peer_in["tri_open"], peer_out["tri_close"]))
                except LookupError as exc:
                    label_error = str(exc)
                row["missing_reason"] = feature_error
                row["label_missing_reason"] = label_error
                yield row
            if not count and not m.get("allow_empty_dates"):
                raise ValueError("no PIT members in scheduled decision cross-section: " + day)


def build_t3(root, *, cutoff=HARD_STOP, block_size=32):
    rows = list(iter_t3(root, cutoff=cutoff, block_size=block_size))
    if not rows:
        raise ValueError("no mature scheduled decision dates")
    return rows


def market_tape(root, *, cutoff=HARD_STOP):
    """Executable raw observations only. Realized opening volume is a simulation input."""
    return _tape_loaded(_load(root, cutoff))


def _tape_loaded(loaded):
    _, _, sessions, _, prices = loaded
    events = []
    for (asset, day), vintages in prices.items():
        r = vintages[0]
        for k, at in zip(("open", "close"), sessions[day][:2]):
            opening = k == "open"
            events.append({"asset": asset, "at": at, "kind": k, "price": r[k],
                           "price_basis": r["price_basis"], "currency": r["currency"],
                           "known_at": r["published_at"],
                           "volume": r["open_volume"] if opening else None,
                           "settle_at": r["settle_at"],
                           "split_ratio": r["split_ratio"] if opening else 1.0,
                           "dividend_per_share": r["dividend_per_share"] if opening else 0.0,
                           "ex_at": (_stamp(r["ex_at"]) if opening and r.get("ex_at") else None),
                           "pay_at": (_stamp(r["pay_at"]) if opening and r.get("pay_at") else None),
                           "dividend_category": r.get("dividend_category") if opening else None,
                           "withholding_rate": (r.get("withholding_rate") if opening else None)})
    events.sort(key=lambda e: (e["at"], e["asset"], e["kind"]))
    return events


def prepare_t3(root, *, cutoff=HARD_STOP, block_size=32):
    loaded = _load(root, cutoff)
    rows = list(_iter_loaded(loaded, block_size))
    if not rows:
        raise ValueError("no mature scheduled decision dates")
    return rows, _tape_loaded(loaded)


def freeze_delivery(root, *, first_decision, last_decision, cutoff=HARD_STOP, version="t3-v1"):
    """Freeze publisher-separated partitions; filenames declare bounds before payload I/O."""
    root = Path(root).resolve()
    first_decision, last_decision, cutoff = map(_day, (first_decision, last_decision, cutoff))
    if not first_decision <= last_decision < cutoff <= HARD_STOP:
        raise ValueError("invalid decision or development boundary")
    parts = []
    from .layout import safe_child
    directory = safe_child(root, "training-input")
    seen_roles = set()
    for role in sorted(ROLES):
        base = safe_child(directory, role)
        for path in sorted(base.glob("*")):
            if path.suffix.lower() not in (".csv", ".parquet"):
                continue
            match = PARTITION_NAME.fullmatch(path.stem)
            if not match or not path.resolve().is_relative_to(root):
                raise ValueError("expected a physically bounded file under delivery root: " + path.name)
            first, last, knowledge = map(_day, match.groups())
            if first > last:
                raise ValueError("invalid partition dates")
            if first >= cutoff:
                continue
            if max(last, knowledge) >= cutoff:
                raise ValueError("split mixed-boundary partition before digesting: " + path.name)
            parts.append({"role": role, "path": path.relative_to(root).as_posix(), "first": first,
                          "last": last, "last_knowledge_date": knowledge})
            seen_roles.add(role)
    if REQUIRED - seen_roles:
        raise ValueError("missing training-input roles: " + ", ".join(sorted(REQUIRED - seen_roles)))
    for part in parts:
        named = root / part["path"]
        _check_location(named, part, cutoff)
        _check_location(named.resolve(), part, cutoff)
    for part in parts:
        with (root / part["path"]).open("rb") as handle:
            part["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    payload = {"schema": 1, "kind": "real", "version": version, "exclusive_cutoff": cutoff,
               "first_decision": first_decision, "last_decision": last_decision, "partitions": parts}
    destination = safe_child(root, MANIFEST)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8-sig")) != payload:
            raise ValueError("existing frozen delivery differs; use a new version directory")
        return destination
    with tempfile.NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as out:
        tmp = Path(out.name)
        json.dump(payload, out, indent=2)
    try:
        # Atomic, create-only publish; another publisher cannot overwrite an earlier freeze.
        if os.name == "nt":
            tmp.rename(destination)
        else:
            os.link(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def _main():
    import argparse
    parser = argparse.ArgumentParser(description="Freeze physically bounded T3 input partitions")
    sub = parser.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("freeze")
    cmd.add_argument("root")
    cmd.add_argument("--first-decision", required=True)
    cmd.add_argument("--last-decision", required=True)
    cmd.add_argument("--cutoff", default=HARD_STOP)
    cmd.add_argument("--version", required=True)
    args = parser.parse_args()
    from .layout import Layout
    source = Path(__file__).resolve().parents[1]
    config = json.loads((source / "config" / "project.json").read_bytes())
    selected = Layout.from_config(source, config).delivery_path(args.root)
    print(freeze_delivery(selected, first_decision=args.first_decision,
                          last_decision=args.last_decision, cutoff=args.cutoff, version=args.version))


if __name__ == "__main__":
    _main()
