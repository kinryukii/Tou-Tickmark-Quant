"""Decision-time position features for the T5 historical, five-session exit contract."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal
import hashlib
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import storage, t5_data, t5_replay
from .account import COST_SCENARIOS
from .t5_execution_anchors import price_anchors
from .layout import safe_child
from .t5_coverage import _version
from .t5_history_build import PLAN_IDS, RULES
from .t5_history_minutes import FIELDS
from .t5_reconstruct import GRID

MINUTE = timedelta(minutes=1)
HOLDING_FEATURES = ("unrealized_return", "holding_sessions", "remaining_review_slots", "participation_30m")
PRICE_RULE = ("Most recent positive-volume Finnhub USD intraday close within the frozen trailing 30-minute "
              "window, ending at stamp <= decision - 2 minutes. Historical unadjusted-source convention. "
              "Exclude ambiguous provider prices. Value / frozen pre-decision dollar volume is a proxy.")
FINNHUB_DIRS = {"美股分钟线/finnhub_archive", "T4/normalized-minutes/finnhub_archive"}


def _inputs(project, state, root):
    if safe_child(root) != safe_child(project.data, "T5"):
        raise ValueError("Extended T5 reader requires the registered T5 producer")
    manifest, parts, limit = t5_data._delivery(root, state.get("cutoff", t5_data.HARD_STOP),
                                              shared_root=project.data, historical_replay=True)
    if storage.digest(manifest) != state["delivery_id"]:
        raise ValueError("T5 extension delivery changed after registration")
    if manifest["historical_rules"].get("fixed_exit") != RULES["fixed_exit"]:
        raise ValueError("Position ages require the frozen five-session historical rule")
    ref = storage.read(safe_child(root, "coverage-reference.json"))
    rel = Path(ref["path"]).parts
    if len(rel) != 5 or rel[0] != "reconstruction" or rel[2:] != ("coverage", "verified", "counts.json"):
        raise ValueError("Unrecognized T5 feature coverage reference")
    _version(rel[1])
    receipt = safe_child(root, *rel)
    if storage.file_hash(receipt) != ref["sha256"] or ref["sha256"] != manifest["sources"]["minute_vintage"]:
        raise ValueError("T5 frozen minute source coverage changed")
    cov = storage.read(receipt)
    if (cov["target"] != "T5" or cov["calendar_id"] != manifest["sources"]["calendar"]
            or storage.digest(cov["minutes"]) != manifest["sources"]["minute"] or cov["cutoff"] != limit):
        raise ValueError("T5 extension sources or cutoff differ from frozen features")
    execution_plans = manifest["historical_rules"]["execution_sources"]
    if tuple(execution_plans) != PLAN_IDS:
        raise ValueError("Original opening-fill source list changed")
    plans = {}
    for version in dict.fromkeys([*cov["minutes"], *execution_plans]):
        folder = safe_child(root, "historical-minutes", _version(version))
        plan = storage.read(safe_child(folder, "plan.json"))
        if storage.digest(plan) != version or plan["exclusive_cutoff"] > limit:
            raise ValueError("T5 frozen minute plan changed")
        if version in execution_plans:
            if (plan["source"] != "syncster" or plan["raw_directory"] != "美股分钟线/syncster"
                    or "stamp+2min" not in plan["bar_label"]):
                raise ValueError("Unrecognized historical opening execution archive")
        elif plan["source"] == "finnhub_archive":
            if (plan["raw_directory"] not in FINNHUB_DIRS or "unadjusted" not in plan["price_basis"].lower()
                    or not plan["bar_label"].startswith("UTC minute start;")):
                raise ValueError("No admissible absolute USD price or knowledge clock for Finnhub")
        else:
            continue
        if plan["clock_evidence"]["path"] != "T3/minute-source-evidence.json":
            raise ValueError("Unexpected historical minute clock evidence")
        evidence = safe_child(project.data, "T3", "minute-source-evidence.json")
        if storage.file_hash(evidence) != plan["clock_evidence"]["sha256"]:
            raise ValueError("Frozen minute clock evidence changed")
        receipts = {}
        for year in sorted({item["year"] for item in plan["files"]}):
            if str(year) + "-01-01" >= plan["exclusive_cutoff"]:
                raise ValueError("Future minute source in historical plan")
            receipt_path = safe_child(folder, f"year={year}", "receipt.json")
            receipts[year] = (receipt_path, storage.file_hash(receipt_path))
        plans[version] = plan, receipts
    if not any(p["source"] == "finnhub_archive" for p, _ in plans.values()):
        raise ValueError("T5 freeze contains no historical unadjusted-price archive")
    return manifest, parts, plans


def _fallback_sources(project, manifest, root):
    sources = manifest["sources"]
    seed = storage.read(project.path("training", "development", "t5", "protocols", _version(sources["policy"]), "protocol.json"))
    if (storage.digest(seed) != sources["policy"] or seed["rules"] != RULES
            or any(manifest["historical_rules"].get(k) != v for k, v in RULES.items())
            or seed["producer_sha256"] != manifest["historical_rules"]["code"]
            or seed["accounting"] != t5_replay.simple_accounting()
            or sources["cost"] != t5_replay.SIMPLE_COST_VERSION or sources["tax"] != t5_replay.SIMPLE_TAX_VERSION
            or COST_SCENARIOS["normal"]["slippage_bps"] != "5"):
        raise ValueError("Holding marks require the confirmed, normal-cost T3 opening account")
    daily = storage.read(safe_child(root, "historical-daily", _version(sources["daily"]), "protocol.json"))
    if (storage.digest(daily) != sources["daily"]
            or not daily["policy"]["clock"].startswith("prior close available for next regular-session open")):
        raise ValueError("Prior-close version or its historical publication clock differs")
    return daily


def _metadata(manifest, plans):
    return {"version": storage.file_hash(__file__), "new_features": list(HOLDING_FEATURES), "price": PRICE_RULE,
            "schedule": RULES["fixed_exit"], "source_receipts": {
                v: {str(year): digest for year, (_, digest) in receipts.items()} for v, (_, receipts) in plans.items()},
            "fallbacks": ["Confirmed account entry-session opening reference, recovered from gross average cost, "
                          "the frozen buy fee and normal opening slippage.",
                          "Immediately preceding session's native as-traded close in current share units. Require "
                          "a continuous holding and a verifiable share conversion from consecutive account states."],
            "additions": {"sources": manifest["historical_rules"]["execution_sources"],
                          "protocol": "Only a previously confirmed increase of gross basis, with one unique "
                          "positive-volume opening print across frozen fill sources, and the incremental "
                          "buy agreeing with both share and cost changes under neutral share conversion.",
                          "cost_tolerance": "max(1e-8 USD, 1e-12 times the increase in gross basis)"},
            "account_source": manifest["sources"]["account"], "account_policy": manifest["sources"]["policy"],
            "buy_fee_bps": t5_replay.SIMPLE_FEE_BPS, "buy_slippage_bps": COST_SCENARIOS["normal"]["slippage_bps"],
            "native_daily": manifest["sources"]["daily"],
            "implementation": {name: storage.file_hash(Path(__file__).with_name(name + ".py")) for name in
                               ("account", "replay", "t5_replay", "t5_execution_anchors")}}


def holding_metadata(project, state, root):
    """Read only frozen manifests, receipt digests and source design for registration."""
    manifest, _, plans = _inputs(project, state, root)
    _fallback_sources(project, manifest, root)
    return _metadata(manifest, plans)


def _schedule(sessions):
    days = sorted(sessions)
    calendar = {}
    count = 0
    for index, day in enumerate(days):
        opened, closed = sessions[day]
        slots = (closed - opened - MINUTE) // GRID
        calendar[day] = index, count, opened + slots * GRID
        count += slots
    return days, calendar


def _position(schedule, sessions, decision, state):
    days, calendar = schedule
    due = t5_data.fixed_exit_clock(state)
    if due is None:
        return None, None, None, "fixed_exit_unavailable"
    day = decision.date().isoformat()
    end_day = due.date().isoformat()
    if end_day not in calendar:
        return None, None, None, "fixed_exit_outside_calendar"
    due_index, due_before, due_last = calendar[end_day]
    index, before, _ = calendar[day]
    if due != due_last or due > decision and due_index - index > 4:
        raise ValueError("Frozen exit schedule disagrees with its five-session contract")
    if due_index < 4:
        return None, None, None, "entry_outside_calendar"
    if decision > due:
        return None, None, None, "past_fixed_exit"
    age = index - (due_index - 4) + 1
    identity = storage.digest([state["source"], state["account_id"], state["asset"], days[due_index - 4], due.isoformat()])
    slots_left = due_before + (due - sessions[end_day][0]) // GRID - (before + (decision - sessions[day][0]) // GRID)
    return age, slots_left, identity, ""


def _file_marks(path, item, plan, digest, requested, marks):
    """Prove physical time bounds before hashing or selecting only requested bars."""
    size = path.stat()
    if (size.st_size, size.st_mtime_ns) != (item["size"], item["mtime_ns"]):
        raise ValueError("Frozen historical minute partition size or modification time changed")
    year = item["year"]
    limit = plan["exclusive_cutoff"]
    if "first" in item and not item["first"] <= item["last"] <= item["last_knowledge_date"] < limit:
        raise ValueError("Minute partition crosses the knowledge boundary")
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        field = parquet.schema_arrow.field("ts")
        if field.type.tz != "UTC":
            raise ValueError("Minute partition has no explicit UTC clock")
        selected = []
        col = parquet.schema.names.index("ts")
        for i in range(parquet.num_row_groups):
            stat = parquet.metadata.row_group(i).column(col).statistics
            if not stat or not stat.has_min_max or stat.null_count != 0:
                raise ValueError("Missing physical historical minute bounds")
            first, last = stat.min, stat.max
            if (first.year != year or last.year != year or last.date().isoformat() >= limit
                    or ("first" in item and (first.date().isoformat() < item["first"] or
                                              last.date().isoformat() > item["last"]))):
                raise ValueError("Mixed or out-of-bound historical minute group")
            left = bisect_left(requested, int(first.timestamp()) // 60)
            right = bisect_right(requested, int(last.timestamp()) // 60)
            if right > left:
                selected.append((i, requested[left:right]))
        if not selected:
            return
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Frozen historical minute bytes changed")
        for i, wanted in selected:
            wanted_times = pa.array(np.asarray(wanted) * 60_000_000, type=pa.timestamp("us", tz="UTC")).cast(field.type)
            fragment = ds.ParquetFileFormat().make_fragment(stream, row_groups=[i])
            filtered = fragment.to_batches(columns=list(FIELDS), filter=ds.field("ts").isin(wanted_times),
                                           batch_size=8192, use_threads=False)
            for batch in filtered:
                for row in batch.to_pylist():
                    ts = row["ts"]
                    if (str(row["session"])[:10] != ts.date().isoformat() or row["cusip"] != item["asset"]
                            or row["quarter"] != item["quarter"] or not row["source"]
                            or ts.second or ts.microsecond or (ts + 2 * MINUTE).date().isoformat() >= limit):
                        raise ValueError("Invalid requested historical minute identity, knowledge or clock")
                    key = int(ts.timestamp()) // 60
                    values = tuple(row[k] for k in ("open", "high", "low", "close", "volume"))
                    valid = all(v is not None and np.isfinite(v) for v in values)
                    if valid:
                        op, high, low, close, volume = values
                        valid = 0 < low <= min(op, close) <= max(op, close) <= high and volume > 0 and int(volume) == volume
                    # Any disagreement on the same source minute leaves that clock unusable.
                    value = tuple(float(v) for v in values) if valid else None
                    if marks.setdefault(key, value) != value:
                        marks[key] = None


def _price_map(project, plans, year, requests, *, opening=False):
    output = {}
    for version, (plan, receipts) in plans.items():
        if year not in receipts or (plan["source"] == "syncster") != opening:
            continue
        path, expected = receipts[year]
        if storage.file_hash(path) != expected:
            raise ValueError("Frozen minute year receipt changed")
        receipt = storage.read(path)
        if receipt["plan"] != version or receipt["year"] != year:
            raise ValueError("Minute year receipt has mismatched identity")
        source_digests = {(item["asset"], item["quarter"]): _version(item["sha256"]) for item in receipt["sources"]}
        by_asset = defaultdict(list)
        for item in plan["files"]:
            if item["year"] == year and item["asset"] in requests:
                by_asset[item["asset"]].append(item)
        for asset, files in by_asset.items():
            clocks = requests[asset]
            # Every consulted bar lies inside the same frozen [review-31min, review-1min) window.
            sought = sorted(clocks) if opening else sorted({t - s for t in clocks for s in range(2, 32)})
            bars = {}
            for item in files:
                name = safe_child(project.data, plan["raw_directory"], f"year={year}", item["quarter"], asset + ".parquet")
                digest = source_digests[asset, item["quarter"]]
                if item.get("sha256", digest) != digest:
                    raise ValueError("Minute year receipt differs from normalized source identity")
                if opening:
                    single_file = {}
                    _file_marks(name, item, plan, digest, sought, single_file)
                    for t, bar in single_file.items():
                        if bar is not None:
                            output.setdefault((asset, t), set()).add(bar[0])
                else:
                    _file_marks(name, item, plan, digest, sought, bars)
            if opening:
                continue
            for t in clocks:
                for s in range(2, 32):
                    bar = bars.get(t - s)
                    if bar is None:
                        continue
                    key = asset, t
                    prior = output.get(key)
                    if prior is None or t - s > prior[0]:
                        output[key] = t - s, bar[3], version
                    elif t - s == prior[0] and bar[3] != prior[1]:
                        output[key] = t - s, None, None
                    break
    return output


def _gross_buy_factor():
    fee = Decimal(t5_replay.SIMPLE_FEE_BPS) / 10000
    slip = Decimal(COST_SCENARIOS["normal"]["slippage_bps"]) / 10000
    return (1 + fee) * (1 + slip)


def _confirmed_addition(candidates, changes):
    if not candidates or len(candidates) != 1:
        return None, "add_on_opening_print_missing_or_ambiguous"
    price, = candidates
    delta_qty, delta_basis = changes
    expected = delta_qty * Decimal(str(price)) * _gross_buy_factor()
    tolerance = max(Decimal("1e-8"), delta_basis * Decimal("1e-12"))
    if delta_qty <= 0 or abs(expected - delta_basis) > tolerance:
        return None, "add_on_opening_price_or_share_conversion_not_corroborated"
    return price, ""


def _fallback_proof(holding, age, previous, open_at):
    """One net order per security at each open. Splits change shares but preserve gross basis."""
    qty, basis = (Decimal(holding[k]) for k in ("quantity", "cost_basis_usd"))
    known = t5_data._review_timestamp(holding["known_at"])
    if known < open_at + 2 * MINUTE or qty <= 0 or basis <= 0:
        return None, "opening_state_not_confirmed"
    if age == 1:
        reference = (basis / qty) / _gross_buy_factor()
        return ("confirmed_entry_open", float(reference), open_at, known), ""
    if previous is None:
        return None, "previous_session_holding_checkpoint_missing"
    old_qty, old_basis = previous
    if old_qty <= 0 or old_basis <= 0:
        return None, "previous_session_holding_checkpoint_missing"
    if basis > old_basis:
        return ("confirmed_add_on_open", (qty - old_qty, basis - old_basis), open_at, known), ""
    if basis == old_basis:
        split = qty / old_qty
    else:
        # Only a sale can reduce gross basis. It leaves post-split average cost unchanged.
        split = (old_basis / old_qty) / (basis / qty)
    return ("previous_session_close", float(split), None, known), ""


def _prior_marks(data, daily, limit, requested):
    requested_days = {day for days in requested.values() for day in days}
    parts = [p for p in daily["parts"] if p["kind"] == "native" and p["last"] < limit
             and any(p["first"] <= day <= p["last"] for day in requested_days)]
    result = {}
    for (_, _, asset), days in price_anchors(data, parts, limit, requested=requested).items():
        for day, (_, close) in days.items():
            key = asset, day
            if not np.isfinite(close) or close <= 0 or result.setdefault(key, close) != close:
                result[key] = None
    return result


def iter_extended(project, state, root):
    """Yield every ordinary projected review in source order, with an optional 15-column design."""
    manifest, parts, plans = _inputs(project, state, root)
    daily = _fallback_sources(project, manifest, root)
    if state.get("holding_metadata") is not None and state["holding_metadata"] != _metadata(manifest, plans):
        raise ValueError("Holding projection differs from its registration")
    sessions, successor = t5_data._calendar(parts["t5_calendar"], manifest["sources"]["calendar"])
    previous_day = {b: a for a, b in successor.items()}
    schedule = _schedule(sessions)
    records = t5_data._records(parts["t5_reviews"])
    snapshots = {}
    for year, batch in groupby(records, key=lambda pair: int(pair[0]["session"][:4])):
        pending, requests, prior_requests, open_requests = [], defaultdict(set), defaultdict(set), defaultdict(set)
        for raw, part in batch:
            row = t5_data._project(raw, part, manifest, sessions, successor, state["delivery_id"])
            holding = raw["state"]
            decision = t5_data._review_timestamp(row["decision_at"])
            day = raw["session"]
            prev = previous_day.get(day)
            age, left, identity, reason = _position(schedule, sessions, decision, holding)
            if identity is not None:
                book = tuple(Decimal(holding[k]) for k in ("quantity", "cost_basis_usd"))
                if snapshots.setdefault((identity, day), book) != book:
                    raise ValueError("Frozen opening-only seed account traded intraday")
            row.update(fixed_exit_at=holding.get("fixed_exit_at"), holding_id=identity,
                       price_source=None, price_at=None, price_known_at=None, extended_features=None)
            x = row["features"]
            if x is None:
                reason = "base_features_missing"
            elif not reason and (x[8] <= 0 or x[3] <= 0):
                reason = "nonpositive_cost_basis_or_dollar_volume"
            minute = int(decision.timestamp()) // 60
            fallback, fallback_gap = None, ""
            if not reason:
                requests[row["asset"]].add(minute)
                fallback, fallback_gap = _fallback_proof(holding, age, snapshots.get((identity, prev)), sessions[day][0])
                if fallback and fallback[0] == "previous_session_close":
                    prior_requests[row["asset"]].add(prev)
                elif fallback and fallback[0] == "confirmed_add_on_open":
                    open_requests[row["asset"]].add(int(fallback[2].timestamp()) // 60)
            pending.append((row, minute, age, left, reason, decision, prev, fallback, fallback_gap))
        prices = _price_map(project, plans, year, requests) if requests else {}
        opening = _price_map(project, plans, year, open_requests, opening=True) if open_requests else {}
        closes = _prior_marks(project.data, daily, manifest["exclusive_cutoff"], prior_requests) if prior_requests else {}
        for row, minute, age, left, reason, decision, prev, fallback, fallback_gap in pending:
            if not reason:
                quote = prices.get((row["asset"], minute))
                price = None
                if quote is not None and quote[1] is not None:
                    stamp, price, source = quote
                    at = decision - (minute - stamp) * MINUTE
                    known = at + 2 * MINUTE
                elif fallback is None:
                    reason = fallback_gap
                else:
                    method, value, at, known = fallback
                    if method == "confirmed_entry_open":
                        price, source = value, method + ":" + manifest["sources"]["account"]
                    elif method == "confirmed_add_on_open":
                        candidates = opening.get((row["asset"], int(at.timestamp()) // 60))
                        price, reason = _confirmed_addition(candidates, value)
                        source = method + ":" + manifest["sources"]["account"]
                    else:
                        close = closes.get((row["asset"], prev))
                        if close is None:
                            reason = "previous_session_native_as_traded_close_missing"
                        else:
                            price, at = close / value, sessions[prev][1]
                            source = method + ":" + manifest["sources"]["daily"]
                if price is not None:
                    if not (at <= known <= decision and np.isfinite(price) and price > 0):
                        raise ValueError("Historical mark, converted units or release time is invalid")
                    x = row["features"]
                    value = x[7] * price
                    row["extended_features"] = [*x, value / x[8] - 1.0, age, left, value / x[3]]
                    row.update(price_at=at.isoformat(), price_known_at=known.isoformat(), price_source=source)
            row["extension_missing_reason"] = reason
            yield row
