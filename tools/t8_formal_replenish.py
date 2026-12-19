"""Continue registered formal price supply, newest window first, without evaluating prices."""

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import os
from urllib.error import HTTPError, URLError

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import pipeline, storage
from tickmark.layout import safe_child
from tools import t8_formal_price_intake as intake
from tools import t8_tiingo_quota as quota


PLANS = ("285e9f7eb10887e9ed393570695d393de2fe1eaedc4ab2d9fb56f5163c0d8f97",
         "cba92d96be2aedc8dbc880d3afe14604ff5fbb27b970ee8c3015e65bf8c89bb4")
PERIODS = ("2026", "warmup-pre2026")
SCHEMA = quota.FORMAL_DAILY_SCHEMA
HOUR = quota.HOUR
THROTTLED = quota.THROTTLED
TRANSIENT = THROTTLED | {"URLError", "TimeoutError", "OSError"}
STOP = TRANSIENT | {"http_401", "http_402", "http_403", "response_scope_invalid"}


def _group_key(group):
    return intake.asset_key(group), group["ticker"], group["start"], group["end"]


def _window_keys(group):
    asset, ticker, _, _ = _group_key(group)
    return {(asset, ticker, day) for day in group["sessions"]}


def _catalog(supply):
    groups, hashes = {}, {}
    for identity in PLANS:
        folder = safe_child(supply, identity)
        receipt = storage.read(safe_child(folder, "receipt.json"))
        if receipt["identity"] != identity or storage.digest(receipt["specification"]) != identity:
            raise ValueError("Frozen price request plan receipt does not match its identity")
        for period in PERIODS:
            expected = receipt["coverage"][period]["request_sha256"]
            requests = safe_child(folder, period, "requests.jsonl")
            hashes[identity, period] = expected
            for index, group in enumerate(intake.declared_requests(requests, expected, period)):
                groups[period, identity, index] = group
    return groups, hashes


_raw_root = quota.formal_daily_root


def _receipt_groups(supply, item, receipt, period, groups, hashes):
    protocol = receipt["protocol"]
    identity = item.name
    if protocol.get("schema") == SCHEMA:
        addresses = [(period, plan, offset) for plan, offset in protocol["groups"]]
        path = safe_child(supply, SCHEMA, "registrations", identity, "request.json")
        sources = [[plan, hashes[plan, period]] for plan in PLANS]
        if protocol["plan_hashes"] != sources:
            raise ValueError("Replenishment receipt references another set of frozen plans")
    elif protocol.get("plan") in PLANS:
        plan, start = protocol["plan"], protocol["offset"]
        addresses = [(period, plan, offset) for offset in range(start, start + protocol["request_count"])]
        path = safe_child(supply, plan, period, "intake-registrations", identity, "request.json")
        if protocol["request_sha256"] != hashes[plan, period]:
            raise ValueError("Prior supply receipt references a different frozen request hash")
    else:
        return None
    if (protocol["partition"] != period or identity != storage.digest(protocol) or storage.read(path) != protocol
            or len(set(addresses)) != len(addresses) or any(key not in groups for key in addresses)
            or len(receipt["responses"]) > len(addresses)):
        raise ValueError("Supply receipt is not aligned with registered request addresses")
    allowed = {"prices.parquet", "action-review.jsonl"} if protocol.get("schema") == SCHEMA else {"prices.parquet"}
    if not set(receipt["hashes"]) <= allowed:
        raise ValueError("Unexpected supply receipt payload")
    intake._verify(receipt, protocol, item)
    return addresses


def _coverage(data_root, supply, groups, hashes, now):
    covered, attempted = set(), {}
    recent_attempts, last_rate = 0, None
    for period in PERIODS:
        market = _raw_root(data_root, period)
        if not market.is_dir():
            continue
        for entry in sorted(market.iterdir()):
            if not intake.HEX.fullmatch(entry.name) or not entry.is_dir():
                continue
            item = safe_child(market, entry.name)
            receipt_path = safe_child(item, "receipt.json")
            if not receipt_path.is_file():
                continue
            receipt = storage.read(receipt_path)
            addresses = _receipt_groups(supply, item, receipt, period, groups, hashes)
            if addresses is None:
                continue
            stamp = datetime.fromisoformat(receipt.get("completed_at_utc", receipt["retrieved_at_utc"]))
            if stamp > now:
                stamp = now
            if now - stamp < HOUR:
                recent_attempts += len(receipt["responses"])
            eligible = set()
            for address, response in zip(addresses, receipt["responses"]):
                group = groups[address]
                if any(response[k] != group[k] for k in ("ticker", "cusip", "start", "end")):
                    raise ValueError("Provider response receipt does not match its scheduled group")
                status = response["status"]
                if address not in attempted or stamp >= attempted[address][0]:
                    attempted[address] = stamp, status
                if status in THROTTLED and (last_rate is None or stamp > last_rate):
                    last_rate = stamp
                if status == "received":
                    eligible.update(_window_keys(group))
            if "prices.parquet" in receipt["hashes"]:
                prices = pq.ParquetFile(safe_child(item, "prices.parquet"))
                columns = ["date", "cusip", "ticker"]
                for batch in prices.iter_batches(columns=columns):
                    for row in batch.to_pylist():
                        key = row["cusip"] or row["ticker"], row["ticker"], row["date"]
                        if key not in eligible:
                            raise ValueError("Supplied price identity is outside its receipt window")
                        covered.add(key)
    return covered, attempted, recent_attempts, last_rate


def _queue(groups, covered, attempted, now):
    pending, counts = [], {period: Counter() for period in PERIODS}
    latest_missing = {}
    for address, group in groups.items():
        summary = counts[address[0]]
        missing = _window_keys(group) - covered
        if not missing:
            summary["complete_windows"] += 1
            continue
        summary["missing_security_sessions"] += len(missing)
        prior = attempted.get(address)
        if prior is not None:
            stamp, status = prior
            if status not in TRANSIENT and not status.startswith("http_5"):
                summary["parked_windows"] += 1
                continue
            if now - stamp < HOUR:
                summary["cooldown_windows"] += 1
                continue
        pending.append(address)
        latest_missing[address] = max(day for _, _, day in missing)
        summary["pending_windows"] += 1
    pending.sort(key=lambda address: (PERIODS.index(address[0]), -int(latest_missing[address].replace("-", "")),
                                     groups[address]["ticker"], address[1:]))
    return pending, counts


def _session_lock(supply):
    return quota.session_lock(supply.parent.parent)


def _action_keys(rows):
    """Yield supplier event identities that still need independent account evidence."""
    fields = (
        ("divCash", 0, "cash_distribution",
         ("ex_date", "payment_date_and_clock", "tax_character", "currency_and_per_share_basis")),
        ("splitFactor", 1, "split_or_distribution",
         ("effective_open", "verified_new_to_old_ratio", "CUSIP_continuity")),
    )
    for row in sorted(rows, key=lambda r: (r["date"], r["asset"])):
        for field, neutral, action_kind, needed in fields:
            if row[field] != neutral:
                yield dict(date=row["date"], asset=row["asset"], ticker=row["ticker"],
                           action_kind=action_kind, evidence_fields_to_bind=needed)


def _fetch_and_publish(data_root, supply, selected, groups, hashes, covered, now):
    token = os.environ.get("TIINGO_API_TOKEN")
    if not token:
        return {"status": "credential_unavailable", "attempted_requests": 0}
    period = selected[0][0]
    protocol = {"schema": SCHEMA, "partition": period, "groups": [(p, i) for _, p, i in selected],
                "plan_hashes": [(p, hashes[p, period]) for p in PLANS], "provider": intake.ARCHIVE,
                "attempt_started_utc": now.isoformat(), "supply_only": True, "evaluation_authorized": False}
    identity = storage.digest(protocol)
    registration = safe_child(supply, SCHEMA, "registrations", identity)
    storage.publish(registration, lambda stage: storage.write(stage / "request.json", protocol))
    client = intake.build_opener(intake.NoRedirect)
    responses, rows = [], []
    for address in selected:
        group = groups[address]
        try:
            incoming, status = intake.fetch(client, token, group)
        except HTTPError as exc:
            incoming, status = (), f"http_{exc.code}"
        except (URLError, OSError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            incoming, status = (), type(exc).__name__
        for row in incoming:
            asset = intake.asset_key(group)
            key = asset, row["ticker"], row["date"]
            if key in covered:
                continue
            rows.append({**row, "asset": asset, "sec_series_id": row.get("sec_series_id")})
        responses.append({**{k: group[k] for k in ("ticker", "cusip", "start", "end")},
                          "status": status, "received": len(incoming)})
        if status in STOP or status.startswith("http_5"):
            break

    destination = safe_child(_raw_root(data_root, period), identity)
    review = list(_action_keys(rows))
    counts = {"attempted_requests": len(responses), "new_security_sessions": len(rows),
              "action_review_required": len(review)}
    last_status = responses[-1]["status"] if responses else None

    def save(stage):
        payloads = {}
        if rows:
            prices = stage / "prices.parquet"
            pq.write_table(pa.Table.from_pylist(rows), prices, compression="zstd")
            payloads[prices.name] = storage.file_hash(prices)
        if review:
            actions = stage / "action-review.jsonl"
            storage.write_lines(actions, review)
            payloads[actions.name] = storage.file_hash(actions)
        storage.write(stage / "receipt.json", {"protocol": protocol, "retrieved_at_utc": now.isoformat(),
                      "completed_at_utc": datetime.now(timezone.utc).isoformat(), "hashes": payloads,
                      "counts": counts, "responses": responses, "formal_admission": False,
                      "settlement_and_distribution_pay_dates_bound": False})

    storage.publish(destination, save)
    receipt = storage.read(destination / "receipt.json")
    intake._verify(receipt, storage.read(registration / "request.json"), destination)
    return {"status": "rate_limit" if last_status in THROTTLED else "supply_attempt_complete",
            "partition": period, "last_status": last_status, "receipt": str(destination / "receipt.json"), **counts}


def replenish(project, count, *, dry_run=False):
    if not 1 <= count <= quota.MAX_REQUESTS:
        raise ValueError("The shared hourly request budget must be between 1 and 35")
    root = project.data
    supply = safe_child(root, "T8", "formal-supply")
    lock = nullcontext(True) if dry_run else _session_lock(supply)
    with lock as acquired:
        if not acquired:
            return {"status": "existing_worker_active", "attempted_requests": 0}
        now = datetime.now(timezone.utc)
        groups, hashes = _catalog(supply)
        covered, attempted, _, _ = _coverage(root, supply, groups, hashes, now)
        recent, throttled = quota.snapshot(root, now)
        pending, counts = _queue(groups, covered, attempted, now)
        report = {"coverage_before_attempt": counts, "formal_admission": False, "dry_run": dry_run}
        if throttled:
            return {**report, "status": "rate_cooldown", "attempted_requests": 0}
        if recent >= count:
            return {**report, "status": "hourly_budget_used", "attempted_requests": 0}
        if not pending:
            return {**report, "status": "no_eligible_frozen_requests", "attempted_requests": 0}
        period = pending[0][0]
        if period != "2026" and counts["2026"]["cooldown_windows"]:
            return {**report, "status": "wait_for_2026_retry", "attempted_requests": 0}
        selected = [address for address in pending if address[0] == period][:count - recent]
        if dry_run:
            first = groups[selected[0]]
            return {**report, "status": "dry_run", "partition": period, "eligible_request_count": len(selected),
                    "first_window": {k: first[k] for k in ("ticker", "cusip", "start", "end")}, "attempted_requests": 0}
        return {**report, **_fetch_and_publish(root, supply, selected, groups, hashes, covered, now)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", required=True, type=int, help="combined stock/ETF hourly request budget")
    parser.add_argument("--dry-run", action="store_true", help="validate registered request metadata without writes or network")
    args = parser.parse_args()
    print(storage.encode(replenish(pipeline.LAYOUT, args.count, dry_run=args.dry_run)).decode())


if __name__ == "__main__":
    main()
