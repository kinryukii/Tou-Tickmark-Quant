"""Acquire T8 development quotes only for dates in immutable source plans."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import date, datetime, timedelta, timezone
import os
from urllib.error import HTTPError, URLError

from tickmark import pipeline, storage
from tickmark.layout import safe_child
from tools import t8_formal_price_intake as intake
from tools import t8_tiingo_quota as quota
from tools.t8_formal_replenish import HOUR, STOP, THROTTLED, TRANSIENT, _action_keys


SCHEMA = "t8-development-daily-intake-v1"
WINDOW_SCHEMA = "t8-development-daily-window-intake-v1"
PLAN_SCHEMA = "t8-development-daily-source-planning-v1"
ARCHIVE = "T8-development-as-traded-v1"


def _plan_dir(root, plan):
    if not intake.HEX.fullmatch(plan):
        raise ValueError("Supply plan must use its full SHA-256 identity")
    return safe_child(root, "T8", "development", "price-supply", plan)


def _plan(root, identity, receipt_hash):
    folder = _plan_dir(root, identity)
    receipt_path = safe_child(folder, "receipt.json")
    if not intake.HEX.fullmatch(receipt_hash) or storage.file_hash(receipt_path) != receipt_hash:
        raise ValueError("The development planning receipt does not match the pinned hash")
    receipt = storage.read(receipt_path)
    meta = receipt["metadata"]
    session = meta["session"]
    if (receipt["identity"] != identity or storage.digest(meta) != identity or meta["schema"] != PLAN_SCHEMA
            or meta["scope"] != "development_source_candidates_only" or meta["matched_account_positions"]
            or meta["formal_admission"] or meta["m4_execution_admission"]
            or not date(2024, 1, 1) <= date.fromisoformat(session) < date(2026, 1, 1)
            or meta["calendar"]["clock"]["session"] != session or meta["observation_cutoff_exclusive"] != "2026-01-01"):
        raise ValueError("Receipt is not an eligible single-session development supply plan")

    def candidates(filename, logical_field):
        path = safe_child(folder, filename)
        rows = storage.read_lines(path)
        if (storage.file_hash(path) != receipt["payload_sha256"][filename]
                or storage.digest(rows) != meta[logical_field] or any(row["session"] != session for row in rows)):
            raise ValueError("Candidate rows differ from the frozen planning receipt")
        return rows

    stocks = candidates("stock-source-candidates.jsonl", "stocks_keys_sha256")
    etfs = candidates("etf-source-candidates.jsonl", "etf_keys_sha256")
    unresolved = candidates("identity-unresolved.jsonl", "unresolved_keys_sha256")
    counts = meta["counts"]
    if (len(stocks), len(etfs), len(unresolved)) != (
            counts["stocks_source_candidates"], counts["etf_candidates"], counts["stocks_identity_unresolved"]):
        raise ValueError("Candidate counts do not reconcile with the planning receipt")
    groups, local, symbols, assets = {}, 0, set(), set()
    for row in stocks + etfs:
        key = intake.asset_key(row)
        ticker, cusip = row["ticker"], row["cusip"]
        if (not intake.TICKER.fullmatch(ticker) or ticker in symbols or key in assets or row["m4_quote_admitted"]
                or (cusip is not None and (row["traded_cusip"] != cusip or not row["source_registration_candidate"]))):
            raise ValueError("Candidate trading identity is ambiguous or outside the permitted scope")
        symbols.add(ticker)
        assets.add(key)
        if row.get("native_row_basis") == "as_traded" or row.get("t4_quote_metadata") or row.get("as_traded_archive_verified"):
            local += 1
            continue
        group = {"ticker": ticker, "cusip": cusip, "start": session, "end": session, "sessions": [session],
                 "fields": list(intake.FIELDS)}
        if cusip is None:
            group.update(asset=key, sec_series_id=row["sec_series_id"])
        groups[key] = group
    return session, groups, local, len(unresolved)


def _raw_dir(root, session):
    return safe_child(root, "美股日线", session[:4], ARCHIVE)


def _attempt_key(row):
    return row["cusip"] or row["ticker"], row["ticker"], row["start"], row["end"]


def _verify_attempt(root, folder, receipt):
    protocol = receipt["protocol"]
    plan = _plan_dir(root, protocol["plan"])
    registered = safe_child(plan, "intake-registrations", folder.name, "request.json")
    if (storage.digest(protocol) != folder.name or len(receipt["responses"]) > len(protocol["groups"])
            or not set(receipt["hashes"]) <= {"prices.parquet", "action-review.jsonl"}
            or not protocol["supply_only"] or protocol["evaluation_authorized"] or receipt["formal_admission"]
            or receipt["counts"]["attempted_requests"] != len(receipt["responses"])):
        raise ValueError("Invalid prior development supply receipt")
    intake._verify(receipt, storage.read(registered), folder)
    if protocol["schema"] == WINDOW_SCHEMA:
        approved = {entry["session"] for entry in protocol["plans"]}
        if (min(approved) != protocol["session"] or len(approved) != len(protocol["plans"])
                or any(day[:4] != protocol["session"][:4] for day in approved)):
            raise ValueError("Historical batch crosses its pinned plan dates")
    elif protocol["schema"] == SCHEMA:
        approved = {protocol["session"]}
    else:
        raise ValueError("Unexpected development intake schema")

    for group, response in zip(protocol["groups"], receipt["responses"]):
        dates = group["sessions"]
        returned = _returned_sessions(response, dates)
        if (_attempt_key(group) != _attempt_key(response) or not dates
                or dates != sorted(set(dates)) or not set(dates) <= approved
                or group["start"] != dates[0] or group["end"] != dates[-1]
                or len(returned) != response["received"] or not returned <= set(dates)
                or bool(returned) != (response["status"] == "received")):
            raise ValueError("Development intake response is not bound to its exact request")
    received = sum(row["received"] for row in receipt["responses"])
    if (received != receipt["counts"]["new_security_sessions"]
            or bool(received) != ("prices.parquet" in receipt["hashes"])):
        raise ValueError("Development intake response counts do not match its source archive")


def _returned_sessions(response, requested):
    if "received_sessions" in response:
        return set(response["received_sessions"])
    return {requested[0]} if len(requested) == 1 and response["status"] == "received" else set()


def _prior_attempts(root, session, *, sessions=None):
    days = set(sessions) if sessions is not None else {session}
    latest = {}
    base = _raw_dir(root, session)
    for receipt_path in sorted(base.glob("*/receipt.json")):
        path = safe_child(base, receipt_path.parent.name, "receipt.json")
        receipt = storage.read(path)
        protocol = receipt["protocol"]
        if protocol["schema"] == WINDOW_SCHEMA:
            if not any(entry["session"] in days for entry in protocol["plans"]):
                continue
        elif protocol["schema"] != SCHEMA or protocol["session"] not in days:
            continue
        _verify_attempt(root, path.parent, receipt)
        completed = datetime.fromisoformat(receipt["completed_at_utc"])
        if completed.utcoffset() is None:
            raise ValueError("Development attempt timestamp has no UTC offset")
        for group, response in zip(protocol["groups"], receipt["responses"]):
            returned = _returned_sessions(response, group["sessions"])
            for day in days.intersection(group["sessions"]):
                key = (response["cusip"] or response["ticker"], response["ticker"], day, day)
                status = response["status"]
                if status == "received" and day not in returned:
                    status = "empty"
                previous = latest.get(key)
                if previous is None or (previous[1] != "received" and (
                        status == "received" or completed > previous[0])):
                    latest[key] = completed, status
    return latest


def _pending(groups, prior, now):
    pending, counts = [], Counter()
    for group in sorted(groups.values(), key=lambda row: (row["cusip"] is None, row["ticker"])):
        stamp, status = prior.get(_attempt_key(group), (None, None))
        if status is None:
            pending.append(group)
        elif status == "received":
            counts["already_received"] += 1
        elif status not in TRANSIENT and not status.startswith("http_5"):
            counts["parked_previous_response"] += 1
        elif now - stamp < HOUR:
            counts["retry_cooldown"] += 1
        else:
            pending.append(group)
    return pending, counts


def _weekday_neighbors(previous, following):
    """Allow weekends, but never request an unpinned weekday in a provider range."""
    day = date.fromisoformat(previous) + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day.isoformat() == following


def _merge_pending(pending):
    per_asset = defaultdict(list)
    for group in pending:
        per_asset[(intake.asset_key(group), group["ticker"], group.get("sec_series_id"))].append(group)
    windows = []
    for matching in per_asset.values():
        window = None
        for group in sorted(matching, key=lambda row: row["start"]):
            if window is None or not _weekday_neighbors(window["end"], group["start"]):
                window = {**group, "sessions": list(group["sessions"])}
                windows.append(window)
            else:
                window["sessions"].append(group["start"])
                window["end"] = group["end"]
    return sorted(windows, key=lambda row: (-len(row["sessions"]), row["start"],
                                             row["cusip"] is None, row["ticker"]))


def _bounded_pending(pending, calendar):
    """Coalesce exact missing sessions, using a separate bounded response calendar."""
    if (list(calendar) != sorted(set(calendar))
            or len({date.fromisoformat(day).year for day in calendar}) != 1):
        raise ValueError("Use one ordered pre-2026 exchange calendar")
    by_asset = defaultdict(list)
    for row in pending:
        by_asset[(intake.asset_key(row), row["ticker"], row.get("sec_series_id"))].append(row)
    requests = []
    for rows in by_asset.values():
        rows.sort(key=lambda row: row["start"])
        first = rows[0]
        dates = sorted({day for row in rows for day in row["sessions"]})
        response_dates = [day for day in calendar if dates[0] <= day <= dates[-1]]
        if not set(dates) <= set(response_dates) or dates[-1] >= "2026-01-01":
            raise ValueError("Missing supply date outside the approved response calendar")
        requests.append(dict(first, start=dates[0], end=dates[-1],
                             sessions=dates, bounded_response_sessions=response_dates))
    return sorted(requests, key=lambda row: (-len(row["sessions"]), row["start"], row["ticker"]))


def _fetch_window(client, token, group):
    wanted = group["sessions"]
    response_dates = group.get("bounded_response_sessions", wanted)
    rows, status = intake.fetch(client, token, dict(group, sessions=response_dates))
    if status != "received":
        return rows, status
    requested = set(wanted)
    retained = [row for row in rows if row["date"] in requested]
    return retained, "received" if retained else "empty"


def _fetch_and_publish(root, plans, groups, token, now):
    first = plans[0]
    plan, session = first["identity"], first["session"]
    multi = len(plans) > 1
    protocol = {"schema": WINDOW_SCHEMA if multi else SCHEMA, "plan": plan,
                "plan_receipt_sha256": first["receipt_sha256"], "session": session,
                "groups": groups, "provider": intake.ARCHIVE, "fields": list(intake.FIELDS),
                "quota_policy": quota.SHARED_POLICY,
                "supply_only": True, "evaluation_authorized": False,
                "historical_first_publication_verified": False, "attempt_started_utc": now.isoformat()}
    if multi:
        protocol["plans"] = plans
    identity = storage.digest(protocol)
    registration = safe_child(_plan_dir(root, plan), "intake-registrations", identity)
    storage.publish(registration, lambda stage: storage.write(stage / "request.json", protocol))
    client = intake.build_opener(intake.NoRedirect)
    rows, responses = [], []
    for group in groups:
        attempt = quota.reserve_attempt(root)
        if attempt is None:
            break
        try:
            incoming, status = _fetch_window(client, token, group)
        except HTTPError as exc:
            incoming, status = (), f"http_{exc.code}"
        except (URLError, OSError, TimeoutError, ValueError, KeyError, TypeError, OverflowError) as exc:
            incoming, status = (), type(exc).__name__
        quota.finish_attempt(root, attempt, status)
        rows.extend({**row, "asset": intake.asset_key(group), "sec_series_id": group.get("sec_series_id")} for row in incoming)
        response = {key: group[key] for key in ("ticker", "cusip", "start", "end")} | {
            "status": status, "received": len(incoming)}
        if multi:
            response["received_sessions"] = sorted(row["date"] for row in incoming)
        responses.append(response)
        if status in STOP or status.startswith("http_5"):
            break

    if not responses:
        return {"status": "hourly_budget_used", "attempted_requests": 0}

    review = list(_action_keys(rows))
    counts = {"attempted_requests": len(responses), "new_security_sessions": len(rows),
              "action_review_required": len(review)}
    destination = safe_child(_raw_dir(root, session), identity)

    def save(stage):
        hashes = {}
        if rows:
            import pyarrow as pa
            import pyarrow.parquet as pq

            path = stage / "prices.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
            hashes[path.name] = storage.file_hash(path)
        if review:
            path = stage / "action-review.jsonl"
            storage.write_lines(path, review)
            hashes[path.name] = storage.file_hash(path)
        storage.write(stage / "receipt.json", {"protocol": protocol, "retrieved_at_utc": now.isoformat(),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "responses": responses, "hashes": hashes,
            "counts": counts, "formal_admission": False, "m4_execution_admission": False,
            "settlement_and_distribution_pay_dates_bound": False})

    storage.publish(destination, save)
    path = safe_child(destination, "receipt.json")
    _verify_attempt(root, destination, storage.read(path))
    last_status = responses[-1]["status"]
    return {"status": "rate_limit" if last_status in THROTTLED else "supply_attempt_complete",
            "receipt": str(path), "last_status": last_status, **counts}


def acquire(project, plan, receipt_hash, count, *, dry_run=False):
    return acquire_plans(project, [(plan, receipt_hash)], count, dry_run=dry_run)


def acquire_plans(project, bindings, count, *, dry_run=False, bounded_response_calendar=None):
    if count < 1 or not bindings:
        raise ValueError("At least one pinned plan and a positive request count are required")
    root = project.data
    by_session, plans = {}, []
    local = unresolved = 0
    for identity, receipt_hash in bindings:
        session, groups, existing, unbound = _plan(root, identity, receipt_hash)
        if session in by_session:
            raise ValueError("Batch contains two plans for one decision date")
        by_session[session] = groups
        local += existing
        unresolved += unbound
        plans.append({"identity": identity, "receipt_sha256": receipt_hash, "session": session})
    plans.sort(key=lambda plan: plan["session"])
    session = plans[0]["session"]
    if any(day[:4] != session[:4] for day in by_session):
        raise ValueError("Run each development year in its own request batch")

    lock = nullcontext(True) if dry_run else quota.session_lock(root)
    with lock as acquired:
        report = {"session": session, "attempted_requests": 0, "held_existing_local_source": local,
                  "held_unresolved_identity": unresolved, "dry_run": dry_run, "formal_admission": False}
        if len(plans) > 1:
            report.update(planned_sessions=len(plans), last_session=plans[-1]["session"])
        if not acquired:
            return {**report, "status": "existing_worker_active"}
        now = datetime.now(timezone.utc)
        prior = _prior_attempts(root, session, sessions=by_session)
        pending_dates, statuses = [], Counter()
        for groups in by_session.values():
            pending, counts = _pending(groups, prior, now)
            pending_dates.extend(pending)
            statuses.update(counts)
        if bounded_response_calendar is not None:
            pending = _bounded_pending(pending_dates, bounded_response_calendar)
        else:
            pending = _merge_pending(pending_dates) if len(plans) > 1 else pending_dates
        report.update(eligible_remaining=len(pending), eligible_security_sessions=len(pending_dates),
                      coverage_before_attempt=dict(statuses))
        if not pending:
            return {**report, "status": "no_eligible_requests"}
        if dry_run:
            first = pending[0]
            return {**report, "status": "dry_run", "selected_count": min(len(pending), count),
                    "first_request": {key: first[key] for key in ("ticker", "cusip", "start", "end")}}
        recent, rate_cooldown = quota.shared_snapshot(root, now)
        if rate_cooldown:
            return {**report, "status": "rate_cooldown"}
        if recent >= quota.MAX_REQUESTS:
            return {**report, "status": "hourly_budget_used"}
        token = os.environ.get("TIINGO_API_TOKEN")
        if not token:
            return {**report, "status": "credential_unavailable"}
        selected = pending[:min(count, quota.MAX_REQUESTS - recent)]
        return {**report, **_fetch_and_publish(root, plans, selected, token, now)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="append", required=True, help="exact development planning identity")
    parser.add_argument("--plan-receipt-sha256", action="append", required=True, help="pinned planning receipt SHA-256")
    parser.add_argument("--count", required=True, type=int, help="maximum actual calls in this run")
    parser.add_argument("--dry-run", action="store_true", help="validate exact dates and identities with no writes or calls")
    args = parser.parse_args()
    if len(args.plan) != len(args.plan_receipt_sha256):
        parser.error("provide one pinned receipt SHA-256 per development plan")
    bindings = list(zip(args.plan, args.plan_receipt_sha256))
    print(storage.encode(acquire_plans(pipeline.LAYOUT, bindings, args.count, dry_run=args.dry_run)).decode())


if __name__ == "__main__":
    main()
