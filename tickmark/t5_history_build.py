"""Build the T5 historical review delivery and its readiness counts without fitting."""
import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

from . import pipeline, storage, t5_data, t5_oof, t5_producer, t5_replay
from .layout import safe_child
from .t1_history_daily import _bounds
from .t5_execution_anchors import PLAN_IDS, DAY_FIELDS, matching_grid
from .t5_execution_supply import settlement_clocks
from .t5_history_daily import _observation
from .t5_history_features import HistoricalFeatures
from .t5_history_minutes import _source
from .t5_publish import calendar_receipt, publish_reviews
from .t5_reconstruct import GRID, clock_pairs

MINUTE = timedelta(minutes=1)
PUBLICATION = 2 * MINUTE
ACTION_FIELDS = ("source", "divCash", "splitFactor", "dividend_event_ids", "split_event_id",
                 "split_day_status", "official_new_per_old")
RULES = {
    "clock": "Anchor the archived minute grid to as-traded daily open and close. Use stamps as starts for a historical execution proxy, with confirmation two minutes after the stamp.",
    "cash_and_events": "Require corroborated native as-traded action coverage for live positions. Apply verified pure splits; an unresolved distribution or action suspends the continuous account from that session. For carried positions, an independently checked native action record remains admissible on a roster-boundary day; the full-session roster gate still applies to execution anchors.",
    "liquidity": "Seed account uses the common T3 replay, participation and slippage. T5 sells use the same normal slippage and 10 percent participation in each first complete minute.",
    "fixed_exit": "Fifth regular session counting the initial confirmed buy as day one, last regular T5 review. Keep the schedule through increases/reductions, reset after full liquidation.",
}


def _action_evidence(data, features, identities, *, native_daily=None):
    evidence = {}
    native_daily = native_daily or features.source_ids["daily"]
    root = safe_child(data, "T5", "reconstruction")
    for identity in identities:
        if not re.fullmatch("[0-9a-f]{64}", identity):
            raise ValueError("Invalid T5 action supplement identity")
        receipt = storage.read(safe_child(root, identity, "actions", "coverage.json"))
        if (storage.digest(receipt) != identity or receipt["schema"] != 1
                or receipt["kind"] != "t5_native_action_supplement"
                or receipt["daily"] != native_daily
                or not receipt["first"] <= receipt["last"] < receipt["cutoff"] <= features.limit):
            raise ValueError("T5 action supplement identity or bounds changed")
        for row in receipt["records"]:
            asset, day = row["asset"], row["session"]
            if (asset not in receipt["request_assets"] or day not in features.sessions
                    or not receipt["first"] <= day <= receipt["last"]
                    or row["divCash"] != 0 or row["splitFactor"] != 1):
                raise ValueError("T5 action supplement must explicitly confirm a neutral action")
            witness = row["native_sha256"], identity
            if evidence.setdefault((asset, day), witness) != witness:
                raise ValueError("Conflicting T5 action supplements")
    return evidence


def _cash_distributions(data, features, identities, action_supplements):
    """Bind issuer evidence to a frozen same-security vendor action witness."""
    distributions = {}
    for identity in identities:
        if not re.fullmatch("[0-9a-f]{64}", identity):
            raise ValueError("Invalid T5 distribution identity")
        directory = safe_child(data, "T5", "reconstruction")
        evidence = storage.read(safe_child(directory, identity, "corporate-distribution", "evidence.json"))
        asset, date = evidence["asset"], evidence["ex_date"]
        pay = evidence["pay_date"]
        amount = t5_replay.positive(evidence["amount_per_share"])
        if (storage.digest(evidence) != identity or evidence["schema"] != 1 or evidence["target"] != "T5"
                or evidence["kind"] != "corporate_cash_distribution_evidence"
                or evidence["currency"] != "USD" or evidence["dividend_type"] != "regular_cash"
                or not evidence["declared_date"] < date <= evidence["record_date"] <= pay
                or not pay < features.limit <= evidence["development_end_exclusive"]
                or date not in features.sessions or pay not in features.sessions):
            raise ValueError("Invalid bounded T5 ordinary cash dividend")
        source_id = evidence["action_supplement"]
        if source_id not in action_supplements:
            raise ValueError("T5 dividend lacks a registered vendor action witness")
        source = storage.read(safe_child(directory, source_id, "actions", "coverage.json"))
        matches = [row for row in source["unresolved_events"]
                   if row["asset"] == asset and row["session"] == date]
        if (storage.digest(source) != source_id or len(matches) != 1
                or source["request_assets"].get(asset) != evidence["ticker"]
                or matches[0]["splitFactor"] != 1 or Decimal(str(matches[0]["divCash"])) != amount):
            raise ValueError("T5 issuer dividend disagrees with the archived vendor action")
        key = asset, date
        if key in distributions:
            raise ValueError("Duplicate T5 dividend evidence")
        distributions[key] = dict(evidence=identity, native_sha256=matches[0]["native_sha256"],
                                  amount=str(amount), pay_at=features.sessions[pay][1].isoformat())
    return distributions


def _daily_inputs(data, features, action_supplements=(), distributions=None):
    path = safe_child(data, "T5", "historical-daily", features.source_ids["daily"], "protocol.json")
    plan = storage.read(path)
    if storage.digest(plan) != features.source_ids["daily"]:
        raise ValueError("Historical daily plan changed")
    anchors = defaultdict(dict)
    actions = {}
    native_daily = plan.get("base_daily")
    if native_daily is not None:
        if not re.fullmatch("[0-9a-f]{64}", native_daily):
            raise ValueError("Invalid T5 native daily source identity")
        native = storage.read(safe_child(data, "T5", "historical-daily", native_daily, "protocol.json"))
        if storage.digest(native) != native_daily or native["parts"] != plan["parts"]:
            raise ValueError("The T5 daily projection uses different source partitions")
    evidence = _action_evidence(data, features, action_supplements, native_daily=native_daily)
    neutral, verified_distributions = {}, set()
    distributions = {} if distributions is None else distributions
    for part in plan["parts"]:
        if (part["kind"] != "native" or part["first"] < "2021-01-01"
                or part["last"] >= features.limit):
            continue
        file = safe_child(data, *Path(part["path"]).parts)
        if _bounds(file, "date") != (part["first"], part["last"]) or storage.file_hash(file) != part["sha256"]:
            raise ValueError("T5 daily partition changed")
        stream = pq.ParquetFile(file)
        names = set(stream.schema.names)
        columns = list(DAY_FIELDS) + [k for k in ACTION_FIELDS if k in names]
        for batch in stream.iter_batches(columns=columns, batch_size=8192, use_threads=False):
            for row in batch.to_pylist():
                if row["traded_cusip"] != row["cusip"] or not row["close"]:
                    continue
                asset, day = row["cusip"], str(row["date"])[:10]
                if not part["first"] <= day <= part["last"]:
                    raise ValueError("T5 daily observation outside admitted partition")
                distribution = distributions.get((asset, day))
                if (distribution and part["sha256"] == distribution["native_sha256"]
                        and row["price_basis"] in ("as_traded", "vendor_split_adjusted")
                        and row.get("splitFactor") == 1 and not row.get("split_event_id")
                        and row.get("split_day_status") == "no_split_observed_in_checked_sources"
                        and row.get("divCash") is not None
                        and Decimal(str(row["divCash"])) == Decimal(distribution["amount"])):
                    verified_distributions.add((asset, day))
                if row["price_basis"] != "as_traded":
                    witness = evidence.get((asset, day))
                    if witness and part["sha256"] == witness[0]:
                        checked, _ = _observation(row, False)
                        if (row["price_basis"] == "vendor_split_adjusted" and checked and checked[2] == 1):
                            neutral[asset, day] = (1, storage.digest(witness))
                    continue
                if row["full_session_within_disclosure_window"] and row["open"]:
                    key = (int(day[:4]), row["quarter"], asset)
                    value = float(row["open"]), float(row["close"])
                    if anchors[key].setdefault(day, value) != value:
                        raise ValueError("Conflicting T5 daily price anchors")
                checked, why = _observation(row, False)
                action = (checked[2], part["sha256"]) if checked else (None, why)
                if actions.setdefault((asset, day), action)[0] != action[0]:
                    actions[asset, day] = (None, "conflicting_native_action_checks")
    if neutral.keys() != evidence.keys():
        raise ValueError("T5 action supplement lacks a matching neutral native observation")
    for key, action in neutral.items():
        actions.setdefault(key, action)
    if verified_distributions != distributions.keys():
        raise ValueError("T5 cash distribution lacks a matching native cash and split observation")
    for key, item in distributions.items():
        actions[key] = (1, item["evidence"])
    return anchors, actions


def _minutes(data, features, anchors):
    calendar = defaultdict(list)
    for day, (op, cl) in sorted(features.sessions.items()):
        calendar[op.year].append((day, int(op.timestamp()) // 60, int(cl.timestamp()) // 60))
    calendar = {year: tuple(np.asarray(x) for x in zip(*rows)) for year, rows in calendar.items()}
    quotes = {}
    for identity in PLAN_IDS:
        plan = storage.read(safe_child(data, "T5", "historical-minutes", identity, "plan.json"))
        if (storage.digest(plan) != identity or plan["source"] != "syncster"
                or plan["exclusive_cutoff"] > features.limit):
            raise ValueError("T5 execution plan changed")
        for item in plan["files"]:
            year, quarter, asset = (item[k] for k in ("year", "quarter", "asset"))
            targets = anchors.get((year, quarter, asset))
            if not targets:
                continue
            days, opens, closes = calendar[year]
            width = int(np.max(closes - opens))
            matrix = np.full((len(days) * width, 5), np.nan)
            bad = np.zeros(len(matrix), dtype=np.uint8)
            receipt = _source(data, plan, item, (days, opens, closes), matrix, bad)
            for day, (op, cl) in targets.items():
                i = int(np.searchsorted(days, day))
                if i >= len(days) or days[i] != day:
                    raise ValueError("Native anchor outside T5 calendar")
                pos = i * width
                if not matching_grid(matrix[pos:pos + width], bad[pos:pos + width], opens[i], closes[i], op, cl):
                    continue
                session_open = features.sessions[day][0]
                for offset in range(0, int(closes[i] - opens[i]), 30):
                    at = session_open + offset * MINUTE
                    price, _, _, close, volume = map(float, matrix[pos + offset])
                    value = (price, close, volume, storage.digest([identity, asset, day, offset, receipt]))
                    previous = quotes.setdefault((asset, at), value)
                    if previous[:3] != value[:3]:
                        raise ValueError("Conflicting anchored T5 execution bars")
    return quotes


def _account_tape(features, anchors, actions, quotes, settlement, distributions=None):
    tape = {}
    for (_, _, asset), days in anchors.items():
        for day, (op_price, cl_price) in days.items():
            op, cl = features.sessions[day]
            core = dict(asset=asset, currency="USD", price_basis="as_traded")
            tape[asset, cl] = dict(core, at=cl.isoformat(), known_at=cl.isoformat(), price=cl_price, kind="close")
            quote = quotes.get((asset, op))
            ratio, _ = actions[asset, day]
            if ratio is None:
                continue
            if quote is None and ratio == 1:
                continue
            fill_report = (op + PUBLICATION).isoformat()
            tape[asset, op] = dict(core, at=op.isoformat(), known_at=fill_report,
                                   fill_report_at=fill_report, kind="open",
                                   price=quote[0] if quote else op_price, volume=quote[2] if quote else None,
                                   settle_at=settlement[day].isoformat() if day in settlement else None,
                                   split_ratio=ratio, ex_at=op.isoformat())
            if day not in settlement:
                tape[asset, op]["volume"] = None
    for (asset, day), item in (distributions or {}).items():
        op = features.sessions[day][0]
        event = tape.setdefault((asset, op), dict(asset=asset, currency="USD", price_basis="as_traded",
                                                   at=op.isoformat(), known_at=(op + PUBLICATION).isoformat(),
                                                   kind="open", price=None, volume=None))
        event.update(dividend_per_share=item["amount"], dividend_category="us_ordinary_treaty",
                     ex_at=op.isoformat(), pay_at=item["pay_at"])
    return (tape[k] for k in sorted(tape, key=lambda k: (k[1], k[0])))


def _open_schedules(journal, features):
    sessions = list(sorted(features.sessions))
    index = {day: i for i, day in enumerate(sessions)}
    orders, balances = {}, defaultdict(lambda: t5_replay.ZERO)
    for event in journal:
        kind = event["type"]
        at = t5_replay._time(event["at"])
        if kind == "order":
            orders[event["id"]] = event["asset"], event["side"]
        elif kind == "split":
            balances[event["asset"]] *= t5_replay.positive(event["ratio"])
        elif kind == "fill":
            asset, side = orders[event["order_id"]]
            quantity = t5_replay.positive(event["quantity"])
            if side == "buy" and not balances[asset]:
                fifth = index[at.date().isoformat()] + 4
                if fifth >= len(sessions):
                    schedule = {"baseline_missing_reason": "fixed_exit_outside_development_calendar"}
                else:
                    op, cl = features.sessions[sessions[fifth]]
                    steps = (cl - op - MINUTE) // GRID
                    schedule = dict(at=(op + steps * GRID).isoformat(), known_at=event["known_at"],
                                    evidence=event["id"])
                yield event["id"], asset, schedule
            balances[asset] += quantity if side == "buy" else -quantity


def _quote(asset, at, features, quotes, settlement):
    quote = quotes.get((asset, at))
    day = at.date().isoformat()
    if quote is None or day not in settlement:
        return None
    price, _, volume, evidence = quote
    return dict(asset=asset, session=day, source=features.source_ids["minute"], start_at=at.isoformat(),
                end_at=(at + MINUTE).isoformat(), published_at=(at + PUBLICATION).isoformat(),
                status="observed" if volume > 0 else "zero", open=price, volume=volume,
                settle_at=settlement[day].isoformat(), evidence=evidence)


def _interval(start, end, assets, actions, features, quotes, events_by_day, opening):
    day = start.date().isoformat()
    next_day = end.date().isoformat()
    event_rows = []
    action_ids = []
    for asset in assets:
        for session in (day, next_day):
            ratio, witness = actions.get((asset, session), (None, "native_action_day_missing"))
            if ratio is None:
                return None, (), {}, witness
            action_ids.append(witness)
            if session == next_day and ratio != 1:
                at = features.sessions[session][0]
                event_rows.append(dict(at=at.isoformat(), available_at=(at + PUBLICATION).isoformat(),
                                       evidence=witness, event=dict(type="split", id=f"t5-split-{asset}-{session}",
                                                  asset=asset, ratio=ratio)))
    outstanding_dividends = set(opening.book.dividends)
    for session in (day, next_day):
        for e in events_by_day.get(session, ()):
            if not start < t5_replay._time(e["at"]) <= end:
                continue
            kind = e["type"]
            if kind == "dividend_right" and e["asset"] in assets:
                outstanding_dividends.add(e["id"])
                if e["category"] == "us_ordinary_treaty":
                    e = dict(e, withholding_rate="0.10")
            elif kind == "dividend_pay" and e["right_id"] in outstanding_dividends:
                outstanding_dividends.remove(e["right_id"])
            elif kind != "settle" or e["fill_id"] not in opening.book.receivables:
                continue
            event_rows.append(dict(at=e["at"], available_at=e["known_at"], evidence=e["id"], event=e))
    marks = {}
    for asset in assets:
        quote = quotes.get((asset, end - MINUTE))
        if quote:
            marks[asset] = dict(asset=asset, source=features.source_ids["minute"], at=end.isoformat(),
                                available_at=(end + MINUTE).isoformat(), price=quote[1], evidence=quote[3])
    return action_ids, sorted(event_rows, key=lambda x: x["at"]), marks, ""


def _rows(project, plan, features, quotes, actions, settlement, sources, events, upstream, deliveries, gaps,
          *, label_window_fixes=None):
    opening = t5_replay.OpeningLedger("t3-equal-historical-usd", plan["initial_cash_usd"], sources["account"],
                                      cutoff=features.limit, cost_version=t5_replay.SIMPLE_COST_VERSION)
    events_by_day = defaultdict(list)
    schedules_at_buy = {event: (asset, schedule) for event, asset, schedule in _open_schedules(events, features)}
    for event in events:
        events_by_day[event["at"][:10]].append(event)
    schedules = {}
    cursor = 0
    _, successor = t5_data._calendar(t5_data.shared_calendar_parts(
        project.data, calendar_receipt(safe_child(project.data, "T5"))["shared_calendar"],
        features.limit), sources["calendar"])
    terms = dict(t5_replay.simple_accounting(), policy=sources["policy"], slippage_bps="5",
                 precision="0.000001", participation="0.10", sell_floor="0.000001")
    last_day = None
    with t5_oof.OOFJoin(project, "development", run_ids=upstream, delivery_ids=deliveries,
                        cutoff=features.limit, historical_replay=True) as oof:
        for clock in clock_pairs(features.sessions, successor):
            day, decision, end, clock_reason = clock
            if day != last_day:
                # Check shares carried in across the opening before accepting any same-day journal fill.
                unavailable = [asset for asset, qty in opening.book.positions.items()
                               if qty and actions.get((asset, day), (None,))[0] is None]
                if unavailable:
                    gaps["unresolved_opening_account_action"] += len(unavailable)
                    gaps["first_unresolved_account_day"] = day
                    gaps["first_unresolved_account_assets"] = sorted(unavailable)
                    gaps["last_verified_account_day"] = last_day
                    gaps["first_unresolved_account_reasons"] = dict(Counter(
                        actions.get((asset, day), (None, "native_action_day_missing"))[1] for asset in unavailable))
                    break
                last_day = day
            added = []
            while cursor < len(events) and t5_replay._time(events[cursor]["known_at"]) <= decision:
                added.append(events[cursor])
                cursor += 1
            if cursor < len(events) and t5_replay._time(events[cursor]["at"]) <= decision:
                # Accumulate, preserving the account prefix for the next confirmed checkpoint.
                cursor -= len(added)
                gaps["unconfirmed_review_clock"] += 1
                continue
            opening.advance(added, as_of=decision)
            for e in added:
                if e["id"] in schedules_at_buy:
                    asset, schedule = schedules_at_buy[e["id"]]
                    schedules[asset] = schedule
            assets = sorted(asset for asset, qty in opening.book.positions.items() if qty)
            if assets:
                oof.lookup(decision, market="SPY", sector="", asset="")
            for asset in assets:
                schedule = schedules[asset]
                if "at" in schedule and t5_replay._time(schedule["at"]) < decision:
                    gaps["past_fixed_exit"] += 1
                    continue
                fix = {}
                if label_window_fixes is not None:
                    fix = label_window_fixes.get((asset, decision.isoformat()))
                    if fix is None:
                        continue
                group = oof.live["T3"].get(asset, ())
                sector = next((row["benchmark"] for _, ready, _, row in reversed(group) if ready <= decision), None)
                sector = sector or "unavailable"
                now = _quote(asset, decision, features, quotes, settlement)
                future = _quote(asset, end, features, quotes, settlement) if end else None
                if "sell" in fix:
                    now = now or _quote(asset, decision, features, fix["sell"], settlement)
                    if end:
                        future = future or _quote(asset, end, features, fix["sell"], settlement)
                coverage, pair_events, marks, action_gap = None, (), {}, ""
                if not clock_reason and now and future:
                    terminal = end + MINUTE
                    evidence, pair_events, marks, action_gap = _interval(
                        decision, terminal, assets, actions, features, quotes, events_by_day, opening)
                    if evidence is not None:
                        for held, mark in fix.get("marks", {}).items():
                            if held not in assets or held == asset or mark["at"] != terminal.isoformat():
                                raise ValueError("T5 supplemental mark does not match this holding and endpoint")
                            marks.setdefault(held, mark)
                        coverage = dict(start_at=decision.isoformat(), end_at=terminal.isoformat(),
                                        available_at=(terminal + MINUTE).isoformat(), source=sources["account"],
                                        evidence=storage.digest(evidence))
                row = t5_producer.reconstruct_review(
                    clock, opening, asset=asset, sector=sector, market="SPY", sources=sources,
                    sessions=features.sessions, prices=None, bars=None, oof=oof, fixed_exit=schedule,
                    terms=terms, now_quote=now, next_quote=future, coverage=coverage, events=pair_events,
                    marks=marks, historical_replay=True, historical_features=features)
                if action_gap:
                    row["label_missing_reason"] = "unresolved_pair_action:" + action_gap
                yield row


def _readiness(project, features):
    data_root = safe_child(project.data, "T5")
    admissible = t5_data.preflight(data_root, cutoff=features.limit, shared_root=project.data,
                                   historical_replay=True, required_accounting=t5_replay.simple_accounting())
    if not admissible["ready"]:
        raise ValueError("Published T5 delivery failed preflight")
    dates, baseline_dates, all_days = set(), set(), set()
    mature_by_day = defaultdict(list)
    counts, missing, label_missing = Counter(), Counter(), Counter()
    clock_starts = {}
    input_rows = t5_data.iter_t5(data_root, cutoff=features.limit, delivery_id=admissible["delivery_id"],
                                 shared_root=project.data, historical_replay=True)
    for row in input_rows:
        day = row["decision_at"][:10]
        all_days.add(day)
        clock_starts.setdefault(day, row["decision_at"])
        counts["reviews"] += 1
        if row["missing_reason"]:
            missing[row["missing_reason"]] += 1
        if row["label_missing_reason"]:
            label_missing[row["label_missing_reason"]] += 1
        if row["y"] is not None:
            counts["mature_tax_pairs"] += 1
        if row["features"] is not None and row["y"] is not None:
            counts["fit_eligible_rows"] += 1
            dates.add(day)
            mature_by_day[day].append((row["decision_at"], row["label_available_at"]))
            if row["simple_baseline"] is not None:
                counts["baseline_eligible_rows"] += 1
                baseline_dates.add(day)
    # Match the date grouping and strict pre-fold label boundary in methods.run_methods.
    schedule = sorted(all_days)
    minimum, width = (pipeline.CONFIG[k] for k in ("first_train_dates", "fold_dates"))
    folds = []
    for i in range(minimum, len(schedule), width):
        start = clock_starts[schedule[i]]
        mature = sum(any(ready < start for _, ready in labels) for labels in mature_by_day.values())
        test_rows = sum(len(mature_by_day.get(day, ())) for day in schedule[i:i + width])
        folds.append(dict(start=start, mature_training_dates=mature, eligible_validation_rows=test_rows,
                          can_score=mature >= minimum and test_rows > 0))
    return dict(delivery_id=admissible["delivery_id"], counts=dict(counts), fit_eligible_days=len(dates),
                baseline_eligible_days=len(baseline_dates), decision_days=len(all_days),
                first_fit_date=min(dates, default=None), last_fit_date=max(dates, default=None),
                folds=folds, missing_features=dict(missing), missing_labels=dict(label_missing),
                training_started=False)


def build(project, protocol_id):
    training = project.path("training", "development", "t5", "protocols", protocol_id)
    plan = storage.read(safe_child(training, "protocol.json"))
    if (storage.digest(plan) != protocol_id or plan["target"] != "T5"
            or plan["stage"] != "historical_sample_preparation" or plan["fit"] is not False
            or plan["rules"] != RULES or plan["producer_sha256"] != storage.file_hash(__file__)):
        raise ValueError("T5 preparation protocol mismatch")
    features = HistoricalFeatures(project.data, cutoff=plan["cutoff"], reference=plan.get("feature_coverage"))
    data_root = safe_child(project.data, "T5")
    report_path = project.path("results", "development", "t5", "preparation", protocol_id, "coverage.json")
    if report_path.is_file():
        return storage.read(report_path)
    latest = t5_oof.registration_status(project, "development", cutoff=features.limit, historical_replay=True)
    upstream = plan["upstream"]
    if any(latest[k].get("run_id") != upstream[k] for k in upstream):
        raise ValueError("T5 frozen upstream run changed")
    deliveries = {k: latest[k]["delivery_id"] for k in upstream}
    release = safe_child(data_root, t5_data.HISTORICAL_MANIFEST)
    supersedes = plan.get("supersedes_delivery")
    if release.is_file():
        manifest = storage.read(release)
        if manifest["historical_rules"]["protocol"] == protocol_id:
            result = _readiness(project, features)
            result.update(account_census=manifest["historical_rules"]["account_census"], protocol=protocol_id)
            storage.publish(report_path.parent, lambda folder: storage.write(folder / report_path.name, result))
            return result
        if not supersedes or storage.digest(manifest) != supersedes:
            raise ValueError("An unrelated frozen T5 delivery already exists")
    action_supplements = plan.get("action_supplements", ())
    distributions = _cash_distributions(project.data, features, plan.get("distribution_evidence", ()),
                                        action_supplements)
    print("T5 reading bounded native daily evidence", flush=True)
    anchors, actions = _daily_inputs(project.data, features, action_supplements, distributions)
    print("T5 anchoring execution minutes", flush=True)
    quotes = _minutes(project.data, features, anchors)
    settlement = settlement_clocks(features.sessions)
    print("T5 reconstructing T3 portfolio", flush=True)
    replay, confirmed = t5_replay.replay_equal_t3(
        project, run_id=upstream["T3"], delivery_id=deliveries["T3"], cutoff=features.limit,
        tape=_account_tape(features, anchors, actions, quotes, settlement, distributions),
        initial_cash=plan["initial_cash_usd"])
    events = list(confirmed)
    account_id = storage.digest([protocol_id, events])
    rules = dict(RULES, protocol=protocol_id, execution_sources=list(PLAN_IDS),
                 code=storage.file_hash(__file__), account_fill_count=sum(e["type"] == "fill" for e in events))
    if action_supplements:
        rules["action_supplements"] = action_supplements
    if distributions:
        rules["distribution_evidence"] = plan["distribution_evidence"]
        rules["distribution_posting"] = "Entitlement at ex-session open, net ordinary withholding before receivable, cash at payment-session close."
    sources = dict(features.source_ids, account=account_id, policy=protocol_id,
                   cost=t5_replay.SIMPLE_COST_VERSION, tax=t5_replay.SIMPLE_TAX_VERSION)
    gaps = Counter()
    rows = list(_rows(project, plan, features, quotes, actions, settlement, sources, events, upstream, deliveries, gaps))
    print("T5 constructed held reviews:", len(rows), flush=True)
    census = dict(fills=rules["account_fill_count"], economic_events=len(events), held_reviews=len(rows),
                  dividend_rights=sum(e["type"] == "dividend_right" for e in events),
                  dividend_payments=sum(e["type"] == "dividend_pay" for e in events),
                  quoted_asset_minutes=len(quotes), gaps=dict(gaps), training_started=False)
    if any(row["session"] < max(features.sessions) for row in rows):
        last = max(features.sessions)
        rules["account_census"] = census
        publish_reviews(project, lambda oof: iter(rows), version=protocol_id, sources=sources,
                                   upstream=upstream, upstream_deliveries=deliveries,
                                   domain_bounds=(min(features.sessions), last, last, features.limit),
                                   population_id=storage.digest([account_id, rules, len(rows)]),
                                   expected_rows=len(rows), historical_rules=rules, supersedes_delivery=supersedes)
        result = _readiness(project, features)
    else:
        result = dict(status="no_publishable_held_reviews", fit_eligible_days=0, training_started=False)
    result.update(account_census=census, protocol=protocol_id)
    storage.publish(report_path.parent, lambda folder: storage.write(folder / report_path.name, result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol_id")
    args = parser.parse_args()
    print(storage.encode(build(pipeline.LAYOUT, args.protocol_id)).decode("utf-8"))
