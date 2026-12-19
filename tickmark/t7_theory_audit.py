"""Reconcile scheduled T7 theory branches from the frozen T8, M4 and M5 releases."""
from collections import Counter
from datetime import date
from decimal import Decimal as D
import json
from math import isclose
from pathlib import Path

from . import account, pipeline, replay, storage, t8_portfolio as t8


def _rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def _check(actual, expected, field):
    if not isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-6):
        raise ValueError("T7 account reconciliation failed for " + field)


def _plans(folder, identity):
    planned, reasons, sides = {}, Counter(), Counter()
    statuses, decisions, batches = Counter(), Counter(), Counter()
    deferred = risk_gaps = 0
    for plan in _rows(folder / "plans.jsonl"):
        pid = plan.pop("plan_id")
        if (storage.digest(plan) != pid or plan["account_id"] != identity["account_id"]
                or plan["run_id"] != identity["position_run"] or plan["variant"] != identity["variant"]):
            raise ValueError("T7 plan identity mismatch")
        statuses[plan["status"]] += 1
        review = plan.get("portfolio_review", {})
        if review:
            decisions[review["status"]] += 1
        batch = review.get("batch")
        if batch:
            batches[batch["status"]] += 1
            deferred += len(batch["barriers"])
            risk_gaps += bool(batch["gaps"])
            for key, limit in batch["limits"].items():
                if D(batch["worst_case"][key]) > max(D(limit), D(batch["before"][key])):
                    raise ValueError("T7 release worsens a temporary risk breach")
        for asset, leg in plan["legs"].items():
            reason = leg.get("review", {}).get("source")
            if reason:
                reasons[reason] += 1
            if leg["side"] != "hold":
                sides[leg["side"]] += 1
                planned[pid, asset] = (leg["side"], D(leg["planned_quantity"]), reason)
    return planned, dict(plans=statuses.total(), plan_status=dict(statuses), portfolio_status=dict(decisions),
                         planned_legs=sides.total(), planned_sides=dict(sides), review_sources=dict(reasons),
                         t5_scheduled_exits=reasons["scheduled_exit"], t6_emergencies=reasons["t6_emergency"],
                         batch_status=dict(batches), deferred_legs=deferred, preexisting_risk_gaps=risk_gaps)


def _ledger(folder, identity, metrics, planned, action_gaps):
    """Check gap dates before their first event, including days with no journal rows."""
    ledger = account.Account(identity["initial_cash"])
    gaps = iter(sorted(action_gaps))
    gap = next(gaps, None)
    held_gaps, entered = {}, set()
    by_side, source, filled, shares = Counter(), Counter(), Counter(), Counter()
    order_links = {}
    reentries = valuations = 0
    journal = _rows(folder / "journal.jsonl")
    event, last = next(journal, None), None
    for point in _rows(folder / "curve.jsonl"):
        at = replay._utc(point["at"])
        if last is not None and at <= last:
            raise ValueError("Unordered M4 valuation")
        last = at
        valuations += 1
        while gap and gap <= at.date().isoformat():
            missing = sorted(a for a in action_gaps[gap] if ledger.positions.get(a))
            if missing:
                held_gaps[gap] = missing
            gap = next(gaps, None)
        while event is not None and replay._utc(event["at"]) == at:
            kind = event["type"]
            if kind == "order":
                key = event["plan_id"], event["asset"]
                if key not in planned or planned[key][0] != event["side"]:
                    raise ValueError("M4 order without a matching T7 leg")
                split = account.positive(event["split_factor"])
                if D(event["quantity"]) > (planned[key][1] - filled[key]) * split:
                    raise ValueError("M4 order exceeds T7 authorization")
                order_links[event["id"]] = key, split
            if kind == "fill":
                order = ledger.orders[event["order_id"]]
                approval, split = order_links[event["order_id"]]
                asset, side = order.asset, order.side
                key = event["plan_id"], asset
                if key != approval or planned[key][0] != side:
                    raise ValueError("M4 fill without a matching T7 leg")
                if side == "buy" and not ledger.positions.get(asset):
                    reentries += asset in entered
                    entered.add(asset)
                by_side[side] += 1
                shares[side] += D(event["quantity"])
                source[planned[key][2]] += 1
                filled[key] += D(event["quantity"]) / split
                if filled[key] > planned[key][1]:
                    raise ValueError("M4 fills exceed T7 authorization")
            if not ledger.apply(event):
                raise ValueError("Duplicate M4 journal event")
            event = next(journal, None)
        for field in ("cash", "available_cash", "fees", "slippage", "capital_tax", "withholding"):
            _check(getattr(ledger, field), point[field], field)
        _check(sum(ledger.receivables.values()), point["unsettled_sales"], "unsettled sales")
        _check(sum(ledger.dividends.values()), point["dividends_receivable"], "dividends")
    if (not valuations or event is not None or last != replay._utc(metrics["end_at"])
            or by_side.total() != metrics["trade_fill_count"] or ledger.working_assets):
        raise ValueError("M4 journal, fill count or terminal clock mismatch")
    _check(metrics["initial_cash"], identity["initial_cash"], "initial cash")
    result = storage.read(folder / "contributions.json")
    _check(result["reconciliation"]["residual"], 0, "M5 residual")
    securities = result["by_security"]
    marks = {}
    for a in securities.keys() | ledger.positions.keys():
        qty = ledger.positions.get(a, account.ZERO)
        _check(qty, securities[a]["terminal_shares"], "terminal position")
        if qty:
            marks[a] = D(str(securities[a]["terminal_market_value"])) / qty
    snapshot = replay._values(ledger.snapshot(marks))
    for field, value in snapshot.items():
        _check(value, metrics[field], field)
        _check(value, point[field], field)
    _check(snapshot["nav_after_tax"] - metrics["initial_cash"],
           result["reconciliation"]["nav_change_after_tax"], "M5 contribution")
    return dict(**snapshot, ledger_verified=True, cash_reconciled=True, valuations=valuations,
                orders=len(order_links), trade_fill_count=by_side.total(), buy_fills=by_side["buy"], sell_fills=by_side["sell"],
                buy_shares=str(shares["buy"]), sell_shares=str(shares["sell"]), reentries=reentries,
                t5_exit_fills=source["scheduled_exit"], t6_emergency_fills=source["t6_emergency"],
                filled_legs=len(filled), unfilled_legs=len(planned)-len(filled),
                partial_legs=sum(q < planned[k][1] for k, q in filled.items()),
                held_action_gaps=held_gaps, held_action_gap_count=sum(map(len, held_gaps.values())))


def audit(report_path, coverage):
    """Verify one T8 comparison, with explicit limits on claims from a price-only proxy."""
    path = Path(report_path).absolute()
    scope = path.parent.parent.parent.name
    layout = pipeline.LAYOUT
    root = layout.path("analysis", scope, "t8_portfolio", path.parent.name)
    if path != root / "report.json":
        raise ValueError("Expected a T8 release in the configured project")
    manifest = pipeline._verified_manifest(root, ("curve.jsonl", "report.json"))
    report = storage.read(path)
    reg = report["registration"]
    lock = layout.path("training", scope, "t8_portfolio", "registrations", reg["study_id"], "registration.json")
    plan = storage.read(lock)
    if (report["schema"] != t8.SCHEMA or report["scope"] != scope or reg["scope"] != scope
            or reg["exclusive_cutoff"] > pipeline.CUTOFF or reg["end_at"][:10] >= reg["exclusive_cutoff"]
            or plan["registration"] != reg or storage.digest(plan) != root.name
            or manifest["identity"] != root.name or report["comparison_id"] != root.name
            or set(report["branches"]) != {b["name"] for b in reg["branches"]} or not reg["branches"]):
        raise ValueError("Invalid T8 registration, release or cutoff")
    if "end_at" in coverage and replay._utc(coverage["end_at"]) != replay._utc(reg["end_at"]):
        raise ValueError("Corporate action coverage has the wrong terminal date")
    gaps = coverage["action_gaps"]
    for day, assets in gaps.items():
        if (date.fromisoformat(day).isoformat() != day or day >= reg["exclusive_cutoff"]
                or not isinstance(assets, list) or any(not isinstance(a, str) or not a for a in assets)):
            raise ValueError("Invalid corporate action gap evidence")
    branches, blockers = {}, set()
    for b in reg["branches"]:
        row = report["branches"][b["name"]]
        folder = layout.path("results", scope, "replays", row["replay_id"])
        m4 = pipeline._verified_manifest(folder, t8.M4_MEMBERS)
        identity, metrics = m4["identity"], m4["metrics"]
        if (storage.digest(identity) != row["replay_id"] or identity["scope"] != scope
                or identity["account_id"] != reg["account_id"] or identity["position_run"] != b["run_id"]
                or identity["variant"] != b["variant"] or identity["execution_inputs"] != reg["execution_inputs"]
                or identity["scenario"] != reg["scenario"] or not metrics["replay_verified"]
                or identity["position_checksum"] != plan["position_sha256"][b["run_id"]]
                or identity["execution_model"] != reg.get("execution_model", account.VOLUME_CAPPED)
                or any(replay._utc(metrics[k]) != replay._utc(reg[k]) for k in ("first_decision", "end_at"))
                or any(row["metrics"][k] != metrics[k] for k in t8.METRICS)):
            raise ValueError("M4 branch differs from the T8 comparison")
        planned, detail = _plans(folder, identity)
        detail.update(_ledger(folder, identity, metrics, planned, gaps))
        issues = set(metrics["evaluation_issues"])
        if row["coverage"]["blocked"] or row["coverage"]["missing_trace"]:
            issues.add("incomplete_execution_coverage")
        if not detail["trade_fill_count"]:
            issues.add("no_fills")
        if detail["held_action_gaps"]:
            issues.add("held_action_gaps")
        if metrics["evaluation_status"] != "evaluable":
            issues.add(metrics["evaluation_status"])
        if metrics["execution_model"] == account.PRICE_ONLY:
            issues.add("price_only_no_capacity_evidence")
        if metrics["execution_model"] == account.VOLUME_CAPPED and scope == "development":
            volume = coverage.get("volume") or {}
            if (not volume.get("paired_execution_eligible") or not volume.get("execution_admission")
                    or not volume.get("venue_and_share_basis_verified")
                    or not volume.get("original_publication_verified")
                    or identity["admission"].get("execution_admission") is False):
                issues.add("unverified_opening_volume")
        blockers.update(issues)
        branches[b["name"]] = dict(detail, replay_id=row["replay_id"], coverage=row["coverage"],
                                   execution_model=metrics["execution_model"], blockers=sorted(issues),
                                   missing_volume_windows=metrics.get("missing_volume_windows"),
                                   terminal_stale_assets=metrics.get("terminal_stale_assets", []))
    traded = all(x["trade_fill_count"] for x in branches.values())
    if scope == "engineering":
        blockers.add("synthetic")
    price_coverage = {k: coverage[k] for k in ("sessions", "nominated_assets", "missing_prices", "routes",
                                                 "volume", "corporate_actions", "day_quotes")
                      if k in coverage}
    price_coverage.update(action_gap_days=len(gaps), action_gap_pairs=sum(map(len, gaps.values())))
    return dict(comparison_id=root.name, scope=scope, ledger_verified=True, all_branches_traded=traded,
                stage="no_fills_in_one_or_more_branches" if not traded else
                      ("engineering_synthetic" if scope == "engineering" else "development_theory"),
                economic_acceptance=not blockers, blockers=sorted(blockers), branches=branches,
                common_coverage=report["common_coverage"], price_coverage=price_coverage)
