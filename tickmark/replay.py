"""One USD ledger for scheduled opens and T7-authorized intraday execution."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal as D

from .account import (Account, COST_SCENARIOS, EXECUTION_MODELS, PRICE_ONLY, VOLUME_CAPPED,
                      ONE, ZERO, BPS, lot_floor, number, positive, sleeve_budgets)


def _utc(value):
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        raise ValueError("account timestamps require an explicit timezone")
    return dt.astimezone(timezone.utc)


def _execution_report(value, earliest, cutoff):
    """No order outcome may be used on or beyond the exclusive development cutoff."""
    confirmed = _utc(value)
    if confirmed < earliest:
        raise ValueError("execution report precedes its completed window")
    if confirmed.date().isoformat() >= cutoff:
        raise ValueError("execution report reaches the exclusive cutoff")
    return confirmed


def _values(snapshot):
    return {k: float(v) for k, v in snapshot.items() if isinstance(v, D)}


def position_receipt(project, scope, run_id, *, cutoff="2026-01-01"):
    """Authenticate the T7 recipe and its development cutoff before opening row payloads."""
    import re

    from . import data, storage, t7_position

    if not isinstance(run_id, str) or not re.fullmatch("[0-9a-f]{64}", run_id):
        raise ValueError("invalid T7 publication ID")
    limit = data._day(cutoff)
    if scope not in ("engineering", "development") or limit > data.HARD_STOP:
        raise ValueError("invalid T7 publication scope or development cutoff")
    receipt = storage.read(project.path("results", scope, "t7_position", run_id, "receipt.json"))
    keys = ("schema", "methods", "budget_modes", "cutoff", "delivery_id", "implementation")
    if "scope" in receipt:
        if receipt["scope"] != scope:
            raise ValueError("T7 publication belongs to a different scope")
        keys += ("scope", "available_at_basis", "dynamic_budget_policy")
    recipe = {key: receipt.get(key) for key in keys}
    if (receipt.get("run_id") != run_id or receipt.get("schema") != t7_position.SCHEMA
            or storage.digest(recipe) != run_id or data._day(receipt["cutoff"]) > limit):
        raise ValueError("T7 publication does not match its frozen development recipe")
    return receipt


def iter_position_targets(project, scope, run_id, *, cutoff="2026-01-01", account_id=None,
                          variant=None, expected_sha256=None):
    """Admit the T7 recipe and hash the target file before yielding any matching row."""
    import hashlib
    import json

    from . import t7_position

    if variant is not None and variant not in t7_position.VARIANTS:
        raise ValueError("unknown T7 target variant")
    receipt = position_receipt(project, scope, run_id, cutoff=cutoff)
    if expected_sha256 is not None and receipt.get("sha256") != expected_sha256:
        raise ValueError("T7 publication checksum differs from the frozen reference")
    path = project.path("results", scope, "t7_position", run_id, "targets.jsonl")
    scoped = "scope" in receipt
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt.get("sha256"):
            raise ValueError("T7 published target checksum mismatch")
        stream.seek(0)
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("invalid T7 publication row")
            if account_id is not None and row.get("account_id") != account_id:
                continue
            if variant is not None and row.get("variant") != variant:
                continue
            clock = _utc(row.get("as_of"))
            if (row.get("scope", None if scoped else scope) != scope or row.get("run_id") != run_id
                    or row.get("delivery_id") != receipt["delivery_id"]
                    or clock.date().isoformat() >= receipt["cutoff"]):
                raise ValueError("T7 published decision is outside its frozen identity or cutoff")
            available = row.get("available_at", None if scoped else row["as_of"])
            if _utc(available) > clock:
                raise ValueError("T7 allocation was unavailable at the decision")
            selected = row.get("variant")
            if selected not in t7_position.VARIANTS or row.get("method") != selected.split("_", 1)[1]:
                raise ValueError("T7 method does not match its published variant")
            sources = row.get("sources")
            if not isinstance(sources, dict) or not all(
                    isinstance(sources.get(k), str) and sources[k].strip() for k in t7_position.SOURCES):
                raise ValueError("T7 publication is missing upstream provenance")
            t7_position.validate_target(row, account_id=row.get("account_id"), decision_at=clock.isoformat())
            yield row


def replay_t7_publication(predictions, sample_meta, tape, *, project, scope, run_id,
                          account_id, variant, initial_cash, scenario, expected_sha256=None,
                          cutoff="2026-01-01", execution_model=VOLUME_CAPPED, execution=None, t4_runtime=None):
    """Replay exactly one frozen T7 account/variant on its matching decision panel."""
    selected = iter_position_targets(project, scope, run_id, account_id=account_id, variant=variant,
                                     cutoff=cutoff, expected_sha256=expected_sha256)
    return replay_scores(predictions, sample_meta, tape, initial_cash=initial_cash, scenario=scenario,
                         position_targets=selected, account_id=account_id, target_variant=variant,
                         execution_model=execution_model, execution=execution, cutoff=cutoff, t4_runtime=t4_runtime)


def _position_panel(targets, decisions, account_id, variant):
    from . import t7_position

    if not isinstance(variant, str) or variant not in t7_position.VARIANTS:
        raise ValueError("select exactly one T7 budget and stock-weighting variant")
    panel = {}
    run_ids = set()
    for target in targets:
        if not isinstance(target, dict) or target.get("variant") != variant:
            raise ValueError("T7 account replay received another target variant")
        at = _utc(target.get("as_of"))
        if at not in decisions or at in panel:
            raise ValueError("duplicate T7 decision or unmatched decision clock")
        t7_position.validate_target(target, account_id=account_id, decision_at=at.isoformat())
        if target["method"] != variant.split("_", 1)[1]:
            raise ValueError("T7 method does not match the selected variant")
        if "available_at" in target and _utc(target["available_at"]) > at:
            raise ValueError("T7 allocation was unavailable at the decision")
        eligible = {row["asset"] for row in decisions[at] if row["eligible"]}
        if target["asset_weights"].keys() != eligible:
            raise ValueError("T7 weights must cover exactly the eligible decision assets")
        panel[at] = target
        run_ids.add(target.get("run_id"))
    if panel.keys() != decisions.keys() or len(run_ids) != 1:
        raise ValueError("missing T7 decision or mixed T7 run identities")
    return panel


def replay_scores(predictions, sample_meta, tape, *, initial_cash, scenario, passive=None,
                  sector_neutral=False, position_targets=None, account_id=None, target_variant=None,
                  fee_bps_override=None, execution_model=VOLUME_CAPPED, execution=None, cutoff=None, t4_runtime=None):
    """Equal USD sleeves among eligible positive scores; uncovered/negative securities target zero.

    Complete decision panels and the most recent known marks determine target shares. Subsequent
    opens price executions. Price-only replay assumes the submitted quantity is available at
    the quote, subject to the same order and ledger rules. Settlements follow supplied clocks.
    """
    from . import data
    cutoff = min(data.HARD_STOP, data._day(cutoff) if cutoff is not None else data.HARD_STOP)
    if execution:
        cutoff = min(cutoff, data._day(execution["cutoff"]))
        execution = dict(execution, cutoff=cutoff)
    if t4_runtime is not None:
        from . import t4_routing
        if not execution or execution["timing"] != t4_routing.GROUPED:
            raise ValueError("T4 runtime requires grouped minute execution")
    if execution and (position_targets is None or execution_model != VOLUME_CAPPED):
        raise ValueError("Minute execution requires an approved T7 plan and volume evidence")
    if execution_model not in EXECUTION_MODELS:
        raise ValueError("unknown replay execution model")
    if execution_model == PRICE_ONLY and position_targets is None:
        raise ValueError("price-only replay requires a frozen T7 allocation")
    price_only = execution_model == PRICE_ONLY
    if position_targets is None and (account_id is not None or target_variant is not None):
        raise ValueError("T7 account and variant require position targets")
    if position_targets is not None and (passive is not None or sector_neutral):
        raise ValueError("T7 position targets already define the entire allocation")
    if passive not in (None, "SPY", "QQQ"):
        raise ValueError("unknown passive benchmark")
    from . import t7_position
    costs = (t7_position.POSITION_COSTS if position_targets is not None else COST_SCENARIOS)[scenario]
    theory = None
    if target_variant in t7_position.THEORY_VARIANTS:
        if execution is not None:
            raise ValueError("A scheduled T7 account cannot switch to minute execution")
        from . import t7_theory
        theory = t7_theory.History()
    if fee_bps_override is not None:
        costs = {**costs, "fee_bps": str(number(fee_bps_override))}
    ledger = Account(positive(initial_cash))
    split = defaultdict(list)
    bars = defaultdict(list)
    decisions = defaultdict(list)
    due = defaultdict(list)
    times = set()
    seen = set()
    ends = []
    for row in predictions:
        key = row["sample_id"]
        if key in seen:
            raise ValueError("duplicate account input sample")
        seen.add(key)
        if row["fold"] == 0 or not row.get("model_ready", True):
            continue
        decision, earliest, end = (_utc(row[k]) for k in ("decision_at", "available_at", "end_at"))
        if not decision < earliest <= end or end.date().isoformat() >= cutoff:
            raise ValueError("invalid development account clock")
        asset = row["asset"]
        meta = sample_meta[key]
        eligible = meta["trade_eligible"]
        if sector_neutral and eligible and not meta.get("sector"):
            raise ValueError("sector-neutral allocation needs the effective sector of each eligible stock")
        if not isinstance(eligible, bool):
            raise ValueError("trade eligibility must be explicit")
        score = row.get("prediction")
        if score is not None and not D(str(score)).is_finite():
            raise ValueError("non-finite account score")
        decisions[decision].append(dict(sample_id=key, asset=asset, prediction=score,
                                        fold=row["fold"], decision_at=decision.isoformat(),
                                        eligible=eligible, sector=meta.get("sector"), earliest=earliest,
                                        missing_reason=row.get("missing_reason") or ""))
        ends.append(end)
    if seen != set(sample_meta):
        raise ValueError("prediction and frozen sample metadata coverage differ")
    if not decisions:
        raise ValueError("no non-warmup evaluation folds available")
    position_panel = (_position_panel(position_targets, decisions, account_id, target_variant)
                      if position_targets is not None else None)
    start, stop = min(decisions), max(ends)
    times.update(decisions)
    times.update(row["earliest"] for rows in decisions.values() for row in rows)
    times.update((start, stop))
    seen_bars = set()
    unverified_opening_volume = False
    prior_marks, publications, split_history = {}, [], defaultdict(list)
    exit_only = set()
    for bar in tape:
        at = _utc(bar["at"])
        if at <= stop and bar.get("price") is not None and bar["currency"] == "USD" and bar["price_basis"] == "as_traded":
            if not bar.get("known_at"):
                raise ValueError("quoted observations require an explicit known_at")
            known = _utc(bar["known_at"])
            if known < at:
                raise ValueError("quote publication precedes its observation")
            if known <= stop and (not theory or bar["kind"] == "close"):
                publications.append((known, at, bar["asset"], positive(bar["price"])))
                if theory and bar.get("carry_only"):
                    exit_only.add((bar["asset"], at))
            ratio = positive(bar.get("split_ratio") or 1)
            if bar["kind"] == "open" and ratio != ONE:
                split_history[bar["asset"]].append((at, ratio))
        if at < start:
            asset = bar["asset"]
            if (bar.get("price") is not None and bar["currency"] == "USD" and
                    bar["price_basis"] == "as_traded" and
                    (asset not in prior_marks or at >= prior_marks[asset][0])):
                prior_marks[asset] = (at, positive(bar["price"]))
            continue
        if at > stop:
            continue
        asset, kind = bar["asset"], bar["kind"]
        if (at, asset, kind) in seen_bars or kind not in ("open", "close"):
            raise ValueError("duplicate or unknown tape event")
        seen_bars.add((at, asset, kind))
        if bar["currency"] != "USD" or bar["price_basis"] != "as_traded":
            raise ValueError("account tape needs USD as-traded prices")
        bars[at].append(bar)
        times.add(at)
        if kind != "open":
            continue
        if theory and not price_only and bar.get("volume_admission") is False:
            unverified_opening_volume = True
        settle = bar.get("settle_at")
        if settle:
            when = _utc(settle)
            if when < at:
                raise ValueError("settlement precedes execution")
            if when <= stop:
                times.add(when)
        ratio = positive(bar.get("split_ratio") or 1)
        dividend = number(bar.get("dividend_per_share") or 0)
        if ratio != ONE or dividend:
            if _utc(bar["ex_at"]) != at:
                raise ValueError("corporate action needs an explicit ex-open")
            pay = _utc(bar["pay_at"]) if dividend else None
            if pay is not None:
                if pay < at:
                    raise ValueError("payment precedes ex-date")
                if pay <= stop:
                    times.add(pay)
            split[at].append((asset, ratio, dividend, pay, bar))
    publications.sort()
    pub_index = 0
    published, published_at = {}, {}
    factors = {}
    for asset, events in split_history.items():
        factor = ONE
        clocks, cumulative = [], []
        for event_at, ratio in sorted(events):
            factor *= ratio
            clocks.append(event_at)
            cumulative.append(factor)
        factors[asset] = (clocks, cumulative)

    def known_price(asset, when):
        if asset not in published:
            return None
        quote_at, price = published[asset]
        if asset not in factors:
            return price
        clocks, cumulative = factors[asset]
        quoted, current = bisect_right(clocks, quote_at), bisect_right(clocks, when)
        return price * (cumulative[quoted - 1] if quoted else ONE) / (cumulative[current - 1] if current else ONE)

    marks = {asset: price for asset, (_, price) in prior_marks.items()}
    mark_at = {asset: when for asset, (when, _) in prior_marks.items()}
    active = {}
    trace, curve, annotated, plans = [], [], [], []
    reasons = Counter()
    seq = 0
    turnover = ZERO
    capacity_gap = ZERO
    missing_volume = 0
    peak = positive(initial_cash)
    drawdown = ZERO
    max_weight = ZERO
    stamped_events = []
    passive_started = False
    execution_confirmed_at = start
    unconfirmed_orders = set()
    scheduled = defaultdict(list)
    intended_orders = fills = 0
    slip_rate, fee_rate = (number(costs[k]) / BPS for k in ("slippage_bps", "fee_bps"))

    def next_id(prefix):
        nonlocal seq
        seq += 1
        return f"{prefix}-{seq}"

    def record(event):
        if event is not None:
            stamped_events.append(dict(event, at=at.isoformat()))
            if theory and event["type"] == "fill":
                theory.fill(ledger, event, at)

    def apply(kind, **fields):
        event = dict(id=next_id(kind), type=kind, **fields)
        ledger.apply(event)
        record(event)
        return event["id"]

    def note(intent, status, **extra):
        row = {k: intent.get(k) for k in ("sample_id", "asset", "prediction", "decision_at", "fold")}
        target = intent.get("quantity")
        row.update(at=at.isoformat(), target=None if target is None else float(target),
                   decision_reference_price=intent.get("decision_reference_price"),
                   decision_price_at=intent.get("decision_price_at"),
                   order_id=None, fill_id=None, execution_price=None, status=status)
        if position_panel is not None:
            proposal = position_panel[_utc(intent["decision_at"])]
            row.update(t7_variant=target_variant, t7_run_id=proposal.get("run_id"),
                       target_weight=float(proposal["asset_weights"].get(intent["asset"], 0)),
                       target_cash_weight=float(proposal["cash_weight"]))
        if intent.get("plan_id"):
            leg = intent["leg"]
            row.update(plan_id=intent["plan_id"], planned_side=leg["side"],
                       planned_quantity=leg["planned_quantity"], plan_reason=leg["reason"],
                       remaining_quantity=str(intent["remaining"]), split_factor=str(intent["split_factor"]))
        row.update(extra)
        trace.append(row)
        annotated.append(row)
        reasons[status] += 1

    def release():
        for kind, fields in due.pop(at, []):
            apply(kind, **fields)

    windows = None
    if execution:
        from . import m4_intraday
        windows = m4_intraday.Windows(execution, sample_meta, ledger, costs, scenario, stop, note,
                                       apply, record, next_id, due, t4_runtime=t4_runtime)
    for at in (windows.timeline(times) if windows else sorted(times)):
        annotated.clear()
        release()
        current_bars = bars.get(at, ())
        for asset, ratio, dividend, pay, bar in split.get(at, ()):
            owns_asset = ledger.positions.get(asset, ZERO) != ZERO
            if ratio != ONE:
                if owns_asset:
                    apply("split", asset=asset, ratio=str(ratio))
                    if windows:
                        windows.inventory.split(asset, ratio)
                    if theory:
                        theory.inventory.split(asset, ratio)
                if asset in marks:
                    marks[asset] /= ratio
                intent = active.get(asset)
                if intent and intent.get("quantity") is not None:
                    intent["quantity"] *= ratio
                if intent and intent.get("plan_id"):
                    intent["remaining"] *= ratio
                    intent["split_factor"] *= ratio
            if dividend and owns_asset:
                category = bar.get("dividend_category")
                tax_fields = {"category": category}
                if category != "us_ordinary_treaty":
                    if bar.get("withholding_rate") is None:
                        raise ValueError("missing dividend tax category/rate")
                    tax_fields["withholding_rate"] = str(bar["withholding_rate"])
                right = apply("dividend_right", asset=asset, per_share=str(dividend), **tax_fields)
                due[pay].append(("dividend_pay", {"right_id": right}))
        release()
        opened = {}
        for bar in current_bars:
            if bar.get("price") is None:
                continue
            marks[bar["asset"]] = positive(bar["price"])
            mark_at[bar["asset"]] = at
            if bar["kind"] == "open":
                opened[bar["asset"]] = bar

        # A known alert attached to an existing plan outranks simultaneous routine approval.
        if windows and windows.overnight:
            windows.overnight.observe(at, current_bars, active)
        if windows and at in windows.alerts:
            windows.protect(at, active)

        # The historical ledger records fills at the economic window. A strategy may use their effect
        # on positions and cash only when that window's execution evidence is available.
        decision_due = at in decisions and (not passive or not passive_started)
        if theory and at in decisions:
            theory.session += 1
        if decision_due and at < execution_confirmed_at:
            if not windows:
                if position_panel is not None:
                    for intent in active.values():
                        if not intent["closed"]:
                            note(intent, "superseded_unconfirmed", confirmed_at=execution_confirmed_at.isoformat())
                active = {}
            for row in decisions[at]:
                note(row, "unconfirmed_execution_state", confirmed_at=execution_confirmed_at.isoformat())
        if decision_due and at >= execution_confirmed_at:
            while pub_index < len(publications) and publications[pub_index][0] <= at:
                known, observed, asset, value = publications[pub_index]
                if asset not in published or observed >= published[asset][0]:
                    published[asset] = (observed, value)
                    published_at[asset] = known
                pub_index += 1
            rows = sorted(decisions[at], key=lambda r: r["asset"])
            if len({r["asset"] for r in rows}) != len(rows):
                raise ValueError("multiple decisions for one asset in the same panel")
            first_exec = min(r["earliest"] for r in rows)
            if passive:
                rows = [dict(asset=passive, decision_at=at.isoformat(), earliest=first_exec,
                             prediction=None, eligible=True, sample_id=None, fold=rows[0]["fold"])]
                passive_started = True
            previous = active
            active = windows.retain(previous, rows, at) if windows else {}
            if not windows:
                for intent in previous.values():
                    if not intent.get("closed"):
                        note(intent, "superseded_unfilled" if intent.get("seen_open") else "no_execution_quote")
            present = {r["asset"] for r in rows}
            for asset, qty in sorted(ledger.positions.items()):
                if qty and asset not in present:
                    rows.append(dict(asset=asset, eligible=False, prediction=None, decision_at=at.isoformat(),
                                     earliest=first_exec, sample_id=None, fold=rows[0]["fold"],
                                     missing_reason="left_universe"))
            if position_panel is not None:
                from . import t7_plan

                references = {}
                if theory:
                    theory.carry_only = {a for a,(ts,_) in published.items() if (a,ts) in exit_only}
                for row in rows:
                    asset = row["asset"]
                    price = known_price(asset, at)
                    if price is not None and (not theory or published[asset][0].date() == at.date()):
                        references[asset] = {"price": str(price), "available_at": published_at[asset].isoformat()}
                plan = t7_plan.make_plan(position_panel[at], ledger, account_id=account_id,
                                         decision_at=at.isoformat(), account_available_at=at.isoformat(),
                                         references=references, fee_bps=costs["fee_bps"],
                                         slippage_bps=costs["slippage_bps"],
                                         precision=execution["rules"]["precision"] if windows else "0.000001",
                                         review=(windows.review(rows, at, active) if windows else
                                                 theory.review(position_panel[at], at, costs["slippage_bps"])
                                                 if theory else None))
                plans.append(plan)
                for row in rows:
                    asset = row["asset"]
                    leg = plan["legs"].get(asset)
                    if leg is None:
                        if row["eligible"] or ledger.positions.get(asset, ZERO):
                            raise ValueError("T7 plan omits an eligible or held asset")
                        note(row, "not_trade_eligible", plan_id=plan["plan_id"])
                        continue
                    ref = leg["reference_price"]
                    target = leg["target_quantity"]
                    intent = dict(row, plan_id=plan["plan_id"], leg=leg, split_factor=ONE,
                                  remaining=number(leg["planned_quantity"]), seen_open=False,
                                  closed=leg["side"] == "hold",
                                  quantity=None if target is None else number(target),
                                  decision_reference_price=None if ref is None else float(ref),
                                  decision_price_at=published[asset][0].isoformat() if ref is not None else None)
                    if windows and asset in active:
                        note(intent, "continued_existing_plan", continued_plan=active[asset]["plan_id"])
                        continue
                    active[asset] = intent
                    if windows:
                        windows.monitor(intent, at)
                    if intent["closed"]:
                        status = ("missing_decision_reference" if leg["reason"] in
                                  ("missing_holdings_reference", "missing_reference") else "t7_hold")
                        note(intent, status)
                    else:
                        intended_orders += 1
                        if windows:
                            windows.submit(intent, at)
                        else:
                            scheduled[row["earliest"]].append(intent)
            else:
                decision_marks = {asset: known_price(asset, at) for asset, qty in ledger.positions.items() if qty}
                nav = ledger.snapshot(decision_marks)["nav_after_tax"]
                tradable = [r for r in rows if r["eligible"]]
                scores = {r["asset"]: (1 if passive else r["prediction"]) for r in tradable}
                sectors = {r["asset"]: r["sector"] for r in tradable} if sector_neutral and not passive else None
                budgets = sleeve_budgets(scores, max(ZERO, nav), sectors)
                for r in rows:
                    asset = r["asset"]
                    budget = budgets.get(asset, ZERO)
                    reference = known_price(asset, at)
                    qty = lot_floor(budget / (reference * (ONE + slip_rate) * (ONE + fee_rate)), "0.000001") if budget and reference else ZERO
                    intent = dict(r, quantity=qty, closed=False, seen_open=False,
                                  decision_reference_price=float(reference) if reference else None,
                                  decision_price_at=published[asset][0].isoformat() if reference else None)
                    active[asset] = intent
                    if qty != ledger.positions.get(asset, ZERO):
                        intended_orders += 1
                        scheduled[r["earliest"]].append(intent)
                    if budget and reference is None:
                        intent["closed"] = True
                        note(intent, "missing_decision_reference")
                    elif not budget:
                        if r.get("missing_reason") == "left_universe":
                            status = "left_universe"
                        elif not r["eligible"]:
                            status = "not_trade_eligible"
                        elif r["prediction"] is None:
                            status = "missing_score_cash"
                        else:
                            status = "nonpositive_score_cash"
                        note(intent, status)
                        if ledger.positions.get(asset, ZERO) == ZERO:
                            intent["closed"] = True

        for intent in scheduled.pop(at, []):
            if active.get(intent["asset"]) is intent and not intent["closed"] and intent["asset"] not in opened:
                note(intent, "missing_scheduled_open")
                if theory:
                    intent["closed"] = True
        if windows:
            windows.execute(at, active)
            if windows.confirmed:
                execution_confirmed_at = max(execution_confirmed_at, windows.confirmed)
        executions = []
        for asset, bar in (() if windows else sorted(opened.items())):
            intent = active.get(asset)
            # The once-per-decision scheduled proxy never renews a cancelled remainder.
            if (not intent or intent["closed"] or at < intent["earliest"]
                    or (theory and at != intent["earliest"])):
                continue
            if at < execution_confirmed_at:
                note(intent, "unconfirmed_execution_state", confirmed_at=execution_confirmed_at.isoformat())
                continue
            intent["seen_open"] = True
            if intent.get("plan_id"):
                if bar.get("carry_only") and intent["leg"]["side"] == "buy":
                    note(intent, "carry_only_cannot_enter")
                    intent["closed"] = True
                    continue
                executions.append((intent["leg"]["side"] == "buy", asset, intent, bar))
                continue
            delta = intent["quantity"] - ledger.positions.get(asset, ZERO)
            if not delta:
                intent["closed"] = True
                note(intent, "target_unchanged")
            else:
                executions.append((delta > ZERO, asset, intent, bar))
        # Reserve cash and commit every order before matching or observing available capacity.
        submitted = []
        for is_buy, asset, intent, bar in sorted(executions, key=lambda x: (x[0], x[1])):
            reference = marks[asset]
            quantity_before = ledger.positions.get(asset, ZERO)
            if intent.get("plan_id"):
                leg = intent["leg"]
                quantity = intent["remaining"]
                limit = positive(leg["limit_price"]) / intent["split_factor"]
                # Submit the frozen remaining instruction in current split units, or record a rejection.
                reserve = quantity * limit * (ONE + fee_rate)
                if ((is_buy and reserve > ledger.available_cash) or
                        (not is_buy and quantity > quantity_before - ledger.working(asset, "sell")) or
                        lot_floor(quantity, leg["precision"]) != quantity):
                    note(intent, "plan_execution_constraint")
                    continue
                order = dict(id=next_id("order"), type="order", asset=asset, side=leg["side"],
                             quantity=str(quantity), limit_price=str(limit), fee_bps=str(costs["fee_bps"]),
                             plan_id=intent["plan_id"], split_factor=str(intent["split_factor"]))
                ledger.apply(order)
            else:
                limit = reference * (ONE + slip_rate if is_buy else ONE - slip_rate)
                order = ledger.order_for_target(next_id("order"), asset, intent["quantity"], limit,
                                                fee_bps=costs["fee_bps"])
            if order is None:
                note(intent, "funding_or_lot_limit")
                continue
            record(order)
            submitted.append((is_buy, asset, intent, bar, reference, order, quantity_before))
        for is_buy, asset, intent, bar, reference, order, quantity_before in submitted:
            # A separately timed execution report can establish earlier availability than the daily tape.
            report_at = _execution_report(bar.get("fill_report_at") or bar["known_at"], at, cutoff)
            execution_confirmed_at = max(execution_confirmed_at, report_at)
            oid = order["id"]
            if report_at > stop:
                # Stop scheduling, preserving the live order and its cash/stock reservation.
                unconfirmed_orders.add(oid)
                intent["closed"] = True
                note(intent, "unconfirmed_execution_state", order_id=oid, confirmed_at=report_at.isoformat())
                continue
            volume = None if price_only else bar.get("volume")
            volume_missing = volume is None and not price_only
            fill = None
            plan_link = {"plan_id": intent["plan_id"]} if intent.get("plan_id") else {}
            price_blocked = False
            if plan_link:
                actual_price = reference * (ONE + slip_rate if is_buy else ONE - slip_rate)
                limit = positive(order["limit_price"])
                price_blocked = actual_price > limit if is_buy else actual_price < limit
            if volume_missing:
                missing_volume += 1
            else:
                fill = ledger.simulate_fill(next_id("fill"), oid, reference, volume, at.year,
                                            precision=intent.get("leg", {}).get("precision", "0.000001"),
                                            window_id=None if price_only else at.isoformat(),
                                            execution_model=execution_model, **costs)
            link = dict(order_id=oid, ordered_quantity=float(order["quantity"]), side=order["side"])
            if fill:
                fills += 1
                record({**fill, **plan_link})
                quantity, price = D(fill["quantity"]), D(fill["price"])
                turnover += quantity * price
                link.update(fill_id=fill["id"], filled_quantity=float(quantity), execution_price=float(price),
                            reference_price=float(reference), fee=float(fill["fee"]))
                if not is_buy:
                    if not bar.get("settle_at"):
                        raise ValueError("sell requires observed or contracted settlement time")
                    due[_utc(bar["settle_at"])].append(("settle", {"fill_id": fill["id"], **plan_link}))
            remaining = ledger.orders[oid].open_quantity
            if remaining:
                if volume is not None and not price_blocked:
                    capacity_gap += remaining * reference
                apply("cancel_request", order_id=oid, **plan_link)
                apply("cancel_confirm", order_id=oid, final_filled=str(ledger.orders[oid].filled), **plan_link)
            if plan_link:
                intent["remaining"] -= ledger.orders[oid].filled
                intent["closed"] = intent["remaining"] == ZERO
                missed = ZERO
            else:
                intent["closed"] = ledger.positions.get(asset, ZERO) == intent["quantity"]
                missed = abs(intent["quantity"] - quantity_before) - D(order["quantity"])
            link.update(capacity_gap_quantity=float(remaining) if volume is not None and not price_blocked else None,
                        funding_or_rounding_gap_quantity=float(missed))
            status = "filled" if intent["closed"] else ("partial" if fill else "unfilled")
            if price_blocked:
                status = "outside_planned_limit"
            note(intent, "missing_execution_volume" if volume_missing else status, **link)
            if theory:
                intent["closed"] = True
        release()
        if at not in times and not annotated:
            continue
        snap = ledger.snapshot(marks)
        nav = snap["nav_after_tax"]
        if at not in times:
            for row in annotated:
                row["nav_after_tax"] = float(nav)
            continue
        peak = max(peak, nav)
        drawdown = max(drawdown, (peak - nav) / peak)
        weights = [qty * marks[s] / nav for s, qty in ledger.positions.items() if qty and nav > 0]
        concentration = max(weights, default=ZERO)
        max_weight = max(max_weight, concentration)
        stale = [s for s, qty in ledger.positions.items() if qty and mark_at[s] < at]
        point = dict(at=at.isoformat(), **_values(snap), max_asset_weight=float(concentration),
                     stale_held_assets=sorted(stale))
        if position_panel is not None:
            point["equity_weight"] = float(sum(weights, ZERO))
        curve.append(point)
        for row in annotated:
            row["nav_after_tax"] = float(nav)
    for intent in active.values():
        if not intent.get("closed"):
            note(intent, "terminal_unfilled" if intent.get("seen_open") else "no_execution_quote")
            trace[-1]["nav_after_tax"] = float(nav)
    if windows:
        unconfirmed_orders.update(windows.unconfirmed_orders)
        if any(order.open_quantity and oid not in unconfirmed_orders for oid, order in ledger.orders.items()):
            raise ValueError("Unclosed intraday order at end of replay")
        turnover, capacity_gap, fills, missing_volume = windows.turnover, windows.gap, windows.fills, windows.missing
        intended_orders += windows.protective_orders
    if Account.replay(initial_cash, stamped_events).snapshot(marks) != snap:
        raise RuntimeError("replayed event ledger differs at terminal marks")
    mean_nav = sum(float(p["nav_after_tax"]) for p in curve) / len(curve)
    # Last valuation on each UTC date avoids overweighting settlement timestamps in cash statistics.
    daily = {p["at"][:10]: p for p in curve}.values()
    cash_weights = [p["available_cash"] / p["nav_after_tax"] for p in daily if p["nav_after_tax"] > 0]
    issues = sorted(k for k in m4_intraday.BLOCKED if reasons[k]) if windows else []
    if reasons["unconfirmed_execution_state"] and not windows:
        issues.append("unconfirmed_execution_state")
    if reasons["missing_decision_reference"]:
        issues.append("missing_decision_reference")
    if reasons["missing_scheduled_open"] or reasons["no_execution_quote"]:
        issues.append("missing_execution_quote")
    if unverified_opening_volume:
        issues.append("unverified_opening_volume")
    if missing_volume:
        issues.append("missing_execution_volume")
    if passive and not fills:
        issues.append("passive_no_fills")
    if curve[-1]["stale_held_assets"]:
        issues.append("missing_terminal_mark")
    if issues:
        evaluation_status = "not_evaluable"
    elif fills:
        evaluation_status = "evaluable"
    else:
        evaluation_status = "evaluable_unfilled" if intended_orders else "evaluable_cash"
    extra = {}
    if windows:
        legs = [leg for plan in plans for leg in plan["legs"].values()]
        extra = dict(timing=execution["timing"], timing_methods=dict(windows.methods), t4_usage=windows.usage(),
                     batch_outcomes=dict(windows.outcomes), timing_reasons=dict(windows.routing),
                     routes=[dict(side=k[0], quantity=k[1], group=k[2] or None, method=k[3],
                                  reason=k[4], count=n) for k,n in sorted(windows.routes.items())],
                     shadow_orders=sum("shadow" in leg["review"] for leg in legs),
                     holding_reviews=sum(leg["review"]["holding_review"] is not None for leg in legs),
                     unpriced_orders=sum(leg["side"] != "hold" and leg["review"]["risk"] != "emergency"
                                         and leg["review"].get("estimate") is None for leg in legs))
        if windows.overnight:
            extra["t6_protection"] = windows.overnight.summary()
    return dict(metrics=dict(**_values(snap), **extra, initial_cash=float(initial_cash),
                             evaluation_status=evaluation_status, evaluation_issues=issues,
                             unconfirmed_orders=sorted(unconfirmed_orders),
                             intended_orders=intended_orders, trade_fill_count=fills,
                             max_drawdown=float(drawdown), turnover_notional=float(turnover),
                             turnover_ratio=float(turnover) / mean_nav if mean_nav > 0 else None,
                             max_concentration=float(max_weight),
                             mean_available_cash_fraction=sum(cash_weights) / len(cash_weights) if cash_weights else None,
                             execution_model=execution_model,
                             capacity_shortfall_notional=None if price_only else float(capacity_gap),
                             missing_volume_windows=None if price_only else missing_volume,
                             status_counts=dict(reasons), terminal_stale_assets=curve[-1]["stale_held_assets"],
                             first_decision=start.isoformat(), end_at=stop.isoformat(), replay_verified=True),
                trace=trace, journal=stamped_events, curve=curve, plans=plans)
