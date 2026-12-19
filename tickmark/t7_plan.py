"""Translate one T7 target into feasible orders using the shared USD account rules."""
from . import account, storage, t7_position

SCHEMA = "t7-trade-plan-v1"


def make_plan(target, ledger, *, account_id, decision_at, account_available_at, references,
              fee_bps=0, slippage_bps=0, precision="0.000001", execution_limits=None, review=None):
    """Pure planning against a confirmed account. The caller owns submission and fills."""
    stamp = t7_position._stamp
    clock = stamp(decision_at)
    t7_position.validate_target(target, account_id=account_id, decision_at=clock)
    issued = stamp(target.get("available_at", target["as_of"]))
    account_at = stamp(account_available_at)
    if max(issued, account_at) > clock:
        raise ValueError("T7 target or account became available after the decision")
    if not isinstance(references, dict) or (execution_limits is not None and not isinstance(execution_limits, dict)):
        raise ValueError("expected per-asset decision-time references and limits")
    limits = {} if execution_limits is None else execution_limits
    fee, slip = account.number(fee_bps), account.number(slippage_bps)
    if slip >= account.BPS:
        raise ValueError("invalid planning slippage")
    default_step = account.positive(precision)
    # A flat name in a T6 observation period still needs a review even after leaving the target.
    monitored = {a for a, info in review.inputs.items()
                 if (info.get("protection") or {}).get("release_id")} if review is not None else set()
    assets = sorted(set(target["asset_weights"]) | {a for a, q in ledger.positions.items() if q}
                    | set(ledger.working_assets) | monitored)
    prices, trading = {}, {}
    for asset in assets:
        quote = references.get(asset)
        if quote is not None:
            if not isinstance(quote, dict) or stamp(quote.get("available_at")) > clock:
                raise ValueError("T7 reference was unavailable at decision")
            if quote.get("price") is not None:
                prices[asset] = account.positive(quote["price"])
        restriction = limits.get(asset, {})
        if asset in limits:
            if (not isinstance(restriction, dict) or stamp(restriction.get("available_at")) > clock
                    or set(restriction) - {"available_at", "tradable", "max_buy_qty", "max_sell_qty", "precision"}):
                raise ValueError("invalid or future T7 execution limit")
        tradable = restriction.get("tradable", True)
        if not isinstance(tradable, bool):
            raise ValueError("invalid T7 tradability flag")
        trading[asset] = dict(tradable=tradable, precision=account.positive(restriction.get("precision", default_step)),
                              max_buy_qty=account.number(restriction["max_buy_qty"]) if "max_buy_qty" in restriction else None,
                              max_sell_qty=account.number(restriction["max_sell_qty"]) if "max_sell_qty" in restriction else None)
    missing_held = sorted(asset for asset, qty in ledger.positions.items() if qty and asset not in prices)
    nav = None if missing_held else ledger.snapshot(prices)["nav_after_tax"]
    if nav is not None and nav < 0:
        raise ValueError("T7 cannot allocate a negative account NAV")
    if review is not None:
        review.bind_account(account_id, ledger)
    cash = (ledger.available_cash if review is None else
            review.funds(ledger, nav, prices, target.get("equity_limit", 1), fee))
    planning_budget = cash
    unavailable = set(target.get("unavailable_assets", ()))
    legs = {}
    # Stable stock order allocates scarce cash. A suggested sale never replenishes this cash balance.
    for asset in assets:
        weight = t7_position._weight(target["asset_weights"].get(asset, 0))
        held = ledger.positions.get(asset, account.ZERO)
        buying, selling = ledger.working(asset, "buy"), ledger.working(asset, "sell")
        effective = held + buying - selling
        ref, terms = prices.get(asset), trading[asset]
        step = terms["precision"]
        goal = None if nav is None or (weight and ref is None) else (
            account.lot_floor(nav * weight / ref, step) if weight else account.ZERO)
        if review is not None:
            goal, assessment = review.proposal(asset, goal, held, effective, step,
                                               nominated=asset in target["asset_weights"]
                                               and asset not in unavailable)
        leg = dict(target_weight=str(weight), target_quantity=None if goal is None else str(goal),
                   held_quantity=str(held), pending_buy=str(buying), pending_sell=str(selling),
                   reference_price=None if ref is None else str(ref), side="hold", planned_quantity="0",
                   limit_price=None, precision=str(step), reason="at_target")
        if review is not None:
            leg["review"] = assessment
        legs[asset] = leg
        if goal is None or (ref is None and goal != effective):
            leg["reason"] = "missing_holdings_reference" if missing_held else "missing_reference"
            continue
        if goal == effective:
            continue
        if not terms["tradable"]:
            leg["reason"] = "not_tradable"
            continue
        buy = goal > effective
        cap = terms["max_buy_qty" if buy else "max_sell_qty"]
        limit = ref * (account.ONE + (slip if buy else -slip) / account.BPS)
        if review is not None and assessment["risk"] == "emergency":
            limit = review.limit(asset, limit)
        side, qty = ledger.feasible_order(asset, goal, limit, fee, step, available_cash=cash, quantity_limit=cap)
        if not qty:
            leg["reason"] = "opposite_order_working" if (selling if buy else buying) else "funding_lot_or_execution_limit"
            continue
        if review is not None and not review.approve(asset, leg, ref, side, qty):
            continue
        leg.update(side=side, planned_quantity=str(qty), limit_price=str(limit),
                   reason="target_delta" if qty == abs(goal-effective) else "constrained")
        if side == "buy":
            cash -= qty * limit * (account.ONE + fee / account.BPS)
    status = "missing_holdings_reference" if missing_held else (
        "incomplete_references" if any(leg["reason"] == "missing_reference" for leg in legs.values()) else "planned")
    result = dict(schema=SCHEMA, account_id=account_id, decision_at=clock, account_available_at=account_at,
                  target_available_at=issued, target_id=storage.digest(target), run_id=target.get("run_id"),
                  variant=target.get("variant"), scope=target.get("scope"), delivery_id=target.get("delivery_id"),
                  status=status,
                  missing_holdings_reference=missing_held, nav_after_tax=None if nav is None else str(nav),
                  available_cash=str(ledger.available_cash), remaining_planning_cash=str(cash),
                  reference_inputs_id=storage.digest({a: references.get(a) for a in assets}),
                  execution_limits_id=storage.digest({a: limits[a] for a in assets if a in limits}),
                  fee_bps=str(fee), slippage_bps=str(slip), legs=legs)
    if review is not None:
        result["planning_budget"] = str(planning_budget)
        review.finish(result)
    return {**result, "plan_id": storage.digest(result)}


def validate_delivery(policy, sources):
    if (not isinstance(policy, dict) or policy.get("account_source") != sources["account"]
            or set(policy) != {"account_source", "reference_source", "execution_source", "fee_bps", "slippage_bps", "precision"}):
        raise ValueError("invalid T7 frozen planning contract")
    for key in ("reference_source", "execution_source"):
        t7_position._name(policy[key])
    account.number(policy["fee_bps"])
    if account.number(policy["slippage_bps"]) >= account.BPS:
        raise ValueError("invalid planning slippage")
    account.positive(policy["precision"])


def read_inputs(row, policy, clock):
    """Rebuild only identified, already-known events with the shared Account implementation."""
    state = row.get("plan_inputs")
    if (not isinstance(state, dict) or state.get("account_id") != row["account_id"]
            or any(state.get(k) != policy[k] for k in ("account_source", "reference_source", "execution_source"))):
        raise ValueError("T7 plan inputs must match frozen account and sources")
    available = t7_position._stamp(state.get("available_at"))
    if available > clock:
        raise ValueError("T7 plan inputs became available after the frozen input clock")
    events = state.get("events")
    if not isinstance(events, list):
        raise ValueError("T7 planning needs a frozen account event history")
    ledger = account.Account(state["initial_cash"])
    previous = None
    for item in events:
        at, known = (t7_position._stamp(item.get(k)) for k in ("at", "available_at"))
        if not at <= known <= available or (previous is not None and at < previous):
            raise ValueError("invalid planning event order or availability")
        ledger.apply(item["event"])
        previous = at
    refs, restrictions = state["references"], state["execution_limits"]
    if not isinstance(refs, dict) or not isinstance(restrictions, dict):
        raise ValueError("T7 plan data must include reference and execution limit maps")
    for entry in [*refs.values(), *restrictions.values()]:
        if not isinstance(entry, dict) or t7_position._stamp(entry.get("available_at")) > available:
            raise ValueError("T7 quote or limit exceeds frozen delivery availability")
    return ledger, dict(account_id=row["account_id"], decision_at=row["as_of"], account_available_at=available,
                        references=refs, execution_limits=restrictions, fee_bps=policy["fee_bps"],
                        slippage_bps=policy["slippage_bps"], precision=policy["precision"])
