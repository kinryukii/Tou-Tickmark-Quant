"""Common account review. T5 values inventory, T6 constrains exposure, T7 alone approves orders."""
from . import account, storage, t4_routing as timing, t7_position

OFF = "follow_t7_plan_without_hold_extension_v1"
VALUE = "t5_remaining_value_v1"


def rules(values):
    result = dict(rebalance=True, allow_add=False, equity_limit="1", cash_buffer="0",
                  minimum_notional="0", minimum_change="0", precision="0.000001",
                  require_estimate=False, minimum_gain_usd="0", require_new_evidence=False)
    if not isinstance(values, dict) or values.keys() - result.keys():
        raise ValueError("Unknown portfolio execution rule")
    result.update(values)
    for name in ("rebalance", "allow_add", "require_estimate", "require_new_evidence"):
        if type(result[name]) is not bool:
            raise ValueError("Explicit portfolio switches required")
    for name in ("equity_limit", "cash_buffer"):
        t7_position._weight(result[name])
    for name in ("minimum_notional", "minimum_change", "minimum_gain_usd"):
        account.number(result[name])
    account.positive(result["precision"])
    return result


class Inventory:
    """The account journal is authoritative. This index only tracks decision history and Q."""
    def __init__(self):
        self.cycles, self.risk, self.suggestions, self.approved = {}, {}, {}, {}
        self.events, self.stops, self.exits, self.evidence = {}, {}, {}, {}
        self.observed, self.recovered = {}, {}

    def fill(self, ledger, fill, at, deadline=None):
        order = ledger.orders[fill["order_id"]]
        asset = order.asset
        if order.side == "buy":
            cycle = self.cycles.setdefault(asset, dict(first_fill=at.isoformat(), deadline=deadline,
                                                      acquired=account.ZERO))
            cycle["acquired"] += account.positive(fill["quantity"])
        if asset in self.cycles:
            self.cycles[asset]["last_fill"] = at.isoformat()
        held = ledger.positions.get(asset, account.ZERO)
        if held == 0:
            self.cycles.pop(asset, None)
            self.exits[asset] = at
        if self.risk.get(asset) == "emergency" and held <= self.stops.get(asset, {}).get("target", 0):
            self.risk[asset] = "observe"
            self.observed[asset] = at
            self.stops.pop(asset, None)

    def split(self, asset, ratio):
        if asset in self.cycles:
            self.cycles[asset]["acquired"] *= ratio
        if asset in self.approved:
            self.approved[asset] *= ratio
        if asset in self.stops:
            self.stops[asset]["target"] *= ratio
            if self.stops[asset]["limit"] is not None:
                self.stops[asset]["limit"] /= ratio

    def state(self, asset, signal, held, at):
        previous = self.risk.get(asset, "normal")
        if not signal:
            return previous
        known = timing.instant(signal["available_at"])
        if known > at:
            raise ValueError("T6 event not available at decision")
        action = signal["state"]
        if action == "emergency":
            event = (asset, signal.get("event_id") or signal["available_at"])
            identity = storage.digest(signal)
            if event in self.events:
                if self.events[event] != identity:
                    raise ValueError("T6 event was changed after confirmation")
                return previous
            amount = held if signal.get("quantity") in (None, "all") else account.positive(signal["quantity"])
            limit = account.positive(signal["limit_price"]) if signal.get("limit_price") is not None else None
            prior = self.stops.get(asset, {})
            target = min(prior.get("target", held), max(account.number(signal.get("minimum_remaining", 0)),
                                                          held - amount))
            self.events[event] = identity
            if target < held:
                self.stops[asset] = dict(target=target, limit=limit or prior.get("limit"), event_id=event[1])
                previous = "emergency"
            else:
                self.stops.pop(asset, None)
                previous = "observe"
        elif action == "observe":
            if previous != "emergency":
                previous = "observe"
        elif action == "recover":
            if (previous == "emergency" or not signal.get("evidence_id")
                    or asset in self.observed and known <= self.observed[asset]):
                raise ValueError("T6 cannot release an outstanding emergency or recover without evidence")
            self.recovered[asset] = known
            previous = "normal"
        elif action != "normal":
            raise ValueError("Unknown T6 state")
        if previous == "observe" and action in ("emergency", "observe"):
            self.observed[asset] = max(known, self.observed.get(asset, known))
        self.risk[asset] = previous
        return previous


def validate_protection(binding, at):
    """Validate a T7 pre-approval both at release binding and at actual account review."""
    if (timing.instant(binding["available_at"]) > at or not binding["rule_id"]
            or binding["trigger"] not in ("open", "intraday")):
        raise ValueError("T6 requires a pre-approved protection rule")
    if binding["quantity"] != "all":
        account.positive(binding["quantity"])
    account.positive(binding["limit_price"])


def protective_leg(inventory, ledger, asset, original, event, at, factor):
    """Resolve one previously authorized T6 event. Only confirmed, uncommitted shares are available."""
    binding = original["review"]["protection"]
    if (not binding or not event["event_id"] or event["rule_id"] != binding["rule_id"]
            or timing.instant(event["available_at"]) > at or event["asset"] != asset):
        raise ValueError("Unbound or premature protective action")
    if (asset, event["event_id"]) in inventory.events:
        raise ValueError("Duplicate protective event")
    amount = binding["quantity"]
    if amount != "all":
        amount = str(account.positive(amount)*factor)
    limit = account.positive(binding["limit_price"]) / factor
    held = ledger.positions.get(asset, account.ZERO)
    signal = dict(state="emergency", event_id=event["event_id"], available_at=event["available_at"],
                  quantity=amount, limit_price=str(limit))
    if "minimum_remaining" in binding:
        signal["minimum_remaining"] = str(account.number(binding["minimum_remaining"]) * factor)
    state = inventory.state(asset, signal, held, at)
    if state == "observe":
        return None
    target = inventory.stops[asset]["target"]
    side, qty = ledger.feasible_order(asset, target, limit, precision=original["precision"])
    if side != "sell" or not qty:
        return None
    inventory.approved[asset] = target
    review = dict(risk=state, source="t6_emergency", event_id=event["event_id"], protection=binding)
    return dict(side=side, planned_quantity=str(qty), target_quantity=str(target),
                precision=original["precision"], limit_price=str(limit), review=review, reason="t6_emergency")


def holding_snapshot(account_id, asset, ledger, cycle, commitment=None):
    """Bind a T5 valuation to the confirmed cycle, tax state and outstanding orders."""
    if not account_id or not asset or not cycle or not ledger.positions.get(asset):
        raise ValueError("Missing T5 account or inventory cycle")
    if account.positive(cycle["acquired"]) < ledger.positions[asset]:
        raise ValueError("Inconsistent acquired quantity")
    working = {}
    if ledger.working_assets:
        working = {key: vars(order) for key, order in ledger.orders.items() if order.open_quantity}
    return storage.digest(dict(schema="t5-holding-snapshot-v1", account_id=account_id, asset=asset,
                               cycle=cycle, positions=ledger.positions, basis=ledger.basis,
                               realized=ledger.realized_by_year, cash=ledger.cash,
                               receivables=ledger.receivables, dividends=ledger.dividends,
                               working=working, commitment=commitment))


def advice(assessment, held, acquired, at, *, snapshot_id):
    """Compare alternatives on the same inventory snapshot. T5 does not submit a trade."""
    if not assessment or not held:
        return None
    if timing.instant(assessment["available_at"]) > at or not assessment["id"]:
        raise ValueError("Late or unidentified T5 inventory review")
    if not snapshot_id or assessment.get("snapshot_id") != snapshot_id:
        raise ValueError("Stale or unbound T5 holding snapshot; revalue against the current ledger")
    if account.positive(assessment["held"]) != held or held > acquired:
        raise ValueError("T5 review does not describe the confirmed inventory")
    options = {}
    for row in assessment["values"]:
        q = account.number(row["remaining"])
        if q > held or q in options:
            raise ValueError("Invalid T5 candidate quantity")
        options[q] = t7_position._number(row["net_value_usd"])
    if held not in options or account.ZERO not in options:
        raise ValueError("T5 must compare at least holding and liquidating")
    best = max(options, key=lambda q: (options[q], q))
    return dict(id=assessment["id"], snapshot_id=snapshot_id, remaining=str(best), decrease=str(held-best),
                gain_usd=str(options[best]-options[held]), acquired=str(acquired),
                exit_fraction=str(1-best/held), actual_cumulative_exit=str(1-held/acquired),
                suggested_cumulative_exit=str(1-best/acquired))


class Review:
    """One T7.4 review over a confirmed ledger. No simulated sale finances a purchase."""
    def __init__(self, inventory, at, gates, t5, inputs, *, commitments=None):
        if t5 not in (VALUE, OFF):
            raise ValueError("Unsupported T5 policy")
        self.inventory, self.at, self.rules = inventory, at, rules(gates)
        self.t5, self.inputs = t5, inputs
        self.commitments = commitments or {}
        self.applied, self.checked = {}, {}
        self.account_id, self.ledger = None, None

    def bind_account(self, account_id, ledger):
        self.account_id, self.ledger = account_id, ledger

    def funds(self, ledger, nav, prices, equity_limit=1, fee=0):
        if nav is None:
            return account.ZERO
        value = sum(q * prices[a] for a, q in ledger.positions.items() if q)
        committed = ledger.committed_buys
        ceiling = min(account.number(self.rules["equity_limit"]), t7_position._weight(equity_limit))
        waiting = sum((c["waiting"] * c["limit"] for c in self.commitments.values() if c["side"] == "buy"),
                      account.ZERO)
        room = nav * ceiling - value - committed - waiting
        cash = (ledger.available_cash - nav * account.number(self.rules["cash_buffer"])
                - waiting*(account.ONE+account.number(fee)/account.BPS))
        return max(account.ZERO, min(cash, room))

    def proposal(self, asset, goal, held, effective, step, *, nominated=True):
        info = self.inputs.get(asset, {})
        if info.keys()-{"candidate_present"} and timing.instant(info["available_at"]) > self.at:
            raise ValueError("Late T7 proposal inputs")
        risk = self.inventory.state(asset, info.get("risk"), held, self.at)
        cycle = self.inventory.cycles.get(asset)
        present = nominated and info.get("candidate_present", True)
        rebalance = self.rules["rebalance"] and info.get("rebalance_triggered", True)
        if type(present) is not bool or type(rebalance) is not bool:
            raise ValueError("Explicit nomination and rebalance flags required")
        binding = info.get("protection")
        if binding:
            validate_protection(binding, self.at)
        view = alternatives = None
        reason = "allocation"
        if risk == "emergency":
            candidate = min(effective, self.inventory.stops[asset]["target"])
            reason = "t6_emergency"
        else:
            candidate = goal
            if not present or (held and not rebalance):
                candidate, reason = effective, "retain_existing"
                if (self.rules["allow_add"] and present
                        and goal is not None and goal > effective):
                    candidate, reason = goal, "new_funds"
            if held and self.t5 == VALUE and info.get("holding"):
                assessment = info["holding"]
                key = (asset, assessment["id"])
                digest = storage.digest(assessment)
                if key in self.inventory.suggestions:
                    if self.inventory.suggestions[key] != digest:
                        raise ValueError("Changed repeated T5 suggestion")
                    reason = "previously_reviewed"
                else:
                    if (not cycle or timing.instant(cycle["first_fill"]) >= self.at
                            or timing.instant(assessment["available_at"]) < timing.instant(
                                cycle.get("last_fill", cycle["first_fill"]))):
                        raise ValueError("No matching prior acquisition cycle")
                    snapshot = holding_snapshot(self.account_id, asset, self.ledger, cycle,
                                                self.commitments.get(asset))
                    view = advice(assessment, held, cycle["acquired"], self.at, snapshot_id=snapshot)
                    self.checked[key] = digest
                    if view and account.number(view["decrease"]):
                        # Round the sale down, never sell beyond the proposed reduction.
                        candidate = held - account.lot_floor(account.number(view["decrease"]), step)
                        reason = "t5_value"
            if held and info.get("alternatives"):
                suggested = candidate if reason == "t5_value" else held
                candidate, reason, alternatives = self.compare(
                    info["alternatives"], held, suggested, goal, rebalance and present)
            if candidate is not None and candidate > effective:
                if self.inventory.recovered.get(asset) == self.at:
                    candidate, reason = effective, "await_independent_review"
                elif held and (not self.rules["allow_add"] or not info.get("entry_evidence_id")):
                    candidate, reason = effective, "add_not_permitted"
                elif held and asset in self.inventory.recovered:
                    issued = timing.instant(info.get("entry_evidence_at", info["available_at"]))
                    if not self.inventory.recovered[asset] < issued <= timing.instant(info["available_at"]):
                        candidate, reason = effective, "add_not_reviewed_after_recovery"
                elif asset in self.inventory.exits and not held:
                    entry = info.get("reentry")
                    after = max(self.inventory.exits[asset], self.inventory.recovered.get(asset, self.inventory.exits[asset]))
                    if (not entry or not entry["evidence_id"] or not after < timing.instant(entry["available_at"]) <= self.at):
                        candidate, reason = effective, "reentry_not_reviewed"
            if risk == "observe" and candidate is not None and candidate > effective:
                candidate, reason = effective, "t6_observation"
        if asset in self.commitments:
            candidate, reason = effective, "continue_existing_plan"
        prior = self.inventory.approved.get(asset)
        return candidate, dict(initial=None if goal is None else str(goal),
                               combined=None if candidate is None else str(candidate),
                               previous_approved=None if prior is None else str(prior),
                               risk=risk, protection=binding, holding_review=view, source=reason,
                               alternatives=alternatives, advice_id=(info.get("holding") or {}).get("id"),
                               cycle=None if not cycle else dict(cycle, acquired=str(cycle["acquired"])),
                               deadline=info.get("deadline"), inputs_id=storage.digest(info))

    def compare(self, choices, held, suggested, goal, rebalance):
        """Discrete T7.4 comparison of H, S and W, never the sum of two sell instructions."""
        feasible = {held: "retain_existing"}
        feasible.setdefault(suggested, "t5_value")
        if rebalance and goal is not None and (goal <= held or self.rules["allow_add"]):
            feasible.setdefault(goal, "allocation")
        scores = {}
        for option in choices:
            remaining = account.number(option["remaining"])
            if remaining in scores or timing.instant(option["available_at"]) > self.at:
                raise ValueError("Repeated or unavailable T7 option")
            scores[remaining] = (t7_position._number(option["after_tax_value_usd"])
                                 - account.number(option["risk_cost_usd"]))
        if held not in scores:
            raise ValueError("T7 must value the existing position")
        best = max(feasible.keys() & scores.keys(), key=lambda q: (scores[q], q == held, q))
        return best, feasible[best], dict(gain_usd=str(scores[best]-scores[held]),
                    values={str(q): str(v) for q,v in scores.items()}, feasible=[str(q) for q in sorted(feasible)])

    def limit(self, asset, default):
        return self.inventory.stops.get(asset, {}).get("limit") or default

    def approve(self, asset, leg, price, side, qty):
        note = leg["review"]
        if note["risk"] == "emergency":
            note["event_id"] = self.inventory.stops[asset]["event_id"]
            if side != "sell":
                raise ValueError("A protective exit cannot create a buy")
            return True
        info = self.inputs.get(asset, {})
        estimate = info.get("costs", {}).get(side)
        charge = timing.estimate(estimate, side, qty, self.at)
        amount = qty * price
        view = note["holding_review"]
        gain = view["gain_usd"] if note["source"] == "t5_value" else info.get("reference_gain_usd")
        if note["alternatives"]:
            gain = note["alternatives"]["gain_usd"]
        if abs(account.number(note["combined"]) - account.number(leg["held_quantity"])) != qty:
            gain = None  # Do not scale a full-exit forecast onto a clipped order.
        cost = None if charge is None else amount*charge/account.BPS
        old = account.number(info.get("baseline_cost_usd", 0))
        net = None
        if gain is not None and cost is not None:
            net = t7_position._number(gain) + t7_position._number(info.get("included_cost_delta_usd", 0)) - (cost-old)
        reason = None
        if qty < account.number(self.rules["minimum_change"]) or amount < account.number(self.rules["minimum_notional"]):
            reason = "below_trade_threshold"
        elif (self.rules["require_new_evidence"] and asset in self.inventory.approved and
              (not info.get("evidence_id") or self.inventory.evidence.get(asset) == info["evidence_id"])):
            reason = "no_new_evidence"
        elif (self.rules["require_estimate"] or account.number(self.rules["minimum_gain_usd"])) and net is None:
            reason = "missing_cost_or_value"
        elif net is not None and net <= account.number(self.rules["minimum_gain_usd"]):
            reason = "insufficient_net_gain"
        note.update(estimate=estimate if charge is not None else None,
                    execution_cost_usd=None if cost is None else str(cost),
                    estimated_gain_usd=None if net is None else str(net))
        if reason:
            leg["reason"] = reason
            note["shadow"] = dict(asset=asset, side=side, quantity=str(qty), price=str(price), reason=reason,
                                  available_at=self.at.isoformat(), forecast=note["estimate"])
            return False
        self.applied[asset] = info.get("evidence_id")
        return True

    def finish(self, result):
        dependencies, approvals = {}, {}
        for asset, leg in result["legs"].items():
            effective = account.number(leg["held_quantity"]) + account.number(leg["pending_buy"]) - account.number(leg["pending_sell"])
            if asset in self.commitments:
                prior = self.commitments[asset]
                effective += prior["waiting"] if prior["side"] == "buy" else -prior["waiting"]
                leg["review"].update(continued_plan=prior["plan_id"], waiting=str(prior["waiting"]))
            qty = account.number(leg["planned_quantity"])
            approved = effective + (qty if leg["side"] == "buy" else -qty)
            leg["review"]["approved"] = str(approved)
            if qty and leg["review"]["risk"] != "emergency" and "releases" in self.inputs.get(asset, {}):
                units = self.inputs[asset]["releases"]
                if not isinstance(units, list):
                    raise ValueError("T7 releases must be a list")
                total = account.ZERO
                last = self.at
                for i, unit in enumerate(units):
                    if (set(unit)-{"quantity", "release_at", "withdraw_at", "after_asset", "require_previous_fill"}
                            or timing.instant(unit["release_at"]) < last
                            or unit.get("after_asset") == asset
                            or type(unit.get("require_previous_fill", False)) is not bool
                            or (not i and unit.get("require_previous_fill"))):
                        raise ValueError("Invalid order release or dependency")
                    last = timing.instant(unit["release_at"])
                    if unit.get("withdraw_at") and timing.instant(unit["withdraw_at"]) < self.at:
                        raise ValueError("Withdrawal before T7 authorization")
                    quantity = account.positive(unit["quantity"])
                    if account.lot_floor(quantity, leg["precision"]) != quantity:
                        raise ValueError("T7 batch violates the account trade unit")
                    if "after_asset" in unit:
                        parent = unit["after_asset"]
                        if result["legs"].get(parent, {}).get("side") not in ("buy", "sell"):
                            raise ValueError("Unapproved T7 release dependency")
                        dependencies.setdefault(asset, set()).add(parent)
                    total += quantity
                if total > qty:
                    raise ValueError("Releases exceed approved quantity")
                leg["releases"] = units
            if qty or asset not in self.inventory.approved:
                approvals[asset] = approved
        # Only a completed prerequisite can release a dependent order.
        while dependencies:
            ready = [a for a, parents in dependencies.items() if parents.isdisjoint(dependencies)]
            if not ready:
                raise ValueError("Cyclic T7 batch dependencies")
            for asset in ready:
                del dependencies[asset]
        self.inventory.approved.update(approvals)
        self.inventory.suggestions.update(self.checked)
        self.inventory.evidence.update(self.applied)
        result.update(review_policy=self.rules, t5_policy=self.t5)
