"""Scheduled, development-only T7 account. Economic prices come from M4, never T3 ranks."""
from . import account, storage, t7_position, t7_review, t7_v1
from .account import ZERO, ONE, BPS, number, lot_floor

HOLDING = "t5_scheduled_five_closes_v1"
STOP = "t6_bound_cost_stop_close_v1"


def validate(manifest):
    p = manifest["theory"]
    if (set(p) != {"budgets", "equity_limit", "direction_limit", "loss_limit", "shock",
                   "stop_loss", "hold_sessions", "cooldown", "rebalance", "max_grid"}
            or "planning" in manifest or "dynamic_budget_policy" in manifest
            or manifest["sources"]["T6"] != STOP or not p["budgets"]
            or type(p["rebalance"]) is not bool or p["hold_sessions"] != 5
            or any(type(p[k]) is not int or p[k] <= 0 for k in ("hold_sessions", "max_grid", "cooldown"))):
        raise ValueError("Invalid scheduled theoretical account")
    equity = t7_position._weight(manifest["fixed_equity_budget"])
    budgets = [t7_position._weight(v) for v in p["budgets"].values()]
    if (sum(budgets, ZERO) != equity or equity > t7_position._weight(p["equity_limit"])
            or max(budgets) > t7_position._weight(p["direction_limit"])
            or any(not t7_position._weight(p[k]) for k in ("shock","stop_loss","loss_limit"))):
        raise ValueError("Inconsistent stock, sector or loss budget")


def context(delivery, row):
    p = delivery["theory"]
    if (not set(row["sectors"].values()) <= p["budgets"].keys()
            or number(row["equity_budget"]) != number(delivery["fixed_equity_budget"])):
        raise ValueError("Direction or allocation changed after freeze")
    return dict(theory=p, directions=row["sectors"], equity_limit=p["equity_limit"],
                selection_id=storage.digest(row), selection=row.get("selection", {}))


class History:
    """Derived from actual fills only. The journal owns money, positions and basis."""
    def __init__(self):
        self.inventory = t7_review.Inventory()
        self.entry, self.direction, self.blocked = {}, {}, {}
        self.carry_only = set()
        self.session = 0
        self.policy = None

    def fill(self, ledger, event, at):
        a = ledger.orders[event["order_id"]].asset
        self.inventory.fill(ledger, event, at)
        if ledger.positions.get(a, ZERO):
            self.entry.setdefault(a, self.session)
        else:
            self.entry.pop(a, None)
            if self.inventory.risk.get(a) == "observe":
                self.blocked[a] = self.session + self.policy["cooldown"]

    def review(self, target, at, slip):
        p = target["theory"]
        if self.policy is not None and self.policy != p:
            raise ValueError("T7 account policy changed during replay")
        self.policy = p
        self.direction.update(target["directions"])
        return Scheduled(self, target, at, number(slip))


class Scheduled(t7_review.Review):
    """One common cash/quantity approval path for the simple rule and joint V1."""
    def __init__(self, state, target, at, slip):
        p = target["theory"]
        super().__init__(state.inventory, at, dict(rebalance=p["rebalance"], equity_limit=p["equity_limit"]),
                         t7_review.OFF, {})
        self.state, self.target, self.policy, self.slip = state, target, p, slip
        self.info = {}
        self.audit = {"status": "missing_valuation"}

    def funds(self, ledger, nav, prices, equity_limit=1, fee=0):
        p, t, state = self.policy, self.target, self.state
        cash = super().funds(ledger, nav, prices, equity_limit, fee)
        rows, desired = {}, {}
        for a in sorted(set(t["asset_weights"]) | {k for k,v in ledger.positions.items() if v} |
                        set(ledger.working_assets)):
            held = ledger.positions.get(a, ZERO)
            buy, sell = ledger.working(a,"buy"), ledger.working(a,"sell")
            base = held + buy - sell
            weight = number(t["asset_weights"].get(a, 0))
            if not (held or weight or buy or sell) or a not in prices:
                continue
            price = prices[a]
            step = number(self.rules["precision"])
            w = lot_floor(nav * weight / price, step) if nav is not None else None
            age = state.session - state.entry.get(a, state.session) if held else 0
            emergency = held > 0 and held * price <= ledger.basis[a] * (ONE-number(p["stop_loss"]))
            if emergency and self.inventory.risk.get(a) != "emergency":
                self.inventory.state(a, dict(state="emergency", available_at=self.at.isoformat(),
                                                event_id="bound-stop-"+self.at.isoformat()), held, self.at)
            if a in state.blocked and state.session >= state.blocked[a]:
                self.inventory.state(a, dict(state="recover", available_at=self.at.isoformat(),
                                              evidence_id="completed-cooldown"), held, self.at)
                del state.blocked[a]
            risk = self.inventory.risk.get(a, "normal")
            due = age >= p["hold_sessions"]
            s = ZERO if due else held
            if risk == "emergency" or due:
                proposed, reason = ZERO, "t6_emergency" if risk == "emergency" else "scheduled_exit"
            elif risk == "observe" or self.inventory.recovered.get(a) == self.at:
                proposed, reason = base, "observation"
            elif nav is None or a in state.carry_only:
                proposed, reason = base, "valuation_or_exit_only"
            elif not weight or a in t.get("unavailable_assets", ()):
                proposed, reason = base, "no_entry_nomination"
            elif held and not p["rebalance"]:
                proposed, reason = base, "retain_existing"
            elif held and w > base:
                proposed, reason = base, "no_independent_add"
            else:
                proposed, reason = w, "allocation"
            if buy or sell:
                proposed, reason = base, "working_order"
            direction = state.direction[a]
            forced = reason == "t6_emergency"
            # For ordinary expiry S competes with H. W can only adjust an
            # existing position if rebalancing is both allowed and triggered.
            permitted_w = w if not held or p["rebalance"] else None
            cost = price*(ONE+self.slip/BPS)*(ONE+fee/BPS)
            proceeds = price*(ONE-self.slip/BPS)*(ONE-fee/BPS)
            rows[a] = dict(held=held, goal=permitted_w, suggested=ZERO if forced else s, preferred=proposed,
                           price=price, direction=direction, step=step, pending_buy=buy, pending_sell=sell,
                           buy_cost=cost, buy_drag=cost-price, sell_drag=price-proceeds,
                           lower=min(base,proposed), upper=proposed if forced else max(base,proposed))
            desired[a] = proposed
            self.info[a] = dict(source=reason, risk=risk, age=age, direction=direction, suggested=str(s))
        if nav is None:
            # No portfolio sizing on stale marks. Previously authorized exits of
            # priced holdings still reduce gross and common-down exposure.
            for a, detail in self.info.items():
                detail.update(combined=str(desired[a]), allowed=str(desired[a]))
            self.audit.update(mode="priced_exits_only", missing=sorted(
                a for a,q in ledger.positions.items() if q and a not in prices))
            return ZERO
        limits = dict(cash=cash, equity_cap=nav*number(p["equity_limit"]),
                      direction_caps={k:nav*number(p["direction_limit"]) for k in p["budgets"]},
                      scenarios=[dict(id="common_down",cap=nav*number(p["loss_limit"]),
                                      losses={a:r["price"]*number(p["shock"]) for a,r in rows.items()})])
        if t["variant"] == "v1_equal":
            audit = t7_v1.solve(rows, **limits, max_combinations=p["max_grid"])
            desired = {a:number(q) for a,q in audit["targets"].items()}
        else:
            audit = dict(status="direct", targets={a:str(q) for a,q in desired.items()})
        for a, detail in self.info.items():
            if detail["source"] == "t6_emergency":
                desired[a] = ZERO
        batch = t7_v1.batches(rows, desired, **limits)
        for a, detail in self.info.items():
            r = rows[a]
            base = r["held"] + r["pending_buy"] - r["pending_sell"]
            allowed = number(batch["quantities"][a])
            detail.update(combined=str(desired[a]), allowed=str(base + (allowed if desired[a]>base else -allowed)))
        self.audit = dict(audit, batch=batch)
        return cash

    def proposal(self, asset, goal, held, effective, step, *, nominated=True):
        detail = self.info.get(asset, dict(source="unavailable" if goal is None else "no_nomination",
                                          risk=self.inventory.risk.get(asset, "normal"),
                                          combined=str(effective), allowed=str(effective)))
        allowed = number(detail["allowed"]) if (goal is not None or asset in self.info) else None
        return allowed, dict(detail, initial=None if goal is None else str(goal), holding_review=None,
                             alternatives=None, previous_approved=str(self.inventory.approved.get(asset, held)))

    def finish(self, result):
        super().finish(result)
        result.update(t5_policy=HOLDING, t6_policy=STOP, portfolio_review=self.audit)
