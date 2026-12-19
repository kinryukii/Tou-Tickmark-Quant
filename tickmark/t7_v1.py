"""Exact T7.4 finite target comparison and conservative next-batch authorization.

The caller owns decision-time evidence, permissions, the ledger and T6 priority.
All amounts are USD. Cash is already net of reservations. Shares still working
include unstarted commitments exactly once. No proposed sale supplies cash.
"""
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
from math import prod

from .account import Account, ZERO, lot_floor, number, positive
from .t7_position import _name, _number


def _strings(values):
    return {key: str(value) for key, value in values.items()}


@dataclass(frozen=True)
class _Position:
    held: Decimal
    buying: Decimal
    selling: Decimal
    price: Decimal
    buy_cost: Decimal
    step: Decimal
    lower: Decimal
    upper: Decimal
    direction: str | None

    @property
    def base(self):
        return self.held + self.buying - self.selling

    def restriction(self, quantity):
        if not self.lower <= quantity <= self.upper:
            return "permission"
        if (quantity > self.base and self.selling) or (quantity < self.base and self.buying):
            return "pending_conflict"


def _position(row):
    held = number(row["held"])
    buying, selling = number(row.get("pending_buy", 0)), number(row.get("pending_sell", 0))
    base = held + buying - selling
    lower, upper = number(row.get("lower", base)), number(row.get("upper", base))
    if selling > held or lower > upper:
        raise ValueError("Invalid pending sale or T7 permission bounds")
    price = positive(row["price"])
    return _Position(held, buying, selling, price, positive(row.get("buy_cost", price)),
                     positive(row.get("step", "0.000001")), lower, upper, row.get("direction"))


class _Budget:
    """Common linear constraints for terminal holdings and independent partial fills."""

    def __init__(self, rows, cash, equity_cap, direction_caps, scenarios):
        self.positions = {_name(a): _position(rows[a]) for a in sorted(rows)}
        self.base = {a: p.base for a, p in self.positions.items()}
        self.limits = {"cash": number(cash), "equity": number(equity_cap)}
        self.terms = {a: {"equity": p.price} for a, p in self.positions.items()}
        self.rates, self.sources = {}, {}
        charged = set()
        implicit_charge = False
        if direction_caps is not None:
            for direction, cap in direction_caps.items():
                self.limits["direction:" + _name(direction)] = number(cap)
            for a, p in self.positions.items():
                if p.direction not in direction_caps:
                    raise ValueError("Uncovered direction for " + a)
                self.terms[a]["direction:" + p.direction] = p.price
        for scenario in scenarios:
            key = "scenario:" + _name(scenario["id"])
            if key in self.limits or self.positions.keys() - scenario["losses"].keys():
                raise ValueError("Repeated or incomplete joint stress scenario")
            self.limits[key] = number(scenario["cap"])
            self.rates[key] = number(scenario.get("cost_rate", 0))
            source = _name(scenario.get("source_id", scenario["id"]))
            self.sources[key] = source
            if self.rates[key]:
                if charged and (implicit_charge or "source_id" not in scenario):
                    raise ValueError("Multiple risk charges require explicit source identities")
                implicit_charge = "source_id" not in scenario
                if source in charged:
                    raise ValueError("Duplicate risk charge for one underlying shock")
                charged.add(source)
            for a in self.positions:
                self.terms[a][key] = _number(scenario["losses"][a])

    def usage(self, target=None):
        """With no target, maximize each constraint over independently filling orders."""
        used = dict.fromkeys(self.limits, ZERO)
        for a, p in self.positions.items():
            if target is not None:
                used["cash"] += max(ZERO, target[a] - p.base) * p.buy_cost
            for key, coefficient in self.terms[a].items():
                if target is None:
                    q = p.held + (p.buying if coefficient > 0 else -p.selling)
                else:
                    q = target[a]
                used[key] += coefficient * q
        return used

    def gaps(self, used):
        return {k: used[k] - cap for k, cap in self.limits.items() if used[k] > cap}

    def risk(self, used):
        return sum((rate * max(ZERO, used[k]) for k, rate in self.rates.items()), ZERO)


def _candidates(positions, rows, valued):
    choices, trace, changes = {}, {}, {}
    for a, p in positions.items():
        row = rows[a]
        options, rejected = {p.base}, {}
        for field in ("suggested", "goal"):
            if row.get(field) is not None:
                options.add(number(row[field]))
        values = {}
        for quantity, value in (row.get("values") or {}).items():
            q = number(quantity)
            if q in values:
                raise ValueError("Repeated T7 valuation quantity")
            values[q] = _number(value)
        preferred = next((number(row[k]) for k in ("preferred", "goal", "suggested")
                          if row.get(k) is not None), p.base)
        changes[a] = {}
        for q in sorted(options):
            reason = p.restriction(q)
            if reason:
                rejected[str(q)] = reason
            elif not valued:
                # In the allocation proxy only, subtract the registered trade
                # friction from the dollar reduction in target error. Explicit
                # after-tax values already include their own execution costs.
                drag = number(row.get("buy_drag" if q > p.base else "sell_drag", 0))
                changes[a][q] = ((abs(p.base - preferred) - abs(q - preferred)) * p.price
                                 - abs(q-p.base) * drag)
            elif q == p.base:
                changes[a][q] = ZERO
            elif p.base in values and q in values:
                changes[a][q] = values[q] - values[p.base]
            else:
                changes[a][q] = None
        choices[a] = tuple(changes[a])
        trace[a] = dict(held=str(p.held), continuing=str(p.base),
                        suggested=None if row.get("suggested") is None else str(row["suggested"]),
                        goal=None if row.get("goal") is None else str(row["goal"]),
                        lower=str(p.lower), upper=str(p.upper), excluded=rejected,
                        changes={str(q): None if v is None else str(v) for q, v in changes[a].items()})
    return choices, trace, changes


def _tax_adjuster(rows, base, baseline):
    """Restore standalone tax debits and charge the account once per year.

    Each quantity's realized_delta_by_year is relative to continuing that holding.
    Values must already include its standalone tax change on the same baseline.
    Nonlinear effects are evaluated per scenario, never on an averaged P&L.
    """
    if baseline is None:
        if any("realized_delta_by_year" in row for row in rows.values()):
            raise ValueError("Missing common realized P&L basis")
        return None
    if not isinstance(baseline, dict) or not baseline:
        raise ValueError("Explicit year balances required, including zero")
    book = Account(0)
    def years(values):
        result = {}
        for k,v in values.items():
            y = str(k)
            if not y.isdigit() or len(y) != 4 or y in result:
                raise ValueError("Invalid realized P&L year")
            result[y] = _number(v)
        return result
    starting = years(baseline)
    book.realized_by_year = starting
    initial = book.capital_tax
    lookup = {}
    for name, row in rows.items():
        for quantity, amounts in row.get("realized_delta_by_year", {}).items():
            q = number(quantity)
            move = years(amounts)
            if (move.keys() != starting.keys() or (name, q) in lookup
                    or q == base[name] and any(move.values())):
                raise ValueError("Mismatched joint tax years, quantity or continuation")
            book.realized_by_year = {y:starting[y]+v for y,v in move.items()}
            lookup[name,q] = (move, book.capital_tax-initial)

    def correction(target, delta):
        combined, standalone = starting.copy(), ZERO
        for name in delta:
            item = lookup.get((name, target[name]))
            if item is None:
                return None
            move, extra = item
            standalone += extra
            for year, pnl in move.items():
                combined[year] += pnl
        book.realized_by_year = combined
        return standalone - (book.capital_tax-initial)
    return correction


def solve(rows, *, cash, equity_cap, direction_caps=None, scenarios=(), min_gain=0, tax_baseline=None,
          max_combinations=65536):
    """Select C over H (continuation when orders exist), S and W only.

    Each row supplies held, price, optional pending_buy/pending_sell, all-in
    buy_cost per share, lower/upper permissions (default locked), direction,
    suggested S and goal W. A values map gives *total* after-tax wealth by
    quantity on a common cash basis, after cost replacement and before joint
    risk. If supplied anywhere, unpriced changes cannot earn an economic score.
    Otherwise use the registered allocation-distance benchmark (preferred,
    falling back to W then S). No rank is treated as a return.

    Each scenario has id, signed losses per share, cap and optional cost_rate.
    Multiple priced shocks need distinct, explicit source_id values.
    For standalone tax-inclusive estimates pass tax_baseline and each option's
    realized_delta_by_year. Without those inputs no joint tax claim is made.
    Oversized grids use bounded, economically ordered one- and two-name moves.
    """
    if type(max_combinations) is not int or max_combinations < 1:
        raise ValueError("Invalid T7 enumeration budget")
    budget = _Budget(rows, cash, equity_cap, direction_caps, scenarios)
    valued = any(row.get("values") is not None for row in rows.values())
    choices, trace, changes = _candidates(budget.positions, rows, valued)
    count = prod(map(len, choices.values()))
    exact = count <= max_combinations
    threshold = number(min_gain)
    base = budget.base
    adjust = _tax_adjuster(rows, base, tax_baseline)
    if adjust and not valued:
        raise ValueError("Joint tax adjustment requires standalone after-tax values")
    original = budget.usage(base)
    gaps = budget.gaps(original)
    risk = budget.risk(original)
    continuing = all(q in choices[a] for a, q in base.items())
    evaluations = []
    best = repair = None

    def compare(target):
        nonlocal best, repair
        used = budget.usage(target)
        breaches = budget.gaps(used)
        cost = budget.risk(used)
        delta = {a: q - base[a] for a, q in target.items() if q != base[a]}
        turnover = sum((abs(d) * budget.positions[a].price for a, d in delta.items()), ZERO)
        unpriced = [a for a in delta if changes[a][target[a]] is None]
        value = None if unpriced else sum((changes[a][target[a]] for a in delta), ZERO)
        credit = adjust(target, delta) if adjust and value is not None else ZERO
        if valued and not adjust and sum(d < 0 for d in delta.values()) > 1:
            # Multiple sales can offset taxable gains. Standalone after-tax values
            # alone do not identify their combined account value.
            credit = None
        if credit is None:
            value = None
        elif value is not None:
            value += credit
        gain = None if value is None else value - (cost - risk)
        reasons = list(breaches)
        if credit is None:
            reasons.append("missing_joint_tax_evidence")
        if unpriced:
            reasons.append("missing_value")
        if gaps and any(d > 0 for d in delta.values()):
            reasons.append("reduce_only")
        if delta and continuing and not gaps and gain is not None and gain <= threshold:
            reasons.append("minimum_gain")
        evaluations.append(dict(targets=_strings(target), usage=_strings(used),
                                gaps=_strings(breaches), risk_cost=str(cost),
                                tax_adjustment=None if not adjust or credit is None else str(credit),
                                value_change=None if value is None else str(value),
                                gain=None if gain is None else str(gain),
                                unpriced=unpriced, excluded=reasons))
        if not reasons:
            key = (gain, -turnover)
            if best is None or key > best[0]:
                best = key, target
        # A partial repair can never be reported as an optimal, feasible solution.
        if (gaps and delta and all(d < 0 for d in delta.values()) and breaches != gaps
                and all(v <= gaps.get(k, ZERO) for k, v in breaches.items())):
            key = (-sum(breaches.values(), ZERO), -turnover)
            if repair is None or key > repair[0]:
                repair = key, target

    if exact:
        for combination in product(*choices.values()):
            compare(dict(zip(choices, combination)))
    else:
        # Rank moves by a common marginal objective, then by capital consumption.
        # Never credit hypothetical sale proceeds. The exact comparison remains the oracle.
        seed = {a: min(options, key=lambda q: abs(q - base[a])) for a, options in choices.items()}
        compare(seed)
        def priority(move):
            a,q = move
            p = budget.positions[a]
            used = budget.usage({**seed, a:q})
            v = changes[a][q]
            return (v is None, budget.risk(used) - risk - (v or ZERO),
                    used["cash"], used["equity"], abs(q-base[a])*p.price, a, q)
        moves = sorted(((a,q) for a,opts in choices.items() for q in opts if q != seed[a]),
                       key=priority)
        for a,q in moves:
            prior = (best or repair or (None, seed))[1]
            compare({**prior, a:q})
        # Try exchanges against the incumbent, including a sell and a buy
        # that improve only together. Bound the extra trace for large panels.
        incumbent = (best or repair or (None, seed))[1]
        relevant = list(dict.fromkeys(a for a,q in moves))[:12]
        for i,a in enumerate(relevant):
            for b in relevant[i+1:]:
                for qa in choices[a]:
                    if qa == incumbent[a]:
                        continue
                    for qb in choices[b]:
                        if qb != incumbent[b]:
                            compare({**incumbent, a:qa, b:qb})
    if best:
        status, targets = ("optimal" if exact else "fallback"), best[1]
    elif repair:
        status, targets = "reduce_only", repair[1]
    else:
        status, targets = "infeasible", base
    final = budget.usage(targets)
    return dict(status=status, targets=_strings(targets), limits=_strings(budget.limits),
                binding_constraints=sorted(k for k,cap in budget.limits.items() if final[k] >= cap),
                risk_sources=budget.sources,
                tax_basis="joint_per_year" if adjust else "standalone_values" if valued else "allocation_proxy",
                objective="after_tax_value" if valued else "allocation_distance",
                candidates=trace, combinations=count, max_combinations=max_combinations,
                exact=exact, evaluations=evaluations, initial_gaps=_strings(gaps),
                gaps=_strings(budget.gaps(budget.usage(targets))))


def batches(rows, targets, *, cash, equity_cap, direction_caps=None, scenarios=()):
    """Authorize only the next independently fillable batch for approved G.

    Recompute after a confirmed fill, cancellation or fresh decision. For each
    linear cap, adverse directions can fill in full and beneficial directions
    can remain completely unfilled. The resulting bound covers every subset
    and every fractional fill, including working and not-yet-started orders.
    """
    budget = _Budget(rows, cash, equity_cap, direction_caps, scenarios)
    if targets.keys() != budget.positions.keys():
        raise ValueError("T7 targets must cover exactly the reviewed positions")
    before = budget.usage()
    worst = before.copy()
    gaps = budget.gaps(before)
    quantities, deferred, barriers = {}, {}, {}
    for a, p in budget.positions.items():
        q = number(targets[a])
        delta = q - p.base
        need = abs(delta)
        restrictions = []
        quantity = lot_floor(need, p.step)
        if quantity < need:
            restrictions.append("precision")
        reason = p.restriction(q)
        if reason or (gaps and delta > 0):
            quantity = ZERO
            restrictions.append(reason or "reduce_only")
        sign = 1 if delta > 0 else -1
        costs = {k: sign * v for k, v in budget.terms[a].items() if sign * v > 0}
        if delta > 0:
            costs["cash"] = p.buy_cost
        for key, per_share in costs.items():
            room = max(ZERO, budget.limits[key] - worst[key])
            if need * per_share > room:
                restrictions.append(key)
                quantity = min(quantity, lot_floor(room / per_share, p.step))
                if quantity * per_share > room:
                    quantity -= p.step
        for key, per_share in costs.items():
            worst[key] += quantity * per_share
        quantities[a], deferred[a] = quantity, need - quantity
        if deferred[a]:
            barriers[a] = restrictions
    if any(deferred.values()):
        status = "partial" if any(quantities.values()) else "blocked"
    else:
        status = "ready" if any(quantities.values()) else "idle"
    return dict(status=status, quantities=_strings(quantities), deferred=_strings(deferred),
                barriers=barriers, limits=_strings(budget.limits), before=_strings(before),
                worst_case=_strings(worst), gaps=_strings(gaps),
                next_review="confirm_fill_or_cancellation_and_recompute" if barriers else None)
