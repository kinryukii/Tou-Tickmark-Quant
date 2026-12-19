"""USD long-only research ledger. Events use decimal strings and stable producer IDs."""
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR

D = Decimal
ZERO = D(0)
ONE = D(1)
BPS = D(10000)
VOLUME_CAPPED = "volume_capped"
PRICE_ONLY = "price_only"
EXECUTION_MODELS = (VOLUME_CAPPED, PRICE_ONLY)
COST_SCENARIOS = {
    "normal": {"slippage_bps": "5", "fee_bps": "1"},
    "high": {"slippage_bps": "20", "fee_bps": "2"},
}


def number(value, low=ZERO):
    value = D(str(value))
    if not value.is_finite() or value < low:
        raise ValueError("expected finite value >= " + str(low))
    return value


def positive(value):
    value = number(value)
    if value == 0:
        raise ValueError("expected a positive value")
    return value


def lot_floor(quantity, step):
    step = positive(step)
    return (quantity / step).to_integral_value(rounding=ROUND_FLOOR) * step


def sleeve_budgets(scores, budget, sectors=None, *, direction_budgets=None):
    """Allocate within each direction. Unfunded or empty directions leave their dollars in cash."""
    budget = number(budget)
    if direction_budgets is not None:
        if sectors is None or sum((number(x) for x in direction_budgets.values()), ZERO) > budget:
            raise ValueError("Direction weights require a mapping and cannot exceed the parent budget")
    if sectors is not None:
        groups = {}
        for asset, score in scores.items():
            groups.setdefault(sectors[asset], {})[asset] = score
        result = {}
        for key, members in groups.items():
            quota = budget / len(groups) if direction_budgets is None else direction_budgets.get(key, ZERO)
            result.update(sleeve_budgets(members, quota))
        return result
    selected = set()
    for asset, score in scores.items():
        if score is None:
            continue
        value = D(str(score))
        if not value.is_finite():
            raise ValueError("non-finite score")
        if value > 0:
            selected.add(asset)
    allocation = budget / len(selected) if selected else ZERO
    return {asset: allocation if asset in selected else ZERO for asset in scores}


def targets_from_scores(scores, prices, budget, precision="0.000001"):
    budgets = sleeve_budgets(scores, budget)
    return {asset: lot_floor(amount / positive(prices[asset]), precision) if amount else ZERO
            for asset, amount in budgets.items()}


@dataclass
class Order:
    asset: str
    side: str
    quantity: Decimal
    limit_price: Decimal
    fee_bps: Decimal
    filled: Decimal = ZERO
    cancel_requested: bool = False
    final_quantity: Decimal | None = None

    @property
    def open_quantity(self):
        ceiling = self.quantity if self.final_quantity is None else self.final_quantity
        return ceiling - self.filled

    @property
    def reserve(self):
        if self.side == "buy":
            return self.open_quantity * self.limit_price * (ONE + self.fee_bps / BPS)
        return ZERO


class Account:
    """Average-cost USD account. The caller supplies events in economic order."""

    def __init__(self, initial_cash):
        self.cash = number(initial_cash)
        self.positions = {}
        self.basis = {}
        self.orders = {}
        self._open_orders = {}
        self.receivables = {}
        self.dividends = {}
        self.realized_by_year = {}
        self.fees = ZERO
        self.slippage = ZERO
        self.withholding = ZERO
        self._journal = {}
        self._window_usage = {}

    @property
    def events(self):
        return deepcopy(list(self._journal.values()))

    @property
    def capital_tax(self):
        return sum((max(ZERO, pnl) * D("0.20") for pnl in self.realized_by_year.values()), ZERO)

    @property
    def available_cash(self):
        reserved = sum((order.reserve for group in self._open_orders.values() for order in group.values()), ZERO)
        return max(ZERO, self.cash - self.capital_tax - reserved)

    def working(self, asset, side):
        return sum((order.open_quantity for order in self._open_orders.get(asset, {}).values()
                    if order.side == side), ZERO)

    @property
    def committed_buys(self):
        """Open buy principal, excluding fees already included in the cash reserve."""
        return sum((o.open_quantity * o.limit_price for group in self._open_orders.values()
                    for o in group.values() if o.side == "buy"), ZERO)

    @property
    def working_assets(self):
        return tuple(self._open_orders)

    def feasible_order(self, asset, target, limit_price, fee_bps=0, precision="0.000001", *,
                       available_cash=None, quantity_limit=None):
        """Return a funded side and quantity without reserving cash or creating an order."""
        target, limit_price, fee_bps = number(target), positive(limit_price), number(fee_bps)
        buying, selling = self.working(asset, "buy"), self.working(asset, "sell")
        delta = target - (self.positions.get(asset, ZERO) + buying - selling)
        if delta == 0 or (delta < 0 and buying) or (delta > 0 and selling):
            return None, ZERO
        side = "buy" if delta > 0 else "sell"
        quantity = abs(delta)
        if side == "buy":
            cash = self.available_cash if available_cash is None else min(self.available_cash, number(available_cash))
            quantity = min(quantity, cash / (limit_price * (ONE + fee_bps / BPS)))
        if quantity_limit is not None:
            quantity = min(quantity, number(quantity_limit))
        return side, lot_floor(quantity, precision)

    def _close_if_done(self, order_id, order):
        group = self._open_orders.get(order.asset)
        if group is not None and not order.open_quantity:
            group.pop(order_id, None)
            if not group:
                del self._open_orders[order.asset]

    def order_for_target(self, order_id, asset, target, limit_price, fee_bps=0, precision="0.000001"):
        target, limit_price, fee_bps = number(target), positive(limit_price), number(fee_bps)
        existing = self._journal.get(order_id)
        if existing:
            if (existing["type"] != "order" or existing["asset"] != asset
                    or number(existing.get("target", -1)) != target
                    or positive(existing["limit_price"]) != limit_price
                    or number(existing["fee_bps"]) != fee_bps):
                raise ValueError("conflicting order ID")
            return dict(existing)
        side, quantity = self.feasible_order(asset, target, limit_price, fee_bps, precision)
        if not quantity:
            return None
        event = dict(id=order_id, type="order", asset=asset, side=side, target=str(target),
                     quantity=str(quantity), limit_price=str(limit_price), fee_bps=str(fee_bps))
        self.apply(event)
        return event

    def simulate_fill(self, fill_id, order_id, reference_price, volume, year, *,
                      participation="0.1", slippage_bps="5", fee_bps="1", precision="0.000001",
                      window_id=None, execution_model=VOLUME_CAPPED):
        """Simulate a fill at the quoted price and apply any measured window capacity."""
        if execution_model not in EXECUTION_MODELS:
            raise ValueError("unknown fill execution model")
        price_only = execution_model == PRICE_ONLY
        if price_only and (volume is not None or window_id is not None):
            raise ValueError("price-only fills cannot carry observed volume or a capacity window")
        existing = self._journal.get(fill_id)
        reference = positive(reference_price)
        if not price_only:
            volume = number(volume)
        rate, slip, fee = number(participation), number(slippage_bps), number(fee_bps)
        if rate > ONE or slip >= BPS:
            raise ValueError("invalid participation or slippage")
        order = self.orders[order_id]
        sign = ONE if order.side == "buy" else -ONE
        price = reference * (ONE + sign * slip / BPS)
        if existing:
            if (existing["type"] != "fill" or existing["order_id"] != order_id
                    or number(existing["reference_price"]) != reference
                    or number(existing["price"]) != price or int(existing["year"]) != int(year)
                    or number(existing["fee"]) != number(existing["quantity"]) * price * fee / BPS
                    or existing.get("execution_model", VOLUME_CAPPED) != execution_model
                    or existing.get("window_id") != window_id
                    or (window_id is not None and (number(existing["market_volume"]) != volume
                        or number(existing["participation"]) != rate))
                    or (not price_only and number(existing["quantity"]) > lot_floor(volume * rate, precision))):
                raise ValueError("conflicting fill ID")
            return dict(existing)
        if (price - order.limit_price) * sign > ZERO:
            return None
        if price_only:
            quantity = lot_floor(order.open_quantity, precision)
        else:
            capacity = self._window_capacity(order.asset, window_id, volume, rate)
            quantity = min(order.open_quantity, lot_floor(capacity, precision))
        if order.side == "buy" and price * (ONE + fee / BPS) > order.limit_price * (ONE + order.fee_bps / BPS):
            extra = price * (ONE + fee / BPS) - order.limit_price * (ONE + order.fee_bps / BPS)
            quantity = min(quantity, lot_floor(self.available_cash / extra, precision))
        if not quantity:
            return None
        event = dict(id=fill_id, type="fill", order_id=order_id, quantity=str(quantity),
                     price=str(price), reference_price=str(reference), fee=str(quantity * price * fee / BPS),
                     year=int(year))
        if price_only:
            event["execution_model"] = PRICE_ONLY
        elif window_id is not None:
            event.update(window_id=window_id, market_volume=str(volume), participation=str(rate))
        self.apply(event)
        return event

    def apply(self, event):
        """Apply a fill, order, cancel, settlement, or dividend event once. Returns True on change."""
        event = dict(event)
        key = event["id"]
        if not isinstance(key, str) or not key:
            raise ValueError("event ID must be a nonempty string")
        if key in self._journal:
            if self._journal[key] != event:
                raise ValueError("conflicting event ID " + key)
            return False
        kind = event["type"]
        if kind == "order":
            self._place(event)
        elif kind == "fill":
            self._fill(event)
        elif kind == "cancel_request":
            self.orders[event["order_id"]].cancel_requested = True
        elif kind == "cancel_confirm":
            order = self.orders[event["order_id"]]
            final = number(event["final_filled"])
            if not order.filled <= final <= order.quantity or order.final_quantity not in (None, final):
                raise ValueError("invalid broker cumulative fill at cancellation")
            order.final_quantity = final
            self._close_if_done(event["order_id"], order)
        elif kind == "settle":
            self.cash += self.receivables.pop(event["fill_id"])
        elif kind == "split":
            asset, ratio = event["asset"], positive(event["ratio"])
            self.positions[asset] = self.positions.get(asset, ZERO) * ratio
            for order in self._open_orders.get(asset, {}).values():
                order.quantity *= ratio
                order.filled *= ratio
                order.limit_price /= ratio
                if order.final_quantity is not None:
                    order.final_quantity *= ratio
        elif kind == "dividend_right":
            self._dividend(event)
        elif kind == "dividend_pay":
            self.cash += self.dividends.pop(event["right_id"])
        else:
            raise ValueError("unsupported event " + str(kind))
        self._journal[key] = deepcopy(event)
        return True

    def _place(self, event):
        asset, side = event["asset"], event["side"]
        if not isinstance(asset, str) or not asset or side not in ("buy", "sell"):
            raise ValueError("invalid order")
        order = Order(asset, side, positive(event["quantity"]), positive(event["limit_price"]),
                      number(event.get("fee_bps", 0)))
        if side == "buy" and order.reserve > self.available_cash:
            raise ValueError("insufficient available cash")
        if side == "sell" and order.quantity > self.positions.get(asset, ZERO) - self.working(asset, "sell"):
            raise ValueError("insufficient available shares")
        self.orders[event["id"]] = order
        self._open_orders.setdefault(asset, {})[event["id"]] = order

    def _window_capacity(self, asset, window_id, volume, participation):
        if window_id is None:
            return volume * participation
        if not isinstance(window_id, str) or not window_id:
            raise ValueError("window ID must be a nonempty string")
        prior_volume, used = self._window_usage.get((asset, window_id), (volume, ZERO))
        if prior_volume != volume or participation > ONE:
            raise ValueError("inconsistent market volume or participation")
        return max(ZERO, volume * participation - used)

    def _fill(self, event):
        order = self.orders[event["order_id"]]
        asset = order.asset
        quantity, price = positive(event["quantity"]), positive(event["price"])
        reference, fee = positive(event["reference_price"]), number(event["fee"])
        year = int(event["year"])
        if not 1900 <= year <= 9999 or quantity > order.open_quantity:
            raise ValueError("invalid year or excessive fill")
        window = event.get("window_id")
        if window is not None:
            volume, rate = number(event["market_volume"]), number(event["participation"])
            if quantity > self._window_capacity(asset, window, volume, rate):
                raise ValueError("window participation exceeded")
        gross = quantity * price
        current = self.positions.get(asset, ZERO)
        basis = self.basis.get(asset, ZERO)
        if order.side == "buy":
            cost = gross + fee
            released = quantity * order.limit_price * (ONE + order.fee_bps / BPS)
            if price > order.limit_price or cost > min(self.cash, self.available_cash + released):
                raise ValueError("buy exceeds limit or funding")
            self.cash -= cost
            self.positions[asset] = current + quantity
            self.basis[asset] = basis + cost
            self.slippage += (price - reference) * quantity
        else:
            if price < order.limit_price or gross < fee or current < quantity:
                raise ValueError("invalid sell execution")
            removed_basis = basis if current == quantity else basis * quantity / current
            self.receivables[event["id"]] = gross - fee
            self.positions[asset] = current - quantity
            self.basis[asset] = basis - removed_basis
            self.realized_by_year[year] = self.realized_by_year.get(year, ZERO) + gross - fee - removed_basis
            self.slippage += (reference - price) * quantity
        self.fees += fee
        order.filled += quantity
        self._close_if_done(event["order_id"], order)
        if window is not None:
            _, used = self._window_usage.get((asset, window), (volume, ZERO))
            self._window_usage[asset, window] = (volume, used + quantity)

    def _dividend(self, event):
        """Record entitlement before ex-date orders. Supply an explicit rate for other classes."""
        if event.get("category") == "us_ordinary_treaty":
            tax_rate = D("0.10")
        else:
            tax_rate = number(event["withholding_rate"])
        if tax_rate > ONE:
            raise ValueError("invalid withholding rate")
        shares = self.positions.get(event["asset"], ZERO)
        gross = shares * number(event["per_share"])
        self.dividends[event["id"]] = gross * (ONE - tax_rate)
        self.withholding += gross * tax_rate

    def snapshot(self, prices):
        marked = sum((qty * number(prices[asset]) for asset, qty in self.positions.items() if qty), ZERO)
        proceeds = sum(self.receivables.values(), ZERO)
        dividends = sum(self.dividends.values(), ZERO)
        after_cost = self.cash + proceeds + dividends + marked + self.withholding
        return dict(nav_gross=after_cost + self.fees + self.slippage, nav_after_cost=after_cost,
                    nav_after_tax=after_cost - self.withholding - self.capital_tax,
                    cash=self.cash, available_cash=self.available_cash, unsettled_sales=proceeds,
                    dividends_receivable=dividends, fees=self.fees, slippage=self.slippage,
                    withholding=self.withholding, capital_tax=self.capital_tax,
                    positions=dict(self.positions), cost_basis=dict(self.basis))

    @classmethod
    def replay(cls, initial_cash, events):
        account = cls(initial_cash)
        for event in events:
            account.apply(event)
        return account
