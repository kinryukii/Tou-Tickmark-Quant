"""Five economically paired actions on the project's common USD ledger."""
from decimal import Decimal as D

from . import account, storage, t5_replay as replay
from .t5_history_build import PUBLICATION, MINUTE

FEE = replay.SIMPLE_FEE_BPS
BANDS = (0, 25, 50, 75, 100)
TERMS = dict(replay.simple_accounting(), slippage_bps="5", precision="0.000001",
             participation="0.10", sell_floor="0.000001")


def _order(book, asset, target, ceiling, at, price, volume, name):
    order = book.order_for_target(name, asset, target, ceiling, FEE, TERMS["precision"])
    if order is None:
        return None
    fill = book.simulate_fill(name + "-fill", name, str(price), str(volume), at.year,
                              participation=TERMS["participation"], fee_bps=FEE,
                              slippage_bps=TERMS["slippage_bps"], precision=TERMS["precision"],
                              window_id=at.isoformat())
    if book.orders[name].open_quantity:
        book.apply(dict(type="cancel_request", id=name+"-cancel", order_id=name))
        book.apply(dict(type="cancel_confirm", id=name+"-confirm", order_id=name,
                        final_filled=str(book.orders[name].filled)))
    if book.working_assets:
        raise ValueError("Unconfirmed one-minute order")
    return fill


def buy(source, initial, asset, at, prior, opening):
    """Isolated research position. Size before observing the fill and its volume."""
    ledger = account.Account(initial)
    limit = D(str(prior)) * D("1.10")
    target = D(initial) / 4 / (limit * (1 + D(FEE) / account.BPS))
    fill = _order(ledger, asset, target, limit, at, opening[0], opening[2], "entry")
    if not fill:
        return None, None
    events = [dict(e, at=at.isoformat(), known_at=(at+PUBLICATION).isoformat()) for e in ledger.events]
    op = replay.OpeningLedger(source, initial, source, cost_version=replay.SIMPLE_COST_VERSION)
    op.advance(events, as_of=at+PUBLICATION)
    if op.book.basis != ledger.basis or op.book.positions != ledger.positions or op.book.cash != ledger.cash:
        raise ValueError("Opening replay did not reconcile")
    return op, events


def leg(book, asset, target, clock, bar, name):
    before = book.positions[asset]
    if target == before:
        return None
    f = _order(book, asset, target, TERMS["sell_floor"], clock, bar["open"], bar["volume"], name)
    qty = D(f["quantity"]) if f else D(0)
    if before - qty != book.positions[asset]:
        raise ValueError("Exit size mismatch")
    return dict(quantity=qty, remaining=book.positions[asset], price=f["price"] if f else None,
                fee=f["fee"] if f else "0", unfilled=before-target-qty, order=name,
                basis=book.basis[asset], cash=book.cash, tax=book.capital_tax)


def actions(op, asset, now, later, first, last, fixed, info_at, mark):
    """Neutral corporate-action interval only. Recheck both endpoints with review_pair."""
    src = dict(account=op.source, policy=op.source, minute=first["source"],
               cost=TERMS["cost_version"], tax=TERMS["tax_version"])
    terms = dict(TERMS, policy=op.source)
    maturity = max(later + PUBLICATION, info_at)
    proof = dict(start_at=now.isoformat(), end_at=(later+MINUTE).isoformat(),
                 available_at=maturity.isoformat(), source=op.source,
                 evidence=storage.digest([op.source, first["evidence"], last["evidence"]]))
    paired = replay.review_pair(op, asset=asset, decision_at=now, end_at=later,
                                fixed_exit=fixed, sources=src, terms=terms, now_quote=first,
                                next_quote=last, coverage=proof, marks={}, events=(), historical_replay=True)
    h = op.book.positions[asset]
    nav = op.book.snapshot({asset: str(mark)})["nav_after_tax"] if mark else None
    branches = []
    for pct in BANDS:
        q = account.lot_floor(h * pct / 100, TERMS["precision"])
        book = replay._fork(op.book)
        early = leg(book, asset, q, now, first, "reduce")
        if early and early["quantity"] and replay._time(first["settle_at"]) <= later + MINUTE:
            book.apply(dict(type="settle", id="receive", fill_id="reduce-fill"))
        late = leg(book, asset, D(0), later, last, "exit")
        if late and late["quantity"] and replay._time(last["settle_at"]) <= later + MINUTE:
            book.apply(dict(type="settle", id="receive-later", fill_id="exit-fill"))
        complete = not any(x and x["unfilled"] for x in (early, late))
        terminal = book.snapshot({}) if complete else None
        branches.append(dict(percent=pct, target=q, first=early, later=late, complete=complete,
                             nav=terminal["nav_after_tax"] if complete else None,
                             fees=book.fees, slippage=book.slippage, tax=book.capital_tax,
                             receivables=sum(book.receivables.values(), D(0))))
    w0, wh = branches[0]["nav"], branches[-1]["nav"]
    ok = w0 is not None and wh is not None
    if ok != bool(paired["paths"]):
        raise ValueError("Different endpoint executability")
    out = dict(actions=branches, available_at=maturity.isoformat(), nav_at_review=nav,
               reason=paired["label_missing_reason"], pair_usd=None, review=now.isoformat(),
               terminal=(later+MINUTE).isoformat(), now_quote=first, next_quote=last)
    if not ok:
        return out
    for name, expected in (("sell", w0), ("hold", wh)):
        if D(paired["paths"][name]["nav_after_tax_usd"]) != expected:
            raise ValueError("Paired label disagrees with common ledger")
    out.update(pair_usd=wh-w0, endpoint_receipts=[paired["paths"][k]["replay_receipt"] for k in ("sell","hold")])
    if nav is not None:
        if nav <= 0:
            raise ValueError("Invalid pre-trade NAV")
        for branch in branches:
            if branch["complete"]:
                x = (branch["nav"] - w0) * 10000 / nav
                branch.update(x_bp=x, g_bp=(branch["nav"] - wh) * 10000 / nav, d_bp2=min(x, D(0))**2)
    return out
