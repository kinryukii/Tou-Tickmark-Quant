"""Historical small-account contrasts on the common stock ledger (no orders leave the process)."""
from datetime import datetime, timedelta
from decimal import Decimal as D
import math

from . import account, storage, t5_replay as replay, t5_v4_actions as actions

MIN = timedelta(minutes=1)
VISIBLE = 2 * MIN
STALE = 30
ZERO = D('0')
FEE = actions.FEE
TERMS = dict(actions.TERMS, participation=None, execution_model=account.PRICE_ONLY,
             tax_version='single-lot-usd-realized-net-20-v1',
             minute_volume_feature=False, max_published_mark_minutes=STALE)


def point(tape, sessions, asset, at):
    """Separate the mark known at review from a later simulated fill. Never require a volume signal."""
    day = str(at.date())
    op, close = sessions[day]
    if not op <= at < close or day not in tape:
        return None, None, None
    bars, bad, receipt, _ = tape[day]
    i = (at-op)//MIN
    def valid(j, col):
        return (0 <= j < len(bars) and not bad[j] and
                math.isfinite(bars[j,col]) and bars[j,col] > 0)
    j = next((k for k in range(i-2,max(-1,i-STALE-2),-1) if valid(k,3)),None)
    mark = None if j is None else dict(price=str(float(bars[j,3])), source='published_close',
            bar=(op+j*MIN).isoformat(), known_at=(op+(j+2)*MIN).isoformat(),
            lag_from_end=i-j-1, proof=storage.digest([receipt,j,'close']))
    # No execution outcomes enter the feature vector. The first review can
    # use the observed prefix without requiring a full 30-minute feature.
    ret = None
    if mark and valid(i-31,0) and j>i-31:
        ret = float(bars[j,3]/bars[i-31,0]-1)
    quote = None
    if valid(i,0):
        quote = dict(price=str(float(bars[i,0])),source='minute_open',bar=at.isoformat(),
                     known_at=(at+VISIBLE).isoformat(),proof=storage.digest([receipt,i,'open']))
    elif mark:
        quote = dict(mark,source='prior_mark_proxy')
    return mark,ret,quote


def fill(book, asset, target, at, price, name, limit):
    order=book.order_for_target(name,asset,target,limit,FEE,TERMS['precision'])
    if order is None:
        return None
    event=book.simulate_fill(name+'-fill', name, price, None, at.year,
                execution_model=account.PRICE_ONLY, fee_bps=FEE,
                slippage_bps=TERMS['slippage_bps'],precision=TERMS['precision'])
    if not event:
        return None
    if book.working_assets:
        raise ValueError('Unexpected remainder under price-only execution')
    return {f:event[f] for f in ('id','quantity','reference_price','price','fee','year','execution_model')}


def enter(asset, start, initial, prev, price):
    limit=D(str(prev))*D('1.10')
    qty=D(initial)/4/(limit*(1+D(FEE)/account.BPS))
    book=account.Account(initial)
    if not fill(book,asset,qty,start,str(price),'entry',limit):
        return None
    if book.cash != D(initial)-book.basis[asset] or book.positions[asset]<=0:
        raise ValueError('Cost basis mismatch')
    return book


def apply_day(book,asset,day,event):
    if not event or event['status']=='neutral':
        return
    if event['status']=='cash':
        if D(event['amount'])<=0 or event.get('category')=='special_cash':
            raise ValueError('Invalid entitlement')
        book.apply(dict(type='dividend_right',id='right-'+day,asset=asset,per_share=str(event['amount']),
                        category='us_ordinary_treaty' if event.get('category')=='regular_cash' else 'proxy_cash',
                        withholding_rate='0.10'))
    elif event['status']=='split':
        before=book.basis[asset]
        book.apply(dict(type='split',asset=asset,id='split-'+day,ratio=str(event['ratio'])))
        if book.basis[asset]!=before:
            raise ValueError('Split changed basis')
    else:
        raise ValueError('Unverified event')


def _leg(book,asset,target,at,quote,name,settle,terminal):
    leg=fill(book,asset,target,at,quote['price'],name,TERMS['sell_floor'])
    if leg is None or book.positions[asset]!=target:
        return None
    when=settle.get(str(at.date()))
    leg.update(settle_at=when.isoformat() if when else None,
               settlement='outside_development_receivable' if not when else 'scheduled')
    if when and when<=terminal:
        book.apply(dict(type='settle',id=name+'-settle',fill_id=leg['id']))
        leg['settlement']='settled'
    return leg


def liquidation(book,asset,at,quote,settle):
    if not quote or not book:
        return None
    branch=replay._fork(book)
    leg=_leg(branch,asset,ZERO,at,quote,'exit',settle,at+MIN)
    if not leg:
        return None
    state=branch.snapshot({})
    return dict(leg=leg,nav=state['nav_after_tax'],fees=branch.fees,capital_tax=branch.capital_tax,
                withheld=branch.withholding,dividend_rights=state['dividends_receivable'])


def evaluate(book,asset,at,end,now,later,first,last,mark,settle,event,info):
    """All five cash values use the same end, including sale receivables and qualified dividend rights."""
    if not at < end or not first or not last or not now or not later:
        raise ValueError('Invalid paired exit')
    h=book.positions[asset]
    nav=book.snapshot({asset:mark['price']})['nav_after_tax'] if mark else None
    terminal=end+MIN
    mature=max(info,end+VISIBLE)
    if not at<terminal<=mature or str(mature.date())>='2026-01-01':
        raise ValueError('Unbounded wealth')
    w0,wh=now['nav'],later['nav']
    out=dict(pair_usd=wh-w0,nav_at_review=nav,quote=first,deferred_quote=last,
             terminal=terminal.isoformat(),available_at=mature.isoformat(),actions=[])
    if mark:
        out['normalized']=(wh-w0)/(h*D(mark['price']))
    for pct in actions.BANDS:
        q=account.lot_floor(h*pct/100,TERMS['precision'])
        b=replay._fork(book)
        early=late=None
        if q!=h:
            early=_leg(b,asset,q,at,first,'reduce',settle,terminal)
            if not early:
                return dict(reason='fractional_remainder')
        if q:
            apply_day(b,asset,str(end.date()),event)
            late=_leg(b,asset,ZERO,end,last,'remaining',settle,terminal)
            if not late:
                return dict(reason='fractional_remainder')
        state=b.snapshot({})
        w=state['nav_after_tax']
        if (pct==0 and w!=w0) or (pct==100 and w!=wh):
            raise ValueError('Whole-position contrast differs from endpoint ledger')
        y=dict(percent=pct,target=q,nav=w,first=early,later=late,fees=b.fees,tax=b.capital_tax,
               dividend_net=state['dividends_receivable'],withholding=b.withholding,
               receivables=state['unsettled_sales'])
        if nav is not None and nav>0:
            x=(w-w0)*10000/nav
            y.update(x_bp=x,g_bp=(w-wh)*10000/nav,d_bp2=min(ZERO,x)**2)
        out['actions'].append(y)
    out['five']=len({r['target'] for r in out['actions'] if 'x_bp' in r})==5
    return out
