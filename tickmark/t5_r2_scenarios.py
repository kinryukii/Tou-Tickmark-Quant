"""Conditional H2 scenarios for V4's price-only, single-lot account.

Use one sealed, mature OOF pool per fold.  Historical dollar balances never
transfer to another account.  Only relative price paths and net cash rights
do.  This is an analytic projection of t5_simple_ledger's linear sell legs,
verified against the event ledger in test_t5_r2_scenarios.
"""
import numpy as np

from . import t5_simple_ledger as ledger

_BPS = float(ledger.account.BPS)
_STEP = float(ledger.TERMS['precision'])
_NET = ((1 - float(ledger.FEE) / _BPS)
        * (1 - float(ledger.TERMS['slippage_bps']) / _BPS))
_TAX = .20
MIN_DAYS = 20
MIN_ASSET_DAYS = 30
PAIR_LIMIT = 131072


def _cols(table, names):
    n = len(table['day'])
    result = {}
    for name in names:
        x = np.asarray(table[name])
        if x.shape != (n,):
            raise ValueError('Expected a vector for ' + name)
        result[name] = x
    if np.any((result['next_day'] <= result['day']) | (result['next_day'] >= 20260101)):
        raise ValueError('Invalid H2 calendar or outside development')
    return result


def _valid(t):
    ok = np.isfinite(t['mu']) & np.isfinite(t['risk']) & (t['risk'] >= 0)
    for k in ('price', 'now', 'later', 'H', 'nav', 'basis', 'split'):
        if k in t:
            ok &= np.isfinite(t[k]) & (t[k] > 0)
    if 'div' in t:
        ok &= np.isfinite(t['div']) & (t['div'] >= 0)
    if 'realized' in t:
        ok &= np.isfinite(t['realized'])
    return ok


def _scenarios(t):
    # Repeated nominations share one historical path. Average their OOF
    # conditioning scores before computing fold-local quantiles.
    keys = ('day', 'at', 'asset')
    rows = np.flatnonzero(_valid(t))
    if rows.size == 0:
        return {}
    rows = rows[np.lexsort(tuple(t[k][rows] for k in reversed(keys)))]
    start = np.flatnonzero(np.r_[True, np.logical_or.reduce(
        [np.diff(t[k][rows]) != 0 for k in keys])])
    count = np.diff(np.r_[start, rows.size])
    first = rows[start]
    if len(first) < rows.size:
        for k in ('sector', 'now', 'later', 'price', 'div', 'split', 'next_day'):
            if k in t and not np.allclose(t[k][rows], np.repeat(t[k][first], count),
                                          rtol=1e-11, atol=1e-12):
                raise ValueError('Inconsistent historical path at repeated stock clock')
    s = {k: t[k][first] for k in ('day', 'asset', 'sector')}
    for k in ('mu', 'risk'):
        s[k] = np.add.reduceat(t[k][rows].astype(float), start) / count
    price = t['price'][first].astype(float)
    s['sell'] = _NET * t['now'][first] / price
    ratio = t['split'][first] if 'split' in t else 1.
    s['end'] = _NET * t['later'][first] * ratio / price
    s['cash'] = t['div'][first] / price
    return s


def _weights(s, j):
    days, counts = np.unique(s['day'][j], return_counts=True)
    if len(days) < MIN_DAYS:
        return None
    if len(set(zip(s['day'][j], s['asset'][j]))) < MIN_ASSET_DAYS:
        return None
    # j indexes the chronological source, so each day is contiguous.
    return np.repeat(1. / (len(days) * counts), counts), len(days)


def _moments(s, j, w, t, ix, m, v, cross, pairs):
    # Work in units of today's marked stake. Present cash, prior rights and
    # previous years' taxes cancel. Settled and unsettled claims are valued
    # equally. Preserve per-action lot rounding and the capital-tax kink.
    sell, end, cash = (s[k][j] for k in ('sell', 'end', 'cash'))
    delta = end - sell
    gross = delta + cash
    size = max(1, pairs // len(j))
    for start in range(0, len(ix), size):
        b = ix[start:start+size]
        H = t['H'][b].astype(float)
        units = np.rint(H / _STEP).astype(np.int64)
        if np.any((units <= 0) | (units > np.iinfo(np.int64).max // 100)
                  | (np.abs(units * _STEP - H) > 1e-9)):
            raise ValueError('Unexpected lot precision')
        position = H * t['price'][b]
        scale = position * _BPS / t['nav'][b]
        cost = (t['basis'][b] / position)[:, None]
        pnl = (t['realized'][b] / position)[:, None]
        current = sell - cost
        base = current + pnl
        now_taxable = np.maximum(base, 0)
        if cross:
            next_taxable = np.maximum(end - cost, 0)
        for col, pct in enumerate(ledger.actions.BANDS[1:], 1):
            f = ((units * pct // 100) / units)[:, None]
            if cross:
                taxable = np.maximum((1 - f) * current + pnl, 0)
                taxable += f * next_taxable
            else:
                taxable = f * delta
                taxable += base
                np.maximum(taxable, 0, out=taxable)
            taxable -= now_taxable
            taxable *= _TAX
            value = f * gross
            value -= taxable
            m[b, col] = scale * np.einsum('ij,j->i', value, w)
            np.minimum(value, 0, out=value)
            np.square(value, out=value)
            v[b, col] = scale**2 * np.einsum('ij,j->i', value, w)


def estimate(train, test, *, pairs=PAIR_LIMIT):
    """Return conditional mean bp, downside bp² and matched day count.

    train must contain only mature OOF scenarios. now and later are raw
    pre-slippage reference prices. div is the net incremental right per
    original share. next_day on queries is the known next session date.
    No outcome field on test is accessed. Unsupported rows stay NaN.
    """
    if not isinstance(pairs, int) or pairs <= 0:
        raise ValueError('Invalid block size')
    common = ('day', 'next_day', 'sector', 'mu', 'risk', 'price')
    hist = _cols(train, common + ('at', 'asset', 'now', 'later', 'div')
                 + (('split',) if 'split' in train else ()))
    query = _cols(test, common + ('H', 'nav', 'basis', 'realized'))
    n = len(query['day'])
    m = np.full((n, len(ledger.actions.BANDS)), np.nan)
    v = np.full_like(m, np.nan)
    support = np.zeros(n, dtype=np.int32)
    if not n or not len(hist['day']):
        return m, v, support
    if np.max(hist['next_day']) >= np.min(query['day']):
        raise ValueError('Immature H2 path in training fold')
    if 'available_at' in train and np.max(train['available_at']) >= np.min(test['at']):
        raise ValueError('H2 evidence arrived after fitting cutoff')
    s = _scenarios(hist)
    if not s:
        return m, v, support
    thresholds = np.quantile(s['mu'], [1/3, 2/3])
    med = np.median(s['risk'])
    for table in (s, query):
        table['gain_band'] = np.searchsorted(thresholds, table['mu'])
        table['risk_band'] = (table['risk'] > med).astype(int)
    available = _valid(query)
    cross = query['next_day'] // 10000 != query['day'] // 10000
    # Optional sector first, then risk, then gain. Back off before scoring.
    fields = ('gain_band', 'risk_band', 'sector')
    for level in (3, 2, 1, 0):
        left = np.flatnonzero(available & (support == 0))
        if not len(left):
            break
        group = fields[:level]
        combos = sorted(set(zip(*(query[k][left] for k in group)))) if group else [()]
        for combo in combos:
            mask = np.ones(len(s['day']), dtype=bool)
            ix = left
            for k, band in zip(group, combo):
                mask &= s[k] == band
                ix = ix[query[k][ix] == band]
            j = np.flatnonzero(mask)
            info = _weights(s, j)
            if info is None:
                continue
            w, support[ix] = info
            m[ix, 0] = v[ix, 0] = 0.
            for year_end in (False, True):
                subset = ix[cross[ix] == year_end]
                if len(subset):
                    _moments(s, j, w, query, subset, m, v, year_end, pairs)
    return m, v, support
