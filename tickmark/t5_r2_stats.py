"""Development H2 evaluation, using only supplied arrays and common outer clocks.

All ratings use a review-day, holding-within-day, review-within-holding
hierarchy. A day missing all common predictions is omitted from point estimates
and kept (with zero exposure, never a zero return) in the resampling calendar.
"""
import numpy as np

_MAIN = ('A2', 'B', 'C')
_NAMES = ('B-A2', 'C-A2', 'C-B')
_PAIR = ((1, 0), (2, 0), (2, 1))
_NBOOT = 2000


def _weights(day, hold):
    """Return normalized decision weights. Empty input has empty weights."""
    if not len(day):
        return np.empty(0)
    ix = np.lexsort((hold, day))
    d, h = day[ix], hold[ix]
    start = np.r_[0, 1 + np.flatnonzero((d[1:] != d[:-1]) | (h[1:] != h[:-1]))]
    length = np.diff(np.r_[start, len(day)])
    days, count = np.unique(d[start], return_counts=True)
    w = np.empty(len(day))
    w[ix] = np.repeat(1. / (len(days) * np.repeat(count, count) * length), length)
    return w


def _counts(day, hold, asset, fold):
    return dict(rows=len(day), days=len(np.unique(day)), holds=len(np.unique(hold)),
                assets=len(np.unique(asset)), folds=len(np.unique(fold)))


def _gaps(c):
    gaps = []
    if not c['rows']:
        return ['no_common_sample']
    if c['folds'] < 3:
        gaps.append('under_three_folds')
    if c['days'] < 20:
        gaps.append('under_twenty_dates')
    if c['holds'] < 15:
        gaps.append('under_fifteen_holdings')
    if c['assets'] < 2:
        gaps.append('single_asset')
    return gaps


def _mean(x, w):
    return float(np.einsum('i,i->', x, w))


def _method(a, x, g, d, w):
    if not len(w):
        return dict(x_bp=None, g_bp=None, d_bp2=None, retained_fraction=None)
    risk = _mean(d, w)
    fraction = _mean(a, w) / 4.
    return dict(x_bp=_mean(x, w), g_bp=_mean(g, w), d_bp2=risk,
                downside_rms_bp=float(np.sqrt(risk)), retained_fraction=fraction,
                sold_fraction=1. - fraction, action_weights=np.bincount(a, weights=w, minlength=5).tolist(),
                avoided_loss_bp=_mean(np.maximum(g, 0.), w),
                missed_upside_bp=_mean(np.maximum(-g, 0.), w),
                improved_weight=_mean(g > 0., w), worse_weight=_mean(g < 0., w))


def _concentration(keys, w):
    codes, inv = np.unique(keys, return_inverse=True)
    mass = np.bincount(inv, weights=w)
    i = int(np.argmax(mass))
    return dict(top_id=int(codes[i]), top_weight=float(mass[i]),
                effective_count=float(1. / np.sum(mass**2)))


def _holm(raw):
    """Keep the full registered family, even when one hypothesis is unsupported."""
    order = np.argsort(raw, kind='stable')
    out = np.empty(len(raw))
    out[order] = np.minimum(1., np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)))
    return out


def _bootstrap(calendar, day, w, gains, delta, reasons, size, seed):
    """Paired, non-circular blocks. Only the final sampled block may be short."""
    loc = np.searchsorted(calendar, day)
    n = len(calendar)
    active = np.bincount(loc, minlength=n) > 0
    values = np.column_stack([np.bincount(loc, weights=w * x * active.sum(), minlength=n)
                              for x in gains.T] + [active])
    nfull, tail = divmod(n, size)
    blocks = int(np.count_nonzero(active[:nfull * size].reshape(nfull, size).any(axis=1)))
    out = dict(block_days=size, calendar_days=n, full_blocks=nfull,
               full_blocks_with_support=blocks, draws=0, comparisons={})
    if blocks < 3 or all(reasons):
        for name, gap in zip(_NAMES, reasons):
            out['comparisons'][name] = dict(inference=gap or 'under_three_active_blocks',
                                            p_holm=None, lower95_simultaneous_bp=None)
        return out
    prefix = np.vstack((np.zeros(4), np.cumsum(values, axis=0)))
    rng = np.random.default_rng(np.random.SeedSequence([seed, size]))
    totals = np.zeros((_NBOOT, 4))
    for length, number in ((size, nfull), (tail, int(tail > 0))):
        if not number:
            continue
        starts = rng.integers(n - length + 1, size=(_NBOOT, number))
        totals += (prefix[starts + length] - prefix[starts]).sum(axis=1)
    totals = totals[totals[:, 3] > 0]
    out['draws'] = len(totals)
    ok = np.array([not r for r in reasons])
    p = np.ones(len(delta))
    lower = np.zeros(len(delta))
    spread = np.zeros(len(delta))
    if len(totals) != _NBOOT:
        ok[:] = False
    else:
        boot = totals[:, :3] / totals[:, 3:]
        spread = np.std(boot, axis=0, ddof=1)
        ok &= spread > (1. + np.abs(delta)) * 1.e-12
        if ok.any():
            # Center each paired contrast, then use the same draws for all three.
            error = boot[:, ok] - delta[ok]
            p[ok] = (1. + np.sum(error >= delta[ok], axis=0)) / (_NBOOT + 1.)
            max_z = np.max(error / spread[ok], axis=1)
            crit = float(np.quantile(max_z, .95, method='higher'))
            lower[ok] = delta[ok] - crit * spread[ok]
    adjusted = _holm(p)
    for i, name in enumerate(_NAMES):
        gap = reasons[i] or ('empty_resample' if len(totals) != _NBOOT else 'degenerate_variance')
        out['comparisons'][name] = dict(
            inference='estimated' if ok[i] else gap, p_one_sided=float(p[i]) if ok[i] else None,
            p_holm=float(adjusted[i]) if ok[i] else None,
            se_bp=float(spread[i]) if ok[i] else None,
            lower95_simultaneous_bp=float(lower[i]) if ok[i] else None)
    return out


def _slice(mask, day, hold, asset, fold, gains, risks):
    rows = np.flatnonzero(mask)
    support = _counts(day[rows], hold[rows], asset[rows], fold[rows])
    support['gaps'] = _gaps(support)
    if len(rows):
        w = _weights(day[rows], hold[rows])
        support['comparisons'] = {
            k: dict(delta_g_bp=_mean(gains[rows, i], w), delta_d_bp2=_mean(risks[rows, i], w))
            for i, k in enumerate(_NAMES)}
    return support


def evaluate(day, hold, asset, phase, fold, flags, X, G, D, actions, *, seed=47):
    """Score one frozen five-band H2 run. Inputs refer to the same row order.

    The caller supplies the complete outer calendar in the included decision
    rows and marks warm-up and excluded partial windows with fold=-1.
    Returns only JSON-safe Python scalars and containers. No approval decision.
    """
    n = len(day)

    def ids(values):
        x = np.asarray(values)
        if x.shape != (n,) or (n and x.dtype.kind not in 'iu'):
            raise ValueError('Expected one integer per decision')
        return x if n else x.astype(int)

    day, hold, asset, phase, fold, flags = map(ids, (day, hold, asset, phase, fold, flags))
    if (np.any(day >= 20260101) or np.any((phase < 0) | (phase > 3)) or
            np.any(flags < 0) or np.any(fold < -1)):
        raise ValueError('Expected development-only dates and valid metadata')
    X, G, D = (np.asarray(a, dtype=float) for a in (X, G, D))
    if any(x.shape != (n, 5) for x in (X, G, D)):
        raise ValueError('Expected five action outcomes per decision')
    routes = {}
    for key, values in actions.items():
        act = ids(values)
        if np.any((act < -1) | (act > 4)):
            raise ValueError('Invalid action index')
        routes[str(key)] = act.astype(np.int8, copy=False)
    for key in _MAIN:
        if key not in routes:
            routes[key] = np.full(n, -1, dtype=np.int8)
    outer = fold >= 0
    calendar = np.unique(day[outer])
    labels = outer & np.isfinite(X).all(1) & np.isfinite(G).all(1) & np.isfinite(D).all(1)
    if np.any(D[labels] < 0):
        raise ValueError('Invalid downside square')
    shared = labels & np.logical_and.reduce([routes[k] >= 0 for k in _MAIN])
    out = dict(status='insufficient_support', seed=int(seed), methods={}, comparisons={},
               coverage=dict(all_rows=n, outer_rows=int(outer.sum()), outer_days=len(calendar),
                             unscored_fold_rows=int((~outer).sum()), labelled_rows=int(labels.sum()),
                             common_rows=int(shared.sum()), common_fraction=(
                                 float(shared.sum() / outer.sum()) if outer.any() else None)),
               slices={}, bootstrap={}, concentration={})
    for k, act in routes.items():
        ix = np.flatnonzero(labels & (act >= 0))
        a = act[ix]
        w = _weights(day[ix], hold[ix])
        info = _counts(day[ix], hold[ix], asset[ix], fold[ix])
        info.update(_method(a, X[ix, a], G[ix, a], D[ix, a], w))
        info.update(predictions=int(np.sum(outer & (act >= 0))),
                    coverage=float(len(ix) / outer.sum()) if outer.any() else None)
        out['methods'][k] = info
    ix = np.flatnonzero(shared)
    day, hold, asset, phase, fold, flags = (c[ix] for c in (day, hold, asset, phase, fold, flags))
    common = out['common'] = _counts(day, hold, asset, fold)
    common.update(gaps=_gaps(common), methods={})
    if not len(ix):
        return out
    w = _weights(day, hold)
    a = np.column_stack([routes[k][ix] for k in _MAIN])
    x, g, d = (table[ix[:, None], a] for table in (X, G, D))
    for j, k in enumerate(_MAIN):
        common['methods'][k] = _method(a[:, j], x[:, j], g[:, j], d[:, j], w)
    gains, risks = (np.column_stack([y[:, i] - y[:, j] for i, j in _PAIR]) for y in (g, d))
    delta = np.einsum('i,ij->j', w, gains)
    out['concentration'] = {name: _concentration(keys, w)
                            for name, keys in (('asset', asset), ('holding', hold))}
    hold_w = _weights(hold, day)
    distinct = np.unique(asset)
    loo = []
    if len(distinct) > 1:
        for code in distinct:
            keep = asset != code
            wk = _weights(day[keep], hold[keep])
            loo.append(np.einsum('i,ij->j', wk, gains[keep]))
    fs, f_ix = np.unique(fold, return_inverse=True)
    reasons = []
    for j, (k, (ia, ib)) in enumerate(zip(_NAMES, _PAIR)):
        diff = a[:, ia] != a[:, ib]
        counts = _counts(day[diff], hold[diff], asset[diff], fold[diff])
        why = common['gaps'][0] if common['gaps'] else ''
        if not why and not counts['rows']:
            why = 'identical_actions'
        elif not why and (counts['folds'] < 3 or counts['holds'] < 2 or counts['assets'] < 2):
            why = 'sparse_action_disagreement'
        reasons.append(why)
        dd = _mean(risks[:, j], w)
        fw = np.bincount(f_ix, weights=w)
        fg = np.bincount(f_ix, weights=w * gains[:, j]) / fw
        gap_w = float(w[diff].sum())
        entry = out['comparisons'][k] = dict(
            delta_g_bp=float(delta[j]), delta_d_bp2=dd, realized_risk_nonincrease=bool(dd <= 0),
            different=counts, disagreement_weight=gap_w,
            diff_only_g_bp=_mean(gains[diff, j], w[diff]) / gap_w if gap_w else None,
            hold_equal_g_bp=_mean(gains[:, j], hold_w),
            positive_folds=int(np.sum(fg > 0)), negative_folds=int(np.sum(fg < 0)),
            fold_g_bp={str(int(f)): float(b) for f, b in zip(fs, fg)})
        if loo:
            values = np.asarray(loo)[:, j]
            entry.update(leave_one_asset_out_min_bp=float(values.min()),
                         leave_one_asset_out_max_bp=float(values.max()),
                         most_damaging_exclusion=int(distinct[values.argmin()]))
    buckets = dict(early=phase == 0, due=phase == 1, extension_probe=phase == 2,
                   no_schedule=phase == 3, clean=flags == 0, flagged=flags != 0,
                   without_unclassified_cash=(flags & 32) == 0, unclassified_cash=(flags & 32) != 0)
    years = day // 10000
    for year in np.unique(years):
        buckets['year_' + str(int(year))] = years == year
    for k, mask in buckets.items():
        out['slices'][k] = _slice(mask, day, hold, asset, fold, gains, risks)
    for size in (20, 10, 40):
        out['bootstrap'][str(size)] = _bootstrap(calendar, day, w, gains, delta, reasons,
                                                 size, int(seed))
    for k, item in out['bootstrap']['20']['comparisons'].items():
        out['comparisons'][k].update(item)
    if not common['gaps']:
        out['status'] = ('estimated' if all(x['inference'] == 'estimated'
                                           for x in out['comparisons'].values())
                         else 'incomplete_inference')
    return out
