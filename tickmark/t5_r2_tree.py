"""T5 V4 B/C. Shared constrained policy trees on fold-local decile grids.

The caller supplies time-purged, mature training labels and out-of-fold
candidate-to-quantity mappings. No rowwise best-action pseudo-targets.
"""
from dataclasses import dataclass

import numpy as np


GAMMAS = (0., .01, .05)
MIN_DAYS = 20
MIN_HOLDINGS = 15


@dataclass(frozen=True)
class PolicyTree:
    """Each leaf stores a candidate index, not an ex-post quantity index."""
    root: object
    n_features: int
    depth: int
    n_leaves: int
    gain: float
    risk: float

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features or not np.isfinite(X).all():
            raise ValueError('Invalid R2 prediction features')

        def visit(node):
            if isinstance(node, int):
                return node
            j, cut, left, right = node
            return np.where(X[:, j] <= cut, visit(left), visit(right))

        if isinstance(self.root, int):
            return np.full(len(X), self.root, dtype=np.intp)
        return visit(self.root)


def _bins(X):
    """Candidate split j is X[:, column] <= threshold. Indicators always split."""
    columns, rules = [], []
    for j, col in enumerate(X.T):
        lo, hi = col.min(), col.max()
        if not lo < hi:
            continue
        if not np.any((lo < col) & (col < hi)):
            cuts = np.array([lo])
        else:
            cuts = np.unique(np.quantile(col, np.arange(1, 10) / 10))
            cuts = cuts[cuts < hi]
        if len(cuts):
            start = len(rules)
            rules.extend((j, float(c)) for c in cuts)
            code = np.searchsorted(cuts, col, side='left').astype(np.intp)
            columns.append((slice(start, len(rules)), len(cuts) + 1, code))
    return columns, rules


def _quadrants(table):
    """Unsubtracted prefix sums keep exact zero risk for all-cash leaves."""
    result = []
    for row in (table, table[::-1]):
        prefix = row.cumsum(axis=0)[:-1]
        result.extend([prefix.cumsum(axis=1)[:, :-1],
                       prefix[:, ::-1].cumsum(axis=1)[:, -2::-1]])
    result[2:] = [v[::-1] for v in result[2:]]
    return np.stack(result, axis=2)


def _supported(code, shape, groups, threshold, group_block):
    """Count a date or holding once per quadrant, regardless of its row count."""
    groups, num = groups
    r, c = shape
    if num == len(code):
        hist = np.bincount(code, minlength=r*c).reshape(r, c)
        return _quadrants(hist) >= threshold
    counts = np.zeros((r-1, c-1, 4), dtype=np.int32)
    # Limit dense temporary storage even when almost every ID is distinct.
    for start in range(0, num, group_block):
        size = min(((num-start+63)//64)*64, group_block)
        if size >= num:
            ids = code * size + groups
        else:
            take = (start <= groups) & (groups < start + size)
            ids = code[take]*size + groups[take] - start
        seen = np.bincount(ids, minlength=r*c*size).reshape(r, c, size) > 0
        # Union distinct group IDs in each quadrant via compact bitsets.
        seen = np.packbits(seen, axis=2).view(np.uint64)
        for i, row in enumerate((seen, seen[::-1])):
            prefix = np.bitwise_or.accumulate(row, axis=0)[:-1]
            if i:
                prefix = prefix[::-1]
            for j, tab in enumerate((prefix, prefix[:, ::-1])):
                region = np.bitwise_or.accumulate(tab, axis=1)[:, :-1]
                counts[:, :, i*2+j] += np.bitwise_count(region[:, ::-1] if j else region).sum(axis=2, dtype=np.int32)
        if counts.min() >= threshold:
            break
    return counts >= threshold


def _panels(columns, n, data, groups, group_block):
    """For each ordered pair of splits, compute weighted actions in four leaves."""
    stats = np.empty((n, n, 4, data.shape[0]), dtype=float)
    valid = np.empty((n, n, 4), dtype=bool)
    for i, (a, r, row) in enumerate(columns):
        for b, c, col in columns[i:]:
            code = row * c + col
            hist = np.stack([np.bincount(code, weights=u, minlength=r*c)
                             for u in data], axis=-1).reshape(r, c, -1)
            stats[a, b] = _quadrants(hist)
            ok = _supported(code, (r, c), groups[0], MIN_DAYS, group_block)
            ok &= _supported(code, (r, c), groups[1], MIN_HOLDINGS, group_block)
            valid[a, b] = ok
            if a != b:
                stats[b, a] = stats[a, b].transpose(1, 0, 2, 3)[:, :, [0, 2, 1, 3]]
                valid[b, a] = ok.transpose(1, 0, 2)[:, :, [0, 2, 1, 3]]
    return stats.reshape(n, n, 4, 3, -1), valid


def _front(scores):
    """Return increasing risk / strictly improving value, resolving share ties."""
    g, d, shares = scores
    order = np.lexsort((-shares, -g, d))
    top = np.maximum.accumulate(g[order])
    return order[np.r_[True, top[1:] > top[:-1]]]


def _options(stats, valid, side, root, ids, pairs):
    """Options per side: one leaf, or all supported child rules and action pairs."""
    triple = stats[root, root, 3*side][:, ids]
    leaves = (triple, _front(triple), None)
    ok = valid[root, :, side*2:side*2+2].all(axis=1)
    children = np.flatnonzero(ok)
    if not children.size:
        return leaves, None
    x = stats[root, children, side*2:side*2+2]
    values = x[:, 0][:, :, pairs[0]] + x[:, 1][:, :, pairs[1]]
    values = values.transpose(1, 0, 2).reshape(3, -1)
    return leaves, (values, _front(values), children)


def _join(left, right, limit):
    """Best feasible pair of subtrees under one global discrete budget."""
    l, li, _ = left
    r, ri, _ = right
    j = np.searchsorted(r[1, ri], limit-l[1, li], side='right') - 1
    count = np.count_nonzero(j >= 0)
    if not count:
        return None
    li, ri = li[:count], ri[j[:count]]
    total = l[:, li] + r[:, ri]
    best = np.lexsort((-total[2], total[1], -total[0]))[0]
    return total[:, best], li[best], ri[best]


def _node(option, index, rules, ids, pairs):
    children = option[2]
    if children is None:
        return int(ids[index])
    child, pair = divmod(int(index), len(pairs[0]))
    return (*rules[children[child]], int(pairs[0][pair]), int(pairs[1][pair]))


def _labels(labels, n):
    a = np.asarray(labels)
    if a.shape != (n,) or a.dtype.kind not in 'iu':
        raise ValueError('Use integer day and holding IDs')
    values, inv = np.unique(a, return_inverse=True)
    return inv.astype(np.intp), len(values)


def _better(economics, best):
    for x, y in zip(economics, best):
        if abs(x-y) > 1e-12 * max(1., abs(x), abs(y)):
            return x > y
    return False


def _solve(X, g, d, actions, w, days, holds, budget, reference, depth, group_block):
    if not isinstance(group_block, int) or not 64 <= group_block <= 4096 or group_block % 64:
        raise ValueError('group_block must be a multiple of 64 from 64 to 4096')
    X, g, d, w = (np.asarray(x, dtype=float) for x in (X, g, d, w))
    a = np.asarray(actions)
    n = len(X)
    if (X.ndim != 2 or g.shape != (n, 5) or d.shape != (n, 5)
            or a.ndim != 2 or len(a) != n or not 1 <= a.shape[1] <= 5
            or w.shape != (n,) or any(not np.isfinite(x).all() for x in (X, g, d, w))
            or a.dtype.kind not in 'iu' or np.any((a < 0) | (a > 4))
            or (d < 0).any() or (w <= 0).any()
            or (n and not np.isclose(w.sum(), 1., atol=1e-10, rtol=1e-9))
            or not np.isfinite(budget) or budget < 0):
        raise ValueError('Invalid mature R2 training arrays, weights, or risk limit')
    groups = (_labels(days, n), _labels(holds, n))
    if groups[0][1] < MIN_DAYS or groups[1][1] < MIN_HOLDINGS:
        return []
    k = a.shape[1]
    ids = np.array(sorted(range(k), key=lambda j: (abs(j-reference), -j)))
    ii = np.arange(n)
    data = np.ascontiguousarray(np.stack((g[ii[:, None], a], d[ii[:, None], a], a))
                                .transpose(0, 2, 1).reshape(3*k, n))
    data *= w
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite weighted policy moments')
    # Float summation allowance only; recheck predictions against raw rows.
    limit = budget * (1 + 1e-12)
    best = {}

    def keep(num, values, root):
        key = (values[0], -values[1], values[2])
        if num not in best or _better(key, best[num][0]):
            best[num] = key, root

    totals = data.sum(axis=1).reshape(3, k)
    for j in ids:
        if totals[1, j] <= limit:
            keep(1, totals[:, j], int(j))

    if depth and k > 1:
        columns, rules = _bins(X)
        if rules:
            stats, valid = _panels(columns, len(rules), data, groups, group_block)
            pairs = (np.repeat(ids, k), np.tile(ids, k))
            different = pairs[0] != pairs[1]
            pairs = (pairs[0][different], pairs[1][different])  # Same-action leaves equal the unsplit child.
            for i, rule in enumerate(rules):
                if not (valid[i, i, 0] and valid[i, i, 3]):
                    continue
                branches = [_options(stats, valid, s, i, ids, pairs) for s in (0, 1)]
                for nl, left in enumerate(branches[0][:depth], 1):
                    for nr, right in enumerate(branches[1][:depth], 1):
                        if left is None or right is None:
                            continue
                        pair = _join(left, right, limit)
                        if pair is not None:
                            values, lidx, ridx = pair
                            keep(nl+nr, values, (*rule, _node(left, lidx, rules, ids, pairs),
                                                _node(right, ridx, rules, ids, pairs)))
    out = []
    for size, (_, root) in sorted(best.items()):
        levels = 0 if size == 1 else 1 if size == 2 else 2
        model = PolicyTree(root, X.shape[1], levels, size, 0., 0.)
        q = a[ii, model.predict(X)]
        gain = float(np.sum(w*g[ii, q]))
        risk = float(np.sum(w*d[ii, q]))
        if risk <= limit:
            out.append(PolicyTree(root, X.shape[1], levels, size, gain, risk))
    return out


def _pick(candidates, depth, gamma):
    best = None
    for model in candidates:
        if model.depth > depth:
            continue
        value = model.gain - gamma * (model.n_leaves-1)
        key = (value, -model.depth, -model.risk)
        if best is None or _better(key, best_key):
            best, best_key = model, key
    return best


def fit_grid(X, g, d, actions, w, days, holds, budget, *, reference=2, group_block=4096):
    """Share split statistics and all constrained leaf assignments over nine fits."""
    models = _solve(X, g, d, actions, w, days, holds, budget, reference, 2, group_block)
    return {(depth, gamma): _pick(models, depth, gamma)
            for depth in (0, 1, 2) for gamma in GAMMAS}


def fit(X, g, d, actions, w, days, holds, budget, depth, gamma, *, reference=2, group_block=4096):
    if depth not in (0, 1, 2) or not np.isfinite(gamma) or gamma < 0:
        raise ValueError('Unsupported depth or complexity penalty')
    return _pick(_solve(X, g, d, actions, w, days, holds, budget, reference, depth, group_block),
                 depth, gamma)
