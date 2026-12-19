"""T5 V4 fold-local estimators with day/holding weights and five aligned output heads.

The caller owns calendar purging, eligibility and OOF construction. No observations
or provenance are loaded here. A missing reliability target cannot affect a different head.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import methods, t5_gam

TAUS = (.05, .10, .50, .90, .95)
POOLS = {'pool01': .01, 'pool1': .1, 'pool10': 1.}
NAMES = ('mean', 'elastic', 'gam', 'gbr', *POOLS, 'quantile')
BLOCK = 4096


def _moments(x, w):
    mean = w @ x
    std = np.sqrt(w @ np.square(x - mean))
    fixed = np.min(x, axis=0) == np.max(x, axis=0)
    mean[fixed] = x[0, fixed]
    std[fixed | (std == 0)] = 1.
    return mean, std


def _scaled(x, stats):
    return (x - stats[0]) / stats[1]


def _spline(x, knots):
    active, low, span = knots
    if not len(active):
        return np.ones((len(x), 1))
    unit = np.clip((x[:, active] - low) / span, 0., 1.) * 3.
    return t5_gam._design(unit, 3, None)


def _sectors(x, groups, levels):
    # The unpenalized population intercept remains active for an unseen sector.
    return np.column_stack((np.ones(len(x)), x, groups[:, None] == levels))


def _normal(design, w, y, penalty):
    # Accumulate weighted moments once for all active outputs of the same support.
    lhs = penalty.copy()
    rhs = np.zeros((lhs.shape[0], y.shape[1]))
    for start in range(0, len(y), BLOCK):
        part = slice(start, start + BLOCK)
        a = design(part)
        wa = a.T * w[part]
        lhs += wa @ a
        rhs += wa @ y[part]
    return cho_solve(cho_factor(lhs, check_finite=False), rhs, check_finite=False)


def _elastic(gram, cross):
    """Solve the centered sklearn objective in the small sufficient statistics.

    A feature-sign active set avoids slow coordinate cycling for duplicated or
    nearly collinear signals. The ridge term makes each restricted solve unique.
    Check the original ElasticNet KKT conditions before returning.
    """
    spec = methods.PARAMS['elastic_net']
    l1 = spec['alpha'] * spec['l1_ratio']
    matrix = gram.copy()
    matrix[np.diag_indices(len(gram))] += spec['alpha'] - l1
    coef = np.zeros(len(gram))
    signs = np.zeros_like(coef)
    for _ in range(spec['max_iter']):
        active = np.flatnonzero(signs)
        if len(active):
            rhs = cross[active] - l1 * signs[active]
            trial = np.linalg.solve(matrix[np.ix_(active, active)], rhs)
            wrong = trial * signs[active] <= 0.
            if wrong.any():
                ids = active[wrong]
                old = coef[ids]
                denom = old - trial[wrong]
                ratios = np.divide(old, denom, out=np.zeros_like(old), where=denom != 0.)
                step = ratios.min()
                coef[active] += step * (trial - coef[active])
                zero = ids[ratios == step]
                coef[zero] = signs[zero] = 0.
                continue
            coef[active] = trial
        score = cross - matrix @ coef
        if np.max(np.abs(score[active] - l1 * signs[active]), initial=0.) > 1.e-9:
            raise ArithmeticError('T5 elastic active set failed optimality check')
        score[active] = 0.
        j = np.argmax(np.abs(score))
        if abs(score[j]) <= l1 + 1.e-10:
            return coef
        signs[j] = np.sign(score[j])
    raise ArithmeticError('T5 elastic active set iteration limit')


def _boost(x, y, w):
    # sklearn's splitter uses float32. Avoid conversion of the whole feature
    # matrix per target. Parallelism is limited to independent scalar targets.
    raw = os.getenv('T5_GBR_THREADS', '1')
    if raw not in ('1', '2', '3'):
        raise ValueError('T5_GBR_THREADS must be 1, 2 or 3')
    threads = min(int(raw), y.shape[1])
    x = np.asarray(x, order='F', dtype=np.float32)
    weight = w * len(w)

    def one(j):
        return methods._model('shallow_gbr').fit(x, y[:, j], sample_weight=weight)

    if threads == 1:
        return tuple(map(one, range(y.shape[1])))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return tuple(pool.map(one, range(y.shape[1])))


@dataclass
class _Part:
    cols: tuple
    target: tuple
    transform: object = None
    params: object = None
    checks: object = None

    def score(self, name, x, groups):
        if name == 'mean':
            return self.target[0]
        if name == 'gam':
            out = _spline(x, self.transform) @ self.params
        else:
            z = _scaled(x, self.transform)
            if name in POOLS:
                levels, coef = self.params
                out = _sectors(z, groups, levels) @ coef
            elif name == 'gbr':
                z = np.asarray(z, dtype=np.float32)
                out = np.column_stack([m.predict(z) for m in self.params])
            elif name == 'quantile':
                out = z @ self.params[1:] + self.params[0]
            else:
                out = z @ self.params
        return out * self.target[1] + self.target[0]


@dataclass
class Model:
    name: str
    features: int
    parts: list

    def predict(self, X, groups):
        x, groups = _matrix(X, groups)
        if x.shape[1] != self.features:
            raise ValueError('T5 feature count changed')
        out = np.full((len(x), 5), np.nan)
        for part in self.parts:
            for start in range(0, len(x), BLOCK):
                sl = slice(start, start + BLOCK)
                values = part.score(self.name, x[sl], groups[sl])
                if not np.isfinite(values).all():
                    raise ValueError('Non-finite T5 prediction')
                out[sl, part.cols] = values
        if self.name != 'quantile':
            np.clip(out[:, 2], 0., 1., out=out[:, 2])
            np.maximum(out[:, 3:], 0., out=out[:, 3:])
        return out


def _matrix(X, groups):
    x, group = np.asarray(X, float), np.asarray(groups)
    if (x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all()
            or group.shape != (len(x),)):
        raise ValueError('Invalid T5 feature/group matrix')
    return x, group


def _heads(name, x, y, w, groups, cols):
    w = w / w.sum()
    part = _Part(cols, _moments(y, w))
    if name == 'mean':
        return part
    y = _scaled(y, part.target)
    if name == 'gam':
        low, high = x.min(axis=0), x.max(axis=0)
        active = np.flatnonzero(high > low)
        part.transform = active, low[active], (high - low)[active]
        # t5_gam's existing fit only accepts a scalar response and uniform rows.
        penalty = t5_gam._penalty(len(active)) if len(active) else np.zeros((1, 1))
        part.params = _normal(lambda s: _spline(x[s], part.transform), w, y, penalty)
        return part
    part.transform = _moments(x, w)
    z = _scaled(x, part.transform)
    if name in POOLS:
        levels = np.unique(groups)
        penalty = np.diag(np.r_[0., np.full(z.shape[1], .01), np.full(len(levels), POOLS[name])])
        coef = _normal(lambda s: _sectors(z[s], groups[s], levels), w, y, penalty)
        part.params = levels, coef
    elif name == 'elastic':
        gram = z.T @ (w[:, None] * z)
        cross = z.T @ (w[:, None] * y)
        part.params = np.column_stack([_elastic(gram, c) for c in cross.T])
    elif name == 'gbr':
        part.params = _boost(z, y, w)
    elif name == 'quantile':
        part.params, part.checks = _quantiles(z, y[:, 0], w)
        part.cols = tuple(range(5))
    return part


def fit(name, X, Y, w, groups):
    """Fit one R1 method. Target order is y, dollars, loss indicator,
    downside square and historical OOF error square. M081/M634 use columns
    0 and 1 only. M095 returns five quantiles of y in TAUS order.
    """
    if name not in NAMES:
        raise ValueError('Unknown T5 method')
    x, groups = _matrix(X, groups)
    y, w = np.asarray(Y, float), np.asarray(w, float)
    if (y.shape != (len(x), 5) or w.shape != (len(x),) or np.isinf(y).any()
            or not np.isfinite(w).all() or np.any(w < 0.) or not np.isfinite(w.sum())
            or w.sum() <= 0.):
        raise ValueError('Invalid T5 target or sample weight')
    nhead = 1 if name == 'quantile' else 2 if name == 'elastic' or name in POOLS else 5
    supports = {}
    for j in range(nhead):
        usable = (w > 0.) & np.isfinite(y[:, j])
        if not usable.any():
            if j == 0:
                raise ValueError('No finite T5 return targets')
            continue
        key = np.packbits(usable).tobytes()
        supports.setdefault(key, (usable, []))[1].append(j)
    parts = []
    for mask, cols in supports.values():
        s = slice(None) if mask.all() else mask
        parts.append(_heads(name, x[s], y[:, cols][s], w[s], groups[s], tuple(cols)))
    return Model(name, x.shape[1], parts)


def _quantiles(z, y, w):
    """Unpenalized conditional weighted quantiles, with no n-by-n LP.

    Unlike the regularized T6 solver, the dual must annihilate all columns.
    Damped Newton iterates use a shrinking Huber transition band. Diagnostics
    are for the original unsmoothed pinball objective on standardized returns.
    """
    from scipy.optimize import brentq

    def percentile(values, tau):
        ix = np.argsort(values, kind='stable')
        return values[ix[np.searchsorted(np.cumsum(w[ix]), tau)]]

    a = np.column_stack((np.ones(len(z)), z))
    gram = a.T @ (w[:, None] * a)
    projection = np.linalg.pinv(gram, hermitian=True)
    diag = np.diag_indices(a.shape[1])

    def one(tau):
        low = tau - 1.
        beta = np.zeros(a.shape[1])
        beta[0] = percentile(y, tau)
        gap = np.inf
        info = {}
        iterations = 0
        best = beta.copy()

        def assess(residual, dual, gradient):
            nonlocal gap, best, info
            # Project onto the linear constraints, then rescale to stay
            # inside the quantile bounds. Zero dual is always feasible.
            feasible = dual - a @ (projection @ gradient)
            feasible /= max(1., feasible.min() / low, feasible.max() / tau)
            weights = w * feasible
            defect = np.max(np.abs(a.T @ weights))
            primal = w @ np.maximum(tau * residual, low * residual)
            delta = primal - weights @ y
            if delta < gap and delta >= -1.e-9 and defect < 1.e-8:
                gap = max(0., delta)
                best = beta.copy()
                info = dict(gap=float(gap), residual=float(defect), loss=float(primal))

        for eps in (.15, .025, .003, .0003, .00003, .000003):
            r = y - a @ beta
            for j in range(36):
                iterations += 1
                dual = np.clip(r / eps, low, tau)
                grad = a.T @ (w * dual)
                size = np.max(np.abs(grad))
                if size < 1.e-7 or j == 35:
                    assess(r, dual, grad)
                    if gap < 2.e-6 or size < 2.e-10:
                        break
                active = (r > low * eps) & (r < tau * eps)
                b = a[active]
                hessian = b.T @ ((w[active] / eps)[:, None] * b)
                hessian[diag] += 1.e-7
                step = np.linalg.solve(hessian, grad)
                change = a @ step
                direction = w * change

                def slope(s):
                    return direction @ np.clip((r - s * change) / eps, low, tau)

                scale = 1.
                if slope(1.) < -1.e-14:
                    if slope(0.) <= 0.:
                        break
                    scale = brentq(slope, 0., 1., xtol=1.e-14)
                beta += scale * step
                r -= scale * change
            if gap < 2.e-6:
                break
        if not info:
            raise ArithmeticError('No feasible T5 quantile dual')
        # Exact intercept minimization at fixed slopes cannot increase loss.
        residual = y - a @ best
        shift = percentile(residual, tau)
        best[0] += shift
        residual -= shift
        loss = float(w @ np.maximum(tau * residual, low * residual))
        info['gap'] = float(max(0., gap + loss - info['loss']))
        info.update(iterations=iterations, loss=loss, tau=tau, converged=info['gap'] <= 2.e-6)
        return best, info

    coefs, checks = zip(*(one(tau) for tau in TAUS))
    return np.column_stack(coefs), checks
