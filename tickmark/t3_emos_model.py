"""Fixed-center Gaussian EMOS estimation and paired scoring for T3."""
from math import pi, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri


Z80 = float(ndtri(0.9))
_INV_SQRT_PI = 1 / sqrt(pi)
_SQRT_2_PI = sqrt(2 / pi)
_MIN_SIGMA = 0.0001


def _crps(abs_error, sigma):
    z = abs_error / sigma
    density = _SQRT_2_PI * np.exp(-0.5 * z * z)
    return abs_error * (2 * ndtr(z) - 1) + sigma * (density - _INV_SQRT_PI), density


def scores(error, sigma):
    """CRPS, coverage, interval score, width, lower miss, upper miss."""
    half_width = Z80 * sigma
    lower_miss = error < -half_width
    upper_miss = error > half_width
    return np.column_stack((
        _crps(np.abs(error), sigma)[0],
        ~(lower_miss | upper_miss),
        2 * half_width + 10 * np.maximum(np.abs(error) - half_width, 0),
        2 * half_width,
        lower_miss,
        upper_miss,
    ))


def predict(coefficients, volatility, disagreement):
    variance = coefficients[0] + coefficients[1] * np.square(volatility)
    if len(coefficients) == 3:
        variance = variance + coefficients[2] * np.square(disagreement)
    return np.sqrt(variance)


def fit(error, volatility, disagreement, weights, *, previous=None, nested=None):
    """Estimate nonnegative variance coefficients on date-weighted mature rows.

    All inputs use decimal returns. A missing disagreement column fits the
    volatility baseline. The nested and preceding-fold fits are valid starts.
    """
    weights = np.asarray(weights, dtype=float)
    error = np.abs(error)
    columns = [np.ones_like(error), np.square(volatility)]
    if disagreement is not None:
        columns.append(np.square(disagreement))
    if not len(error) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("EMOS requires positive weights and a nonempty sample")
    if any(not np.isfinite(column).all() for column in [error, *columns]):
        raise ValueError("EMOS estimation requires finite inputs")
    weights = weights / weights.sum()
    target_scale = max(float(np.median(error)), _MIN_SIGMA)
    response = error / target_scale
    scales = np.array([max(float(np.mean(column)), 1e-20) for column in columns])
    design = np.asarray([column / scale for column, scale in zip(columns, scales, strict=True)])
    variance_floor = (_MIN_SIGMA / target_scale) ** 2
    divisor = scales / target_scale ** 2

    def objective(parameters):
        sigma = np.sqrt(np.einsum("i,ij->j", parameters, design))
        values, density = _crps(response, sigma)
        ds = weights * (density - _INV_SQRT_PI) / (2 * sigma)
        gradient = np.einsum("ij,j->i", design, ds)
        return float(np.sum(weights * values)), gradient

    size = len(columns)
    constant = [max(variance_floor, 2.0), *([0.0] * (size - 1))]
    dispersed = [max(variance_floor, 0.25), *([1.75 / (size - 1)] * (size - 1))]
    bounds = [(variance_floor, None), *([(0, None)] * (size - 1))]
    starts = [constant, dispersed]
    if previous is not None:
        starts.append(np.maximum(np.asarray(previous) * divisor, [variance_floor, *([0.0] * (size - 1))]))
    if nested is not None:
        starts.append(np.maximum(np.asarray([*nested, 0.0]) * divisor, [variance_floor, 0.0, 0.0]))

    best = None
    for start in starts:
        result = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                          options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 200})
        if result.success and np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError("All EMOS optimization starts failed")
    if nested is not None and objective(starts[-1])[0] < best.fun:
        return [*nested, 0.0]
    return (best.x / divisor).tolist()


def paired_interval(daily_delta, *, block_days=20, repeats=2000, seed=173):
    """Percentile interval from moving blocks over the trading-session index."""
    values = np.asarray(daily_delta, dtype=float)
    observed = np.isfinite(values)
    if observed.sum() < 2 * block_days:
        return None
    rng = np.random.default_rng(seed)
    full, tail = divmod(len(values), block_days)
    starts = rng.integers(0, len(values) - block_days + 1, size=(repeats, full + bool(tail)))
    lengths = np.full(starts.shape[1], block_days)
    if tail:
        lengths[-1] = tail

    def total(values):
        prefix = np.r_[0, np.cumsum(values)]
        return (prefix[starts + lengths] - prefix[starts]).sum(axis=1)

    counts = total(observed)
    sums = total(np.where(observed, values, 0))
    means = sums[counts > 0] / counts[counts > 0]
    return np.quantile(means, [0.025, 0.975]).tolist()
