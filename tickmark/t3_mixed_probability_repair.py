"""Convergence repair for the frozen T3 multinomial random stock intercept."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from .t3_joint_models import OPTIONS, PARAMS as ORIGINAL, _RandomIntercept, _group_sum, _prepare, _variance_ratio, _weights


DESIGN = "t3-mixed-direction-contrast-newton-v1"
PARAMS = {
    "original_fixed_alpha": ORIGINAL["mixed"]["fixed_alpha"],
    "original_empirical_multipliers": ORIGINAL["mixed"]["empirical_multiplier"],
    "minimum_per_class": 1,
    "max_iterations": 60,
    "max_backtracks_per_iteration": 24,
    "gradient_atol_per_weight": 1e-7,
    "armijo": 1e-4,
    "algorithm": "Exact multinomial Newton in centered orthonormal logits, using 2x2 stock-block elimination",
}
_CONTRAST = np.array([[1 / np.sqrt(2), 1 / np.sqrt(6)],
                      [-1 / np.sqrt(2), 1 / np.sqrt(6)],
                      [0., -2 / np.sqrt(6)]])


@dataclass
class _Repair:
    center: np.ndarray
    scale: np.ndarray
    direction: _RandomIntercept | None
    audit: dict


def _probabilities(x, fixed, random, groups):
    score = x @ fixed
    if len(random):
        score += random[groups]
    logits = score @ _CONTRAST.T
    normalizer = logsumexp(logits, axis=1)
    return logits, normalizer, np.exp(logits - normalizer[:, None])


def _loss(y, w, fixed, random, random_penalty, projection):
    logits, normalizer, _ = projection
    fixed_penalty = PARAMS["original_fixed_alpha"]
    value = np.dot(w, normalizer - np.einsum("ij,ij->i", y, logits))
    value += fixed_penalty / 2 * np.square(fixed[1:]).sum()
    if len(random):
        value += random_penalty / 2 * np.square(random).sum()
    return float(value)


def _gradients(x, y, w, probability, fixed, random, groups, random_penalty):
    error = w[:, None] * ((probability - y) @ _CONTRAST)
    grad = x.T @ error
    grad[1:] += PARAMS["original_fixed_alpha"] * fixed[1:]
    effects = _group_sum(groups, error, len(random)) + random_penalty * random if len(random) else random
    return grad, effects


def _step(x, probability, w, groups, fixed_grad, random_grad, random_penalty):
    width = x.shape[1]
    direction_mean = probability @ _CONTRAST
    variance = np.einsum("ic,ca,cb->iab", probability, _CONTRAST, _CONTRAST)
    variance -= direction_mean[:, :, None] * direction_mean[:, None, :]
    variance *= w[:, None, None]
    hessian = np.empty((2 * width, 2 * width))
    stock_count = len(random_grad)
    cross = np.empty((stock_count, 2, 2 * width))
    stock_block = np.empty((stock_count, 2, 2))
    for a, b in ((0, 0), (1, 1), (0, 1)):
        weighted = variance[:, a, b, None] * x
        part = x.T @ weighted
        hessian[a::2, b::2], hessian[b::2, a::2] = part, part.T
        if stock_count:
            grouped = _group_sum(groups, weighted, stock_count)
            cross[:, b, a::2], cross[:, a, b::2] = grouped, grouped
            weight = _group_sum(groups, variance[:, a, b], stock_count)
            stock_block[:, a, b], stock_block[:, b, a] = weight, weight
    slopes = np.arange(2, 2 * width)
    hessian[slopes, slopes] += PARAMS["original_fixed_alpha"]
    rhs = fixed_grad.ravel()
    if stock_count:
        stock_block += np.eye(2)[None, :, :] * random_penalty
        scaled_cross = np.linalg.solve(stock_block, cross)
        scaled_rhs = np.linalg.solve(stock_block, random_grad[..., None])[..., 0]
        hessian -= cross.reshape(-1, 2 * width).T @ scaled_cross.reshape(-1, 2 * width)
        rhs = rhs - cross.reshape(-1, 2 * width).T @ scaled_rhs.ravel()
    hessian = (hessian + hessian.T) / 2
    fixed_step = cho_solve(cho_factor(hessian, lower=True, check_finite=False), rhs, check_finite=False)
    effects = scaled_rhs - scaled_cross @ fixed_step if stock_count else random_grad
    return fixed_step.reshape(width, 2), effects


def _solve(x, target, w, groups, start, n_stocks, random_penalty):
    fixed = start.copy()
    random = np.zeros((n_stocks, 2))
    total = float(w.sum())
    backtracks = 0
    reason = "max_iterations"
    steps = 0
    for iteration in range(PARAMS["max_iterations"] + 1):
        projection = _probabilities(x, fixed, random, groups)
        objective = _loss(target, w, fixed, random, random_penalty, projection)
        grad, stock_grad = _gradients(x, target, w, projection[2], fixed, random, groups, random_penalty)
        max_grad = max(np.max(np.abs(grad)), np.max(np.abs(stock_grad), initial=0.)) / total
        if not np.isfinite(objective) or not np.isfinite(max_grad):
            reason = "nonfinite_objective_or_gradient"
            break
        if max_grad <= PARAMS["gradient_atol_per_weight"]:
            reason = "converged"
            break
        if iteration == PARAMS["max_iterations"]:
            break
        try:
            fixed_step, random_step = _step(x, projection[2], w, groups, grad, stock_grad, random_penalty)
        except np.linalg.LinAlgError:
            reason = "nonpositive_hessian"
            break
        descent = np.sum(grad * fixed_step) + np.sum(stock_grad * random_step)
        if not np.isfinite(descent) or descent <= 0.:
            reason = "invalid_newton_direction"
            break
        for reductions in range(PARAMS["max_backtracks_per_iteration"] + 1):
            step = 0.5 ** reductions
            candidate = fixed - step * fixed_step
            candidate_random = random - step * random_step
            candidate_projection = _probabilities(x, candidate, candidate_random, groups)
            candidate_loss = _loss(target, w, candidate, candidate_random, random_penalty, candidate_projection)
            if candidate_loss <= objective - PARAMS["armijo"] * step * descent:
                fixed, random = candidate, candidate_random
                steps += 1
                backtracks += reductions
                break
        else:
            reason = "line_search_failed"
            backtracks += PARAMS["max_backtracks_per_iteration"] + 1
            break
    return fixed, random, {"status": reason, "iterations": steps, "backtracks": backtracks,
                           "loss_per_weight": objective / total if np.isfinite(objective) else None,
                           "max_abs_gradient_per_weight": float(max_grad) if np.isfinite(max_grad) else None}


def fit(x, targets, assets, days, option):
    """Refit strictly the registered stock-intercept probability head using qualified rows."""
    if option not in OPTIONS["mixed"]:
        raise ValueError("Unknown T3 mixed direction repair option")
    with threadpool_limits(limits=1):
        z, y, ids, dates, center, scale = _prepare(x, targets, assets, days)
        own = np.isfinite(y[:, 0])
        target, names, sessions = y[own, :3], ids[own], dates[own]
        counts = target.sum(axis=0).astype(int)
        audit = {"option": option, "rows": int(own.sum()), "dates": int(len(np.unique(sessions))),
                 "class_rows": counts.tolist(), "status": "missing_class"}
        if (counts < PARAMS["minimum_per_class"]).any():
            return _Repair(center, scale, None, audit)
        w = _weights(sessions)
        x = np.column_stack((np.ones(len(target)), z[own]))
        stocks, group = np.unique(names, return_inverse=True)
        prior = np.average(target, weights=w, axis=0)
        initial = np.zeros((x.shape[1], 2))
        initial[0] = np.log(prior) @ _CONTRAST
        fixed, _, audit["fixed"] = _solve(x, target, w, group, initial, 0, np.inf)
        if audit["fixed"]["status"] != "converged":
            audit["status"] = "fixed_fit_unconverged"
            return _Repair(center, scale, None, audit)
        residual = target - softmax((x @ fixed) @ _CONTRAST.T, axis=1)
        precision = float(np.mean(1. / _variance_ratio(residual, group, len(stocks), w)))
        multiplier = PARAMS["original_empirical_multipliers"][option]
        if not precision:
            audit.update(status="fixed_only_zero_estimated_stock_variance", stock_penalty=None, stocks=int(len(stocks)))
            direction = _RandomIntercept(fixed @ _CONTRAST.T, stocks[:0], np.empty((0, 3)))
            return _Repair(center, scale, direction, audit)
        penalty = multiplier / precision
        fixed, effects, audit["random"] = _solve(x, target, w, group, fixed, len(stocks), penalty)
        audit.update(stock_penalty=float(penalty), stocks=int(len(stocks)))
        if audit["random"]["status"] != "converged":
            audit["status"] = "random_fit_unconverged"
            return _Repair(center, scale, None, audit)
        audit["status"] = "random"
        direction = _RandomIntercept(fixed @ _CONTRAST.T, stocks, effects @ _CONTRAST.T)
        return _Repair(center, scale, direction, audit)


def predict(model, x, assets):
    """Return three normalized direction probabilities, or NaNs for an unsupported head."""
    x, names = np.asarray(x, dtype=float), np.asarray(assets, dtype=str)
    if x.ndim != 2 or x.shape[1:] != model.center.shape or names.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Invalid T3 mixed repair prediction input")
    if model.direction is None or not len(x):
        return np.full((len(x), 3), np.nan)
    variables = np.column_stack((np.ones(len(x)), (x - model.center) / model.scale))
    with threadpool_limits(limits=1):
        return softmax(model.direction.score(variables, names), axis=1)

