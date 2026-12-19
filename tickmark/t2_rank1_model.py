"""Joint rank-one ridge regression for a panel with partially observed targets."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Rank1Fit:
    """Predict with direct + x @ coef + intercept."""

    coef: np.ndarray
    intercept: np.ndarray
    diagnostics: dict


def _ridge_direction(gram, cross):
    """Find the leading supervised direction in the ridge metric."""
    chol = np.linalg.cholesky(gram)
    transformed_cross = np.linalg.solve(chol, cross)
    left, _, _ = np.linalg.svd(transformed_cross, full_matrices=False)
    direction = np.linalg.solve(chol.T, left[:, 0])
    return direction / np.linalg.norm(direction)


def _fit_loadings(direction, gram, cross):
    numerators = direction @ cross
    denominators = np.einsum("p,qpr,r->q", direction, gram, direction)
    loadings = numerators / denominators
    gain = float(numerators @ loadings)
    return loadings, gain


def _alternate(direction, gram, cross, max_iter):
    loadings, gain = _fit_loadings(direction, gram, cross)
    for iteration in range(1, max_iter + 1):
        if not np.any(loadings):
            return direction, loadings, gain, iteration, True

        weighted_gram = np.einsum("q,qpr->pr", loadings**2, gram)
        next_direction = np.linalg.solve(weighted_gram, cross @ loadings)
        next_direction /= np.linalg.norm(next_direction)
        next_loadings, next_gain = _fit_loadings(next_direction, gram, cross)
        converged = abs(next_gain - gain) <= 1e-8 * max(next_gain, gain)
        direction, loadings, gain = next_direction, next_loadings, next_gain
        if converged:
            return direction, loadings, gain, iteration, True

    return direction, loadings, gain, max_iter, False


def fit_rank1(x, y, direct, *, alpha, max_iter=20, alternate_start=False):
    """Fit rank-one coefficients with a separate unpenalized intercept per output.

    Minimize observed squared error plus alpha times the coefficient matrix's
    squared Frobenius norm. Alpha is in units of the raw sum of squared errors.
    NaNs in y mask labels. The input x must already be made finite by the caller.
    Common target masks admit a direct solution. Otherwise, solve by alternating
    exact ridge updates and optionally compare two deterministic initializations.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    direct = np.asarray(direct, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or y.shape != direct.shape:
        raise ValueError("Expected x (n, p), y (n, q), and direct (n, q)")
    if not np.isfinite(alpha) or alpha <= 0 or max_iter < 1:
        raise ValueError("alpha and max_iter must be positive")

    observed = ~np.isnan(y)
    if not np.isfinite(x).all() or not np.isfinite(y[observed]).all():
        raise ValueError("x and observed y must be finite")
    if not np.isfinite(direct[observed]).all():
        raise ValueError("direct must be finite wherever y is observed")

    p, q = x.shape[1], y.shape[1]
    counts = observed.sum(axis=0)
    active = np.flatnonzero(counts)
    x_mean = np.zeros((q, p))
    y_mean = np.zeros(q)
    penalty = alpha * np.eye(p)
    gram = np.broadcast_to(penalty, (q, p, p)).copy()
    cross = np.zeros((p, q))
    centered_ss = 0.0

    groups = {}
    for output in active:
        groups.setdefault(observed[:, output].tobytes(), []).append(output)

    for outputs in groups.values():
        rows = observed[:, outputs[0]]
        xs = x if rows.all() else x[rows]
        ys = y[np.ix_(rows, outputs)] - direct[np.ix_(rows, outputs)]
        x_mean[outputs] = xs.mean(axis=0)
        y_mean[outputs] = ys.mean(axis=0)
        xs = xs - x_mean[outputs[0]]
        ys -= y_mean[outputs]
        gram[outputs] = xs.T @ xs + penalty
        cross[:, outputs] = xs.T @ ys
        centered_ss += float(np.sum(ys**2))

    coef = np.zeros((p, q))
    gain = 0.0
    diagnostics = {
        "solver": "intercept_only",
        "iterations": 0,
        "converged": True,
        "start": None,
        "observed_labels": int(counts.sum()),
        "observed_outputs": int(active.size),
    }
    if np.any(cross):
        if len(groups) == 1:
            direction = _ridge_direction(gram[active[0]], cross)
            loadings, gain = _fit_loadings(direction, gram, cross)
            diagnostics.update(solver="analytic", start="common_mask")
        else:
            pooled_gram = gram[active].mean(axis=0)
            starts = [("pooled_ridge", _ridge_direction(pooled_gram, cross))]
            if alternate_start:
                left, _, _ = np.linalg.svd(cross, full_matrices=False)
                starts.append(("cross_product", left[:, 0]))
            solutions = [
                (name, _alternate(direction, gram, cross, max_iter))
                for name, direction in starts
            ]
            start, (direction, loadings, gain, iterations, converged) = max(
                solutions, key=lambda solution: solution[1][2]
            )
            diagnostics.update(
                solver="alternating",
                start=start,
                iterations=iterations,
                converged=bool(converged),
            )
        coef = np.outer(direction, loadings)

    intercept = y_mean - np.einsum("qp,pq->q", x_mean, coef)
    diagnostics["objective"] = max(0.0, centered_ss - gain)
    return Rank1Fit(coef=coef, intercept=intercept, diagnostics=diagnostics)
