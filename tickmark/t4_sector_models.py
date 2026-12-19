"""Order-weighted T4 tabular models for the sector timing comparison."""
from dataclasses import dataclass, field

import numpy as np

from .t3_history import ETFS
from .t4_research_models import MissingTargets

KNOTS = (-1.5, -0.75, 0.0, 0.75, 1.5)
MAX_PAIRS = 8
KNOT_PENALTY = 3.0
RIDGE_ALPHA = 1.0
SECTOR_ALPHA = 200.0
HEADS = ("cost_advantage_bps", "fill_advantage")
MODEL_SPEC = {
    "target_order": list(HEADS),
    "shared_scaling": "weighted mean and population scale on the fold's training rows",
    "weights": "each order has unit mass for each supported paired head",
    "ridge": {"alpha": RIDGE_ALPHA, "penalized_intercept": False},
    "mars": {"degree": 1, "training_standardized_grid": list(KNOTS),
             "max_forward_pairs": MAX_PAIRS, "gcv_penalty_per_knot": KNOT_PENALTY,
             "pruning": "backward deletion of single hinge terms; keep best weighted GCV"},
    "sector": {"categories": list(ETFS), "unknown_code": 0, "alpha": SECTOR_ALPHA,
               "target": "residual from the same pooled MARS",
               "design": ["bias", "log_relative_order_size", "minutes_to_deadline"],
               "interaction_scaling": "same fold-wide pooled scaler"},
}


def advantages(y):
    """Compute now's cost and fill advantage from the four matched path labels."""
    y = np.asarray(y)
    return np.column_stack((y[:, 2] - y[:, 0], y[:, 1] - y[:, 3]))


def _batches(source):
    for x, y, weights, sectors in source():
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        sectors = np.asarray(sectors)
        if (x.ndim != 2 or y.shape != (len(x), 4) or weights.shape != (len(x), 2)
                or sectors.shape != (len(x),) or sectors.dtype.kind not in "iu"
                or np.any((sectors < 0) | (sectors > len(ETFS)))):
            raise ValueError("T4 sector batch has an invalid row schema")
        if (np.any(~np.isfinite(weights)) or np.any(weights < 0)
                or np.any((weights > 0) & ~np.isfinite(advantages(y)))
                or np.any((weights > 0).any(axis=1) & ~np.isfinite(x).all(axis=1))):
            raise ValueError("T4 sector weights require finite input and paired path labels")
        keep = (weights > 0).any(axis=1)
        if keep.any():
            yield x[keep], y[keep], weights[keep], sectors[keep]


@dataclass(frozen=True)
class _Basis:
    location: np.ndarray
    scale: np.ndarray

    @property
    def linear_width(self):
        return len(self.location) + 1

    def standardized(self, x):
        return (x - self.location) / self.scale

    def full(self, z):
        shifts = z[:, :, None] - np.asarray(KNOTS)
        hinges = np.empty((*shifts.shape, 2))
        np.maximum(shifts, 0, out=hinges[..., 0])
        np.minimum(shifts, 0, out=hinges[..., 1])
        hinges[..., 1] *= -1
        return np.column_stack((np.ones(len(z)), z, hinges.reshape(len(z), -1)))

    def selected(self, z, columns):
        raw = columns < self.linear_width
        matrix = np.ones((len(z), len(columns)))
        linear = raw & (columns > 0)
        matrix[:, linear] = z[:, columns[linear] - 1]
        pairs, reflected = np.divmod(columns[~raw] - self.linear_width, 2)
        features, knots = np.divmod(pairs, len(KNOTS))
        sign = np.where(reflected, -1, 1)
        matrix[:, ~raw] = np.maximum((z[:, features] - np.asarray(KNOTS)[knots]) * sign, 0)
        return matrix


def _scale(batches):
    mass, totals, squares = 0.0, None, None
    for x, _, weights, _ in _batches(batches):
        w = weights.sum(axis=1)
        moments = w @ x
        second = w @ np.square(x)
        totals = moments if totals is None else totals + moments
        squares = second if squares is None else squares + second
        mass += w.sum()
    if not mass:
        raise MissingTargets(HEADS)
    mean = totals / mass
    variance = squares / mass - mean ** 2
    error = 8 * np.finfo(float).eps * (squares / mass + mean ** 2)
    return _Basis(mean, np.sqrt(np.where(variance > error, variance, 1.0)))


@dataclass
class _Stats:
    gram: np.ndarray
    cross: np.ndarray
    square: float = 0.0


def _stats(batches, basis):
    width = basis.linear_width + (basis.linear_width - 1) * len(KNOTS) * 2
    stats = [_Stats(np.zeros((width, width)), np.zeros((width, 3))) for _ in HEADS]
    for x, y, weights, _ in _batches(batches):
        design = basis.full(basis.standardized(x))
        delta = advantages(y)
        for head, state in enumerate(stats):
            w = weights[:, head]
            paths = np.column_stack((y[:, head], y[:, head + 2], delta[:, head]))
            paths = np.where(w[:, None] > 0, paths, 0.0)
            state.gram += design.T @ (design * w[:, None])
            state.cross += design.T @ (paths * w[:, None])
            state.square += w @ np.square(paths[:, 2])
    missing = [name for name, state in zip(HEADS, stats) if state.gram[0, 0] == 0]
    if missing:
        raise MissingTargets(missing)
    return stats


@dataclass(frozen=True)
class _Terms:
    columns: np.ndarray
    coefficients: np.ndarray

    def evaluate(self, basis, z):
        return basis.selected(z, self.columns) @ self.coefficients


def _subset_inverse(gram, order):
    return np.linalg.pinv(gram[np.ix_(order, order)], hermitian=True, rcond=1e-10)


def _forward_geometry(gram, chosen, pairs, inverse):
    projection = gram[:, chosen] @ inverse
    square = gram[pairs[:, :, None], pairs[:, None, :]]
    square -= projection[pairs] @ gram[chosen[None, :, None], pairs[:, None, :]]
    # Give near-duplicate bases the same relative cutoff as the active fit.
    square = (square + square.swapaxes(1, 2)) * 0.5
    eigen, eigenvectors = np.linalg.eigh(square)
    return projection, eigen, eigenvectors


@dataclass(frozen=True)
class _MarsGeometry:
    """Response-independent intermediates for one fixed Gram matrix."""

    gram: np.ndarray
    _inverses: dict = field(default_factory=dict, init=False)
    _forward: dict = field(default_factory=dict, init=False)

    def inverse(self, order):
        key = tuple(order)
        inverse = self._inverses.get(key)
        if inverse is None:
            inverse = self._inverses[key] = _subset_inverse(self.gram, order)
        return inverse

    def prime_subsets(self, orders):
        keys = [tuple(order) for order in orders]
        missing = [key for key in keys if key not in self._inverses]
        if len(missing) < 2:
            return
        columns = np.asarray(missing, dtype=np.intp)
        blocks = self.gram[columns[:, :, None], columns[:, None, :]]
        inverses = np.linalg.pinv(blocks, hermitian=True, rcond=1e-10)
        self._inverses.update(zip(missing, inverses, strict=True))

    def forward(self, first_hinge, chosen, pairs):
        # The ordered selected pairs uniquely determine the remaining candidates.
        key = first_hinge, tuple(chosen)
        factors = self._forward.get(key)
        if factors is None:
            factors = self._forward[key] = _forward_geometry(self.gram, chosen, pairs, self.inverse(chosen))
        return factors


def _fit_subset(state, columns, *, geometry=None):
    order = np.asarray(columns, dtype=np.intp)
    cross = state.cross[order, 2]
    inverse = _subset_inverse(state.gram, order) if geometry is None else geometry.inverse(order)
    coef = inverse @ cross
    sse = max(0.0, float(state.square - cross @ coef))
    return sse, _Terms(order, coef)


def _mars(state, first_hinge, *, prune=None, geometry=None, max_pairs=MAX_PAIRS):
    if geometry is not None and geometry.gram is not state.gram:
        raise ValueError("MARS geometry must use the fit's Gram matrix")
    # Greedy reflected hinge additions on the degree-one additive basis.
    # Residualize all candidate pairs against the active terms once per step.
    pairs = np.arange(first_hinge, len(state.gram), dtype=np.intp).reshape(-1, 2)
    active = [0]
    for _ in range(max_pairs):
        if not len(pairs):
            break
        chosen = np.asarray(active)
        if geometry is None:
            inverse = _subset_inverse(state.gram, chosen)
            projection, eigen, eigenvectors = _forward_geometry(state.gram, chosen, pairs, inverse)
        else:
            projection, eigen, eigenvectors = geometry.forward(first_hinge, chosen, pairs)
        residual = state.cross[:, 2] - projection @ state.cross[chosen, 2]
        rotated = (eigenvectors.swapaxes(1, 2) @ residual[pairs, None]).squeeze(-1)
        tol = state.gram[0, 0] * 1e-10
        gain = np.divide(np.square(rotated), eigen, out=np.zeros_like(eigen), where=eigen > tol).sum(axis=1)
        pick = int(np.argmax(gain))
        if gain[pick] <= max(1.0, state.square) * 1e-12:
            break
        active.extend(pairs[pick].tolist())
        pairs = np.delete(pairs, pick, axis=0)

    # Smaller bases win a GCV tie. An intercept alone is always admissible.
    intercept_sse, best = _fit_subset(state, [0], geometry=geometry)
    denominator = state.gram[0, 0]

    def gcv(sse, columns):
        knots = len({(term - first_hinge) // 2 for term in columns[1:]})
        degrees = len(columns) + KNOT_PENALTY * knots
        if degrees >= denominator:
            return sse if len(columns) == 1 else float("inf")
        return sse / (1 - degrees / denominator) ** 2

    best_score = gcv(intercept_sse, [0])
    while len(active) > 1:
        sse, model = _fit_subset(state, active, geometry=geometry)
        score = gcv(sse, active)
        if score < best_score or (score == best_score and len(active) < len(best.columns)):
            best_score, best = score, model
        if prune is None:
            trials = (active[:i] + active[i + 1:] for i in range(1, len(active)))
            active = min(trials, key=lambda subset: _fit_subset(state, subset, geometry=geometry)[0])
        else:
            active = prune(state, active)
    return best


def _ridge(state, width, path):
    columns = np.arange(width)
    gram = state.gram[:width, :width].copy()
    gram.flat[width + 1::width + 1] += RIDGE_ALPHA
    rhs = state.cross[:width, :2] if path else state.cross[:width, 2]
    return _Terms(columns, np.linalg.solve(gram, rhs))


@dataclass(frozen=True)
class _Prediction:
    basis: _Basis
    terms: tuple[_Terms, _Terms]
    paths: bool = False
    sector_columns: tuple[int, int] | None = None
    effects: np.ndarray | None = None

    def predict(self, x, sectors):
        x, sectors = np.asarray(x), np.asarray(sectors)
        if (x.ndim != 2 or x.shape[1] != len(self.basis.location)
                or sectors.shape != (len(x),) or sectors.dtype.kind not in "iu"
                or np.any((sectors < 0) | (sectors > len(ETFS)))):
            raise ValueError("T4 sector prediction has an invalid row schema")
        out = np.full((len(x), 2), np.nan)
        ready = np.isfinite(x).all(axis=1)
        if not ready.any():
            return out
        z = self.basis.standardized(x[ready])
        prediction = [term.evaluate(self.basis, z) for term in self.terms]
        if self.paths:
            cost, fill = prediction
            fill = np.clip(fill, 0, 1)
            estimate = np.column_stack((cost[:, 1] - cost[:, 0], fill[:, 0] - fill[:, 1]))
        else:
            estimate = np.column_stack(prediction)
        if self.effects is not None:
            interactions = np.column_stack((np.ones(len(z)), z[:, self.sector_columns]))
            estimate += np.einsum("nhp,np->nh", self.effects[sectors[ready]], interactions)
        estimate[:, 1] = np.clip(estimate[:, 1], -1, 1)
        out[ready] = estimate
        return out


def _industry_effects(batches, pooled, columns):
    size = len(ETFS) + 1
    gram = np.zeros((size, 2, 3, 3))
    cross = np.zeros((size, 2, 3))
    for x, y, weights, sectors in _batches(batches):
        z = pooled.basis.standardized(x)
        baseline = np.column_stack([term.evaluate(pooled.basis, z) for term in pooled.terms])
        residual = np.where(weights > 0, advantages(y) - baseline, 0)
        design = np.column_stack((np.ones(len(x)), z[:, columns]))
        for group in np.unique(sectors):
            if group == 0:
                continue
            mask = sectors == group
            design_s = design[mask]
            for head in range(len(HEADS)):
                weight = weights[mask, head]
                gram[group, head] += design_s.T @ (design_s * weight[:, None])
                cross[group, head] += design_s.T @ (residual[mask, head] * weight)
    bias = np.zeros_like(cross)
    bias[:, :, 0] = cross[:, :, 0] / (gram[:, :, 0, 0] + SECTOR_ALPHA)
    full = np.linalg.solve(gram + SECTOR_ALPHA * np.eye(3), cross[..., None]).squeeze(-1)
    return bias, full


def fit_tabular(batches, *, capacity_column, remaining_column):
    """Fit nested candidates from a replayable source of bounded weighted batches."""
    basis = _scale(batches)
    columns = capacity_column, remaining_column
    if len(set(columns)) != 2 or not all(0 <= col < basis.linear_width - 1 for col in columns):
        raise ValueError("T4 sector interactions need distinct columns in the shared schema")
    stats = _stats(batches, basis)
    width = basis.linear_width
    pooled = _Prediction(basis, tuple(_mars(head, width) for head in stats))
    bias, interactions = _industry_effects(batches, pooled, columns)
    return {
        "ridge_paths": _Prediction(basis, tuple(_ridge(head, width, True) for head in stats), paths=True),
        "ridge_delta": _Prediction(basis, tuple(_ridge(head, width, False) for head in stats)),
        "mars": pooled,
        "mars_sector_bias": _Prediction(basis, pooled.terms, sector_columns=columns, effects=bias),
        "mars_sector": _Prediction(basis, pooled.terms, sector_columns=columns, effects=interactions),
    }
