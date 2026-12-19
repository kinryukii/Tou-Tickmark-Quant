"""Two-state statistical jump model with a forward-only decision path."""
from math import isfinite

import numpy as np


PENALTY = 4.0
MAX_ITERATIONS = 30
DESIGN = {
    "method": "two_state_statistical_jump",
    "features": ("trend_20", "downside_volatility_20"),
    "state_definition": {"calm": 0, "stress": 1},
    "loss": "standardized squared distance plus a fixed charge per state switch",
    "initialization": "split training features at the median rank of downside volatility, breaking ties by adverse trend",
    "training": "alternate exact sequence assignment and state means on the training prefix",
    "prediction": "argmin of forward endpoint costs using the current and earlier observations",
    "penalty": PENALTY,
    "max_iterations": MAX_ITERATIONS,
}


def _matrix(values, name, *, allow_empty=False):
    matrix = np.asarray(values, dtype=float)
    if allow_empty and matrix.shape == (0,):
        matrix = matrix.reshape(0, 2)
    if (matrix.ndim != 2 or matrix.shape[1] != 2
            or (not allow_empty and len(matrix) < 2) or not np.all(np.isfinite(matrix))):
        raise ValueError(f"{name} must contain finite rows of trend and downside volatility")
    return matrix


def _distance(values, centers):
    return np.sum((values[:, None, :] - centers[None, :, :]) ** 2, axis=2)


def _trace(distances, penalty, *, initial=(0.0, 0.0), backtrack=False):
    """Retain endpoint costs at every step and backtrack only for fit assignments."""
    costs = tuple(initial)
    states = np.empty(len(distances), dtype=np.int8)
    previous = np.empty((len(distances), 2), dtype=np.int8) if backtrack else None
    for index, (calm_loss, stress_loss) in enumerate(distances):
        calm, stress = costs
        calm_from = int(stress + penalty < calm)
        stress_from = int(not (calm + penalty < stress))
        calm_score = costs[calm_from] + (penalty if calm_from else 0.) + calm_loss
        stress_score = costs[stress_from] + (0. if stress_from else penalty) + stress_loss
        mid = min(calm_score, stress_score)
        costs = calm_score - mid, stress_score - mid
        states[index] = int(stress_score < calm_score)
        if previous is not None:
            previous[index] = calm_from, stress_from
    if previous is not None:
        for index in range(len(states) - 1, 0, -1):
            states[index - 1] = previous[index, states[index]]
    return states, costs


def _fit(values, penalty):
    order = np.lexsort((-values[:, 0], values[:, 1]))
    low, high = np.split(order, [len(order) // 2])
    centers = np.stack((values[low].mean(axis=0), values[high].mean(axis=0)))
    last = None
    for iteration in range(1, MAX_ITERATIONS + 1):
        states, _ = _trace(_distance(values, centers), penalty, backtrack=True)
        if not (states.min() < states.max()):
            return centers, iteration, False, False
        if last is not None and np.array_equal(last, states):
            return centers, iteration, True, True
        centers = np.stack((values[states == 0].mean(axis=0), values[states == 1].mean(axis=0)))
        last = states
    return centers, MAX_ITERATIONS, True, False


def jump_states(train, validation, *, penalty=PENALTY):
    """Return states, per-feature stress contributions and JSON-ready fold diagnostics.

    Rows are oldest first. Both columns and all model parameters are frozen using
    the supplied training prefix. A positive contribution favors the stress
    center and excludes the temporal switch penalty.
    """
    known = _matrix(train, "train")
    upcoming = _matrix(validation, "validation", allow_empty=True)
    if not isfinite(penalty) or penalty < 0:
        raise ValueError("The statistical jump penalty must be finite and nonnegative")
    center = known.mean(axis=0)
    deviation = known.std(axis=0)
    scale = np.where(deviation > 0, deviation, 1.0)
    train_z = (known - center) / scale
    upcoming_z = (upcoming - center) / scale
    centroids, iterations, identifiable, converged = _fit(train_z, penalty)
    # Order by downside volatility, then by trend so a lower trend means more stress.
    centroids = centroids[np.lexsort((-centroids[:, 0], centroids[:, 1]))]
    if identifiable:
        _, terminal = _trace(_distance(train_z, centroids), penalty)
        states, _ = _trace(_distance(upcoming_z, centroids), penalty, initial=terminal)
        impacts = (upcoming_z - centroids[0]) ** 2 - (upcoming_z - centroids[1]) ** 2
    else:
        states = np.zeros(len(upcoming), dtype=np.int8)
        impacts = np.zeros((len(upcoming), 2), dtype=float)
    diagnostics = {
        "centers": (centroids * scale + center).tolist(),
        "mean": center.tolist(),
        "scale": scale.tolist(),
        "constant_training_features": (deviation == 0).tolist(),
        "iterations": iterations,
        "identifiable": identifiable,
        "converged": converged,
        "penalty": float(penalty),
    }
    return states, impacts, diagnostics
