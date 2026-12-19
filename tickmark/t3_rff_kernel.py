"""Numerically equivalent Ridge/RFF–Ridge kernels for the T3 daily study."""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt, tau

import numpy as np
from scipy.linalg import eigh, solve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


LAMBDAS = (0.0001, 0.001, 0.01)
METHODS = ("ridge", "rff_ridge")
FEATURE_COUNT = 8
FEATURES_RFF = 256
GAMMA = 1 / FEATURE_COUNT
SEED = 47
BLOCK_ROWS = 4096
STAGES = (
    "materialize_and_solve_per_penalty",
    "in_place_rff_and_centering",
    "share_gram_across_penalties",
    "shared_spectral_factorization",
    "blockwise_moments_and_prediction",
    "limit_blas_threads",
)


@lru_cache(maxsize=1)
def _projection():
    generator = np.random.Generator(np.random.PCG64(SEED))
    weights = generator.normal(0, sqrt(2 * GAMMA), size=(FEATURE_COUNT, FEATURES_RFF))
    offsets = generator.uniform(0, tau, size=FEATURES_RFF)
    weights.flags.writeable = offsets.flags.writeable = False
    return weights, offsets


def _rff(x, in_place):
    weights, offsets = _projection()
    if not in_place:
        return sqrt(2 / FEATURES_RFF) * np.cos(x @ weights + offsets)
    result = x @ weights
    result += offsets
    np.cos(result, out=result)
    result *= sqrt(2 / FEATURES_RFF)
    return result


def _x(x):
    x = np.asarray(x, dtype=np.float64, order="C")
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT or not np.isfinite(x).all():
        raise ValueError(f"Expected {FEATURE_COUNT} finite features per row")
    return x


def _blocked_moments(x, centered_y):
    sums = np.zeros(FEATURES_RFF)
    gram = np.zeros((FEATURES_RFF, FEATURES_RFF))
    cross = np.zeros(FEATURES_RFF)
    for start in range(0, len(x), BLOCK_ROWS):
        batch = _rff(x[start:start + BLOCK_ROWS], True)
        sums += batch.sum(axis=0)
        gram += batch.T @ batch
        cross += batch.T @ centered_y[start:start + BLOCK_ROWS]
    center = sums / len(x)
    gram -= np.outer(sums, center)
    cross -= center * centered_y.sum()
    return center, gram, cross


def _solve_penalty(gram, cross, n, penalty):
    regularized = gram.copy()
    regularized.flat[::len(regularized) + 1] += n * penalty
    return solve(regularized, cross, assume_a="pos", overwrite_a=True, check_finite=False)


def _solve_grid(gram, cross, n, stage):
    if stage < 3:
        return np.column_stack([_solve_penalty(gram, cross, n, penalty) for penalty in LAMBDAS])
    values, vectors = eigh(gram, overwrite_a=True, check_finite=False, driver="evd")
    rotated = vectors.T @ cross
    return vectors @ (rotated[:, None] / (values[:, None] + n * np.asarray(LAMBDAS)))


def _fit_branch(x, centered_y, y_mean, stage, *, rff):
    if rff and stage >= 4:
        center, gram, cross = _blocked_moments(x, centered_y)
    else:
        z = _rff(x, stage >= 1) if rff else x.copy()
        center = z.mean(axis=0)
        if stage == 0:
            coefficients = []
            for penalty in LAMBDAS:
                centered = z - center
                coefficients.append(_solve_penalty(centered.T @ centered, centered.T @ centered_y, len(x), penalty))
            coefficients = np.column_stack(coefficients)
            return coefficients, y_mean - center @ coefficients
        z -= center
        if stage == 1:
            coefficients = np.column_stack([
                _solve_penalty(z.T @ z, z.T @ centered_y, len(x), penalty) for penalty in LAMBDAS
            ])
            return coefficients, y_mean - center @ coefficients
        gram, cross = z.T @ z, z.T @ centered_y
    coefficients = _solve_grid(gram, cross, len(x), stage)
    return coefficients, y_mean - center @ coefficients


def _threads(stage):
    return 1 if stage >= 5 else 4


@dataclass
class FitGrid:
    stage: int
    mean: np.ndarray
    scale: np.ndarray
    coefficients: dict
    intercepts: dict


def fit_grid(x, y, *, stage=5):
    """Fit both branches on the same rows, with LAMBDAS in parameter-column order."""
    if type(stage) is not int or not 0 <= stage < len(STAGES):
        raise ValueError("Unknown RFF optimization stage")
    x, y = _x(x), np.asarray(y, dtype=np.float64)
    if not len(x) or y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Ridge needs one finite response per training row")
    scaler = StandardScaler()
    standardized = scaler.fit_transform(x)
    y_mean = float(y.mean())
    centered_y = y - y_mean
    coefficients, intercepts = {}, {}
    with threadpool_limits(limits=_threads(stage), user_api="blas"):
        for method in METHODS:
            coefficients[method], intercepts[method] = _fit_branch(
                standardized, centered_y, y_mean, stage, rff=method == "rff_ridge",
            )
    return FitGrid(stage, scaler.mean_, scaler.scale_, coefficients, intercepts)


def _predict_rff(x, coefficients, intercepts, stage):
    if stage < 4:
        return _rff(x, stage >= 1) @ coefficients + intercepts
    result = np.empty((len(x), *coefficients.shape[1:]), dtype=np.float64)
    for start in range(0, len(x), BLOCK_ROWS):
        window = slice(start, start + BLOCK_ROWS)
        result[window] = _rff(x[window], True) @ coefficients + intercepts
    return result


def _standardize(x, mean, scale):
    return (_x(x) - mean) / scale


def predict_grid(fit, x):
    standardized = _standardize(x, fit.mean, fit.scale)
    with threadpool_limits(limits=_threads(fit.stage), user_api="blas"):
        return {
            "ridge": standardized @ fit.coefficients["ridge"] + fit.intercepts["ridge"],
            "rff_ridge": _predict_rff(standardized, fit.coefficients["rff_ridge"],
                                      fit.intercepts["rff_ridge"], fit.stage),
        }


def model_record(fit, method, penalty):
    column = LAMBDAS.index(penalty)
    record = dict(schema=1, method=method, penalty=penalty, stage=fit.stage,
                  standard_mean=fit.mean.tolist(), standard_scale=fit.scale.tolist(),
                  coef=fit.coefficients[method][:, column].tolist(),
                  intercept=float(fit.intercepts[method][column]))
    if method == "rff_ridge":
        record["projection"] = _projection_spec()
    return record


def _projection_spec():
    return dict(rng="numpy-pcg64", seed=SEED, gamma=GAMMA, features=FEATURES_RFF)


def predict_record(record, x):
    method, stage = record["method"], record["stage"]
    if (record["schema"] != 1 or method not in METHODS or record["penalty"] not in LAMBDAS
            or type(stage) is not int or not 0 <= stage < len(STAGES)):
        raise ValueError("Unknown or incompatible persisted RFF model")
    standardized = _standardize(x, record["standard_mean"], record["standard_scale"])
    coefficients, intercept = np.asarray(record["coef"]), float(record["intercept"])
    with threadpool_limits(limits=_threads(stage), user_api="blas"):
        if method == "ridge":
            return standardized @ coefficients + intercept
        if record.get("projection") != _projection_spec():
            raise ValueError("RFF projection identity differs")
        return _predict_rff(standardized, coefficients, intercept, stage)

