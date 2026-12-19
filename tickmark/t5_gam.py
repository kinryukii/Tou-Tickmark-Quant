"""Degree-one additive B-spline regression for T5's common-endpoint USD target."""
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from sklearn.preprocessing import SplineTransformer

METHOD = "t5_penalized_gam"
PARAMS = {"knots_per_feature": 4, "degree": 1, "knots": "training_min_max_uniform",
          "extrapolation": "constant", "mean_squared_loss": True,
          "second_difference_penalty": 0.01, "coefficient_l2": 1e-6,
          "constant_training_features": "drop", "intercept": "unpenalized"}
DEFAULT_OPTIMIZATION = 3
OPTIMIZATIONS = (
    "reference: general B-spline transform, augmented least squares",
    "solve penalized normal equations using Cholesky",
    "evaluate four linear B-spline hats directly",
    "fill the design matrix in place with contiguous columns",
    "accumulate sufficient statistics and score in blocks of 512 rows",
    "score via interpolation between the two adjacent coefficients",
)
_BLOCK_SIZE = 512
_KNOTS = np.arange(4, dtype=np.float64)


def _design(unit, stage, spline):
    n, p = unit.shape
    if stage < 2:
        return np.column_stack((np.ones(n), spline.transform(unit)))
    if stage == 2:
        hats = np.maximum(1.0 - np.abs(unit[:, :, None] - _KNOTS), 0.0)
        return np.column_stack((np.ones(n), hats.reshape(n, 4 * p)))
    design = np.empty((n, 1 + 4 * p), dtype=float, order="F")
    design[:, 0] = 1.0
    # Each slice is a view into the single output allocation.
    for k in range(4):
        columns = design[:, (1 + k)::4]
        np.subtract(unit, float(k), out=columns)
        np.abs(columns, out=columns)
        np.subtract(1.0, columns, out=columns)
        np.maximum(columns, 0.0, out=columns)
    return design


def _penalty(p):
    difference = np.diff(np.eye(4), n=2, axis=0)
    single = PARAMS["second_difference_penalty"] * (difference.T @ difference)
    single += PARAMS["coefficient_l2"] * np.eye(4)
    return block_diag(np.zeros((1, 1)), *([single] * p))


class PenalizedSplineGAM:
    """Fold-local additive conditional mean. The four knot values are per-feature effects."""

    def __init__(self, optimization=DEFAULT_OPTIMIZATION):
        if type(optimization) is not int or not 0 <= optimization < len(OPTIMIZATIONS):
            raise ValueError("Unknown T5 GAM optimization stage")
        self.optimization = optimization

    def _unit(self, x):
        unit = np.array(x[:, self.active_], dtype=float, order="F", copy=True)
        unit -= self.minimum_
        unit /= self.span_
        np.clip(unit, 0.0, 1.0, out=unit)
        unit *= 3.0
        return unit

    def _blocks(self, n):
        step = _BLOCK_SIZE if self.optimization >= 4 else max(n, 1)
        return (slice(start, min(n, start + step)) for start in range(0, n, step))

    def fit(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or y.shape != (len(x),) or not len(x) or not x.shape[1]:
            raise ValueError("T5 GAM expects nonempty aligned feature and target arrays")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite values in T5 GAM fit")
        self.n_features_in_ = x.shape[1]
        low, high = np.min(x, axis=0), np.max(x, axis=0)
        self.active_ = np.flatnonzero(high > low)
        self.minimum_ = low[self.active_]
        self.span_ = high[self.active_] - self.minimum_
        if not np.isfinite(self.span_).all():
            raise ValueError("Training span exceeds floating point range")
        p = len(self.active_)
        # The unpenalized intercept is the exact fit on a constant response.
        if not p or np.all(y == y[0]):
            self.coef_ = np.zeros(1 + 4 * p)
            self.coef_[0] = float(y[0]) if np.all(y == y[0]) else y.mean()
            self.constant_ = True
            return self
        self.constant_ = False
        penalty = _penalty(p)
        self.spline_ = None
        if self.optimization < 2:
            knots = np.repeat(_KNOTS[:, None], p, axis=1)
            self.spline_ = SplineTransformer(knots=knots, degree=1, include_bias=True,
                                             extrapolation="constant").fit(knots)
        if self.optimization == 0:
            design = _design(self._unit(x), 0, self.spline_)
            # L.T @ L equals the quadratic penalty on non-intercept coefficients.
            extra = np.zeros((4 * p, 1 + 4 * p))
            extra[:, 1:] = np.linalg.cholesky(len(x) * penalty[1:, 1:]).T
            augmented = np.vstack((design, extra))
            self.coef_ = np.linalg.lstsq(augmented, np.r_[y, np.zeros(4 * p)], rcond=None)[0]
        else:
            gram = len(x) * penalty
            rhs = np.zeros(1 + 4 * p)
            for sl in self._blocks(len(x)):
                design = _design(self._unit(x[sl]), self.optimization, self.spline_)
                gram += design.T @ design
                rhs += design.T @ y[sl]
            self.coef_ = cho_solve(cho_factor(gram, check_finite=False), rhs, check_finite=False)
        if not np.isfinite(self.coef_).all():
            raise ValueError("Nonfinite fitted T5 GAM coefficients")
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Prediction inputs must match the finite T5 GAM training schema")
        if self.constant_:
            return np.full(len(x), self.coef_[0])
        prediction = np.empty(len(x))
        for sl in self._blocks(len(x)):
            unit = self._unit(x[sl])
            if self.optimization < 5:
                prediction[sl] = _design(unit, self.optimization, self.spline_) @ self.coef_
            else:
                left = np.minimum(unit.astype(np.intp), 2)
                fraction = unit - left
                indices = 1 + 4 * np.arange(unit.shape[1]) + left
                lower = self.coef_[indices]
                prediction[sl] = self.coef_[0] + np.sum(
                    lower + fraction * (self.coef_[indices + 1] - lower), axis=1)
        return prediction
