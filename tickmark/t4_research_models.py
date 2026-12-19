"""Frozen T4 tabular estimators on bounded, re-iterable development batches."""
from dataclasses import dataclass
from math import ceil

import numpy as np

from .t4_intraday_data import REALTIME_FEATURES


TARGETS = ("cost_now", "fill_now", "cost_wait", "fill_wait")
TABULAR_METHODS = ("ridge", "hist_gbdt", "gam", "str", "str_ablation", "extra_trees",
                   "mixed_ridge", "quantile", "tail_history")
PRICE = REALTIME_FEATURES.index("side_signed_return_5m")
VOLUME = REALTIME_FEATURES.index("relative_log_volume_5m")
ELAPSED = REALTIME_FEATURES.index("minutes_since_open")
CAPACITY = REALTIME_FEATURES.index("expected_fill_fraction")
HISTORY = REALTIME_FEATURES.index("capacity_history_count")
CHUNK_ROWS = 65_536
HIST_GBDT = dict(max_depth=2, max_leaf_nodes=4, max_iter=48, learning_rate=0.05,
                 min_samples_leaf=20, early_stopping=False, random_state=47)
EXTRA_TREES = dict(n_estimators=32, max_depth=6, min_samples_leaf=16, max_features=1.0,
                   bootstrap=False, n_jobs=1, random_state=47)
RIDGE_ALPHA = 1.0
GAM_ALPHA = 10.0
STR_ALPHA = 1.0
MIXED_ALPHA = 200.0
SPLINE_KNOTS = (-3, -2, -1, 0, 1, 2, 3)
SPLINE_DEGREE = 3
TAIL_Q = 0.90
TAIL_BUCKET_MINUTES = 30
TAIL_TIME_BUCKETS = 13
TAIL_CAPACITY_THRESHOLD = 0.95
TAIL_LINEAR_STEP = 0.25
TAIL_LINEAR_BOUND = 500
TAIL_OUTER_BOUND = 1e8
TAIL_OUTER_RATIO = 1.05
TAIL_GROUPS = 3 * TAIL_TIME_BUCKETS
_POSITIVE_OUTER = TAIL_LINEAR_BOUND * TAIL_OUTER_RATIO ** np.arange(
    1, ceil(np.log(TAIL_OUTER_BOUND / TAIL_LINEAR_BOUND) / np.log(TAIL_OUTER_RATIO)) + 1
)
TAIL_EDGES = np.r_[-_POSITIVE_OUTER[::-1],
                   np.arange(-TAIL_LINEAR_BOUND, TAIL_LINEAR_BOUND + TAIL_LINEAR_STEP,
                             TAIL_LINEAR_STEP),
                   _POSITIVE_OUTER]

MODEL_PROTOCOL = {
    "features": list(REALTIME_FEATURES),
    "targets": list(TARGETS),
    "training_rows": "finite common features; independent finite target mask for each head",
    "prediction": "clip each fill head to [0,1]; unavailable feature rows produce NaN",
    "ridge": {"alpha": RIDGE_ALPHA, "scaler": "per-head training mean and population deviation"},
    "hist_gbdt": {"loss": "squared_error", **HIST_GBDT},
    "gam": {"alpha": GAM_ALPHA, "degree": SPLINE_DEGREE, "knots": list(SPLINE_KNOTS),
            "basis": "additive standardized cubic B-splines with constant extrapolation"},
    "str": {"alpha": STR_ALPHA, "core": "linear features and centered logistic volume gate",
            "gate_feature": REALTIME_FEATURES[VOLUME], "gate": "tanh(z_volume / 2)",
            "interaction": REALTIME_FEATURES[PRICE] + " multiplied by centered logistic gate",
            "interaction_price_clip": [-6, 6]},
    "str_ablation": {"alpha": STR_ALPHA, "core": "same STR features with the interaction removed"},
    "extra_trees": EXTRA_TREES,
    "mixed_ridge": {"fixed": "identical fitted Ridge heads", "slope": REALTIME_FEATURES[PRICE],
                    "slope_alpha": MIXED_ALPHA, "asset_fallback": "zero slope correction"},
    "quantile": {"quantile": TAIL_Q, "tail_target": "cost_wait - cost_now", "heads": "Ridge",
                 "tail": {"loss": "quantile", **HIST_GBDT}},
    "tail_history": {"quantile": TAIL_Q, "tail_target": "cost_wait - cost_now",
                     "heads": "Ridge", "bucket_minutes": TAIL_BUCKET_MINUTES,
                     "capacity_threshold": TAIL_CAPACITY_THRESHOLD,
                     "capacity_groups": ["unknown", "tight", "wide"],
                     "fallback": "pooled training histogram for empty groups",
                     "histogram": {"center_step_bps": TAIL_LINEAR_STEP,
                                   "center_limit_bps": TAIL_LINEAR_BOUND,
                                   "outer_growth": TAIL_OUTER_RATIO,
                                   "outer_limit_bps": TAIL_OUTER_BOUND,
                                   "estimate": "upper endpoint of the nearest-rank quantile bucket"}},
    "tree_batches": {"rows": CHUNK_ROWS, "order": "input order; remainder retained",
                     "combine": "per-head mean of chunk predictions weighted by finite target rows",
                     "quantile_combine": "row-weighted mean of conditional chunk q90 estimates"},
}

_ALIASES = {"gbdt": "hist_gbdt", "shallow_gbdt": "hist_gbdt", "mixed_effects": "mixed_ridge",
            "quantile_gbdt": "quantile", "historical_q90": "tail_history"}


class MissingTargets(ValueError):
    """A chronological fitting unit has no usable examples for a required head."""

    def __init__(self, targets):
        self.targets = tuple(targets)
        super().__init__("T4 tabular fit has no finite rows for " + ", ".join(self.targets))


def _batches(batches):
    width = len(REALTIME_FEATURES)
    for x, y, assets in batches():
        x, y, assets = np.asarray(x), np.asarray(y), np.asarray(assets)
        if (x.ndim != 2 or x.shape[1] != width or y.shape != (len(x), len(TARGETS))
                or assets.shape != (len(x),) or not np.issubdtype(assets.dtype, np.integer)):
            raise ValueError("T4 tabular batch does not match the fixed feature, target and asset schema")
        for i in range(0, len(x), CHUNK_ROWS):
            block = x[i:i + CHUNK_ROWS]
            eligible = np.isfinite(block).all(axis=1)
            if eligible.any():
                yield block[eligible].astype(np.float32, copy=False), y[i:i + CHUNK_ROWS][eligible], assets[i:i + CHUNK_ROWS][eligible]


def _tree_chunks(batches):
    """Make fixed boundaries independent of how the reader groups storage blocks."""
    x = np.empty((CHUNK_ROWS, len(REALTIME_FEATURES)), dtype=np.float32)
    y = np.empty((CHUNK_ROWS, len(TARGETS)))
    used = 0
    for features, outcomes, _ in _batches(batches):
        offset = 0
        while offset < len(features):
            size = min(CHUNK_ROWS - used, len(features) - offset)
            x[used:used + size] = features[offset:offset + size]
            y[used:used + size] = outcomes[offset:offset + size]
            used += size
            offset += size
            if used == CHUNK_ROWS:
                yield x, y
                used = 0
    if used:
        yield x[:used], y[:used]


@dataclass
class _Moments:
    n: int
    total: np.ndarray
    squares: np.ndarray
    cross: np.ndarray
    outcome: float = 0.0

    @classmethod
    def empty(cls, width):
        return cls(0, np.zeros(width), np.zeros((width, width)), np.zeros(width))

    def add(self, x, y=None):
        if not len(x):
            return
        self.n += len(x)
        self.total += x.sum(axis=0)
        self.squares += x.T @ x
        if y is not None:
            self.outcome += y.sum()
            self.cross += x.T @ y

    def location_scale(self):
        mean = self.total / self.n
        variance = self.squares.diagonal() / self.n - mean ** 2
        # Near constants follow the fixed scaler convention of unit scale.
        error = np.finfo(float).eps * (self.squares.diagonal() / self.n + mean ** 2) * 8
        scale = np.sqrt(np.where(variance > error, variance, 1.0))
        return mean, scale

    def ridge(self, alpha):
        mean, scale = self.location_scale()
        target_mean = self.outcome / self.n
        covariance = self.squares - self.n * np.outer(mean, mean)
        covariance /= np.outer(scale, scale)
        covariance.flat[::len(mean) + 1] += alpha
        rhs = (self.cross - self.outcome * mean) / scale
        coefficient = np.linalg.solve(covariance, rhs)
        return mean, scale, target_mean, coefficient


@dataclass
class _Features:
    kind: str
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    def __call__(self, features):
        if self.kind == "ridge":
            return features.astype(float, copy=False)
        z = (features - self.mean) / self.scale
        if self.kind in ("str", "str_ablation"):
            gate = np.tanh(z[:, VOLUME] / 2)
            if self.kind == "str":
                interaction = gate * np.clip(z[:, PRICE], -6, 6)
                return np.column_stack((z, gate, interaction))
            return np.column_stack((z, gate))
        from scipy.interpolate import BSpline
        lo, hi = SPLINE_KNOTS[0], SPLINE_KNOTS[-1]
        knots = np.r_[[lo] * SPLINE_DEGREE, SPLINE_KNOTS, [hi] * SPLINE_DEGREE]
        return np.hstack([
            BSpline.design_matrix(np.clip(column, lo, hi), knots, SPLINE_DEGREE).toarray()[:, :-1]
            for column in z.T
        ])


@dataclass
class _Ridge:
    mapping: _Features
    heads: tuple

    def predict(self, features):
        mapped = self.mapping(features)
        return np.column_stack([
            intercept + ((mapped - mean) / scale) @ coefficient
            for mean, scale, intercept, coefficient in self.heads
        ])


def _required(names, counts):
    missing = [name for name, count in zip(names, counts) if count == 0]
    if missing:
        raise MissingTargets(missing)


def _ridge(batches, mapping=None, alpha=RIDGE_ALPHA):
    mapping = mapping or _Features("ridge")
    moments = None
    for features, outcomes, _ in _batches(batches):
        mapped = mapping(features)
        if moments is None:
            moments = [_Moments.empty(mapped.shape[1]) for _ in TARGETS]
        for index, term in enumerate(moments):
            target = outcomes[:, index]
            keep = np.isfinite(target)
            term.add(mapped[keep], target[keep])
    _required(TARGETS, [term.n for term in moments] if moments else [0] * len(TARGETS))
    return _Ridge(mapping, tuple(term.ridge(alpha) for term in moments))


def _smooth_fit(name, batches):
    scale_source = _Moments.empty(len(REALTIME_FEATURES))
    for x, y, _ in _batches(batches):
        eligible = np.isfinite(y).any(axis=1)
        scale_source.add(x[eligible].astype(float))
    if not scale_source.n:
        raise MissingTargets(TARGETS)
    center, scale = scale_source.location_scale()
    return _ridge(batches, _Features(name, center, scale), GAM_ALPHA if name == "gam" else STR_ALPHA)


@dataclass
class _TreeHeads:
    members: tuple

    def predict(self, features):
        values = []
        for head in self.members:
            weight = sum(count for count, _ in head)
            values.append(sum(count * model.predict(features) for count, model in head) / weight)
        return np.column_stack(values)


def _trees(name, batches):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

    tail = name == "quantile"
    names = ("cost_wait - cost_now",) if tail else TARGETS
    heads = [[] for _ in names]
    for x, y in _tree_chunks(batches):
        outcomes = (y[:, 2] - y[:, 0])[:, None] if tail else y
        for index, members in enumerate(heads):
            target = outcomes[:, index]
            keep = np.isfinite(target)
            count = int(keep.sum())
            if not count:
                continue
            if name == "extra_trees":
                model = ExtraTreesRegressor(**EXTRA_TREES)
            else:
                loss = {"loss": "quantile", "quantile": TAIL_Q} if tail else {"loss": "squared_error"}
                model = HistGradientBoostingRegressor(**HIST_GBDT, **loss)
            model.fit(x[keep], target[keep])
            members.append((count, model))
    _required(names, [len(members) for members in heads])
    return _TreeHeads(tuple(tuple(members) for members in heads))


@dataclass
class _Mixed:
    fixed: _Ridge
    groups: tuple

    def predict(self, features, assets):
        mean = self.fixed.predict(features)
        for index, (keys, effects) in enumerate(self.groups):
            if not len(keys):
                continue
            location = np.minimum(np.searchsorted(keys, assets), len(keys) - 1)
            fixed_mean, scale, _, _ = self.fixed.heads[index]
            slope = np.where(keys[location] == assets, effects[location], 0.0)
            mean[:, index] += slope * ((features[:, PRICE] - fixed_mean[PRICE]) / scale[PRICE])
        return mean


def _mixed_fit(batches):
    fixed = _ridge(batches)
    moments = [{} for _ in TARGETS]
    for features, outcomes, assets in _batches(batches):
        prediction = fixed.predict(features)
        for index, (mean, scale, _, _) in enumerate(fixed.heads):
            keep = np.isfinite(outcomes[:, index])
            if not keep.any():
                continue
            z = (features[keep, PRICE] - mean[PRICE]) / scale[PRICE]
            residual = outcomes[keep, index] - prediction[keep, index]
            keys, reverse = np.unique(assets[keep], return_inverse=True)
            covariance = np.bincount(reverse, weights=z * residual, minlength=len(keys))
            precision = np.bincount(reverse, weights=z * z, minlength=len(keys))
            target = moments[index]
            for asset, cross, squares in zip(keys, covariance, precision):
                prior_cross, prior_squares = target.get(asset, (0.0, 0.0))
                target[asset] = prior_cross + cross, prior_squares + squares
    groups = []
    for target in moments:
        keys = np.asarray(sorted(target), dtype=np.int64)
        effects = np.asarray([target[k][0] / (MIXED_ALPHA + target[k][1]) for k in keys])
        groups.append((keys, effects))
    return _Mixed(fixed, tuple(groups))


def _tail_group(features):
    clock = np.clip(np.floor(features[:, ELAPSED] / TAIL_BUCKET_MINUTES), 0,
                    TAIL_TIME_BUCKETS - 1).astype(np.int32)
    capacity = np.where(features[:, HISTORY] <= 0, 0,
                        np.where(features[:, CAPACITY] < TAIL_CAPACITY_THRESHOLD, 1, 2))
    return clock + TAIL_TIME_BUCKETS * capacity


@dataclass
class _HistoricalTail:
    quantiles: np.ndarray

    def predict(self, features):
        return self.quantiles[_tail_group(features)][:, None]


def _tail_fit(batches):
    counts = np.zeros((TAIL_GROUPS, len(TAIL_EDGES)), dtype=np.int64)
    for x, y, _ in _batches(batches):
        difference = y[:, 2] - y[:, 0]
        keep = np.isfinite(difference)
        upper = np.clip(np.searchsorted(TAIL_EDGES, difference[keep]), 0, len(TAIL_EDGES) - 1)
        np.add.at(counts, (_tail_group(x[keep]), upper), 1)
    pooled = counts.sum(axis=0)
    _required(("cost_wait - cost_now",), [pooled.sum()])
    quantiles = []
    for group in counts:
        if group.sum() == 0:
            group = pooled
        position = np.searchsorted(np.cumsum(group), ceil(TAIL_Q * group.sum()))
        quantiles.append(TAIL_EDGES[position])
    return _HistoricalTail(np.asarray(quantiles))


@dataclass
class TabularModel:
    mean: object
    tail: object | None = None

    def predict(self, x, assets):
        x, assets = np.asarray(x), np.asarray(assets)
        if x.ndim != 2 or x.shape[1] != len(REALTIME_FEATURES) or assets.shape != (len(x),):
            raise ValueError("T4 prediction does not match the fixed feature and asset schema")
        output = np.full((len(x), len(TARGETS) + int(self.tail is not None)), np.nan)
        finite = np.isfinite(x).all(axis=1)
        if finite.any():
            features = x[finite].astype(np.float32, copy=False)
            mean = (self.mean.predict(features, assets[finite]) if isinstance(self.mean, _Mixed)
                    else self.mean.predict(features))
            mean[:, (1, 3)] = np.clip(mean[:, (1, 3)], 0.0, 1.0)
            output[finite, :len(TARGETS)] = mean
            if self.tail is not None:
                output[finite, -1] = self.tail.predict(features)[:, 0]
        return output


def fit_tabular(name, batches):
    """Fit a frozen model from a repeatable callable yielding feature, target, asset batches."""
    name = _ALIASES.get(name, name)
    if name == "ridge":
        return TabularModel(_ridge(batches))
    if name in ("gam", "str", "str_ablation"):
        return TabularModel(_smooth_fit(name, batches))
    if name in ("hist_gbdt", "extra_trees"):
        return TabularModel(_trees(name, batches))
    if name == "mixed_ridge":
        return TabularModel(_mixed_fit(batches))
    if name == "quantile":
        return TabularModel(_ridge(batches), _trees(name, batches))
    if name == "tail_history":
        return TabularModel(_ridge(batches), _tail_fit(batches))
    raise ValueError(f"Unknown T4 tabular model: {name}")
