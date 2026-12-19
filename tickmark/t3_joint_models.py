"""T3 date-weighted PLS2, exact RBF ridge and stock random-intercept models."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from scipy.special import logsumexp, softmax
from sklearn.metrics.pairwise import rbf_kernel

from threadpoolctl import threadpool_limits


OPTIONS = {"pls": (2, 4), "krr": (0.1, 1.0), "mixed": ("empirical", "double_empirical")}
PARAMS = {
    "options": OPTIONS,
    "label_order": ["down", "flat", "up", "U", "D", "y"],
    "training_weights": "Equal total weight per decision date, normalized to mean one within each target mask",
    "input_scaling": "Weighted mean and scale on all admitted training rows",
    "pls": "Weighted PLS2 with dominant cross-covariance direction and observed-only target centering, scaling and deflation",
    "krr": "Exact RBF using the median squared distance on all standardized training pairs; one Cholesky factor per label mask and alpha",
    "mixed": {
        "fixed_alpha": 0.01,
        "random_penalty_floor": 1.0,
        "empirical_multiplier": {"empirical": 1.0, "double_empirical": 2.0},
        "logit_max_iterations": 300,
        "continuous_random_penalty": "Weighted within-stock residual variance / nonnegative between-stock variance",
        "direction_random_penalty": "Training multinomial residual shrinkage reduced to a pooled stock intercept variance",
    },
    "nonnegative_predictions": ["U", "D"],
    "raw_class_scores_require_external_oof_calibration": ["pls", "krr"],
}


def _weights(days):
    _, inverse, count = np.unique(days, return_inverse=True, return_counts=True)
    return len(days) / (len(count) * count[inverse])


def _scale(x, weights):
    if not len(x):
        return np.zeros(x.shape[1]), np.ones(x.shape[1])
    center = np.average(x, weights=weights, axis=0)
    scale = np.sqrt(np.average((x - center) ** 2, weights=weights, axis=0))
    return center, np.where(scale > 1e-12, scale, 1.)


def _prepare(x, targets, assets, days):
    x, y = np.asarray(x, dtype=float), np.asarray(targets, dtype=float)
    assets, days = np.asarray(assets, dtype=str), np.asarray(days, dtype=str)
    if x.ndim != 2 or not x.shape[1] or y.shape != (len(x), 6):
        raise ValueError("T3 joint training requires a feature matrix and six target columns")
    if assets.shape != (len(x),) or days.shape != (len(x),):
        raise ValueError("T3 joint training requires one permanent security and date per row")
    available = np.isfinite(y)
    if (not np.isfinite(x).all() or np.isinf(y).any()
            or not available.any(axis=1).all() or (assets == "").any() or (days == "").any()):
        raise ValueError("Invalid or unlabelled T3 joint training row")
    direction = available[:, 0]
    if (not np.array_equal(available[:, :5], np.broadcast_to(direction[:, None], (len(x), 5)))
            or not np.isin(y[direction, :3], (0., 1.)).all()
            or not np.all(y[direction, :3].sum(axis=1) == 1.)
            or (y[direction, 3:5] < 0).any()):
        raise ValueError("T3 own labels require one class and both nonnegative realized heads")
    weights = _weights(days) if len(days) else np.empty(0)
    center, scale = _scale(x, weights)
    return (x - center) / scale, y, assets, days, center, scale


def _mask_groups(y):
    groups = {}
    for column, known in enumerate(np.isfinite(y).T):
        if known.any():
            groups.setdefault(known.tobytes(), (known, []))[1].append(column)
    return groups.values()


@dataclass
class _Joint:
    name: str
    center: np.ndarray
    scale: np.ndarray
    body: object
    audit: dict


@dataclass
class _PLS:
    means: np.ndarray
    scales: np.ndarray
    components: list

    def score(self, x):
        prediction = np.zeros((len(x), 6))
        for weights, x_loadings, y_loadings in self.components:
            score = x @ weights
            prediction += score[:, None] * y_loadings
            x = x - score[:, None] * x_loadings
        return self.means + prediction * self.scales


def _pls(z, y, days, components):
    means, scales, residual = np.full(6, np.nan), np.ones(6), np.zeros_like(y)
    weights = np.zeros_like(y)
    for mask, columns in _mask_groups(y):
        target = y[np.ix_(mask, columns)]
        weight = _weights(days[mask])
        means[columns], scales[columns] = _scale(target, weight)
        residual[np.ix_(mask, columns)] = (target - means[columns]) / scales[columns]
        weights[np.ix_(mask, columns)] = (weight / weight.sum())[:, None]
    x_weight = _weights(days) if len(days) else np.empty(0)
    fitted = []
    for _ in range(min(components, z.shape[1], max(0, len(z) - 1))):
        covariance = z.T @ (weights * residual)
        directions, singular, _ = np.linalg.svd(covariance, full_matrices=False)
        if singular[0] <= 1e-12:
            break
        direction = directions[:, 0]
        score = z @ direction
        variance = np.dot(x_weight, score * score)
        if variance <= 1e-12:
            break
        loading = z.T @ (x_weight * score) / variance
        weighted_score = weights * score[:, None]
        denominator = weighted_score.T @ score
        response_loading = np.divide(
            np.einsum("ij,ij->j", weighted_score, residual), denominator,
            out=np.zeros(6), where=denominator > 1e-12,
        )
        fitted.append((direction, loading, response_loading))
        z = z - score[:, None] * loading
        residual = residual - (weights > 0) * score[:, None] * response_loading
    return _PLS(means, scales, fitted), {"components_fitted": len(fitted)}


@dataclass
class _Kernel:
    gamma: float
    heads: list

    def score(self, x):
        out = np.full((len(x), 6), np.nan)
        for columns, training, weighted_dual, center in self.heads:
            out[:, columns] = rbf_kernel(x, training, gamma=self.gamma) @ weighted_dual + center
        return out


def _kernel_candidates(z, y, days, options):
    distances = pdist(z, metric="sqeuclidean") if len(z) > 1 else np.empty(0)
    median = float(np.median(distances, overwrite_input=True)) if len(distances) else 0.
    del distances
    gamma = 1.0 / (2.0 * median) if median > 1e-12 else 1.0
    estimators = {alpha: _Kernel(gamma, []) for alpha in options}
    masks = []
    for known, columns in _mask_groups(y):
        training = z[known]
        targets = y[np.ix_(known, columns)]
        weight = _weights(days[known])
        center = np.average(targets, axis=0, weights=weight)
        root = np.sqrt(weight)
        gram = rbf_kernel(training, gamma=gamma)
        gram *= root[:, None]
        gram *= root[None, :]
        rhs = root[:, None] * (targets - center)
        for alpha, estimator in estimators.items():
            system = np.array(gram, order="F", copy=True)
            system.flat[::len(gram) + 1] += alpha
            factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
            dual = cho_solve(factor, rhs, check_finite=False) * root[:, None]
            estimator.heads.append((columns, training, dual, center))
            del system, factor
        masks.append({"outputs": columns, "training_rows": len(training), "training_dates": int(len(np.unique(days[known])))})
        del gram
    return {alpha: (model, {"median_squared_distance": median, "gamma": gamma, "masks": masks})
            for alpha, model in estimators.items()}


def _group_sum(group, values, size):
    if values.ndim == 1:
        return np.bincount(group, weights=values, minlength=size)
    return np.column_stack([np.bincount(group, weights=column, minlength=size) for column in values.T])


def _population(variables, y, w):
    gram = variables.T @ (w[:, None] * variables)
    slopes = np.arange(1, len(gram))
    gram[slopes, slopes] += PARAMS["mixed"]["fixed_alpha"]
    rhs = variables.T @ (w[:, None] * y)
    return gram, rhs, np.linalg.solve(gram, rhs)


def _variance_ratio(residual, group, count, w):
    """Estimate a random stock intercept variance and measurement noise using training residuals."""
    mass = _group_sum(group, w, count)
    square_mass = _group_sum(group, w * w, count)
    total = mass.sum()
    residual_means = _group_sum(group, w[:, None] * residual, count) / mass[:, None]
    within_dof = total - np.sum(square_mass / mass)
    between_dof = total - np.dot(mass, mass) / total
    if within_dof <= 0 or between_dof <= 0:
        return np.full(residual.shape[1], np.inf)
    noise = ((residual - residual_means[group]) ** 2 * w[:, None]).sum(axis=0) / within_dof
    overall = np.average(residual, axis=0, weights=w)
    between = (((residual_means - overall) ** 2) * mass[:, None]).sum(axis=0)
    sampling_noise = np.dot(1. - mass / total, square_mass / mass) * noise
    variance = (between - sampling_noise) / between_dof
    return np.maximum(PARAMS["mixed"]["random_penalty_floor"], np.divide(
        noise, variance, out=np.full_like(noise, np.inf), where=variance > 1e-12,
    ))


@dataclass
class _RandomIntercept:
    population: np.ndarray
    assets: np.ndarray
    offsets: np.ndarray

    def score(self, variables, assets):
        prediction = variables @ self.population
        if len(self.assets):
            location = np.minimum(np.searchsorted(self.assets, assets), len(self.assets) - 1)
            present = self.assets[location] == assets
            prediction[present] += self.offsets[location[present]]
        return prediction


def _mixed_continuous(x, y, assets, days, factor):
    w = _weights(days)
    ids, groups = np.unique(assets, return_inverse=True)
    gram, rhs, baseline = _population(x, y, w)
    residual = y - x @ baseline
    shrink = factor * _variance_ratio(residual, groups, len(ids), w)
    stock_mass = _group_sum(groups, w, len(ids))
    stock_cross = _group_sum(groups, w[:, None] * x, len(ids))
    stock_target = _group_sum(groups, w[:, None] * y, len(ids))
    population, offsets = [], []
    for i, penalty in enumerate(shrink):
        inverse = 1. / (stock_mass + penalty)
        adjusted = stock_cross.T * inverse
        beta = np.linalg.solve(gram - adjusted @ stock_cross, rhs[:, i] - adjusted @ stock_target[:, i])
        population.append(beta)
        offsets.append(inverse * (stock_target[:, i] - stock_cross @ beta))
    return _RandomIntercept(np.column_stack(population), ids, np.column_stack(offsets)), shrink


def _logit_fit(x, y, w, groups, group_count, fixed_start, penalty):
    features, classes = x.shape[1], y.shape[1]
    fixed_alpha = PARAMS["mixed"]["fixed_alpha"]
    randomized = np.isfinite(penalty)
    offsets = group_count if randomized else 0
    scale = w.sum()

    def objective(flat):
        coef = flat.reshape(features + offsets, classes)
        fixed, random = coef[:features], coef[features:]
        score = x @ fixed
        if randomized:
            score += random[groups]
        normalizer = logsumexp(score, axis=1)
        value = np.dot(w, normalizer - np.einsum("ij,ij->i", y, score))
        value += fixed_alpha / 2 * np.square(fixed[1:]).sum()
        derivative = w[:, None] * (np.exp(score - normalizer[:, None]) - y)
        fixed_gradient = x.T @ derivative
        fixed_gradient[1:] += fixed_alpha * fixed[1:]
        if randomized:
            value += penalty / 2 * np.square(random).sum()
            random_gradient = _group_sum(groups, derivative, group_count) + penalty * random
            fixed_gradient = np.concatenate((fixed_gradient, random_gradient), axis=0)
        return value / scale, fixed_gradient.ravel() / scale

    start = np.vstack((fixed_start, np.zeros((offsets, classes))))
    opt = minimize(objective, start.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": PARAMS["mixed"]["logit_max_iterations"], "ftol": 1e-10, "gtol": 1e-7})
    values = opt.x.reshape(features + offsets, classes)
    return values[:features], values[features:], bool(opt.success)


def _mixed_direction(x, target, assets, days, factor):
    w = _weights(days)
    ids, groups = np.unique(assets, return_inverse=True)
    prior = np.average(target, axis=0, weights=w)
    if (prior == 0.).any():
        return None, prior, {"status": "history_missing_class", "stock_penalty": None}
    start = np.zeros((x.shape[1], 3))
    start[0] = np.log(prior)
    fixed, _, good = _logit_fit(x, target, w, groups, len(ids), start, np.inf)
    if not good:
        return None, prior, {"status": "history_fixed_fit_unconverged", "stock_penalty": None}
    residual = target - softmax(x @ fixed, axis=1)
    per_class = _variance_ratio(residual, groups, len(ids), w)
    precision = np.mean(1. / per_class)
    shrink = factor / precision if precision else np.inf
    if np.isfinite(shrink):
        beta, values, good = _logit_fit(x, target, w, groups, len(ids), fixed, shrink)
        if good:
            return _RandomIntercept(beta, ids, values), prior, {"status": "random", "stock_penalty": float(shrink)}
    fixed_model = _RandomIntercept(fixed, ids[:0], np.empty((0, 3)))
    return fixed_model, prior, {"status": "fixed_only" if not np.isfinite(shrink) else "fixed_random_fit_unconverged",
                                "stock_penalty": float(shrink) if np.isfinite(shrink) else None}


@dataclass
class _Mixed:
    direction: _RandomIntercept | None
    prior: np.ndarray
    continuous: list

    def score(self, x, assets):
        variables = np.column_stack((np.ones(len(x)), x))
        values = np.full((len(x), 6), np.nan)
        if self.direction is None:
            values[:, :3] = self.prior
        else:
            values[:, :3] = softmax(self.direction.score(variables, assets), axis=1)
        for columns, head in self.continuous:
            values[:, columns] = head.score(variables, assets)
        return values


def _mixed(z, y, assets, days, option):
    x = np.column_stack((np.ones(len(z)), z))
    multiplier = PARAMS["mixed"]["empirical_multiplier"][option]
    direction, prior = None, np.full(3, np.nan)
    direction_audit = {"status": "no_ready_own_labels", "stock_penalty": None}
    own = np.isfinite(y[:, 0])
    if own.any():
        direction, prior, direction_audit = _mixed_direction(x[own], y[own, :3], assets[own], days[own], multiplier)
    heads, diagnostics = [], []
    for known, columns in _mask_groups(y[:, 3:]):
        columns = [column + 3 for column in columns]
        head, precision = _mixed_continuous(x[known], y[np.ix_(known, columns)], assets[known], days[known], multiplier)
        heads.append((columns, head))
        diagnostics.append({"outputs": columns, "stocks": int(len(head.assets)),
                            "stock_penalty": [float(value) if np.isfinite(value) else None for value in precision]})
    return _Mixed(direction, prior, heads), {"direction": direction_audit, "continuous": diagnostics}


def fit_candidates(name, x, targets, assets, days, options=None, *, probe=False):
    """Fit all requested options on exactly the same samples. Kernel options share their Gram."""
    if name not in OPTIONS:
        raise ValueError(f"Unknown T3 joint model {name}")
    selected = OPTIONS[name] if options is None else tuple(options)
    if not selected or len(set(selected)) != len(selected) or any(option not in OPTIONS[name] for option in selected):
        raise ValueError(f"Unregistered T3 {name} option")
    del probe  # The resource probe uses the same qualified data and estimators.
    with threadpool_limits(limits=1):
        z, y, asset_ids, date_ids, center, scale = _prepare(x, targets, assets, days)
        if name == "krr":
            fitted = _kernel_candidates(z, y, date_ids, selected)
        elif name == "pls":
            fitted = {option: _pls(z, y, date_ids, option) for option in selected}
        else:
            fitted = {option: _mixed(z, y, asset_ids, date_ids, option) for option in selected}
    known = np.isfinite(y)
    members = {key: int(mask.sum()) for key, mask in (
        ("own", known[:, 0]), ("relative", known[:, 5]), ("both", known[:, 0] & known[:, 5]),
        ("own_only", known[:, 0] & ~known[:, 5]), ("relative_only", known[:, 5] & ~known[:, 0]),
    )}
    return {option: _Joint(name, center, scale, body, {"option": option, "fit_rows": members,
               "fit_cases_by_output": known.sum(axis=0).tolist(),
               "fit_dates_by_output": [int(len(np.unique(date_ids[column]))) for column in known.T], **audit})
            for option, (body, audit) in fitted.items()}


def fit(name, x, targets, assets, days, option, *, probe=False):
    """Fit one registered T3 candidate with the six fixed target columns."""
    return fit_candidates(name, x, targets, assets, days, (option,), probe=probe)[option]


def predict(model, x, assets):
    """Return PLS/KRR class scores or mixed probabilities, and U, D and y forecasts."""
    x, names = np.asarray(x, dtype=float), np.asarray(assets, dtype=str)
    if x.ndim != 2 or x.shape[1:] != model.center.shape or names.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Invalid T3 joint prediction matrix or security identity")
    if not len(x):
        return {"probability": np.empty((0, 3)), "up": np.empty(0), "down": np.empty(0), "relative": np.empty(0)}
    z = (x - model.center) / model.scale
    with threadpool_limits(limits=1):
        forecasts = model.body.score(z, names) if model.name == "mixed" else model.body.score(z)
    return {"probability": forecasts[:, :3], "up": np.maximum(0., forecasts[:, 3]),
            "down": np.maximum(0., forecasts[:, 4]), "relative": forecasts[:, 5]}

