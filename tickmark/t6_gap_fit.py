"""Date-weighted T6 gap probability and conditional severity."""
from time import perf_counter
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeWarning, linprog, minimize
from scipy.sparse import csc_matrix, eye, hstack
from scipy.special import expit
from threadpoolctl import threadpool_limits


THRESHOLD = .05
PROBABILITY_GRID = (.001, .01, .1)
SEVERITY_GRID = (0., .001, .01)
QUANTILES = (.5, .9)
MIN_PROBABILITY_PER_CLASS = 10
MIN_SEVERITY_EVENTS = 20
MIN_SEVERITY_DATES = 10
PINBALL_DUAL_GAP = 2e-6
PINBALL_MAX_ITERATIONS = 5000
NO_MATURITY = np.iinfo(np.int64).max

MODEL_RULE = {
    "event_threshold": THRESHOLD, "probability_grid": PROBABILITY_GRID,
    "severity_grid": SEVERITY_GRID, "quantiles": QUANTILES,
    "probability_minimum_per_class": MIN_PROBABILITY_PER_CLASS,
    "severity_minimum": {"events": MIN_SEVERITY_EVENTS, "dates": MIN_SEVERITY_DATES},
    "selection": "earlier mature candidate OOF Brier and mean projected Q50/Q90 pinball",
    "fallback_lambda": {"probability": .1, "severity": .01},
    "penalty_ties": "prefer the strongest penalty, Q50 followed by Q90",
    "severity_solver": {"max_duality_gap": PINBALL_DUAL_GAP, "max_iterations": PINBALL_MAX_ITERATIONS},
}


def _weights(date_ids):
    counts = np.bincount(date_ids)
    weights = 1. / counts[date_ids]
    return weights / weights.sum()


def _quantile(values, weights, tau):
    order = np.argsort(values, kind="stable")
    cdf = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cdf, tau * cdf[-1])]])


def _pinball(actual, predicted, tau):
    residual = actual - predicted
    return np.maximum(tau * residual, (tau - 1.) * residual)


def _project(q50, q90):
    crossing = q50 > q90
    midpoint = (q50 + q90) * .5
    return (np.clip(np.where(crossing, midpoint, q50), THRESHOLD, 1.),
            np.clip(np.where(crossing, midpoint, q90), THRESHOLD, 1.))


def _impute(x, median, indicator):
    missing = np.isnan(x)
    filled = np.where(missing, median, x)
    return np.column_stack((filled, missing[:, indicator])) if indicator.any() else filled


def _transform(train, valid, names):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        median = np.nanmedian(train, axis=0)
    median = np.where(np.isnan(median), 0., median)
    indicator = np.isnan(train).any(axis=0)
    filled = _impute(train, median, indicator)
    retained = np.ptp(filled, axis=0) > 0
    center = filled.mean(axis=0)
    scale = filled.std(axis=0)
    # Missingness flags remain binary.
    center[train.shape[1]:] = 0.
    scale[train.shape[1]:] = 1.
    kept_center, kept_scale = center[retained], scale[retained]
    all_names = (*names, *(name + "__missing" for name, missing in zip(names, indicator) if missing))
    return ((filled[:, retained] - kept_center) / kept_scale,
            (_impute(valid, median, indicator)[:, retained] - kept_center) / kept_scale,
            {"input_features": list(names), "median": median.tolist(), "indicator": indicator.tolist(),
             "retained": retained.tolist(),
             "model_features": [name for name, keep in zip(all_names, retained) if keep],
             "center": kept_center.tolist(), "scale": kept_scale.tolist()})


def _logistic(design, y, weights, penalty, initial):
    def objective(coef):
        score = design @ coef
        error = expit(score) - y
        value = weights @ (np.logaddexp(0., score) - y * score)
        gradient = design.T @ (weights * error)
        gradient[1:] += penalty * coef[1:]
        return value + .5 * penalty * (coef[1:] @ coef[1:]), gradient

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 300})
    gradient = float(np.max(np.abs(result.jac)))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or not np.isfinite(gradient) or gradient > 2e-6:
        raise RuntimeError(f"T6 weighted logistic did not converge: {result.message}, gradient={gradient:g}")
    return result.x, {"iterations": int(result.nit), "gradient_max": gradient}


def _lp_design(design):
    identity = eye(len(design), format="csc")
    return hstack((csc_matrix(design), identity, -identity), format="csc")


def _pinball_lp(design, constraints, y, weights, tau):
    width = design.shape[1]
    costs = np.r_[np.zeros(width), tau * weights, (1. - tau) * weights]
    bounds = np.array([(-np.inf, np.inf)] * width + [(0., np.inf)] * (2 * len(y)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*threads")
        result = linprog(costs, A_eq=constraints, b_eq=y, bounds=bounds, method="highs-ipm",
                         options={"threads": 1})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"T6 weighted linear quantile did not converge: {result.message}")
    coef, dual = result.x[:width], result.eqlin.marginals
    gap = float(weights @ _pinball(y, design @ coef, tau) - dual @ y)
    if (abs(gap) > PINBALL_DUAL_GAP or np.max(np.abs(design.T @ dual)) > 1e-7
            or np.any(dual < (tau - 1.) * weights - 1e-7) or np.any(dual > tau * weights + 1e-7)):
        raise RuntimeError(f"T6 weighted linear quantile failed its optimality check: gap={gap:g}")
    return coef, {"iterations": int(result.nit), "duality_gap": max(0., gap)}


def _pinball_l2(design, gram, target, weights, tau, penalty, initial):
    """Use exact pinball proximal updates and certify the fitted L2 objective."""
    n, width = design.shape
    rho = 30. / n
    normal = gram.copy()
    normal[1:, 1:] += np.eye(width - 1) * (penalty / rho)
    update = cho_solve(cho_factor(normal), design.T)
    lower, upper = weights * (tau - 1.), weights * tau
    lower_step, upper_step = lower / rho, upper / rho
    residual = target - design @ initial
    scaled_dual = np.zeros(n)
    gap = np.inf
    for iteration in range(1, PINBALL_MAX_ITERATIONS + 1):
        coef = update @ (target - residual + scaled_dual)
        relaxed = 1.6 * (target - design @ coef) - .6 * residual
        step = relaxed + scaled_dual
        residual = step - np.clip(step, lower_step, upper_step)
        scaled_dual += relaxed - residual
        if iteration % 20 != 0:
            continue
        # Feasible dual point from a box-clipped vector. Correct the sum
        # to zero along available slack to obtain a valid lower bound.
        dual = np.clip(rho * scaled_dual, lower, upper)
        offset = dual.sum()
        if offset:
            slack = dual - lower if offset > 0 else upper - dual
            dual -= slack * (offset / slack.sum())
        dual_slopes = design[:, 1:].T @ dual
        slope = coef[1:]
        uncentered = target - design[:, 1:] @ slope
        intercept = _quantile(uncentered, weights, tau)
        primal = weights @ _pinball(uncentered, intercept, tau) + .5 * penalty * (slope @ slope)
        dual_value = dual @ target - .5 / penalty * (dual_slopes @ dual_slopes)
        gap = float(primal - dual_value)
        if np.isfinite(gap) and -1e-10 <= gap <= PINBALL_DUAL_GAP:
            coef[0] = intercept
            return coef, {"iterations": iteration, "duality_gap": max(0., gap)}
    raise RuntimeError(f"T6 L2 weighted quantile did not converge: tau={tau}, lambda={penalty}, gap={gap:g}")


def _training_targets(dates, severity):
    weights = _weights(dates)
    event = severity >= THRESHOLD
    positives = severity[event]
    conditional = weights[event]
    if positives.size:
        conditional /= conditional.sum()
    q50, q90 = ([_quantile(positives, conditional, tau) for tau in QUANTILES]
                if positives.size else [None, None])
    rate = float(weights[event].sum() / weights.sum())
    baseline = {"probability": rate, "q50": q50, "q90": q90}
    return weights, event, positives, conditional, baseline


def _fit(x, valid, dates, severity, names):
    weights, event, positives, conditional, baseline = _training_targets(dates, severity)
    count = len(positives)
    prepared, future, transform = _transform(x, valid, names)
    design = np.column_stack((np.ones(len(x)), prepared))
    projected = np.column_stack((np.ones(len(valid)), future))
    probabilities = np.full((len(valid), len(PROBABILITY_GRID)), np.nan)
    q = np.full((len(valid), len(QUANTILES), len(SEVERITY_GRID)), np.nan)
    logit_models, severity_models = {}, {}
    if min(count, len(x) - count) >= MIN_PROBABILITY_PER_CLASS:
        rate = baseline["probability"]
        initial = np.zeros(design.shape[1])
        initial[0] = np.log(rate / (1. - rate))
        for k in reversed(range(len(PROBABILITY_GRID))):
            penalty = PROBABILITY_GRID[k]
            coef, check = _logistic(design, event, weights, penalty, initial)
            probabilities[:, k] = expit(projected @ coef)
            logit_models[str(penalty)] = {**check, "coef": coef.tolist()}
            initial = coef
    event_dates = int(np.unique(dates[event]).size)
    if count >= MIN_SEVERITY_EVENTS and event_dates >= MIN_SEVERITY_DATES:
        tail_design = design[event]
        gram = tail_design.T @ tail_design
        constraints = _lp_design(tail_design)
        for a, tau in enumerate(QUANTILES):
            coef, check = _pinball_lp(tail_design, constraints, positives, conditional, tau)
            q[:, a, 0] = projected @ coef
            entries = {str(SEVERITY_GRID[0]): {**check, "coef": coef.tolist()}}
            for k in range(1, len(SEVERITY_GRID)):
                penalty = SEVERITY_GRID[k]
                coef, check = _pinball_l2(tail_design, gram, positives, conditional, tau, penalty, coef)
                q[:, a, k] = projected @ coef
                entries[str(penalty)] = {**check, "coef": coef.tolist()}
            severity_models[str(tau)] = entries
    return probabilities, q, {
        "transform": transform, "train_events": count, "train_event_dates": event_dates,
        "baseline": baseline, "probability_status": "fit" if logit_models else "historical_rate",
        "severity_status": "fit" if severity_models else ("empirical_quantiles" if count else "no_prior_events"),
        "probability_candidates": logit_models, "severity_candidates": severity_models,
    }


def _choose(prior_dates, prior_actual, probability, q):
    event = prior_actual >= THRESHOLD
    prob_rows = np.isfinite(probability[:, 0])
    prob_scores = {}
    prob_idx = len(PROBABILITY_GRID) - 1
    if prob_rows.any():
        weights = _weights(prior_dates[prob_rows])
        loss = weights @ ((probability[prob_rows] - event[prob_rows, None]) ** 2)
        prob_scores = dict(zip(map(str, PROBABILITY_GRID), loss.tolist()))
        prob_idx = min(range(len(PROBABILITY_GRID)), key=lambda k: (loss[k], -k))
    available = np.isfinite(q[:, 0, 0])
    severity_scores = {}
    severity_idx = (len(SEVERITY_GRID) - 1,) * 2
    if (available & event).any():
        positives = event[available]
        weights = _weights(prior_dates[available])[positives]
        weights /= weights.sum()
        values = prior_actual[available][positives]
        raw = q[available][positives]
        loss = {}
        for a, one in enumerate(SEVERITY_GRID):
            for b, two in enumerate(SEVERITY_GRID):
                q50, q90 = _project(raw[:, 0, a], raw[:, 1, b])
                loss[a, b] = float(weights @ (_pinball(values, q50, .5) + _pinball(values, q90, .9)) * .5)
                severity_scores[f"{one},{two}"] = loss[a, b]
        severity_idx = min(loss, key=lambda k: (loss[k], -k[0], -k[1]))
    return prob_idx, severity_idx, {
        "probability_lambda": PROBABILITY_GRID[prob_idx], "probability_oof_rows": int(prob_rows.sum()),
        "probability_oof_brier": prob_scores, "severity_lambdas": [SEVERITY_GRID[k] for k in severity_idx],
        "severity_oof_events": int((available & event).sum()), "severity_oof_mean_pinball": severity_scores,
    }


def _calendar(dates, decision_ns, cutoff_ns, decision_dates, calendar_decision_ns):
    represented, first_rows, date_ids = np.unique(dates, return_index=True, return_inverse=True)
    if np.any(decision_ns != decision_ns[first_rows[date_ids]]):
        raise ValueError("T6 decisions on a date must share a single clock")
    days = represented if decision_dates is None else np.asarray(decision_dates, dtype="datetime64[D]")
    if (days.ndim != 1 or not days.size or np.isnat(days).any()
            or np.any(days[1:] <= days[:-1]) or not np.isin(represented, days).all()):
        raise ValueError("T6 calendar must be increasing and include every sample date")
    positions = np.searchsorted(days, represented)
    if calendar_decision_ns is None:
        # UTC midnight is a conservative cutoff for empty dates with no supplied clock.
        clocks = days.astype("datetime64[ns]").astype(np.int64)
        clocks[positions] = decision_ns[first_rows]
    else:
        clocks = np.asarray(calendar_decision_ns, dtype=np.int64)
    if (clocks.shape != days.shape or np.any(clocks[positions] != decision_ns[first_rows])
            or np.any(clocks[1:] <= clocks[:-1]) or np.any(clocks >= cutoff_ns)
            or not np.array_equal(clocks.astype("datetime64[ns]").astype("datetime64[D]"), days)):
        raise ValueError("Invalid T6 decision calendar clocks")
    return days, clocks, np.searchsorted(dates, days), date_ids, len(represented)


def run_fit(x, dates, decision_ns, severity, maturity_ns, *, feature_names, cutoff_ns,
            first_train_dates=30, fold_dates=20, decision_dates=None,
            calendar_decision_ns=None, observer=None):
    """Return outer OOF arrays, fold receipts, and an eligible-history final fit."""
    x = np.asarray(x, dtype=np.float64)
    dates = np.asarray(dates, dtype="datetime64[D]")
    decision_ns, maturity_ns = (np.asarray(a, dtype=np.int64) for a in (decision_ns, maturity_ns))
    severity = np.asarray(severity, dtype=np.float64)
    names = tuple(feature_names)
    n = len(dates)
    if (n == 0 or x.shape != (n, len(names)) or len(set(names)) != len(names)
            or any(a.shape != (n,) for a in (dates, decision_ns, maturity_ns, severity))
            or np.isinf(x).any() or np.isinf(severity).any() or np.isnat(dates).any()
            or np.any((severity < 0) | (severity > 1))
            or np.any(dates[1:] < dates[:-1]) or np.any(decision_ns[1:] < decision_ns[:-1])
            or np.any(decision_ns >= cutoff_ns) or np.any(maturity_ns <= decision_ns)
            or np.any(np.isfinite(severity) != (maturity_ns < cutoff_ns))
            or np.any(np.isnan(severity) & (maturity_ns != NO_MATURITY))
            or first_train_dates < 1 or fold_dates < 1):
        raise ValueError("Invalid T6 fitting panel or cutoff")
    days, clocks, rows, date_ids, represented = _calendar(
        dates, decision_ns, cutoff_ns, decision_dates, calendar_decision_ns)
    output = {name: np.full(n, np.nan) for name in
              ("prob", "hist_prob", "q50", "q90", "hist_q50", "hist_q90")}
    probability = np.full((n, len(PROBABILITY_GRID)), np.nan)
    q = np.full((n, len(QUANTILES), len(SEVERITY_GRID)), np.nan)
    folds = []

    def record(fold):
        folds.append(fold)
        if observer is not None:
            observer(fold)

    # Start the 20-day outer schedule as soon as enough distinct training
    # dates have a matured observation after the five-session purge.
    earliest = np.full(represented, NO_MATURITY, dtype=np.int64)
    np.minimum.at(earliest, date_ids, maturity_ns)
    warmup = len(days)
    if represented >= first_train_dates:
        kth = np.partition(earliest, first_train_dates - 1)[first_train_dates - 1]
        warmup = int(np.searchsorted(clocks, kth, side="right"))
    initial_stop = int(rows[warmup]) if warmup < len(days) else n
    if warmup:
        record({"first_date": str(days[0]), "last_date": str(days[warmup - 1]),
                "validation_rows": initial_stop, "status": "initial_training_window"})

    def model_at(first, last, anchor):
        take = np.flatnonzero(maturity_ns[:first] < anchor)
        p_idx, q_idx, selection = _choose(date_ids[take], severity[take], probability[take], q[take])
        train_dates = int(np.unique(date_ids[take]).size)
        summary = {
            "anchor_ns": int(anchor), "selection": selection, "train_rows": len(take), "train_dates": train_dates,
            "latest_training_maturity_ns": int(maturity_ns[take].max()) if len(take) else None,
        }
        valid = slice(first, last)
        if train_dates < first_train_dates:
            summary["status"] = "insufficient_mature_training_dates"
            if len(take):
                *_, baseline = _training_targets(date_ids[take], severity[take])
                summary["baseline"] = baseline
                for name, key in (("prob", "probability"), ("q50", "q50"), ("q90", "q90")):
                    value = baseline[key]
                    if value is not None:
                        output["hist_" + name][valid] = output[name][valid] = value
            return summary
        p, tails, detail = _fit(x[take], x[valid], date_ids[take], severity[take], names)
        probability[valid], q[valid] = p, tails
        baseline = detail["baseline"]
        output["hist_prob"][valid] = baseline["probability"]
        output["prob"][valid] = p[:, p_idx] if detail["probability_candidates"] else baseline["probability"]
        if baseline["q50"] is not None:
            history = baseline["q50"], baseline["q90"]
            output["hist_q50"][valid], output["hist_q90"][valid] = history
            pair = (tails[:, 0, q_idx[0]], tails[:, 1, q_idx[1]]) if detail["severity_candidates"] else history
            output["q50"][valid], output["q90"][valid] = _project(*pair)
        return {**summary, **detail, "status": "fit"}

    with threadpool_limits(limits=1):
        for a in range(warmup, len(days), fold_dates):
            t0 = perf_counter()
            b = min(a + fold_dates, len(days))
            first, last = int(rows[a]), int(rows[b]) if b < len(days) else n
            fold = model_at(first, last, clocks[a])
            record({**fold, "first_date": str(days[a]), "last_date": str(days[b - 1]),
                    "validation_rows": last - first, "seconds": round(perf_counter() - t0, 4)})
        final = model_at(n, n, cutoff_ns)
    return {**output, "folds": folds, "final": final}
