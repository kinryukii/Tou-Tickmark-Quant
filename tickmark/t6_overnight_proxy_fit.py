"""Expanding-date overnight quantile fits for the T6 historical price proxy."""

from collections import defaultdict
from datetime import date

import numpy as np
from threadpoolctl import threadpool_limits

from .t6_gap import _intervals
from .t6_gap_fit import _pinball, _pinball_l2, _quantile, _weights


QUANTILES = (.05, .90, .95)
PENALTIES = (.1, .01, .001)
METHODS = ("E", "A", "B", "C")
MIN_TRAIN_DATES = 60
MIN_TAIL_DATES = 10
FOLD_DAYS = 20
CUTOFF = "2026-01-01"


def _features(rows, method):
    vectors = [row["features"].get(method) for row in rows]
    present = np.flatnonzero([vector is not None for vector in vectors])
    if not len(present):
        return present, np.empty((0, 0))
    matrix = np.asarray([vectors[i] for i in present], dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid T6 {method} feature vectors")
    return present, matrix


def _fit_grid(x, valid, gaps, anchors, weights):
    center = weights @ x
    scale = np.sqrt(weights @ np.square(x - center))
    scale[scale <= 1e-12] = 1.
    train = np.column_stack((np.ones(len(x)), (x - center) / scale))
    validation = np.column_stack((np.ones(len(valid)), (valid - center) / scale))
    gram = train.T @ train
    fitted = np.empty((len(PENALTIES), len(QUANTILES), train.shape[1]))
    checks = []
    for j, tau in enumerate(QUANTILES):
        residual = gaps - anchors[:, j]
        coef = np.zeros(train.shape[1])
        coef[0] = _quantile(residual, weights, tau)
        for k, penalty in enumerate(PENALTIES):
            # The shared solver defines its penalty with the usual factor of one half.
            coef, check = _pinball_l2(train, gram, residual, weights, tau, penalty, coef)
            fitted[k, j] = coef
            checks.append({"quantile": tau, "penalty": penalty, **check})
    predictions = np.einsum("ij,kqj->ikq", validation, fitted)
    return predictions, fitted, {"center": center.tolist(), "scale": scale.tolist(), "solver": checks}


def _quantile_losses(gaps, predictions):
    return _pinball(gaps[..., None], predictions, np.asarray(QUANTILES))


def _fold_samples(stage_days, stage_maturity, gaps, anchors, days):
    valid_anchors = np.isfinite(anchors).all(axis=1)
    trainable = np.isfinite(gaps) & valid_anchors
    low_tail = trainable & (gaps < anchors[:, 0])
    high_tail = trainable & (gaps > anchors[:, 2])
    for start in range(0, len(days), FOLD_DAYS):
        end = min(start + FOLD_DAYS, len(days))
        before_origin = (stage_days < start) & (stage_maturity < days[start])
        train = np.flatnonzero(before_origin & trainable)
        test = np.flatnonzero((start <= stage_days) & (stage_days < end) & valid_anchors)
        record = {
            "train_rows": len(train),
            "train_dates": int(np.unique(stage_days[train]).size),
            "low_tail_dates": int(np.unique(stage_days[before_origin & low_tail]).size),
            "high_tail_dates": int(np.unique(stage_days[before_origin & high_tail]).size),
            "latest_training_maturity_day": str(stage_maturity[train].max()) if len(train) else None,
            "eligible_prediction_rows": len(test),
        }
        if not len(stage_days):
            record["status"] = "no_features"
        elif record["train_dates"] < MIN_TRAIN_DATES:
            record["status"] = "insufficient_mature_dates"
        elif min(record["low_tail_dates"], record["high_tail_dates"]) < MIN_TAIL_DATES:
            record["status"] = "insufficient_independent_tail_dates"
        elif not len(test):
            record["status"] = "no_eligible_prediction_rows"
        else:
            record["status"] = "ready"
        yield train, test, before_origin, record


def _method(rows, method, days, day_ids, maturity, gaps, anchors):
    positions, x = _features(rows, method)
    forecasts = np.full_like(anchors, np.nan)
    reordered = np.zeros(len(rows), dtype=bool)
    stage_days = day_ids[positions]
    stage_maturity = maturity[positions]
    stage_gaps = gaps[positions]
    stage_anchors = anchors[positions]
    inner_losses = np.full((len(positions), len(PENALTIES)), np.nan)
    receipts = []

    for train, test, before_origin, record in _fold_samples(
        stage_days, stage_maturity, stage_gaps, stage_anchors, days,
    ):
        receipts.append(record)
        if record["status"] != "ready":
            continue

        inner = np.flatnonzero(before_origin & np.isfinite(inner_losses).all(axis=1))
        record["inner_rows"] = len(inner)
        record["inner_dates"] = int(np.unique(stage_days[inner]).size)
        if len(inner):
            record["latest_inner_maturity_day"] = str(stage_maturity[inner].max())
            inner_score = _weights(stage_days[inner]) @ inner_losses[inner]
            selected = int(np.argmin(inner_score))
            record["inner_mean_pinball"] = dict(zip(map(str, PENALTIES), inner_score.tolist()))
        else:
            selected = None

        model_pred, coefs, status = _fit_grid(
            x[train], x[test], stage_gaps[train], stage_anchors[train], _weights(stage_days[train]),
        )
        raw = model_pred + stage_anchors[test, None, :]
        projected = np.sort(raw, axis=2)
        labeled_test = np.isfinite(stage_gaps[test])
        inner_losses[test[labeled_test]] = _quantile_losses(
            stage_gaps[test[labeled_test], None], projected[labeled_test],
        ).mean(axis=2)
        if selected is None:
            # These candidates are strictly forward and are available for later inner selection.
            record.update(status="no_mature_inner_validation", candidate_fits=len(PENALTIES) * len(QUANTILES),
                          **status)
            continue

        target_rows = positions[test]
        forecasts[target_rows] = projected[:, selected]
        reordered[target_rows] = np.any(raw[:, selected] != projected[:, selected], axis=1)
        record.update(status="fit", penalty=PENALTIES[selected], coefficients=coefs[selected].tolist(),
                      candidate_fits=len(PENALTIES) * len(QUANTILES),
                      reordered_rows=int(reordered[target_rows].sum()), **status)
    return forecasts, reordered, receipts


def _date_means(values, day_ids):
    _, groups, counts = np.unique(day_ids, return_inverse=True, return_counts=True)
    return np.bincount(groups, weights=values) / counts


def _metrics(prediction, actual, day_ids, reordered, *, intervals):
    if not len(actual):
        return {"rows": 0, "dates": 0}
    losses = _quantile_losses(actual, prediction)
    covered = actual[:, None] <= prediction
    exceed = np.column_stack((
        np.maximum(prediction[:, 0] - actual, 0.),
        np.maximum(actual[:, None] - prediction[:, 1:], 0.),
    ))
    weights = _weights(day_ids)
    score = {}
    for j, tau in enumerate(QUANTILES):
        outside = exceed[:, j] > 0.
        entry = {"pinball": float(weights @ losses[:, j]),
                 "coverage": float(weights @ covered[:, j]),
                 "tail_violation_rows": int(outside.sum()),
                 "mean_violation": (float(_weights(day_ids[outside]) @ exceed[outside, j])
                                    if outside.any() else None)}
        if intervals:
            entry["pinball_ci95_by_block"] = _intervals(_date_means(losses[:, j], day_ids))
            entry["coverage_ci95_by_block"] = _intervals(_date_means(covered[:, j], day_ids))
        score[str(tau)] = entry
    return {
        "rows": len(actual),
        "dates": int(np.unique(day_ids).size),
        "quantiles": score,
        "reordered_rows": int(reordered.sum()),
        "mean_q90_minus_q05": float(weights @ (prediction[:, 1] - prediction[:, 0])),
        "mean_q95_minus_q90": float(weights @ (prediction[:, 2] - prediction[:, 1])),
    }


def _comparison(prediction, actual, day_ids, available, later, earlier):
    pair = available[later] & available[earlier] & np.isfinite(actual)
    if not pair.any():
        return {"rows": 0, "dates": 0}
    days = day_ids[pair]
    delta = (_quantile_losses(actual[pair], prediction[later][pair])
             - _quantile_losses(actual[pair], prediction[earlier][pair]))
    score = {}
    for j, tau in enumerate(QUANTILES):
        daily = _date_means(delta[:, j], days)
        score[str(tau)] = {"mean_pinball_delta": float(np.mean(daily)), "ci95_by_block": _intervals(daily)}
    return {"rows": int(pair.sum()), "dates": int(np.unique(days).size), "quantiles": score}


def _scores(rows, prediction, gaps, day_ids, reordered):
    by_sector = defaultdict(list)
    for i, row in enumerate(rows):
        by_sector[row.get("sector") or "unclassified"].append(i)
    available = {method: np.isfinite(prediction[method]).all(axis=1) for method in METHODS}
    observed = np.isfinite(gaps)
    common = observed & np.logical_and.reduce(list(available.values()))

    def metrics(method, indices, *, intervals=True):
        return _metrics(prediction[method][indices], gaps[indices],
                        day_ids[indices], reordered[method][indices], intervals=intervals)

    native = {}
    for method in METHODS:
        present = available[method]
        use = present & observed
        sectors = {}
        for sector, positions in by_sector.items():
            selected = np.asarray(positions, dtype=np.int64)
            selected = selected[use[selected]]
            sectors[sector] = metrics(method, selected, intervals=False)
        native[method] = {
            "prediction_rows": int(present.sum()),
            "prediction_dates": int(np.unique(day_ids[present]).size),
            "scored": metrics(method, use),
            "by_sector": sectors,
        }
    return {
        "scope": "historical_proxy_exposed_development",
        "native": native,
        "all_methods_common": {method: metrics(method, common) for method in METHODS},
        "paired": {f"{later}_minus_{earlier}": _comparison(
            prediction, gaps, day_ids, available, later, earlier,
        ) for earlier, later in zip(METHODS, METHODS[1:])},
        "primary_block_days": 10,
    }


def _prediction_rows(rows, day_ids, forecasts, reordered, receipts):
    for i, row in enumerate(rows):
        fold = int(day_ids[i] // FOLD_DAYS)
        close = float(row["close"]) if row["close"] is not None else None
        quoteable = close is not None and np.isfinite(close) and close > 0.
        anchor = row["anchor"]
        used, stop_q, stop_source = None, None, None
        methods = {}
        for method in METHODS:
            native = np.isfinite(forecasts[method][i]).all()
            if native:
                used = method
            status = None if native else (
                "missing_stock_anchor" if anchor is None else
                "missing_method_features" if method not in row["features"] or row["features"][method] is None else
                receipts[fold]["methods"][method]["status"]
            )
            if used is None:
                methods[method] = {"quantiles": None, "used_method": None, "fallback_reason": status,
                                   "reordered": False, "stop": None, "defer": None, "resume": None,
                                   "stop_source": None}
                continue
            q05, q90, q95 = map(float, forecasts[used][i])
            if -1. < q05 < 0.:
                stop_q, stop_source = q05, used
            stock90, stock95 = (max(0., float(q)) for q in anchor[1:])
            upper = max(stock90, min(stock95, max(0., q95)))
            recovery = min(stock90, max(0., q90), upper)
            methods[method] = {
                "quantiles": (q05, q90, q95),
                "used_method": used,
                "fallback_reason": status,
                "reordered": bool(reordered[used][i]),
                "stop": float(close * (1. + stop_q)) if quoteable and stop_q is not None else None,
                "defer": float(close * (1. + upper)) if quoteable else None,
                "resume": float(close * (1. + recovery)) if quoteable else None,
                "stop_source": stop_source if quoteable else None,
            }
        yield {field: row.get(field) for field in
               ("day", "label_day", "maturity_day", "asset", "sector", "gap", "close", "anchor")} | {
                   "fold": fold, "methods": methods,
               }


def _panel_arrays(rows, days, cutoff):
    if date.fromisoformat(cutoff) > date.fromisoformat(CUTOFF):
        raise ValueError("T6 proxy cutoff exceeds the development boundary")
    calendar = tuple(days)
    if not calendar or calendar[-1] >= cutoff or tuple(sorted(set(calendar))) != calendar:
        raise ValueError("T6 proxy requires distinct increasing pre-cutoff decision sessions")
    date_ids = {day: i for i, day in enumerate(calendar)}
    sessions = np.asarray(calendar, dtype="datetime64[D]")
    if tuple(map(str, sessions)) != calendar:
        raise ValueError("T6 proxy session dates must use YYYY-MM-DD")
    rows = rows if isinstance(rows, (list, tuple)) else list(rows)
    n = len(rows)
    day_ids = np.empty(n, dtype=np.int64)
    maturity = np.full(n, np.datetime64("NaT"), dtype="datetime64[D]")
    gaps = np.full(n, np.nan)
    anchors = np.full((n, len(QUANTILES)), np.nan)
    seen = set()

    for i, row in enumerate(rows):
        day, label = row["day"], row["label_day"]
        label_maturity = row.get("maturity_day")
        identity = (day, row["asset"])
        if (day not in date_ids or identity in seen or
                (label is not None and not day < label < cutoff)):
            raise ValueError("T6 proxy has a duplicate candidate or an out-of-window date")
        seen.add(identity)
        day_ids[i] = date_ids[day]
        if row["gap"] is not None:
            if (label is None or label_maturity is None or not label <= label_maturity < cutoff
                    or not np.isfinite(row["gap"]) or row["gap"] <= -1.):
                raise ValueError("T6 proxy gap requires a valid pre-cutoff maturity")
            maturity[i] = np.datetime64(label_maturity, "D")
            gaps[i] = row["gap"]
        if row["anchor"] is not None:
            q = np.asarray(row["anchor"], dtype=float)
            if (q.shape != (3,) or not np.isfinite(q).all() or q[0] <= -1. or (q[1:] < q[:-1]).any()):
                raise ValueError("Invalid T6 proxy stock anchor")
            anchors[i] = q

    return rows, calendar, sessions, day_ids, maturity, gaps, anchors


def fit_oof(rows, days, *, cutoff=CUTOFF):
    """Fit strictly forward and return a single-pass prediction iterable, folds and scores.

    Each scored row is weighted equally within its decision date. Only earlier folds'
    candidate forecasts whose labels were mature at the new origin can choose a penalty.
    """
    rows, calendar, sessions, day_ids, maturity, gaps, anchors = _panel_arrays(rows, days, cutoff)
    folds = [
        {"fold": j, "first_day": calendar[start], "last_day": calendar[min(start + FOLD_DAYS, len(calendar)) - 1],
         "methods": {}}
        for j, start in enumerate(range(0, len(calendar), FOLD_DAYS))
    ]
    forecasts = {"E": anchors}
    reordered = {"E": np.zeros(len(rows), dtype=bool)}
    with threadpool_limits(limits=1):
        for method in METHODS[1:]:
            forecasts[method], reordered[method], receipts = _method(
                rows, method, sessions, day_ids, maturity, gaps, anchors,
            )
            for fold, receipt in zip(folds, receipts, strict=True):
                fold["methods"][method] = receipt

        scores = _scores(rows, forecasts, gaps, day_ids, reordered)
    return {"predictions": _prediction_rows(rows, day_ids, forecasts, reordered, folds), "folds": folds,
            "scores": scores}
