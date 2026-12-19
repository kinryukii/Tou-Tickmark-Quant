"""T3 five-session technology risk heads and frozen-family fusions."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .methods import HARD_CUTOFF, _utc
from .t3_direction_models import CLASSES, PARAMS as COMMON, classify


SECTOR = "XLK"
MEMBERS = ("mixed", "qrf", "krr", "knn", "pls")
HEADS = ("probability", "up", "down", "relative")
SPECS = ("D01", "D02", "D03", "D04", "F01", "F02", "F03", "F04")
PARAMS = {
    "specs": SPECS, "members": MEMBERS, "heads": HEADS,
    "feature_source": "eight existing base columns plus masked 10/20 strength, signal age, realized paths",
    "train_weights": "equal decision dates, then equal labeled stocks on each date",
    "tail_boundary_inclusive": -0.05, "event_minimum_rows_per_class": 5,
    "severity_minimum_dates": 20, "logistic": COMMON["logistic"], "ridge": COMMON["ridge"],
    "tree": {"max_iter": 48, "max_depth": 2, "learning_rate": 0.05, "min_samples_leaf": 20,
             "max_bins": 63, "early_stopping": False, "random_state": 271828},
    "quantiles": (0.1, 0.9), "alert_rule": "event probability strictly above trained historical event frequency",
    "alert_equal_count": "within each fold, use original D02 alert count on D02/D03 common candidate rows",
    "sparse_l1": 0.04, "reliability_equal_mix": 0.25, "reliability_stabilizer": 0.25,
    "regime_minimum_dates": 30, "regime_prior_dates": 60, "blocks": (5, 20, 40),
}

_clock = lru_cache(maxsize=22000)(_utc)


def _weights(days):
    _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
    w = 1. / counts[inverse]
    return w / w.mean()


def _decision(row):
    return _clock(row["decision_at"])


def _mature(row, target, start):
    decision = _decision(row)
    if decision >= start:
        return None
    availability = row.get("label_available_at" if target == "y" else "own_label_available_at")
    if availability is None or _clock(availability) >= start:
        return None
    outcome = row.get(target)
    if outcome is None:
        return None
    end = row.get("end_at")
    if end is None or not decision < _clock(end) <= _clock(availability):
        raise ValueError("Technology risk/fusion outcome has invalid maturity clock")
    if not np.isfinite(outcome):
        raise ValueError("Technology risk/fusion mature outcome must be finite")
    return float(outcome)


def _features(row):
    base = row.get("base_features")
    if base is None:
        return None
    clock = row.get("features_available_at")
    if clock and _clock(clock) > _decision(row):
        raise ValueError("Technology risk feature published after decision")
    event = row.get("signal_event") or {}
    if event.get("signal_at") and _clock(event["signal_at"]) > _decision(row):
        raise ValueError("Technology risk price-signal state published after decision")
    past = row.get("rank_predictions", {})
    optional = [past.get("relative_10"), past.get("relative_20"), event.get("signal_direction"),
                event.get("signal_age_sessions"), event.get("signal_realized_change"),
                event.get("signal_realized_relative_change")]
    return (*base, *(x for v in optional for x in (float(v) if v is not None else 0., float(v is not None))))


def _weighted_quantiles(values, weights):
    order = np.argsort(values, kind="stable")
    cdf = np.cumsum(weights[order]) / weights.sum()
    return [float(values[order[np.searchsorted(cdf, point)]]) for point in PARAMS["quantiles"]]


def _history(values, dates):
    if not len(values):
        return None
    w = _weights(dates)
    y = np.asarray(values)
    event = y <= PARAMS["tail_boundary_inclusive"]
    counts = np.bincount(classify(y), weights=w, minlength=len(CLASSES))
    averages = {}
    for name, amount in (("up", np.maximum(y, 0.)), ("down", np.maximum(-y, 0.))):
        selected = amount > 0.
        averages[name] = {"mean": float(np.average(amount, weights=w)),
                          "probability": float(np.average(selected, weights=w)),
                          "magnitude": float(np.average(amount[selected], weights=w[selected])) if selected.any() else 0.}
    return {"probability": (counts / counts.sum()).tolist(), **averages,
            "tail_probability": float(np.average(event, weights=w)),
            "tail_severity": float(np.average(PARAMS["tail_boundary_inclusive"] - y[event], weights=w[event]))
            if event.any() else 0.,
            "quantiles": _weighted_quantiles(y, w), "rows": len(y), "dates": len(set(dates))}


@dataclass(frozen=True)
class Risk:
    history: dict | None
    scale: StandardScaler | None
    heads: dict


def _logit(x, value, weights):
    counts = np.bincount(value)
    if len(counts) != 2 or counts.min() < PARAMS["event_minimum_rows_per_class"]:
        return None
    return LogisticRegression(**PARAMS["logistic"]).fit(x, value, sample_weight=weights)


def _ridge(x, target, days, mask=None):
    if mask is not None:
        x, target, days = x[mask], target[mask], days[mask]
        if len(set(days)) < PARAMS["severity_minimum_dates"]:
            return None
    return Ridge(**PARAMS["ridge"]).fit(x, target, sample_weight=_weights(days))


def _risk_fit(rows, start, minimum):
    all_values, all_dates, x, y, dates, clock = [], [], [], [], [], []
    for row in rows:
        value = _mature(row, "own_return", start)
        if value is None:
            continue
        day = row["decision_at"][:10]
        all_values.append(value)
        all_dates.append(day)
        vector = _features(row)
        if vector is not None:
            x.append(vector)
            y.append(value)
            dates.append(day)
            clock.append(_clock(row["own_label_available_at"]))
    historical = _history(all_values, all_dates)
    report = {"history_rows": len(all_values), "history_dates": len(set(all_dates)),
              "feature_rows": len(y), "feature_dates": len(set(dates)),
              "own_mature_through": max(clock).isoformat() if clock else None}
    if len(set(dates)) < minimum:
        return Risk(historical, None, {}), {**report, "status": "historical_fallback"}
    raw = np.asarray(x, dtype=float)
    y, dates = np.asarray(y), np.asarray(dates)
    w = _weights(dates)
    scaler = StandardScaler().fit(raw, sample_weight=w)
    z = scaler.transform(raw)
    ys = np.column_stack((np.maximum(y, 0.), np.maximum(-y, 0.)))
    categories = classify(y)
    counts = np.bincount(categories, minlength=len(CLASSES))
    model = {"direct": _ridge(z, ys, dates)}
    if counts.min() >= PARAMS["event_minimum_rows_per_class"]:
        model["direction"] = LogisticRegression(**PARAMS["logistic"]).fit(z, categories, sample_weight=w)
    for i, side in enumerate(("up", "down")):
        event = ys[:, i] > 0.
        model[side + "_occurrence"] = _logit(z, event.astype(int), w)
        model[side + "_magnitude"] = _ridge(z, ys[:, i], dates, event)
    severe = y <= PARAMS["tail_boundary_inclusive"]
    model["tail_logit"] = _logit(z, severe.astype(int), w)
    if model["tail_logit"] is not None:
        model["tail_tree"] = HistGradientBoostingClassifier(**PARAMS["tree"]).fit(raw, severe, sample_weight=w)
    model["tail_severity"] = _ridge(z, np.maximum(PARAMS["tail_boundary_inclusive"] - y, 0.), dates, severe)
    for quantile in PARAMS["quantiles"]:
        code = "q" + str(round(100*quantile))
        model[code] = HistGradientBoostingRegressor(loss="quantile", quantile=quantile,
                                                    **PARAMS["tree"]).fit(raw, y, sample_weight=w)
    report.update(status="fitted", direction_rows=dict(zip(CLASSES, map(int, counts), strict=True)),
                  severe_rows=int(severe.sum()), severe_dates=len(set(dates[severe])),
                  fitted={name: estimator is not None for name, estimator in model.items()})
    return Risk(historical, scaler, model), report


def _score_risk(model, validation, start):
    history = model.history
    if history is None:
        return {}
    sample = {}
    valid = [(r["sample_id"], vector) for r in validation if (vector := _features(r)) is not None]
    all_scores = {}
    if valid and model.scale is not None:
        names, x = zip(*valid, strict=True)
        x = np.asarray(x)
        z = model.scale.transform(x)
        answers = {}
        for key, estimator in model.heads.items():
            if estimator is None:
                continue
            data = x if key in ("tail_tree", "q10", "q90") else z
            if key == "direction":
                answers[key] = estimator.predict_proba(data)
            elif key.endswith("_occurrence") or key in ("tail_tree", "tail_logit"):
                answers[key] = estimator.predict_proba(data)[:, 1]
            else:
                answers[key] = estimator.predict(data)
        all_scores = {name: {k: values[i] for k, values in answers.items()} for i, name in enumerate(names)}
    for row in validation:
        name = row["sample_id"]
        point = all_scores.get(name, {})
        prob = point.get("direction")
        baseline = {"probability": history["probability"] if prob is None else prob.tolist(),
                    "probability_state": "historical_fallback" if prob is None else "model"}
        direct = point.get("direct", (history["up"]["mean"], history["down"]["mean"]))
        for i, side in enumerate(("up", "down")):
            occ, mag = side+"_occurrence", side+"_magnitude"
            baseline[occ] = float(point.get(occ, history[side]["probability"]))
            baseline[mag] = float(max(0., point.get(mag, history[side]["magnitude"])))
            baseline[side] = baseline[occ] * baseline[mag]
            baseline[side+"_direct"] = float(max(0., direct[i]))
            baseline[side+"_state"] = ("model" if occ in point and mag in point else
                                      "partial_historical_fallback" if occ in point or mag in point else "historical_fallback")
        sample[name] = {"D01": baseline}
        for code, predictor in (("D02", "tail_logit"), ("D03", "tail_tree")):
            risk = float(point.get(predictor, history["tail_probability"]))
            magnitude = float(max(0., point.get("tail_severity", history["tail_severity"])))
            sample[name][code] = {"tail_probability": risk, "tail_severity": magnitude, "tail_expected": risk*magnitude,
                                  "tail_probability_state": "model" if predictor in point else "historical_fallback",
                                  "tail_severity_state": "model" if "tail_severity" in point else "historical_fallback",
                                  "historical_tail_probability": history["tail_probability"],
                                  "tail_bound": PARAMS["tail_boundary_inclusive"], "fit_origin": start.isoformat()}
        lo, hi = (point.get(code, history["quantiles"][i]) for i, code in enumerate(("q10", "q90")))
        sample[name]["D04"] = {head: baseline[head] for head in ("probability", "probability_state", "up", "down")}
        sample[name]["D04"].update(q10=float(min(lo, hi)), q90=float(max(lo, hi)), quantile_crossed=bool(lo > hi),
                                   quantile_state="model" if "q10" in point else "historical_fallback",
                                   historical_q10=history["quantiles"][0], historical_q90=history["quantiles"][1])
    return sample


def _regime(row):
    regime = row.get("t2_regime")
    if regime is not None and not isinstance(regime, str):
        raise ValueError("T2 regime must be a categorical string")
    available = row.get("t2_regime_available_at")
    if regime is not None and available and _clock(available) > _decision(row):
        raise ValueError("T2 regime was not published by the T3 decision")
    return regime


def _frozen_vector(row, head):
    points = row.get("frozen", {})
    if head == "probability" and any(points.get(m, {}).get("probability_state") == "historical_fallback"
                                     for m in MEMBERS):
        return None
    values = [points.get(m, {}).get(head) for m in MEMBERS]
    if not all(v is not None for v in values):
        return None
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite frozen technology forecast")
    if head == "probability":
        if p.shape != (len(MEMBERS), len(CLASSES)) or np.any(p < -1e-10) or not np.allclose(
                p.sum(axis=1), 1., rtol=0., atol=1e-8):
            raise ValueError("Frozen technology probability must be a valid simplex")
    elif p.shape != (len(MEMBERS),) or (head in ("up", "down") and np.any(p < 0.)):
        raise ValueError("Frozen technology scalar forecast has invalid shape or sign")
    return p


def _target(head, value):
    if head == "probability":
        return np.eye(len(CLASSES))[classify([value])[0]]
    if head == "up":
        return max(0., value)
    if head == "down":
        return max(0., -value)
    return value


def _sparse(x, y, w):
    anchor = x[:, 0]
    diff = x[:, 1:] - anchor[:, None] if x.ndim == 2 else x[:, 1:] - anchor[:, None, :]
    if x.ndim == 3:
        diff = diff.transpose(0, 2, 1).reshape(-1, x.shape[1]-1)
        w = np.repeat(w, x.shape[2])
        anchor, y = anchor.ravel(), y.ravel()
    residual = anchor - y
    w = w / w.sum()
    scale = w @ (residual**2)
    if scale < 1e-12:
        return np.eye(len(MEMBERS))[0]
    l1 = PARAMS["sparse_l1"]

    def objective(alpha):
        adjusted = residual + diff@alpha
        return (w @ (adjusted**2)) / scale + l1*alpha.sum(), 2.*diff.T@(w*adjusted)/scale + l1

    fitted = minimize(objective, np.zeros(len(MEMBERS)-1), method="SLSQP", jac=True,
                      bounds=[(0., 1.)]*(len(MEMBERS)-1),
                      constraints={"type": "ineq", "fun": lambda a: 1.-a.sum(),
                                   "jac": lambda a: -np.ones(len(a))},
                      options={"maxiter": 80, "ftol": 1e-10})
    if not fitted.success:
        raise RuntimeError("Technology anchor fusion failed: " + str(fitted.message))
    other = np.maximum(fitted.x, 0.)
    return np.concatenate(([max(0., 1.-other.sum())], other)) / max(1., other.sum())


def _pair_error(x, y):
    first, second = np.triu_indices(len(y), k=1)
    actual = np.sign(y[first] - y[second])
    kept = actual != 0.
    if not kept.any():
        return None
    delta = np.sign(x[first[kept]] - x[second[kept]])
    return ((delta == 0.)*.5 + (delta*actual[kept, None] < 0.)).mean(axis=0)


def _reliability(head, x, y, day):
    if head == "relative":
        errors = []
        for date in np.unique(day):
            use = day == date
            loss = _pair_error(x[use], y[use])
            if loss is not None:
                errors.append(loss)
        if not errors:
            return None, 0
        average, count = np.mean(errors, axis=0), len(errors)
    else:
        adjust = y[:, None] if x.ndim == 2 else y[:, None, :]
        loss = (x-adjust)**2
        if x.ndim == 3:
            loss = loss.sum(axis=2)
        average, count = np.average(loss, axis=0, weights=_weights(day)), len(np.unique(day))
    if average.mean() <= 1e-15:
        return np.full(len(MEMBERS), 1./len(MEMBERS)), count
    raw = 1. / (average + PARAMS["reliability_stabilizer"]*average.mean())
    mix = PARAMS["reliability_equal_mix"]
    return (1.-mix)*(raw/raw.sum()) + mix/len(MEMBERS), count


def _fit_fusion(prior, start, minimum):
    weights, evidence = {}, {}
    for head in HEADS:
        training = []
        for row in prior:
            value = _mature(row, "y" if head == "relative" else "own_return", start)
            if value is None:
                continue
            frozen = _frozen_vector(row, head)
            if frozen is not None:
                training.append((row["decision_at"][:10], _regime(row), frozen, _target(head, value)))
        counts = {day for day, _, _, _ in training}
        global_weights = np.full(len(MEMBERS), 1./len(MEMBERS))
        anchored = np.eye(len(MEMBERS))[0]
        localized, local_audit = {}, {}
        ready = len(counts) >= minimum
        used_dates = 0
        if ready:
            day, state, points, target = zip(*training, strict=True)
            day, state, x, y = np.asarray(day), np.asarray(state, dtype=object), np.asarray(points), np.asarray(target)
            anchored = _sparse(x, y, _weights(day))
            rel, used_dates = _reliability(head, x, y, day)
            if used_dates >= minimum:
                global_weights = rel
            for label in sorted(s for s in set(state) if s is not None):
                use = state == label
                if len(np.unique(day[use])) < PARAMS["regime_minimum_dates"]:
                    local_audit[label] = {"dates": len(np.unique(day[use])), "status": "global_fallback"}
                    continue
                local, count = _reliability(head, x[use], y[use], day[use])
                local_audit[label] = {"dates": count, "status": "estimated" if
                                      count >= PARAMS["regime_minimum_dates"] else "global_fallback"}
                if count >= PARAMS["regime_minimum_dates"]:
                    share = count/(count+PARAMS["regime_prior_dates"])
                    localized[label] = share*local + (1.-share)*global_weights
                    local_audit[label]["weights"] = dict(zip(MEMBERS, map(float, localized[label]), strict=True))
        weights[head] = {"F01": anchored, "F03": global_weights, "F04": localized,
                         "sparse_estimated": ready, "reliability_estimated": used_dates >= minimum}
        evidence[head] = {"mature_oof_rows": len(training), "mature_oof_dates": len(counts),
                          "reliability_dates": used_dates, "state": local_audit,
                          "sparse_weights": dict(zip(MEMBERS, map(float, anchored), strict=True)),
                          "reliability_weights": dict(zip(MEMBERS, map(float, global_weights), strict=True))}
    return weights, evidence


def _loo(values, weights):
    contributions = weights*values
    mass = 1.-weights
    return {member: float((contributions.sum()-contributions[i])/mass[i]) if mass[i] > 1e-10
            else float(np.delete(values, i).mean()) for i, member in enumerate(MEMBERS)}


def _fuse(models, validation, output):
    pools = defaultdict(list)
    for row in validation:
        name, state = row["sample_id"], _regime(row)
        result = output.setdefault(name, {})
        for head in HEADS:
            vector = _frozen_vector(row, head)
            if vector is None:
                continue
            model = models[head]
            if head == "relative":
                pools[row["decision_at"]].append((name, vector))
            regime_weight = model["F04"].get(state)
            for method, weights, label in (
                ("F01", model["F01"], "estimated" if model["sparse_estimated"] else "anchor_fallback"),
                ("F03", model["F03"], "estimated" if model["reliability_estimated"] else "equal_fallback"),
                ("F04", regime_weight if regime_weight is not None else model["F03"],
                 "regime_estimated" if regime_weight is not None else "global_fallback")):
                point = result.setdefault(method, {"head_states": {}})
                estimate = weights @ vector
                point[head] = estimate.tolist() if head == "probability" else float(estimate)
                point["head_states"][head] = label
                if head == "relative":
                    point["loo_relative"] = _loo(vector, weights)
                    if method == "F04":
                        point["t2_regime"] = state
    equal = np.full(len(MEMBERS), 1./len(MEMBERS))
    for group in pools.values():
        if len(group) < 2:
            continue
        samples, values = zip(*group, strict=True)
        percentiles = (rankdata(np.asarray(values), axis=0, method="average")-1.)/(len(samples)-1)
        for sample, rank in zip(samples, percentiles, strict=True):
            output[sample]["F02"] = {"relative": float(rank.mean()), "relative_rank_only": True,
                                     "candidate_count": len(samples), "loo_relative": _loo(rank, equal)}


def fit_predict(sectors, prior, validation, start, minimum, cutoff):
    origin, limit = _utc(start, cutoff=True), _utc(cutoff, cutoff=True)
    if limit > _utc(HARD_CUTOFF, cutoff=True) or origin > limit or minimum < 1:
        raise ValueError("Invalid T3 risk/fusion development cutoff or fold")
    relevant = [row for row in validation if row["industry"] == SECTOR]
    if any(not origin <= _decision(row) < limit for row in relevant):
        raise ValueError("T3 risk/fusion validation prediction clock outside its fold")
    with threadpool_limits(limits=1):
        risk, risk_audit = _risk_fit(sectors.get(SECTOR, ()), origin, minimum)
        prior_rows = prior.get(SECTOR, ()) if isinstance(prior, dict) else prior
        fusion, fusion_audit = _fit_fusion(prior_rows, origin, minimum)
        scores = _score_risk(risk, relevant, origin)
        _fuse(fusion, relevant, scores)
    return {"risk": risk, "fusion": fusion}, {"risk": risk_audit, "fusion": fusion_audit}, scores


def _date_metrics(values, fields):
    day = defaultdict(list)
    for record in values:
        day[record[0]].append(record[1:])
    if not day:
        return {"rows": 0, "dates": 0}
    daily = np.stack([np.mean(rows, axis=0) for rows in day.values()])
    return {"rows": len(values), "dates": len(day),
            **dict(zip(fields, map(float, daily.mean(axis=0)), strict=True))}


def _tail_summary(cases):
    counts = {
        "severe_events": sum(case["event"] for case in cases),
        "alerts": sum(case["alert"] for case in cases),
        "hits": sum(case["event"] and case["alert"] for case in cases),
        "misses": sum(case["event"] and not case["alert"] for case in cases),
        "false_alerts": sum(not case["event"] and case["alert"] for case in cases),
        "missed_excess_bps": 1e4*sum(case["excess"] for case in cases if not case["alert"]),
        "alerted_future_upside_bps": 1e4*sum(max(0., case["actual"]) for case in cases if case["alert"]),
    }
    losses = [(c["day"], (c["p"]-c["event"])**2, (c["prior"]-c["event"])**2,
               (c["risk"]-c["excess"])**2, c["risk"]-c["excess"]) for c in cases]
    bins = []
    for k in range(5):
        selected = [(c["day"], c["p"], c["event"]) for c in cases if min(int(5*c["p"]), 4) == k]
        if selected:
            bins.append({"interval": [k/5., (k+1)/5.], **_date_metrics(selected, ("predicted", "realized"))})
    return {**counts, **_date_metrics(losses, ("brier", "historical_brier", "excess_mse", "excess_bias")),
            "reliability": bins,
            "conditional_severity": _date_metrics([
                (c["day"], abs(c["severity"]-c["excess"]), c["severity"]-c["excess"])
                for c in cases if c["event"]], ("mae", "bias"))}


def _tail_evaluation(rows, scores, calendar, cutoff):
    from .t3_rank_evaluation import _bands

    natural, equal_count = defaultdict(list), defaultdict(list)
    common = defaultdict(list)
    traces = []
    for row in rows:
        actual = _mature(row, "own_return", cutoff)
        methods = scores.get(row["sample_id"], {})
        paired = {}
        for key in ("D02", "D03"):
            point = methods.get(key)
            if point is None:
                continue
            boundary = point["tail_bound"]
            risk = point["tail_probability"]
            c = {"day": row["decision_at"][:10], "sample_id": row["sample_id"], "asset": row["asset"],
                 "state": point["tail_probability_state"], "y_available": actual is not None,
                 "p": risk, "prior": point["historical_tail_probability"], "severity": point["tail_severity"],
                 "risk": point["tail_expected"], "alert": risk > point["historical_tail_probability"]}
            if actual is not None:
                c.update(actual=actual, event=actual <= boundary, excess=max(0., boundary-actual))
                natural[key].append(c)
            paired[key] = c
        if len(paired) == 2:
            common[methods["D02"]["fit_origin"]].append(paired)
    for fold, cases in common.items():
        count = sum(group["D02"]["alert"] for group in cases)
        for method in ("D02", "D03"):
            ranked = sorted((group[method] for group in cases), key=lambda c: (-c["p"], c["day"], c["asset"]))
            for i, item in enumerate(ranked):
                alert = i < count
                if not item["y_available"]:
                    continue
                equal_count[method].append({**item, "alert": alert})
                if alert or item["event"]:
                    traces.append({"method": method, "fit_origin": fold, **item, "alert": alert})
    metrics = {scope: {m: _tail_summary(items) for m, items in grouped.items()}
               for scope, grouped in (("natural", natural), ("equal_alert_count_common", equal_count))}
    for scope, grouped in (("natural", natural), ("equal_alert_count_common", equal_count)):
        paired = defaultdict(dict)
        for method, cases in grouped.items():
            for item in cases:
                paired[item["sample_id"]][method] = item
        daily = defaultdict(list)
        for cell in paired.values():
            if len(cell) != 2:
                continue
            a, b = cell["D02"], cell["D03"]
            daily[a["day"]].append(((a["p"]-a["event"])**2-(b["p"]-b["event"])**2,
                                    a["excess"]*((not a["alert"])-(not b["alert"]))))
        paths = [np.mean(daily[d], axis=0) if d in daily else (np.nan, np.nan) for d in calendar]
        metrics[scope + "_paired_intervals"] = _bands(paths, ("D03_brier_improvement", "D03_missed_excess_reduction"))
    metrics["equal_alert_input_candidates"] = sum(map(len, common.values()))
    metrics["equal_alert_input_dates"] = len({g["D02"]["day"] for groups in common.values() for g in groups})
    metrics["equal_alert_budgets_by_fold"] = {fold: sum(pair["D02"]["alert"] for pair in pairs)
                                            for fold, pairs in sorted(common.items())}
    return metrics, traces


def _quantile(rows, scores, cutoff):
    samples = defaultdict(list)
    for row in rows:
        y = _mature(row, "own_return", cutoff)
        forest = row.get("frozen", {}).get("qrf", {}).get("q10")
        pred = scores.get(row["sample_id"], {}).get("D04", {})
        if y is None or "q10" not in pred:
            continue
        d = row["decision_at"][:10]
        for key, tau, candidates in (
            ("q10", 0.1, {"boosting": pred["q10"], "historical": pred["historical_q10"], "frozen_qrf": forest}),
            ("q90", 0.9, {"boosting": pred["q90"], "historical": pred["historical_q90"]}),
        ):
            for panel, accepted in (("available", True), ("common", all(q is not None for q in candidates.values()))):
                if not accepted:
                    continue
                for model, q in candidates.items():
                    if q is None:
                        continue
                    diff = y-q
                    breach = diff < 0. if tau < .5 else diff > 0.
                    samples[key, panel, model].append((d, max(tau*diff, (tau-1)*diff), breach, diff == 0.,
                                                       abs(diff) if breach else 0.))
    output = {}
    for (key, panel, model), values in samples.items():
        result = _date_metrics([item[:4] for item in values], ("pinball", "strict_breach_rate", "exact_tie_rate"))
        result["breach_only"] = _date_metrics([(v[0], v[4]) for v in values if v[2]], ("mean_breach_size",))
        output.setdefault(key, {}).setdefault(panel, {})[model] = result
    return output


def _direct_magnitude(rows, scores, cutoff):
    pairs = defaultdict(list)
    frequency = defaultdict(list)
    for row in rows:
        y = _mature(row, "own_return", cutoff)
        method = scores.get(row["sample_id"], {}).get("D01", {})
        if y is None or not method:
            continue
        day = row["decision_at"][:10]
        for side, target in (("up", max(0., y)), ("down", max(0., -y))):
            both = method.get(side)
            direct = method.get(side+"_direct")
            prior = row.get("frozen", {}).get("historical", {}).get(side)
            if prior is None:
                continue
            pairs[side].append((day, (both-target)**2, (direct-target)**2, (prior-target)**2,
                                both-target, direct-target, prior-target))
            occ, mag = method[side+"_occurrence"], method[side+"_magnitude"]
            frequency[side, "occurrence"].append((day, (occ-(target > 0.))**2, occ, float(target > 0.)))
            if target > 0.:
                frequency[side, "conditional_magnitude"].append((day, (mag-target)**2, mag, target))
    return {side: {"common": _date_metrics(values, ("two_part_mse", "direct_mse", "industry_mse",
                  "two_part_bias", "direct_bias", "industry_bias")),
                  "occurrence": _date_metrics(frequency[side, "occurrence"], ("brier", "predicted", "realized")),
                  "conditional": _date_metrics(frequency[side, "conditional_magnitude"], ("mse","predicted","realized"))}
            for side, values in pairs.items()}


def _top(records, values):
    return min(records, key=lambda item: (-values[item["sample_id"]], item["asset"]))


def _trade(case, removed, baseline, alternate, cutoff):
    left = _mature(baseline, "own_return", cutoff)
    right = _mature(alternate, "own_return", cutoff)
    changed = alternate["asset"] != baseline["asset"]
    entry = {"day": baseline["decision_at"][:10], "method": case, "removed": removed,
             "original_sample": baseline["sample_id"], "alternate_sample": alternate["sample_id"],
             "same_stock": not changed}
    if left is None or right is None:
        return entry
    upside = max(0., right) - max(0., left)
    avoided = max(0., -left) - max(0., -right)
    return {**entry, "left_return": left, "right_return": right, "gross_bps": 1e4*(right-left),
            "more_upside_bps": 1e4*max(0., upside), "missed_upside_bps": 1e4*max(0., -upside),
            "loss_avoided_bps": 1e4*max(0., avoided), "added_loss_bps": 1e4*max(0., -avoided)}


def _loo_evaluation(rows, scores, cutoff):
    groups = defaultdict(list)
    for row in rows:
        groups[row["decision_at"]].append(row)
    cells, regimes, trace = defaultdict(list), defaultdict(list), []
    for pool in groups.values():
        for method in ("F01", "F02", "F03", "F04"):
            available = []
            points = {}
            for row in pool:
                name = row["sample_id"]
                point = scores.get(name, {}).get(method, {})
                if point.get("relative") is not None and set(point.get("loo_relative", {})) == set(MEMBERS):
                    points[name] = point
                    available.append(row)
            if len(available) < 2:
                continue
            full = _top(available, {name: point["relative"] for name, point in points.items()})
            for member in MEMBERS:
                without = _top(available, {name: point["loo_relative"][member] for name, point in points.items()})
                result = _trade(method, member, full, without, cutoff)
                cells[method, member].append(result)
                if not result["same_stock"]:
                    trace.append(result)
            if method == "F04":
                common = [r for r in available if scores.get(r["sample_id"], {}).get("F03", {}).get("relative") is not None]
                if len(common) >= 2:
                    original = _top(common, {r["sample_id"]: scores[r["sample_id"]]["F03"]["relative"] for r in common})
                    revised = _top(common, {r["sample_id"]: points[r["sample_id"]]["relative"] for r in common})
                    tag = points[revised["sample_id"]].get("t2_regime") or "unavailable"
                    regimes[tag].append(_trade("F04_vs_F03", None, original, revised, cutoff))

    def summary(values):
        metrics = ("gross_bps", "more_upside_bps", "missed_upside_bps", "loss_avoided_bps", "added_loss_bps")
        ready = [(r["day"], *(r[k] for k in metrics)) for r in values if "gross_bps" in r]
        changed = [(r["day"], *(r[k] for k in metrics)) for r in values if "gross_bps" in r and not r["same_stock"]]
        return {"candidate_dates": len(values), "changed_dates": sum(not r["same_stock"] for r in values),
                "all_scored": _date_metrics(ready, metrics), "scored_changes": _date_metrics(changed, metrics),
                "break_even_bps_per_scored_change": sum(r[1] for r in changed)/len(changed) if changed else None}

    loo = defaultdict(dict)
    for (method, member), values in cells.items():
        loo[method][member] = summary(values)
    return {"effect_of_removing_member_vs_full": dict(loo),
            "regime_vs_global": {key: summary(value) for key, value in regimes.items()}}, trace


def evaluate(rows, scores, calendar, cutoff):
    """Evaluate frozen own-risk and fusion outputs after score creation."""
    limit = _utc(cutoff, cutoff=True)
    if limit > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("T3 risk and fusion evaluation extends past development")
    tech = [r for r in rows if r["industry"] == SECTOR and _decision(r) < limit]
    tail, alerts = _tail_evaluation(tech, scores, calendar, limit)
    loo, changed = _loo_evaluation(tech, scores, limit)
    return ({"D01": _direct_magnitude(tech, scores, limit), "D02_D03": tail,
             "D04": _quantile(tech, scores, limit), "F01_F04": loo},
            {"tech_equal_count_alerts": alerts, "tech_fusion_ablation_switches": changed})
