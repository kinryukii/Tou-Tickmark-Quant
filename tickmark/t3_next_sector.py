"""Registered T3 industrial, discretionary, medical, communication and financial specifications."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import methods, t3_action_refit as action, t3_consumer_tail as tail
from . import t3_industrial_trees as industry, t3_sector_heads as medical
from . import t3_sector_five_evaluation as legacy_evaluation
from .t3_direction_models import PARAMS as DIRECTION, classify
from .t3_joint_models import _weights
from .t3_rank_evaluation import _bands


XLI, XLY, XLV = "XLI", "XLY", "XLV"
INDUSTRIAL = ("I01", "I02", "I03")
DROPS = ("I03_without_strength", "I03_without_age", "I03_without_realized")
CONSUMER = ("C01", "C02", "C03", "C04")
HEALTH = ("H01", "H02")
OTHER = {"XLC": "S01", "XLF": "S02"}
SPECS = (*INDUSTRIAL, *CONSUMER, *HEALTH, *OTHER.values())
PARAMS = {
    "design": "t3-next-sector-11-v1",
    "specs": SPECS,
    "pair_training": "Frozen OOF nomination per industry decision; both own labels mature strictly before fit; equal decision weights.",
    "pair_switch": "Strict positive predicted own return gap from separate conditional upside and downside parts.",
    "pair_ridge": action.PARAMS["ridge"],
    "path_knots": [0.25, 0.5, 0.75],
    "xly_loss_event": "Own loss strictly exceeds the existing empirical negative-return Q90 on all matured history.",
    "xly_alarm": "Expected excess exceeds date-equal mean unconditional historical excess; frozen lower-risk condition is shared.",
    "xly_tree": {**{k: v for k, v in DIRECTION["shallow_gbr"].items() if k != "loss"}, "max_depth": 2, "loss": "log_loss"},
    "medical_prior": "Date-equal historical probability with fixed negligible positivity floor in log-offset.",
    "medical_min_class_rows": DIRECTION["minimum_rows_per_direction_class"],
    "medical_mean_penalty": 0.25,
    "medical_inner_train_fraction": 0.8,
    "medical_curve_recent_fractions": [0.5, 0.75],
    "residual_field": "next_residual20",
    "other_elastic_net": DIRECTION["elastic_net"],
    "random_trials": 10000,
    "random_seed": 271828,
}
_PHASES = ("fresh", "paid_1_4", "paid_5_plus", "unpaid_or_reversed", "signal_unavailable")
_CONTINUOUS_MEDICAL = (0, 1, 2, 4, 7, 8, 11, 12)


def _day(row):
    return row["decision_at"][:10]


def _available(value):
    return value is not None and np.isfinite(value)


def _known(row, name, origin):
    stamp, value = row["decision_at"], row.get(name)
    clock = row.get("_own_maturity" if name == "own_return" else "_relative_maturity")
    if value is None:
        return False
    if clock is None or methods._utc(stamp) >= clock or not np.isfinite(value):
        raise ValueError("Sector sample has invalid label maturity or value")
    return clock < origin


def _known_features(row, field):
    vector = row.get(field)
    if vector is not None and (methods._utc(row["features_available_at"]) > methods._utc(row["decision_at"])
                               or not np.isfinite(vector).all()):
        raise ValueError("Sector feature vector unavailable at decision")
    return vector


def _option(value):
    return (float(value), 1.) if _available(value) else (0., 0.)


def _pair_points(row):
    scores = row["rank_predictions"]
    event = row.get("signal_event") or {}
    if event and methods._utc(event["signal_at"]) > methods._utc(row["decision_at"]):
        raise ValueError("Pair signal starts after decision")
    ten, twenty = scores.get("relative_10"), scores.get("relative_20")
    agree = float(np.sign(ten * twenty) * min(abs(ten), abs(twenty))) if _available(ten) and _available(twenty) else None
    return {"strength": (*_option(twenty), *_option(ten)),
            "age": _option(event.get("signal_age_sessions")),
            "realized": (*_option(event.get("signal_realized_change")),
                         *_option(event.get("signal_realized_relative_change"))),
            "agreement": agree, "phase": industry._phase(row)}


def _knots(x):
    points = np.asarray(x, dtype=float)
    if not len(points):
        return ()
    return tuple(float(v) for v in np.unique(np.quantile(points, PARAMS["path_knots"])) if points.min() < v < points.max())


def _path_vector(point, knots, dropped=None):
    strength = point["strength"] if dropped != "strength" else ()
    age = point["age"] if dropped != "age" else ()
    realized = point["realized"] if dropped != "realized" else ()
    values = (*strength, *age, *realized)
    if knots is None or dropped == "strength" or dropped == "realized":
        return values
    agreement, known = _option(point["agreement"])
    phase = point["phase"]
    if dropped == "age" and phase.startswith("paid_"):
        phase = "paid"
    phases = (*_PHASES, "paid") if dropped == "age" else _PHASES
    interaction = [flag * item for level in phases for flag in (float(phase == level and known),)
                   for item in (agreement, *(max(0., agreement - knot) for knot in knots))]
    return (*values, *interaction)


def _gap(original, alternate, name, knots, old_scores=()):
    if name == "I01":
        return (alternate["strength"][0] - original["strength"][0],)
    if name in ("I02", "C"):
        knots = None
    dropped = name.removeprefix("I03_without_") if name.startswith("I03_without_") else None
    left, right = (_path_vector(r, knots, dropped) for r in (original, alternate))
    return (*np.subtract(right, left), *old_scores)


def _historical_pair(group, sector):
    if sector == XLI:
        pick = action._industry_pair(group)
        return None if pick is None else (pick[0], pick[1], pick[3])
    pick = action._consumer_pair(group)
    return None if pick is None else pick[:3]


def _pairs(rows, sector):
    for _, rows_on_date in action._by_decision(rows):
        pair = _historical_pair(action._trade_rows(rows_on_date), sector)
        if pair is not None:
            yield pair


def _old_score(row):
    return action._forecast(row, 2)


def _risk_gap(first, second):
    first_score, second_score = _old_score(first), _old_score(second)
    extra = _option(second["rank_predictions"].get(tail.TREE))
    prior = _option(first["rank_predictions"].get(tail.TREE))
    out = [extra[0] - prior[0]]
    for key in ("tail_probability", "tail_severity", "tail_expected"):
        out.extend(np.subtract(_option(second_score.get(key)), _option(first_score.get(key))))
    return tuple(out)


@dataclass
class PairRidge:
    scale: StandardScaler
    ridge: Ridge

    def predict(self, vector):
        upside, loss = self.ridge.predict(self.scale.transform([vector]))[0].tolist()
        return {"delta_bp": upside + loss, "up_delta_bp": upside, "loss_delta_bp": loss}


def _fit_pairs(rows, sector, start, minimum):
    prepared = []
    for original, alternate, _ in _pairs(rows, sector):
        if original["asset"] == alternate["asset"]:
            continue
        if not (_known(original, "own_return", start) and _known(alternate, "own_return", start)):
            continue
        before, after = original["own_return"], alternate["own_return"]
        prepared.append((_day(original), _pair_points(original), _pair_points(alternate),
                         (1e4 * (max(0., after) - max(0., before)), 1e4 * (max(0., -before) - max(0., -after))),
                         _risk_gap(original, alternate) if sector == XLY else (),
                         max(original["_own_maturity"], alternate["_own_maturity"])))
    specs = (*INDUSTRIAL, *DROPS) if sector == XLI else ("C",)
    dates = [x[0] for x in prepared]
    evidence = {"pairs": len(prepared), "dates": len(set(dates)),
                "mature_through": max(x[-1] for x in prepared).isoformat() if prepared else None}
    knots = _knots([side["agreement"] for pair in prepared for side in pair[1:3] if side["agreement"] is not None])
    fits = {}
    if len(set(dates)) >= minimum:
        weight = _weights(dates)
        for name in specs:
            x = [_gap(ori, alt, name, knots, old) for _, ori, alt, y, old, _ in prepared]
            y = [y for _, _, _, y, _, _ in prepared]
            scaler = StandardScaler().fit(x, sample_weight=weight)
            fits[name] = PairRidge(scaler, Ridge(**PARAMS["pair_ridge"]).fit(scaler.transform(x), y, sample_weight=weight))
    return fits, knots, {**evidence, "registered": list(specs), "fitted": list(fits), "agreement_knots": list(knots)}


@dataclass
class ConsumerAlert:
    tree: GradientBoostingClassifier | None
    scaler: StandardScaler
    severity: Ridge | None
    reference_probability: float
    reference_severity: float
    threshold: float
    gate: float

    def scores(self, vector):
        z = self.scaler.transform([vector])
        p = float(self.tree.predict_proba([vector])[0, 1]) if self.tree is not None else self.reference_probability
        severity = max(0., float(self.severity.predict(z)[0])) if self.severity is not None else self.reference_severity
        return {"expected_excess": p * severity, "event_probability": p, "severity": severity,
                "threshold": self.threshold, "alert_gate": self.gate, "alert": p * severity > self.gate,
                "model_alert": self.tree is not None}


def _fit_alert(rows, origin, minimum):
    active = [r for r in rows if 1 <= r["rank"] <= action.PARAMS["train_rank"] and _known(r, "own_return", origin)]
    losses = [-r["own_return"] for r in active if r["own_return"] < 0.]
    threshold = float(np.quantile(losses, tail.Q, method="linear")) if losses else None
    ready = [(r, x) for r in active if (x := action._consumer_vector(r, 2)) is not None]
    dates = [_day(r) for r, _ in ready]
    evidence = {"mature_own_rows": len(active), "feature_rows": len(ready), "feature_dates": len(set(dates)),
                "historical_q90": threshold,
                "mature_through": max(r["_own_maturity"] for r in active).isoformat() if active else None}
    if threshold is None or len(set(dates)) < minimum:
        return None, evidence
    excess_all = np.maximum(0., [-r["own_return"] - threshold for r in active])
    weight_all = _weights([_day(r) for r in active])
    events_all = excess_all > 0.
    p_ref = float(np.average(events_all, weights=weight_all))
    s_ref = float(np.average(excess_all[events_all], weights=weight_all[events_all])) if events_all.any() else 0.
    threshold_amount = float(np.average(excess_all, weights=weight_all))
    x = np.asarray([v for _, v in ready], dtype=float)
    excess = np.maximum(0., [-r["own_return"] - threshold for r, _ in ready])
    event = excess > 0
    dates_events = len({date for date, found in zip(dates, event, strict=True) if found})
    scaler = StandardScaler().fit(x, sample_weight=_weights(dates))
    tree = None
    if 0 < event.sum() < len(event):
        tree = GradientBoostingClassifier(**PARAMS["xly_tree"]).fit(x, event, sample_weight=_weights(dates))
    severity = None
    if event.sum() >= action.PARAMS["severity_fallback_min_events"] and dates_events >= action.PARAMS["severity_fallback_min_dates"]:
        severe_days = [day for day, found in zip(dates, event, strict=True) if found]
        severity = Ridge(**PARAMS["pair_ridge"]).fit(scaler.transform(x[event]), excess[event], sample_weight=_weights(severe_days))
    evidence.update(event_rows=int(event.sum()), event_dates=dates_events, historical_event_probability=p_ref,
                    historical_excess=threshold_amount, tree_fitted=tree is not None, severity_fitted=severity is not None)
    return ConsumerAlert(tree, scaler, severity, p_ref, s_ref, threshold, threshold_amount), evidence


def _forecast_actions(xli, xly, knots, alert, validation):
    values = defaultdict(dict)
    for row in validation:
        if row["industry"] in (XLI, XLY):
            values[row["industry"]][row["sample_id"]] = row
    output = defaultdict(dict)
    for origin, alternate, size in _pairs(values[XLI].values(), XLI):
        row = output[origin["sample_id"]]
        for name, model in xli.items():
            forecast = model.predict(_gap(_pair_points(origin), _pair_points(alternate), name, knots))
            row[name] = {"alternative": alternate["sample_id"], "available": True,
                         "switch": origin is not alternate and forecast["delta_bp"] > 0., **forecast}
    for origin, alternate, size in _pairs(values[XLY].values(), XLY):
        row = output[origin["sample_id"]]
        head, other = _old_score(origin), _old_score(alternate)
        old_gate, old_amount, old_other = (head.get("tail_alert_threshold"), head.get("tail_expected"),
                                           other.get("tail_expected"))
        old_alert = old_amount > old_gate if old_amount is not None and old_gate is not None else None
        lower = old_amount is not None and old_other is not None and old_other < old_amount
        threshold = head.get("tail_historical_q90", (origin.get("old_tail") or {}).get("historical_q90"))
        vector = action._consumer_vector(origin, 2)
        new = alert.scores(vector) if vector is not None and alert is not None else None
        if new is not None:
            if threshold is not None and abs(new["threshold"] - threshold) > 1e-12:
                raise ValueError("Frozen and prospective consumer alarms disagree on the loss event definition")
            threshold = new["threshold"]
        pair = xly["C"].predict(_gap(_pair_points(origin), _pair_points(alternate), "C", None, _risk_gap(origin, alternate))) if "C" in xly else {}
        for name, fresh_alert, fresh_choice in (("C01", False, False), ("C02", True, False),
                                                 ("C03", False, True), ("C04", True, True)):
            flagged = new["alert"] if fresh_alert and new is not None else (None if fresh_alert else old_alert)
            allowed = lower and (not fresh_choice or pair.get("delta_bp", 0.) > 0.)
            score = new["expected_excess"] - new["alert_gate"] if fresh_alert and new is not None else (
                old_amount - old_gate if old_alert is not None and not fresh_alert else None)
            row[name] = {"alternative": alternate["sample_id"], "available": flagged is not None
                         and old_other is not None and (not fresh_choice or bool(pair)),
                         "model_alert": (new is not None and new["model_alert"]) if fresh_alert else old_alert is not None,
                         "switch": bool(origin is not alternate and flagged and allowed), "alert": flagged,
                         "alert_margin": score, "frozen_risk_gate": bool(lower), "selection_if_alert": bool(allowed),
                         "tail_threshold": threshold, **pair}
            if fresh_alert and new is not None:
                row[name].update(new_event_probability=new["event_probability"], new_severity=new["severity"],
                                 new_expected_excess=new["expected_excess"])
    return output


def _other_vector(row):
    base = _known_features(row, "base_features")
    if base is None:
        return None
    return (*base, *_option(row.get(PARAMS["residual_field"])))


def _fit_other(rows, origin, minimum):
    ready = [(r, v) for r in rows if _known(r, "y", origin) and (v := _other_vector(r)) is not None]
    dates = [_day(r) for r, _ in ready]
    evidence = {"rows": len(ready), "dates": len(set(dates)), "residual_rows": sum(v[-1] > 0. for _, v in ready),
                "mature_through": max(r["_relative_maturity"] for r, _ in ready).isoformat() if ready else None}
    if len(set(dates)) < minimum:
        return None, evidence
    x, y, w = [v for _, v in ready], [r["y"] for r, _ in ready], _weights(dates)
    scaler = StandardScaler().fit(x, sample_weight=w)
    en = ElasticNet(**PARAMS["other_elastic_net"]).fit(scaler.transform(x), y, sample_weight=w)
    return (scaler, en), evidence


@dataclass
class Offset:
    nodes: dict
    scaler: StandardScaler
    beta: np.ndarray
    prior: np.ndarray

    def _expand(self, x):
        extras = [np.maximum(0., x[:, col] - q) for col, nodes in self.nodes.items() for q in nodes]
        return np.column_stack((x, *extras))

    def predict(self, x):
        transformed = self.scaler.transform(self._expand(x))
        return softmax(np.log(self.prior) + transformed @ self.beta, axis=1)


def _health_probability(ready):
    returns, weights = [r["own_return"] for r in ready], _weights([_day(r) for r in ready])
    shares = np.bincount(classify(returns), weights=weights, minlength=3) / weights.sum()
    positive = np.maximum(shares, 1e-7)
    return positive / positive.sum()


def _offset(x, actual, day, prior, spline):
    w = _weights(day)
    knots = {i: _knots(x[:, i]) for i in _CONTINUOUS_MEDICAL} if spline else {}
    fit = Offset(knots, StandardScaler(), np.empty((0, 3)), prior)
    matrix = fit.scaler.fit_transform(fit._expand(x), sample_weight=w)
    strength = PARAMS["medical_mean_penalty"]
    log_prior = np.log(prior)
    divisor = w.sum()

    def objective(vector):
        beta = vector.reshape(matrix.shape[1], 3)
        logits = log_prior + matrix @ beta
        denominator = logsumexp(logits, axis=1)
        data_loss = np.dot(w, denominator - (logits * actual).sum(axis=1)) / divisor
        delta = (np.exp(logits - denominator[:, None]) - actual) * w[:, None]
        gradient = matrix.T @ delta / divisor + strength * beta
        return data_loss + strength * (beta * beta).sum() / 2, gradient.ravel()

    fit_result = minimize(objective, np.zeros(matrix.shape[1] * 3), jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 120})
    if not np.isfinite(fit_result.x).all() or not np.isfinite(fit_result.jac).all():
        return None
    if not fit_result.success and np.max(np.abs(fit_result.jac)) > 1e-6:
        return None
    fit.beta = fit_result.x.reshape(matrix.shape[1], 3)
    return fit


def _medical_pair(ready, prior, minimum):
    dates = [_day(r) for r, _ in ready]
    if len(set(dates)) < minimum:
        return {}
    actual = classify([r["own_return"] for r, _ in ready])
    if np.bincount(actual, minlength=3).min() < PARAMS["medical_min_class_rows"]:
        return {}
    x = np.asarray([v for _, v in ready], dtype=float)
    y = np.eye(3)[actual]
    return {key: value for name, spline in (("H01", False), ("H02", True))
            for key, value in ((name, _offset(x, y, dates, prior, spline)),) if value is not None}


def _fit_medical(rows, origin, minimum):
    history = [r for r in rows if _known(r, "own_return", origin)]
    ready = [(r, v) for r in history if (v := medical._features(r, 2)) is not None]
    dates = sorted({_day(r) for r, _ in ready})
    if not ready:
        return None, {"own_rows": len(history), "feature_rows": 0}
    prior = _health_probability(history)
    models = _medical_pair(ready, prior, minimum)
    inner_coverage, factors = 0, None
    if len(models) == 2 and len(dates) > minimum:
        split_date = dates[min(len(dates) - 1, int(PARAMS["medical_inner_train_fraction"] * len(dates)))]
        split_clock = min(methods._utc(r["decision_at"]) for r, _ in ready if _day(r) == split_date)
        initial = [r for r in history if _known(r, "own_return", split_clock)]
        before = [(r, v) for r, v in ready if _known(r, "own_return", split_clock)]
        after = [(r, v) for r, v in ready if methods._utc(r["decision_at"]) >= split_clock]
        if initial and after:
            inner_prior = _health_probability(initial)
            inner = _medical_pair(before, inner_prior, minimum)
            if len(inner) == 2:
                x, w = np.asarray([v for _, v in after]), _weights([_day(r) for r, _ in after])
                distances = [float(np.average(np.linalg.norm(inner[key].predict(x) - inner_prior, axis=1), weights=w))
                             for key in HEALTH]
                factors = tuple(min(distances) / dist if dist else 0. for dist in distances)
                inner_coverage = len(after)
    curves = {}
    for frac in PARAMS["medical_curve_recent_fractions"] if len(models) == 2 else ():
        cutoff_day = dates[len(dates) - max(1, int(len(dates) * frac))]
        subset = [(r, v) for r, v in ready if _day(r) >= cutoff_day]
        curve = _medical_pair(subset, prior, minimum)
        if len(curve) == 2:
            curves[f"curve_{int(frac*100)}"] = curve
    evidence = {"own_rows": len(history), "feature_rows": len(ready), "feature_dates": len(dates),
                "fitted": list(models), "inner_projected_stock_days": inner_coverage,
                "inner_match_factors": list(factors) if factors is not None else None, "curve_fits": list(curves),
                "mature_through": max(r["_own_maturity"] for r in history).isoformat()}
    return (prior, models, factors, curves), evidence


def _health_forecasts(bundle, rows):
    if bundle is None:
        return {}
    prior, models, factors, curves = bundle
    ready = [(r["sample_id"], v) for r in rows if (v := medical._features(r, 2)) is not None]
    if len(models) != 2 or not ready:
        return {}
    matrix = np.asarray([v for _, v in ready])
    first, second = (models[name].predict(matrix) for name in HEALTH)
    if factors is None:
        linear, spline, _, _, _ = medical._matched(first, second, prior)
        match = "pointwise_ex_ante_fallback"
    else:
        linear, spline = (prior + weight * (view - prior) for weight, view in zip(factors, (first, second), strict=True))
        match = "inner_mature_oof_distance_matched"
    curve = {key: medical._matched(fitted["H01"].predict(matrix), fitted["H02"].predict(matrix), prior)[:2]
             for key, fitted in curves.items()}
    return {sample: {name: {"probability": p[i].tolist(), "probability_matched_to_same_stock_day": exact[i].tolist(),
                            "probability_raw": raw[i].tolist(), "historical_probability": prior.tolist(), "match": match,
                            **{key: pred[index][i].tolist() for key, pred in curve.items()}}
                     for index, (name, p, raw, exact) in enumerate(zip(
                         HEALTH, (linear, spline), (first, second), medical._matched(first, second, prior)[:2], strict=True))}
            for i, (sample, _) in enumerate(ready)}


def fit_predict(sectors, prior, validation, start, min_dates, cutoff):
    """Fit 11 registered sector specifications and forecast the same decision cohort."""
    origin, end = action._clocks(start, cutoff)
    if min_dates < 1:
        raise ValueError("Sector fit requires a positive date floor")
    if any(not origin <= methods._utc(row["decision_at"]) < end for row in validation):
        raise ValueError("Sector forecast decision is outside the walk-forward fold")
    with threadpool_limits(limits=1):
        xli, knots, aud_i = _fit_pairs(prior.get(XLI, ()), XLI, origin, min_dates)
        xly, _, aud_c = _fit_pairs(prior.get(XLY, ()), XLY, origin, min_dates)
        alert, aud_a = _fit_alert(sectors.get(XLY, ()), origin, min_dates)
        health, aud_h = _fit_medical(sectors.get(XLV, ()), origin, min_dates)
        audits = {XLI: aud_i, XLY: {"pair": aud_c, "alert": aud_a}, XLV: aud_h}
        other = {}
        for sector, name in OTHER.items():
            other[name], audits[sector] = _fit_other(sectors.get(sector, ()), origin, min_dates)
        predictions = _forecast_actions(xli, xly, knots, alert, validation)
        for sample, forecast in _health_forecasts(health, [r for r in validation if r["industry"] == XLV]).items():
            predictions[sample].update(forecast)
        for row in validation:
            name = OTHER.get(row["industry"])
            model = other.get(name)
            if model is not None and (vector := _other_vector(row)) is not None:
                scaler, estimator = model
                score = float(estimator.predict(scaler.transform([vector]))[0])
                predictions[row["sample_id"]][name] = {"relative": score, "residual_available": bool(vector[-1])}
    return {"industrial": xli, "industrial_knots": knots, "consumer_pair": xly, "consumer_alert": alert,
            "medical": health, "other": other}, audits, dict(predictions)


def _mark(row, cutoff):
    return {"asset": row["asset"], "sample_id": row["sample_id"], "own_return": action._outcome(row, cutoff)}


def _action_trace(rows, scores, sector, end):
    for _, group in action._by_decision(rows):
        pool = action._trade_rows(group)
        pair = _historical_pair(pool, sector)
        if pair is None:
            continue
        original, alternate, size = pair
        point = scores.get(original["sample_id"], {})
        if sector == XLI:
            largest = action._industry_pair(pool)[2]
            first_path = original.get("frozen", {}).get("industrial_path", {}).get("relative")
            second_path = alternate.get("frozen", {}).get("industrial_path", {}).get("relative")
            control = {"extra_trees_always": alternate is not original, "relative20_gate": largest is alternate,
                       "old_path_gate": first_path is not None and second_path is not None and second_path > first_path,
                       "old_pair_ridge": action._forecast(alternate, 2).get("industrial_delta_bp", 0.) > 0.}
            keys = (*INDUSTRIAL, *DROPS)
        else:
            control = {}
            keys = CONSUMER
        forecasts = {name: point.get(name, {}) for name in keys}
        if any(score.get("alternative", alternate["sample_id"]) != alternate["sample_id"] for score in forecasts.values()):
            raise ValueError("Sector forecast disagrees with the frozen alternative")
        flags = {**control, **{name: score.get("switch", False) for name, score in forecasts.items()}}
        left, right = _mark(original, end), _mark(alternate, end)
        day = {"date": _day(original), "decision_at": original["decision_at"], "industry": sector,
               "phase": industry._phase(original), "original": left, "alternative": right, "candidate_count": size,
               "tail_threshold": next((f["tail_threshold"] for f in forecasts.values() if f.get("tail_threshold") is not None), None),
               "choices": {"preserve_original": left, **{name: right if flag else left for name, flag in flags.items()}},
               "state": forecasts}
        yield day


def _action_sensitivity(ledger, names, calendar):
    report = {}
    for name in names:
        path = {}
        for r in ledger:
            before = r["original"]["own_return"]
            after = r["alternative"]["own_return"]
            switched = r["choices"][name]["asset"] != r["original"]["asset"]
            measured = before is not None and after is not None
            diff = 1e4 * (after - before) if measured else None
            possible = diff if r["original"]["asset"] != r["alternative"]["asset"] else None
            path[r["date"]] = {"changed": switched, "gross": (diff if switched else 0.) if measured else None,
                               "random": possible, "pair": [r["original"]["asset"], r["alternative"]["asset"]]}
        report[name] = {"sensitivity": legacy_evaluation._sensitivity(path, calendar),
                        "random_same_switch_count_by_year": legacy_evaluation._random(
                            path, PARAMS["random_trials"], PARAMS["random_seed"])}
        candidates = [(abs(score["delta_bp"]), score["delta_bp"], 1e4 * (r["alternative"]["own_return"] - r["original"]["own_return"]))
                      for r in ledger if r["original"]["own_return"] is not None and r["alternative"]["own_return"] is not None
                      and (score := r["state"].get(name, {})).get("delta_bp") is not None]
        if candidates:
            strongest = sorted(candidates, reverse=True)[:max(1, int(np.ceil(len(candidates)*0.1)))]
            report[name]["top_decile_absolute_predicted_gap"] = {"days": len(strongest),
                "mean_predicted_bp": mean(v[1] for v in strongest), "mean_outcome_bp": mean(v[2] for v in strongest)}
    return report


def _summarize_action(ledger, rules, calendar, intervals):
    result = action._summarize(ledger, rules, calendar, intervals=intervals)
    for item in result["rules"].values():
        counts = item["observed_changes"]
        n = item["observed_pairs"]
        item["component_mean_bp_per_observed_day"] = {k: v["sum_bps"]/n if n else None
                                                      for k, v in item["gross_contributions"].items()}
        item["component_mean_bp_per_switch"] = {k: v["sum_bps"]/counts if counts else None
                                                for k, v in item["gross_contributions"].items()}
    return result


def _equal_alerts(ledger, calendar):
    eligible = [r for r in ledger if all(r["state"].get(k, {}).get("available") for k in CONSUMER)
                and all(r["state"][k].get("alert_margin") is not None for k in ("C01", "C02"))]
    target = sum(r["state"]["C01"]["alert"] is True for r in eligible)
    priority = sorted(eligible, key=lambda r: (-r["state"]["C02"]["alert_margin"], r["date"]))
    alert_days = {r["date"] for r in priority[:target]}
    paired = []
    for record in eligible:
        choices, state = record["choices"].copy(), record["state"].copy()
        for name in ("C02", "C04"):
            flag = record["date"] in alert_days
            state[name] = {**state[name], "alert": flag}
            choices[name] = record["alternative"] if flag and state[name]["selection_if_alert"] else record["original"]
        paired.append({**record, "choices": choices, "state": state})
    return {"old_alert_count": target, "new_alert_count": len(alert_days),
            "panel": _summarize_action(paired, ("preserve_original", *CONSUMER), calendar, False)}


def _health_report(rows, scores, calendar, end):
    entries = []
    for r in rows:
        points = scores.get(r["sample_id"], {})
        if not all(k in points for k in HEALTH) or not _known(r, "own_return", end):
            continue
        targets = np.eye(3)[classify([r["own_return"]])[0]]
        h1, h2 = (points[name] for name in HEALTH)
        frozen = r.get("frozen", {})
        views = {"historical": h1["historical_probability"], **{name: points[name]["probability"] for name in HEALTH},
                 **{name + "_pointwise": points[name]["probability_matched_to_same_stock_day"] for name in HEALTH}}
        for key in ("health_linear", "health_gam", "health_linear_equal_shrink", "health_gam_equal_shrink"):
            if (sp := frozen.get(key, {}).get("probability")) is not None:
                views["frozen_" + key] = sp
        for curve_key in ("curve_50", "curve_75"):
            if curve_key in h1 and curve_key in h2:
                views[f"H01_{curve_key}"], views[f"H02_{curve_key}"] = h1[curve_key], h2[curve_key]
        entries.append((_day(r), {key: (np.asarray(value) - targets)**2 for key, value in views.items()}))
    comparisons = (("H01", "historical"), ("H02", "historical"), ("H02", "H01"),
                   ("H02_pointwise", "H01_pointwise"), ("H01", "frozen_health_linear"),
                   ("H02", "frozen_health_gam"), ("H02", "frozen_health_gam_equal_shrink"))
    output, diffs = {}, {}
    for challenger, reference in comparisons:
        combined = [(day, views[challenger], views[reference]) for day, views in entries if challenger in views and reference in views]
        key = challenger + "_vs_" + reference
        delta = defaultdict(list)
        for day, a, b in combined:
            delta[day].append(float(a.sum() - b.sum()))
        diffs[key] = {day: mean(values) for day, values in delta.items()}
        report = {"stock_days": len(combined), "decision_dates": len(delta)}
        if combined:
            w = _weights([day for day, _, _ in combined])
            for index, name in ((1, "challenger"), (2, "reference")):
                errs = np.average([item[index] for item in combined], axis=0, weights=w)
                report[name] = {"brier": float(errs.sum()), "down_error": float(errs[0]), "up_error": float(errs[2])}
        output[key] = report
    curves = {}
    same = [(day, views) for day, views in entries if all(f"{name}_{size}" in views for name in HEALTH
                                                          for size in ("curve_50", "curve_75"))]
    if same:
        weight = _weights([day for day, _ in same])
        curves = {"decision_dates": len({day for day, _ in same}), "stock_days": len(same),
                  **{name: {size: float(np.average([v[name + ("_" + size if size != "full" else "_pointwise")].sum()
                                                   for _, v in same], weights=weight))
                            for size in ("curve_50", "curve_75", "full")} for name in HEALTH}}
    matrix = [[diffs[key].get(day, np.nan) for key in output] for day in calendar]
    return {"comparisons": output, "brier_challenger_minus_reference_intervals": _bands(matrix, tuple(output)),
            "learning_curves_shared_validation": curves}


def _factor_intervals(ledger, calendar):
    names = ("alert", "selector", "interaction")
    paths = {}
    for record in ledger:
        before, after = record["original"]["own_return"], record["alternative"]["own_return"]
        if before is None or after is None:
            continue
        delta = 1e4 * (after - before)
        switches = {name: float(record["choices"][name]["asset"] != record["original"]["asset"]) for name in CONSUMER}
        paths[record["date"]] = (delta * (switches["C02"] - switches["C01"]),
                                 delta * (switches["C03"] - switches["C01"]),
                                 delta * (switches["C04"] - switches["C02"] - switches["C03"] + switches["C01"]))
    return _bands([paths.get(date, (np.nan,) * len(names)) for date in calendar], names)


def evaluate(rows, scores, calendar, cutoff):
    """Paired sector summary and the original/alternative decision audit trail."""
    _, end = action._clocks(cutoff, cutoff)
    calendar = list(calendar)
    if calendar != sorted(set(calendar)):
        raise ValueError("Sector evaluation session grid is not sorted and unique")
    groups = defaultdict(list)
    for r in (r for group in rows.values() for r in group) if isinstance(rows, dict) else rows:
        if methods._utc(r["decision_at"]) >= end:
            raise ValueError("Sector evaluation crosses development")
        groups[r["industry"]].append(r)
    summary, traces = {XLV: _health_report(groups[XLV], scores, calendar, end)}, []
    for sector, specs in ((XLI, INDUSTRIAL), (XLY, CONSUMER)):
        ledger = list(_action_trace(groups[sector], scores, sector, end))
        if not {r["date"] for r in ledger} <= set(calendar):
            raise ValueError("Sector decision is absent from the evaluation grid")
        rules = ("preserve_original", "extra_trees_always", "relative20_gate", "old_path_gate",
                 "old_pair_ridge", *INDUSTRIAL, *DROPS) if sector == XLI else ("preserve_original", *CONSUMER)
        common = [r for r in ledger if all(r["state"].get(name, {}).get("available") for name in specs)]
        phase = [r for r in ledger if r["phase"] == "paid_1_4"]
        paired = {name: _summarize_action([r for r in ledger if r["state"].get(name, {}).get("available")],
                                          ("preserve_original", name), calendar, False) for name in specs}
        report = summary[sector] = {"all_with_hold_fallback": _summarize_action(ledger, rules, calendar, False),
            "common": _summarize_action(common, rules, calendar, True), "maximum_pairwise_vs_hold": paired,
            "paid_1_4_common": _summarize_action([r for r in common if r["phase"] == "paid_1_4"], rules, calendar, True),
            "robustness_common": _action_sensitivity(common, specs, calendar),
            "decision_traces": len(ledger), "forecast_days": {name: sum(bool(r["state"].get(name, {}).get("available")) for r in ledger)
                                                                   for name in specs}}
        if sector == XLY:
            report.update(same_count_alarm=_equal_alerts(ledger, calendar), same_count_alarm_paid_1_4=_equal_alerts(phase, calendar),
                          factor_effect_intervals=_factor_intervals(common, calendar))
            means = {name: report["common"]["rules"][name]["mean_delta_bps"] for name in CONSUMER}
            if all(value is not None for value in means.values()):
                report["factor_effect_bp_common"] = {"alert": means["C02"] - means["C01"],
                    "selector": means["C03"] - means["C01"],
                    "interaction": means["C04"] - means["C02"] - means["C03"] + means["C01"]}
        traces.extend(ledger)
    return summary, sorted(traces, key=lambda r: (r["decision_at"], r["industry"]))

