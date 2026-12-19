"""Development evaluation for T3 direction, gain and loss heads."""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .methods import HARD_CUTOFF, _utc
from .t3_direction_models import CLASSES, classify
from .t3_rank_evaluation import _bands


FAMILIES = ("qrf", "pls", "krr", "knn", "mixed")
HEALTH = ("health_linear", "health_gam")
BASE = "historical"
HEADS = ("probability", "up", "down", "own", "q10")
PARAMS = {"severe_own_return": -0.05, "probability_bins": (0.2, 0.4, 0.6, 0.8),
          "magnitude_bins_bps": (25, 50, 100, 250, 500), "lower_quantile": 0.1,
          "bootstrap_blocks": (5, 20, 40), "primary_scores": {"probability": "multiclass_brier",
          "up": "mse", "down": "mse", "own": "mse", "q10": "pinball"},
          "common_calibration": "five families with actual probability model, excluding historical fallback"}
_clock = lru_cache(maxsize=16000)(_utc)


def _label(row, limit):
    at = _clock(row["decision_at"])
    y = row.get("own_return")
    if at >= limit or y is None:
        return None
    maturity = row.get("own_label_available_at")
    end = row.get("end_at")
    if maturity is None or end is None or not at < _clock(end) <= _clock(maturity):
        raise ValueError("T3 own evaluation has invalid outcome timing")
    if _clock(maturity) >= limit:
        return None
    value = float(y)
    if not np.isfinite(value):
        raise ValueError("T3 own evaluation has a non-finite outcome")
    return value


def _mask(x):
    return np.isfinite(x).all(axis=1) if x.ndim == 2 else np.isfinite(x)


def _date_series(days, x, chosen, size):
    inds, values = days[chosen], x[chosen]
    total = np.bincount(inds, weights=values, minlength=size)
    n = np.bincount(inds, minlength=size)
    return np.divide(total, n, out=np.full(size, np.nan), where=n > 0)


def _average(x):
    finite = x[np.isfinite(x)]
    return float(finite.mean()) if len(finite) else None


def _summary(loss, mask, day, size):
    return {
        "rows": int(mask.sum()), "dates": int(len(np.unique(day[mask]))),
        **{name + "_date_equal": _average(_date_series(day, values, mask, size))
           for name, values in loss.items()},
    }


def _bins(pred, actual, thresholds, keep, day, size):
    index = np.searchsorted(thresholds, pred, side="right")
    edges = [None, *thresholds, None]
    result = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        mask = keep & (index == i)
        if mask.any():
            result.append({"lower_inclusive": lo, "upper_exclusive": hi, "rows": int(mask.sum()),
                           "dates": len(np.unique(day[mask])),
                           "predicted_date_equal": _average(_date_series(day, pred, mask, size)),
                           "actual_date_equal": _average(_date_series(day, actual, mask, size))})
    return result


def _losses(head, point, y, onehot):
    if head == "probability":
        loss = (point - onehot) ** 2
        return {"multiclass_brier": loss.sum(axis=1), "down_brier": loss[:, 0],
                "flat_brier": loss[:, 1], "up_brier": loss[:, 2]}
    if head == "q10":
        residual = y - point
        tau = PARAMS["lower_quantile"]
        return {"pinball": np.maximum(tau*residual, (tau-1.)*residual),
                "below_or_equal": (residual <= 0.).astype(float), "below": (residual < 0.).astype(float)}
    actual = {"up": np.maximum(y, 0.), "down": np.maximum(-y, 0.), "own": y}[head]
    residual = point - actual
    return {"mse": residual ** 2, "mae": np.abs(residual), "bias": residual,
            "underestimate_rate": (residual < 0.).astype(float)}


def _details(head, point, loss, permitted, days, size, y, onehot):
    overall = _summary(loss, permitted, days, size)
    if head == "probability":
        overall["bins"] = {
            label: _bins(point[:, i], onehot[:, i], PARAMS["probability_bins"], permitted, days, size)
            for i, label in enumerate(CLASSES)}
        overall["actual_class_rows"] = {label: int(onehot[permitted, i].sum()) for i, label in enumerate(CLASSES)}
    elif head != "q10":
        actual = {"up": np.maximum(y, 0.), "down": np.maximum(-y, 0.), "own": y}[head]
        if head != "own":
            limits = tuple(x * 0.0001 for x in PARAMS["magnitude_bins_bps"])
            overall["bins"] = _bins(point, actual, limits, permitted, days, size)
        overall["actual_negative_returns"] = _summary(loss, permitted & (y < 0.), days, size)
        overall["actual_positive_returns"] = _summary(loss, permitted & (y > 0.), days, size)
        overall["actual_severe_loss"] = _summary(loss, permitted & (y <= PARAMS["severe_own_return"]), days, size)
    return overall


def _intervals(family):
    names = tuple(name for name, path in family.items() if np.isfinite(path).any())
    result = {}
    for offset in range(0, len(names), 4):
        batch = names[offset:offset+4]
        bands = _bands(np.column_stack([family[name] for name in batch]), batch, comparison_count=len(names))
        for length, intervals in bands.items():
            result.setdefault(length, {}).update(intervals)
    return result


def _to_array(head, value):
    if head == "probability":
        p = np.asarray(value, dtype=float)
        if (p.shape != (3,) or not np.isfinite(p).all() or np.any(p < -1e-12)
                or np.any(p > 1.+1e-12) or not np.isclose(p.sum(), 1., atol=1e-8, rtol=0.)):
            raise ValueError("T3 own probability must be down, flat, up and sum to one")
        return p
    x = float(value)
    if not np.isfinite(x) or (head in ("up", "down") and x < 0):
        raise ValueError("T3 own magnitude invalid: " + head)
    return x


def _collect(cohort):
    arrays, live, statuses = defaultdict(dict), defaultdict(dict), defaultdict(Counter)
    n = len(cohort)
    for index, (_, _, outcome, points) in enumerate(cohort):
        for method, point in points.items():
            if not isinstance(point, dict):
                continue
            heads = {h: point.get(h) for h in HEADS if point.get(h) is not None}
            if "own" not in heads and {"up", "down"} <= heads.keys():
                heads["own"] = heads["up"] - heads["down"]
            state = point.get("probability_state", "estimated" if method != BASE else "sector_frequency")
            if "probability" in heads:
                statuses[method][state] += 1
            if outcome is None:
                continue
            for name, value in heads.items():
                if name not in arrays[method]:
                    arrays[method][name] = np.full((n, 3) if name == "probability" else n, np.nan)
                    live[method][name] = np.zeros(n, dtype=bool)
                arrays[method][name][index] = _to_array(name, value)
                live[method][name][index] = state != "historical_fallback" or name != "probability"
        if outcome is not None and all(k in points for k in (*HEALTH, BASE)):
            models = [points[k].get("probability") for k in (*HEALTH, BASE)]
            if all(x is not None for x in models):
                linear, gam, prior = map(np.asarray, models)
                if not np.isclose(np.linalg.norm(linear - prior), np.linalg.norm(gam - prior),
                                  rtol=0., atol=1e-10):
                    raise ValueError("T3 medical comparison did not match shrinkage against its own prior")
    return arrays, live, {method: dict(states) for method, states in statuses.items()}


def _compare(head, scores, live, base, model, dates, size, case, daily, out):
    both = live[base][head] & live[model][head] & case
    baseline = _summary(scores[base], both, dates, size)
    candidate = _summary(scores[model], both, dates, size)
    key = model + "_vs_" + base
    # All comparisons share exactly the same outcome, date and security support per cell.
    label = PARAMS["primary_scores"][head]
    metrics = (label, "up_brier", "down_brier") if head == "probability" else (label,)
    means = {}
    for metric in metrics:
        delta = _date_series(dates, scores[base][metric] - scores[model][metric], both, size)
        daily[key + "/" + metric] = delta
        means[metric] = _average(delta)
    out[key] = {"baseline": baseline, "candidate": candidate, "improvement_date_equal": means}


def _head_report(name, industry, points, live, days, size, y, onehot, ci):
    all_finite = np.isfinite(y)
    data = {method: _losses(name, values, y, onehot) for method, values in points.items()}
    available = {method: _details(name, array, data[method], all_finite & _mask(array), days, size, y, onehot)
                 for method, array in points.items()}
    paths, pairs = {}, {}
    if BASE in points:
        for method in points:
            if method != BASE:
                _compare(name, data, live, BASE, method, days, size, all_finite, paths, pairs)
    if industry == "XLV" and name == "probability" and all(m in points for m in HEALTH):
        _compare(name, data, live, *HEALTH, days, size, all_finite, paths, pairs)
    common_keys = FAMILIES if industry == "XLK" else HEALTH if industry == "XLV" and name == "probability" else ()
    common = {}
    if common_keys and all(method in points for method in common_keys):
        shared = all_finite.copy()
        for method in common_keys:
            shared &= live[method][name]
        if BASE in points:
            shared &= live[BASE][name]
        methods = [m for m in (*common_keys, BASE, "en_reference", "residual_tree", "equal", "learned") if m in points]
        common["primary_support"] = _summary({}, shared, days, size)
        common["methods"] = {m: _details(name, points[m], data[m], shared & live[m][name],
                                         days, size, y, onehot) for m in methods}
        if BASE in points:
            common["comparisons_on_primary_support"] = {}
            for method in methods:
                if method != BASE:
                    _compare(name, data, live, BASE, method, days, size, shared,
                             ci[name + "_common"], common["comparisons_on_primary_support"])
    ci[name].update(paths)
    return {"all_available": available, "paired": pairs, "common": common}


def _coerrors(round_number, cohort, data, days, size, y, industry):
    if industry != "XLK" or not all(m in data for m in FAMILIES):
        return {}, [], {}
    shared = np.isfinite(y) & (y < 0.)
    for method in FAMILIES:
        shared &= np.isfinite(data[method])
    outcome = np.maximum(-y, 0.)
    misses = np.stack([data[method] < outcome for method in FAMILIES], axis=1)
    multiplicity = misses.sum(axis=1)
    severe = shared & (y <= PARAMS["severe_own_return"])
    details = {
        "common_actual_down": _summary({}, shared, days, size),
        "common_actual_severe": _summary({}, severe, days, size),
        "underestimate_by_method": {m: int((shared & misses[:, k]).sum()) for k, m in enumerate(FAMILIES)},
        "underestimate_model_count": {str(k): int((shared & (multiplicity == k)).sum()) for k in range(6)},
        "all_five_rate_date_equal": _average(_date_series(days, (multiplicity == 5).astype(float), shared, size)),
    }
    paths = {}
    if BASE in data:
        chosen = shared & np.isfinite(data[BASE])
        b = (data[BASE] < outcome).astype(float)
        all_models = (multiplicity == 5).astype(float)
        paths["historical_underestimation_rate_minus_all_five_intersection"] = _date_series(days, b-all_models, chosen, size)
        for name in ("equal", "learned"):
            if name in data:
                valid = chosen & np.isfinite(data[name])
                d = (data[name] < outcome).astype(float)
                paths[name + "_underestimation_rate_improvement"] = _date_series(days, b-d, valid, size)
    evidence = []
    for i in np.flatnonzero(shared & (multiplicity >= 2)):
        row = cohort[i][0]
        evidence.append({"round": round_number, "industry": row["industry"], "day": row["decision_at"][:10],
                         "asset": row["asset"], "sample_id": row["sample_id"], "actual_down": float(outcome[i]),
                         "severe": bool(severe[i]),
                         "predicted_down": {m: float(data[m][i]) for m in (*FAMILIES, BASE, "equal", "learned")
                                            if m in data and np.isfinite(data[m][i])},
                         "underestimated_by": [m for k, m in enumerate(FAMILIES) if misses[i, k]]})
    return details, evidence, paths


def _evidence_state(head, report, intervals):
    if head == "q10":
        return {"state": "tail_diagnostic"}
    if report["all_available"].get(BASE, {}).get("rows", 0) == 0:
        return {"state": "historical_unavailable"}
    name = PARAMS["primary_scores"][head]
    stable = []
    for comparator in report["paired"]:
        if not comparator.endswith("_vs_" + BASE):
            continue
        key = comparator + "/" + name
        lengths = [intervals.get(str(length), {}).get(key) for length in PARAMS["bootstrap_blocks"]]
        if all(bounds and bounds[0] > 0 for bounds in lengths):
            stable.append(comparator.rsplit("_vs_", 1)[0])
    return {"state": "positive_development_increment" if stable else "historical_reference",
            "methods_with_positive_simultaneous_lower_bounds": stable}


def evaluate_own(rows, forecasts, calendar, cutoff):
    limit = _utc(cutoff, cutoff=True)
    if limit > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("T3 own evaluation exceeds admitted development")
    clock = {day: i for i, day in enumerate(calendar)}
    verified = []
    seen = set()
    for row in rows:
        if row.get("industry") in (None, "", "unclassified") or _clock(row["decision_at"]) >= limit:
            continue
        sample = row["sample_id"]
        if sample in seen:
            raise ValueError("T3 own evaluation sample appears more than once")
        seen.add(sample)
        verified.append((row, clock[row["decision_at"][:10]], _label(row, limit)))
    rounds, evidence = {}, []
    for round_number, predictions in sorted(forecasts.items()):
        sectors = defaultdict(list)
        for row, day, value in verified:
            sectors[row["industry"]].append((row, day, value, predictions.get(row["sample_id"], {})))
        parsed = {}
        for industry, cohort in sorted(sectors.items()):
            arrays, live, statuses = _collect(cohort)
            y = np.array([x[2] if x[2] is not None else np.nan for x in cohort])
            days = np.array([item[1] for item in cohort], dtype=int)
            finite = np.isfinite(y)
            onehot = np.eye(3)[classify(np.where(finite, y, 0.))]
            n = len(calendar)
            intervals_by_head = defaultdict(dict)
            scores = {}
            for head in HEADS:
                points = {m: h[head] for m, h in arrays.items() if head in h}
                scores[head] = _head_report(head, industry, points, live, days, n, y, onehot, intervals_by_head)
            downside, trace, paths = _coerrors(round_number, cohort, {
                m: h["down"] for m, h in arrays.items() if "down" in h}, days, n, y, industry)
            evidence.extend(trace)
            interval_results = {head: _intervals(values) for head, values in intervals_by_head.items()}
            state = {h: _evidence_state(h, report, interval_results[h]) for h, report in scores.items()}
            if downside:
                downside["simultaneous_date_block_intervals"] = _intervals(paths)
            parsed[industry] = {"candidate_rows": len(cohort), "mature_own_rows": int(finite.sum()),
                                "mature_own_dates": int(len(np.unique(days[finite]))),
                                "probability_states": statuses, "scores": scores,
                                "field_evidence": state, "simultaneous_date_block_intervals": interval_results,
                                "technology_shared_downside": downside}
        rounds[str(round_number)] = parsed
    return {"rounds": rounds, "protocol": PARAMS}, {"own_common_downside": evidence}


def consumer(rows, forecasts, calendar, cutoff):
    """Calibrate the archived, pre-registered XLY event and excess-loss predictions."""
    from itertools import groupby
    from .t3_action_refit import _consumer_pair, _forecast, _trade_rows

    limit = _utc(cutoff, cutoff=True)
    if limit > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("T3 XLY risk evaluation exceeds admitted development")
    sessions = {day: i for i, day in enumerate(calendar)}
    cases, joint = defaultdict(list), defaultdict(list)
    grouped = sorted((r for r in rows if r.get("industry") == "XLY" and _clock(r["decision_at"]) < limit),
                     key=lambda r: (r["decision_at"], r["asset"]))
    for clock, group in groupby(grouped, key=lambda r: r["decision_at"]):
        pair = _consumer_pair(_trade_rows(group))
        if pair is None:
            continue
        head, other, _, old_supported = pair
        day = sessions[clock[:10]]
        raw = [_label(row, limit) for row in (head, other)]
        for number in (1, 2):
            scores = [_forecast(row, number) for row in (head, other)]
            risks = []
            for name, row, value, score in zip(("original", "runner_up"), (head, other), raw, scores, strict=True):
                risk = probability = excess = severity = event = None
                if name == "runner_up" and head["sample_id"] == other["sample_id"]:
                    continue
                if value is not None and score.get("tail_probability") is not None:
                    threshold = float(score["tail_historical_q90"])
                    probability, severity, risk = map(float, (score["tail_probability"], score["tail_severity"],
                                                              score["tail_expected"]))
                    if not (0. <= probability <= 1. and severity >= 0. and risk >= 0.
                            and 0. <= threshold and np.isclose(risk, probability*severity, rtol=1e-8, atol=1e-12)):
                        raise ValueError("Archived XLY risk probability or expected excess invalid")
                    excess = max(0., -value - threshold)
                    event = float(excess > 0.)
                    old = row.get("old_tail") or {}
                    old_alert = (float(old["q90"] > old["historical_q90"]) if old_supported
                                 and old.get("q90") is not None and old.get("historical_q90") is not None else np.nan)
                    alert = float(risk > score["tail_alert_threshold"])
                    age = (row.get("signal_event") or {}).get("signal_age_sessions")
                    stage = "unknown" if age is None else "first" if age == 0 else "days_1_to_4" if age <= 4 else "later"
                    record = (day, probability, severity, risk, excess, event, alert, old_alert)
                    cases[number, name, "all"].append(record)
                    cases[number, name, stage].append(record)
                risks.append((risk, excess))
            if len(risks) == 2 and all(r is not None and y is not None for r, y in risks):
                (risk, other_risk), (realized, other_realized) = zip(*risks, strict=True)
                if risk != other_risk:
                    joint[number].append((day, risk > other_risk, realized > other_realized,
                                          realized == other_realized, other_realized-realized))
    output = {}
    size = len(calendar)
    for (number, role, stage), values in cases.items():
        days, p, severity, risk, excess, events, alerts, old_alerts = np.asarray(values, float).T
        days = days.astype(int)
        always = np.ones(len(days), dtype=bool)
        hits = events > 0.
        panel = _summary({"occurrence_brier": (p-events)**2, "expected_excess_mse": (risk-excess)**2,
                          "expected_excess_mae": np.abs(risk-excess), "expected_excess_bias": risk-excess},
                         always, days, size)
        panel["conditional_severity"] = _summary({"mae": np.abs(severity-excess), "bias": severity-excess},
                                                   hits, days, size)
        panel["calibration_bins"] = _bins(p, events, PARAMS["probability_bins"], always, days, size)
        for name, call in (("two_part", alerts), ("old_q90", old_alerts)):
            valid = np.isfinite(call)
            panel[name + "_warning"] = {
                "support": int(valid.sum()), "miss": int((valid & hits & (call == 0)).sum()),
                "correct_risk_alert": int((valid & hits & (call == 1)).sum()),
                "false_alert": int((valid & ~hits & (call == 1)).sum()),
                "missed_excess_sum": float(excess[valid & hits & (call == 0)].sum())}
        output.setdefault(str(number), {}).setdefault(role, {})[stage] = panel
    for number, values in joint.items():
        days, order, realized, tied, change = np.asarray(values, float).T
        keep = tied == 0.
        joint_report = _summary({"accuracy": (order == realized).astype(float)}, keep, days.astype(int), size)
        joint_report["tied_realized"] = int(tied.sum())
        joint_report["lower_risk_runner_up_count"] = int(order.sum())
        joint_report["runner_up_more_excess_loss_despite_lower_predicted_risk"] = int(((order == 1.) & (change > 0.)).sum())
        output.setdefault(str(number), {})["paired_risk_ranking"] = joint_report
    return output

