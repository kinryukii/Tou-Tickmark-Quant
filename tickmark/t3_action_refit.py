"""Walk-forward T3 industrial replacement and consumer excess-loss models."""
from collections import defaultdict
from itertools import groupby
from math import nan
from statistics import mean

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import methods, t3_consumer_tail as old_tail, t3_industrial_trees as old_industrial
from .t3_direction_evaluation import _Gross, _number
from .t3_direction_features import BASE_FEATURES, ENHANCED_FEATURES, PEER_CONTEXT_FEATURES
from .t3_rank_evaluation import _bands


DESIGN = "historical-t3-action-refit-v1"
PARAMS = {
    "train_rank": 200,
    "trade_rank": 150,
    "ridge": {**methods.PARAMS["ridge"], "solver": "cholesky"},
    "logistic": {"C": 1.0, "solver": "lbfgs", "max_iter": 300},
    "consumer_threshold": "Empirical Q90 of all mature negative own returns in the fold, including missing features.",
    "consumer_alert": "Expected excess loss exceeds the empirical mean excess across all mature eligible returns.",
    "consumer_action": "Switch only if the original alerts and the frozen runner-up has strictly less expected excess loss.",
    "severity_fallback_min_events": 30,
    "severity_fallback_min_dates": 15,
    "industrial_action": "Switch to frozen Extra Trees head only when predicted five-session own-return delta in bp is positive.",
    "round_1": "Ridge on strength and frozen model score gaps. Consumer two-part model on original base features.",
    "round_2": "Add point-in-time signal maturity and peer context to both, with explicit availability indicators.",
}
XLI, XLY = "XLI", "XLY"
ROUNDS = (1, 2)
INDUSTRIAL_RULES = (
    "preserve_original", "extra_trees_always", "extra_trees_with_relative_20", "ridge_round_1", "ridge_round_2",
)
CONSUMER_RULES = ("preserve_original", "old_q90", "two_part_round_1", "two_part_round_2")


def _clocks(start, cutoff):
    start = methods._utc(start, cutoff=True)
    end = methods._utc(cutoff, cutoff=True)
    if not start <= end <= methods._utc(methods.HARD_CUTOFF, cutoff=True):
        raise ValueError("Action model clock is outside development")
    return start, end


def _own(row, limit, *, training):
    value = _number(row.get("own_return"))
    if value is None:
        return None, None
    decision = methods._utc(row["decision_at"])
    known = methods._utc(row["own_label_available_at"])
    if known <= decision:
        raise ValueError("Own-return label cannot mature at or before the decision")
    if known >= limit or decision >= limit:
        if training:
            return None, None
        raise ValueError("Own-return label is outside the development cutoff")
    return value, known


def _available(row, field, length):
    values = row.get(field)
    if values is None:
        return None
    if methods._utc(row["features_available_at"]) > methods._utc(row["decision_at"]):
        raise ValueError("Action model requires features available at decision time")
    if len(values) != length or any(_number(value) is None for value in values):
        raise ValueError(f"Invalid action model vector for {field}")
    return tuple(values)


def _optional(values, width):
    return (*values, 1.0) if values is not None else (0.0,) * (width + 1)


def _signal(row):
    signal = row.get("signal_event") or {}
    if signal and methods._utc(signal["signal_at"]) > methods._utc(row["decision_at"]):
        raise ValueError("Signal event occurs after action decision")
    fields = ("signal_direction", "signal_age_sessions", "signal_realized_change",
              "signal_directional_realized_relative_change")
    return tuple(item for name in fields for item in _optional(
        (_number(signal[name]),) if signal.get(name) is not None else None, 1))


def _trade_rows(rows):
    active = [row for row in rows if 1 <= row["rank"] <= PARAMS["trade_rank"]]
    if len(active) != len({row["asset"] for row in active}):
        raise ValueError("Duplicate action candidate at one industry decision")
    return active


def _ordered(rows, method):
    return sorted(rows, key=lambda row: (-row["rank_predictions"][method], row["asset"]))


def _industry_pair(rows):
    pool = [row for row in rows if all(row["rank_predictions"].get(name) is not None
                                     for name in old_industrial.SCORES)]
    if not pool:
        return None
    return (_ordered(pool, old_industrial.ORIGINAL)[0], _ordered(pool, old_industrial.EXTRA)[0],
            _ordered(pool, "relative_20")[0], len(pool))


def _consumer_pair(rows):
    def valid(row):
        return all(row["rank_predictions"].get(name) is not None for name in (old_tail.TREE, old_tail.STRENGTH))
    pool = _ordered([row for row in rows if valid(row)], old_tail.TREE)
    common = [row for row in pool if all((row.get("old_tail") or {}).get(name) is not None
                                         for name in ("q90", "ridge", "historical_q90"))]
    if len(common) >= 2:
        return common[0], common[1], len(common), True
    if not pool:
        return None
    return pool[0], pool[1] if len(pool) >= 2 else pool[0], len(pool), False


def _pair_vector(original, alternative, round_number):
    fields = ("relative_10", "relative_20", old_industrial.ORIGINAL, old_industrial.EXTRA)
    vectors = []
    for row in (original, alternative):
        scores = tuple(row["rank_predictions"][name] for name in fields)
        if round_number == 2:
            peer = _available(row, "peer_context_features", len(PEER_CONTEXT_FEATURES))
            scores += _optional(peer, len(PEER_CONTEXT_FEATURES)) + _signal(row)
        vectors.append(scores)
    return np.subtract(vectors[1], vectors[0])


def _consumer_vector(row, round_number):
    base = _available(row, "base_features", len(BASE_FEATURES))
    if base is None:
        return None
    if round_number == 1:
        return base
    enhanced = _available(row, "enhanced_features", len(ENHANCED_FEATURES))
    additions = enhanced[len(BASE_FEATURES):] if enhanced is not None else None
    return base + _optional(additions, len(ENHANCED_FEATURES) - len(BASE_FEATURES)) + _signal(row)


def _by_decision(rows):
    return ((clock, list(group)) for clock, group in groupby(
        sorted(rows, key=lambda row: (row["decision_at"], row["asset"])),
        key=lambda row: row["decision_at"]))


def _fit_industrial(rows, start, minimum, round_number):
    x, y, dates, maturity = [], [], set(), []
    eligible = 0
    for clock, group in _by_decision(rows):
        if methods._utc(clock) >= start:
            raise ValueError("Industrial nomination history contains the current or future fold")
        pair = _industry_pair(_trade_rows(group))
        if pair is None:
            continue
        original, alternative, _, _ = pair
        if original["asset"] == alternative["asset"]:
            continue
        eligible += 1
        before, a = _own(original, start, training=True)
        after, b = _own(alternative, start, training=True)
        if before is None or after is None:
            continue
        x.append(_pair_vector(original, alternative, round_number))
        y.append(1e4 * (after - before))
        dates.add(clock[:10])
        maturity.append(max(a, b))
    audit = {"oof_change_dates": eligible, "mature_pair_rows": len(y), "fit_dates": len(dates),
             "label_mature_through": max(maturity).isoformat() if maturity else None}
    if len(dates) < minimum:
        return None, audit
    scaler = StandardScaler()
    model = Ridge(**PARAMS["ridge"]).fit(scaler.fit_transform(x), y)
    return (scaler, model), audit


def _fit_consumer(rows, start, minimum, round_number):
    history, fit = [], []
    for row in rows:
        if not 1 <= row["rank"] <= PARAMS["train_rank"]:
            continue
        own, known = _own(row, start, training=True)
        if own is None:
            continue
        history.append((-own, known))
        vector = _consumer_vector(row, round_number)
        if vector is not None:
            fit.append((vector, -own, row["decision_at"][:10], known))
    losses = [loss for loss, _ in history if loss > 0]
    threshold = float(np.quantile(losses, old_tail.Q, method="linear")) if losses else None
    dates = {row[2] for row in fit}
    audit = {"mature_all_outcome_rows": len(history), "mature_negative_outcome_rows": len(losses),
             "feature_complete_rows": len(fit), "feature_complete_dates": len(dates), "historical_q90": threshold,
             "label_mature_through": max(known for _, known in history).isoformat() if history else None,
             "fit_mature_through": max(row[3] for row in fit).isoformat() if fit else None}
    if threshold is None or len(dates) < minimum:
        return None, audit
    full_excess = [max(0., loss - threshold) for loss, _ in history]
    observed_events = [value for value in full_excess if value > 0]
    severity_reference = mean(observed_events) if observed_events else 0.
    alert_threshold = mean(full_excess)
    excess = np.maximum(0., np.asarray([row[1] for row in fit]) - threshold)
    event = excess > 0
    n_events = int(event.sum())
    event_dates = {row[2] for row, found in zip(fit, event, strict=True) if found}
    audit.update(fit_event_rows=n_events, fit_event_dates=len(event_dates),
                 historical_event_rows=len(observed_events), historical_mean_excess=alert_threshold)
    scaler = StandardScaler()
    z = scaler.fit_transform([row[0] for row in fit])
    probability, severity = None, None
    if 0 < n_events < len(excess):
        probability = LogisticRegression(**PARAMS["logistic"]).fit(z, event)
    if n_events >= PARAMS["severity_fallback_min_events"] and len(event_dates) >= PARAMS["severity_fallback_min_dates"]:
        severity = Ridge(**PARAMS["ridge"]).fit(z[event], excess[event])
    audit.update(probability_fitted=probability is not None, severity_fitted=severity is not None)
    return {"scaler": scaler, "probability": probability, "severity": severity,
            "p_ref": len(observed_events) / len(history), "s_ref": severity_reference,
            "threshold": threshold, "alert": alert_threshold}, audit


def fit(rows_by_sector, prior_oof, start, minimum, cutoff, round_number):
    """Fit the fixed models with only mature own labels and frozen OOF industrial nominations."""
    if round_number not in ROUNDS:
        raise ValueError("Unknown T3 action round")
    start, end = _clocks(start, cutoff)
    with threadpool_limits(limits=1):
        industrial, industrial_audit = _fit_industrial(prior_oof.get(XLI, ()), start, minimum, round_number)
        consumer, consumer_audit = _fit_consumer(rows_by_sector.get(XLY, ()), start, minimum, round_number)
    models = {"start": start, "cutoff": end, XLI: industrial, XLY: consumer}
    return models, {XLI: industrial_audit, XLY: consumer_audit}


def predict(models, validation, round_number):
    """Score both consumer candidates and each industrial challenger on identical frozen heads."""
    if round_number not in ROUNDS:
        raise ValueError("Unknown T3 action round")
    scores, consumer = {}, []
    industrial = []
    for row in validation:
        sector = row["industry"]
        if sector not in (XLI, XLY):
            continue
        if not models["start"] <= methods._utc(row["decision_at"]) < models["cutoff"]:
            raise ValueError("Action prediction decision is out of the run's development range")
        if sector == XLY and models[XLY] is not None:
            vector = _consumer_vector(row, round_number)
            if vector is not None:
                consumer.append((row["sample_id"], vector))
        if sector == XLI and models[XLI] is not None:
            industrial.append(row)
    with threadpool_limits(limits=1):
        if consumer:
            model = models[XLY]
            z = model["scaler"].transform([vector for _, vector in consumer])
            p = model["probability"].predict_proba(z)[:, 1] if model["probability"] is not None else np.full(len(z), model["p_ref"])
            s = np.maximum(0., model["severity"].predict(z)) if model["severity"] is not None else np.full(len(z), model["s_ref"])
            for (sample, _), probability, severity in zip(consumer, p, s, strict=True):
                scores[sample] = {"tail_probability": float(probability), "tail_severity": float(severity),
                                  "tail_expected": float(probability * severity),
                                  "tail_alert_threshold": model["alert"], "tail_historical_q90": model["threshold"]}
        if industrial:
            scaler, model = models[XLI]
            for _, group in _by_decision(industrial):
                pair = _industry_pair(_trade_rows(group))
                if pair is None:
                    continue
                original, alternative, _, _ = pair
                if original["asset"] != alternative["asset"]:
                    vector = _pair_vector(original, alternative, round_number)
                    delta = model.predict(scaler.transform(vector.reshape(1, -1)))[0]
                    scores[alternative["sample_id"]] = {"industrial_delta_bp": float(delta),
                                                        "industrial_original": original["sample_id"]}
    return scores


def _forecast(row, round_number):
    scores = row.get("new_scores", {})
    return scores.get(round_number) or scores.get(str(round_number)) or {}


def _industrial_day(group):
    pair = _industry_pair(group)
    if pair is None:
        return None
    original, alternative, strength, count = pair
    choices = {"preserve_original": original, "extra_trees_always": alternative,
               "extra_trees_with_relative_20": alternative if strength is alternative else original}
    state = {}
    for number in ROUNDS:
        score = _forecast(alternative, number)
        delta = score.get("industrial_delta_bp")
        if delta is not None and score["industrial_original"] != original["sample_id"]:
            raise ValueError("Industrial prediction refers to a different frozen original")
        name = f"ridge_round_{number}"
        choices[name] = alternative if delta is not None and delta > 0 else original
        state[name] = {"delta_bp": delta}
    return original, alternative, count, choices, state, None


def _consumer_day(group):
    pair = _consumer_pair(group)
    if pair is None:
        return None
    original, alternative, count, q90_available = pair
    choices = {"preserve_original": original}
    q90 = original.get("old_tail") or {}
    threshold = q90.get("historical_q90")
    mark = q90.get("q90")
    alternate_q90 = (alternative.get("old_tail") or {}).get("q90")
    old_warning = q90_available and mark is not None and threshold is not None and mark > threshold
    choices["old_q90"] = alternative if old_warning and alternate_q90 < mark else original
    state = {"old_q90": {"alert": old_warning if q90_available else None, "eligible": q90_available}}
    for number in ROUNDS:
        head, candidate = (_forecast(row, number) for row in (original, alternative))
        risk, other = head.get("tail_expected"), candidate.get("tail_expected")
        alert = risk > head["tail_alert_threshold"] if risk is not None else None
        if threshold is None:
            threshold = head.get("tail_historical_q90")
        elif head.get("tail_historical_q90") is not None and abs(threshold - head["tail_historical_q90"]) > 1e-12:
            raise ValueError("Consumer old and new models disagree on the fold loss threshold")
        name = f"two_part_round_{number}"
        choices[name] = alternative if alert and other is not None and other < risk else original
        state[name] = {"alert": alert, "original": head, "alternative": candidate}
    return original, alternative, count, choices, state, threshold


def _outcome(row, cutoff):
    return _own(row, cutoff, training=False)[0]


def _summarize(ledger, rules, calendar, *, intervals):
    comparison = {name: _Gross() for name in rules}
    days = {day["date"]: day for day in ledger}
    diagnostics = {name: defaultdict(float) for name in rules}
    contributions = {metric: [] for metric in ("gross", "upside", "loss_reduction")}
    for date in calendar:
        record = days.get(date)
        daily = {metric: [] for metric in contributions}
        for name in rules:
            gross = upside = loss_reduction = nan
            if record is not None:
                original, alternative, selected = record["original"], record["alternative"], record["choices"][name]
                before, after, potential = original["own_return"], selected["own_return"], alternative["own_return"]
                statistics = diagnostics[name]
                changed = selected["asset"] != original["asset"]
                if potential is not None and before is not None and alternative["asset"] != original["asset"] and not changed:
                    if before > 0 and potential < before:
                        statistics["winning_original_retained"] += 1
                    if potential > before:
                        statistics["better_alternative_declined"] += 1
                if record["industry"] == XLY:
                    threshold = record["tail_threshold"]
                    alert = record["state"].get(name, {}).get("alert")
                    if threshold is not None and before is not None:
                        loss = max(0., -before - threshold)
                        statistics["alerts"] += int(alert is True)
                        statistics["false_alerts"] += int(alert is True and loss == 0.)
                        statistics["correct_alerts"] += int(alert is True and loss > 0.)
                        if loss > 0:
                            statistics["original_tail_count"] += 1
                            if alert is False:
                                statistics["original_tail_missed_count"] += 1
                                statistics["original_tail_missed_excess_bp"] += 1e4 * loss
                            if alert is None:
                                statistics["original_tail_unscored_count"] += 1
                        if changed and after is not None and -after > threshold:
                            statistics["switched_in_tail_count"] += 1
                            statistics["switched_in_tail_excess_bp"] += 1e4 * (-after - threshold)
                            if loss == 0:
                                statistics["new_tail_count"] += 1
                                statistics["new_tail_excess_bp"] += 1e4 * (-after - threshold)
                if before is not None and potential is not None:
                    comparison[name].add(original, selected)
                    gross = 1e4 * (after - before)
                    upside = 1e4 * (max(0., after) - max(0., before))
                    loss_reduction = gross - upside
                else:
                    comparison[name].add({**original, "own_return": None}, {**selected, "own_return": None})
            for metric, value in zip(daily, (gross, upside, loss_reduction), strict=True):
                daily[metric].append(value)
        for metric, observations in contributions.items():
            contributions[metric].append(daily[metric])
    scores = {}
    for name in rules:
        score = comparison[name].report()
        n = score["observed_changes"]
        scores[name] = {**score, **dict(diagnostics[name]),
                        "breakeven_cost_per_observed_change_bp": score["delta_bps"] / n if n else None}
    return {"decision_dates": len(ledger), "multiple_candidate_dates": sum(day["candidate_count"] >= 2 for day in ledger),
            "old_q90_comparable_dates": sum(bool(day["state"].get("old_q90", {}).get("eligible")) for day in ledger),
            "rules": scores, "intervals": {name: _bands(path, rules) for name, path in contributions.items()} if intervals else {}}


def evaluate(rows_by_sector, calendar, cutoff):
    """Return paired policy reports and original-versus-alternative decision traces."""
    _, end = _clocks(cutoff, cutoff)
    calendar = list(calendar)
    if calendar != sorted(set(calendar)):
        raise ValueError("Action evaluation requires a chronological session grid")
    all_traces, reports = [], {}
    for industry, build, rules in ((XLI, _industrial_day, INDUSTRIAL_RULES), (XLY, _consumer_day, CONSUMER_RULES)):
        traces = []
        for clock, group in _by_decision(rows_by_sector.get(industry, ())):
            if methods._utc(clock) >= end:
                raise ValueError("Action evaluation decision exceeds the development cutoff")
            day = build(_trade_rows(group))
            if day is None:
                continue
            original, alternative, count, selected, state, threshold = day
            def mark(row):
                return {"asset": row["asset"], "sample_id": row["sample_id"], "own_return": _outcome(row, end)}
            traces.append({"date": clock[:10], "decision_at": clock, "industry": industry,
                           "phase": old_industrial._phase(original), "candidate_count": count,
                           "original": mark(original), "alternative": mark(alternative), "tail_threshold": threshold,
                           "choices": {name: mark(row) for name, row in selected.items()}, "state": state})
        if not {day["date"] for day in traces} <= set(calendar):
            raise ValueError("Action decision is absent from the session grid")
        phases = sorted({day["phase"] for day in traces})
        reports[industry] = {"all": _summarize(traces, rules, calendar, intervals=True),
                             "by_phase": {phase: _summarize([day for day in traces if day["phase"] == phase],
                                                            rules, calendar, intervals=phase == "paid_1_4")
                                          for phase in phases}}
        if industry == XLY:
            comparable = [day for day in traces if day["state"]["old_q90"]["eligible"]]
            reports[industry]["on_frozen_q90_support"] = _summarize(comparable, rules, calendar, intervals=True)
        all_traces.extend(traces)
    return reports, sorted(all_traces, key=lambda row: (row["decision_at"], row["industry"]))

