"""Frozen daily walk-forward heads for T7 destination-only selection."""
from math import isfinite

import numpy as np

from .t7_defense_fit import CUTOFF, _Ridge, _time


PENALTY = 0.3
INTERACTION = "stress_codown_interaction"
MARKET_FEATURES = (
    "t1_prediction", "spy_ret_20", "spy_drawdown_20", "spy_downside_vol_20",
    "stock_breadth_1", "stock_breadth_20", "sector_breadth_1", "sector_breadth_20",
)
ACTION_FEATURES = (
    "recipient_relative_return",
    "recipient_ret_20",
    "recipient_downside_vol_20",
    "recipient_downside_beta_60",
    "basket_codown",
    INTERACTION,
)
HEADS = ("downside_delta", "terminal_delta")


def protocol():
    """Describe a fixed study before any observations are opened."""
    return {
        "target": "T7",
        "scope": "development",
        "design": "same-transfer recipient sector selection relative to equal available sector allocation",
        "cutoff_exclusive": CUTOFF.isoformat(),
        "market_features": list(MARKET_FEATURES),
        "action_features": list(ACTION_FEATURES),
        "ablation": {"removed": [INTERACTION],
                     "otherwise": "same candidate-date inputs, training pairs, penalty and decision rule"},
        "labels": {
            "downside_delta": "signed min(0, five normal-net cumulative closes) for candidate minus "
                              "the same signed minimum for equal sectors",
            "terminal_delta": "fifth normal-net cumulative close for candidate minus equal sectors",
            "score": "sum of the two expected relative outcomes, with equal weight",
        },
        "costs": "each input net path bears its own frozen normal transaction cost; no added cost at fit",
        "estimator": "one pooled two-head ridge per variant with a fixed regularization strength, "
                     "training-only imputation, standardization and missing indicators; one total unit of "
                     "weight per mature decision date split equally among its available candidate labels",
        "ridge_penalty": PENALTY,
        "folds": "expanding full decision dates; include only label-available times strictly before "
                 "the validation anchor; same-date candidates never span folds",
        "training_eligibility": "an equal-sectors net path and at least one paired candidate path are required",
        "candidate_eligibility": "from contemporaneous candidate availability; missing subsequent returns "
                                 "never remove an outer-fold choice or forecast",
        "ties": "prefer the preregistered T2-top candidate on exact score ties, then ascending action ID",
        "fallback": "when unavailable, use known T2 top, then known equal sectors, then emit no choice",
        "publication": "freeze outer-fold forecasts and choices before their outcomes are evaluated",
        "evidence": "exploratory development including previously exposed windows; no formal-test read",
    }


def _clocks(rows):
    decisions, maturities, calendar_days = [], [], set()
    for row in rows:
        decision = _time(row["decision_at"])
        entry = _time(row["entry_at"])
        valuation = _time(row["valuation_at"])
        end = _time(row["end_at"])
        known = _time(row.get("label_available_at", row["end_at"]))
        if not decision <= entry < valuation <= end <= known < CUTOFF:
            raise ValueError("T7 destination decision, valuation and maturity clocks are inconsistent")
        if decisions and decision <= decisions[-1]:
            raise ValueError("T7 destination rows must be strictly chronological")
        date = decision.date()
        if date in calendar_days:
            raise ValueError("All T7 candidate actions for a date must be in one row")
        decisions.append(decision)
        maturities.append(known)
        calendar_days.add(date)
        picks, actions = row["choices"], row["actions"]
        t2_top, equal = picks["t2_top"], picks["equal_sectors"]
        if equal not in (None, "equal_sectors") or (equal is not None and equal not in actions):
            raise ValueError("T7 destination missing its registered equal-sector action")
        if t2_top is not None and (t2_top not in actions or t2_top == equal or t2_top == "equal_sectors"):
            raise ValueError("T7 T2-top action must identify one registered recipient sector")
    return decisions, maturities


def _path_metrics(action):
    path = action.get("net_path")
    if path is None or len(path) != 5 or any(value is None or not isfinite(value) for value in path):
        return None
    return np.array([min(0.0, *path), path[-1]], dtype=float)


def _features(row, action):
    known_market = row["market_features"]
    known_destination = action["action_features"]
    return {
        **{"market/" + key: known_market.get(key) for key in MARKET_FEATURES},
        **{key: known_destination.get(key) for key in ACTION_FEATURES},
    }


def _candidates(row):
    return {
        identity: action for identity, action in row["actions"].items()
        if identity != "equal_sectors"
    }


def _training_session(row):
    equal = row["choices"]["equal_sectors"]
    if equal is None:
        return []
    baseline = _path_metrics(row["actions"][equal])
    if baseline is None:
        return []
    pairs = [
        (_features(row, action), outcome - baseline) for action in _candidates(row).values()
        if (outcome := _path_metrics(action)) is not None
    ]
    return [(features, response, 1.0 / len(pairs)) for features, response in pairs]


def _prior(rows, decisions, maturities, anchor, cache):
    mature_dates = []
    for index in range(anchor):
        if maturities[index] >= decisions[anchor]:
            continue
        if index not in cache:
            cache[index] = _training_session(rows[index])
        if cache[index]:
            mature_dates.append(index)
    return mature_dates


def _ablate(features):
    return {key: value for key, value in features.items() if key != INTERACTION}


def _models(examples):
    features, outcomes, weights = zip(*examples)
    return {
        "model": _Ridge(features, outcomes, weights),
        "ablated": _Ridge([_ablate(item) for item in features], outcomes, weights),
    }


def _head_values(prediction):
    downside, terminal = (float(value) for value in prediction)
    if not all(map(isfinite, (downside, terminal))):
        raise ValueError("The T7 destination model produced a nonfinite forecast")
    return dict(downside_delta=downside, terminal_delta=terminal, score=downside + terminal)


def _fallback(t2_top, equal):
    if t2_top is not None:
        return t2_top, "t2_fallback"
    if equal is not None:
        return equal, "equal_fallback"
    return None, "no_eligible_choice"


def _forecast(rows, indices, models, fold):
    choices = [
        (index, identity, _features(rows[index], action))
        for index in indices for identity, action in sorted(_candidates(rows[index]).items())
    ]
    by_date = {index: {} for index in indices}
    for index, identity, _ in choices:
        by_date[index][identity] = {"model": None, "ablated": None}
    design = [features for _, _, features in choices]
    if models:
        for name, model in models.items():
            inputs = [_ablate(features) for features in design] if name == "ablated" else design
            for (index, identity, _), values in zip(choices, model.predict(inputs, PENALTY), strict=True):
                by_date[index][identity][name] = _head_values(values)
    status = "fitted" if models else "insufficient_mature_training"
    outputs = []
    for index in indices:
        row = rows[index]
        t2_top, equal = (row["choices"][key] for key in ("t2_top", "equal_sectors"))
        forecasts = by_date[index]
        selections = {"t2_top": t2_top, "equal_sectors": equal}
        reasons = {}
        for mode in ("model", "ablated"):
            if models and forecasts and equal is not None:
                selections[mode] = min(
                    forecasts,
                    key=lambda key: (-forecasts[key][mode]["score"], key != t2_top, key),
                )
                reasons[mode] = "model_choice"
            else:
                selections[mode], reasons[mode] = _fallback(t2_top, equal)
        outputs.append({
            "decision_at": row["decision_at"], "fold": fold, "choices": selections,
            "forecasts": forecasts, "fit_status": status, "selection_status": reasons,
        })
    return outputs


def _receipt(fold, predictions, prior, examples, clocks, models):
    return {
        "fold": fold,
        "validation_start": predictions[0]["decision_at"], "validation_end": predictions[-1]["decision_at"],
        "outer_days": len(predictions), "mature_training_days": len(prior),
        "paired_training_actions": len(examples),
        "latest_mature_training_label": max((clocks[index] for index in prior), default=None),
        "fit_status": predictions[0]["fit_status"],
        "ridge_penalty": PENALTY,
        "fitted_models": {name: model.receipt(PENALTY) | {"outcomes": list(HEADS)} for name, model in models.items()},
    }


def fit(rows, *, first_train_dates, fold_dates):
    """Yield fitted outer folds after the required mature paired history."""
    if first_train_dates < 1 or fold_dates < 1:
        raise ValueError("T7 destination fold widths must be positive")
    if not rows:
        raise ValueError("No development decision rows for T7 destination")
    decisions, maturities = _clocks(rows)
    clock_text = [value.isoformat() for value in maturities]
    cache = {}
    start = next(
        (index for index in range(first_train_dates, len(rows))
         if len(_prior(rows, decisions, maturities, index, cache)) >= first_train_dates),
        len(rows),
    )
    for fold, anchor in enumerate(range(start, len(rows), fold_dates), start=1):
        indices = range(anchor, min(anchor + fold_dates, len(rows)))
        prior = _prior(rows, decisions, maturities, anchor, cache)
        examples = [example for index in prior for example in cache[index]]
        models = _models(examples)
        predictions = _forecast(rows, indices, models, fold)
        yield _receipt(fold, predictions, prior, examples, clock_text, models), predictions

