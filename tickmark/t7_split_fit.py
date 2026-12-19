"""Development-only T7 cash/rotation split fitted to mature net paths."""
from math import isfinite
from statistics import fmean

import numpy as np

from .t7_defense_fit import CUTOFF, _Ridge, _prediction, _score_options, _time


FRACTIONS = {
    "rotate_all": 0.0,
    "cash_25": 0.25,
    "fixed_50": 0.5,
    "cash_75": 0.75,
    "cash_all": 1.0,
}
CHOICE_ORDER = ("fixed_50", "cash_25", "cash_75", "rotate_all", "cash_all")
PENALTIES = (0.3, 0.1, 1.0)
FEATURE_MODES = (False, True)
QUANTILES = (0.75, 0.50, 0.90)
MIN_SPLIT_DATES = 10
MIN_CALIBRATION_DATES = 10
INTERACTION = "stress_codown_interaction"
CODOWN = "basket_codown"


def protocol():
    """Return the choices, clocks and scoring recorded before observation access."""
    return {
        "target": "T7",
        "scope": "development",
        "design": "same-donor, recipient and transfer dynamic cash-versus-T3-basket split",
        "cutoff_exclusive": CUTOFF.isoformat(),
        "evidence": "development research; previously exposed periods including April and May 2025 "
                    "retain their exposure status and provide no independent confirmation",
        "flow_policy": "no fund-flow feature or external portfolio flow",
        "alternatives": dict(FRACTIONS),
        "comparison": "dynamic_always vs fixed_50 is the split comparison; dynamic_gated vs hold is a "
                      "separate decision to act. The all-cash and all-rotate ratios are controls.",
        "tie_order": list(CHOICE_ORDER),
        "outcomes": {
            "path": "five cumulative post-execution net close returns on account NAV, normal "
                    "execution costs charged once, with zero as the pre-execution reference",
            "downside": "maximum nonnegative loss from the initial value",
            "terminal": "net return at the fifth close",
            "recovery": "terminal plus downside, preserving the same trough identity",
            "utility": "terminal minus downside, fixed study objective",
        },
        "fit": "date-balanced ridge with fit-only imputation and scaling. Hold heads are absolute; "
               "split heads are net differences from paired hold per unit transferred. Recombine "
               "with the hold heads so common portfolio losses remain present.",
        "co_move": "scale raw basket co-down and raw market-stress/co-down interaction by the share "
                   "of the transferred weight retained in the T3 recipient basket",
        "inner": "forward blocks of up to ten decisions starting after half of the outer minimum "
                 "mature hold dates (at least five); only earlier matured inner scores influence "
                 "the preceding choices and calibration for an inner forecast",
        "min_complete_split_training_days": MIN_SPLIT_DATES,
        "min_inner_effect_days": MIN_SPLIT_DATES,
        "min_optimism_calibration_days": MIN_CALIBRATION_DATES,
        "rounds": [
            {
                "round": 1,
                "name": "net split ridge strength",
                "candidates": list(PENALTIES),
                "criterion": "lowest mean squared net downside and terminal error with co-down "
                             "main effect and no stress interaction; compare on complete paired menus",
            },
            {
                "round": 2,
                "name": "market stress times recipient co-down",
                "candidates": list(FEATURE_MODES),
                "criterion": "positive fixed-objective improvement of the always-split decision "
                             "on matched inner dates, with minimum support and no-interaction on ties",
            },
            {
                "round": 3,
                "name": "act versus hold uncertainty penalty",
                "candidates": list(QUANTILES),
                "criterion": "select by paired inner net utility; subtract the nonnegative upper "
                             "empirical quantile of earlier model optimism per unit transferred "
                             "and act only on strictly positive remaining gain",
            },
        ],
        "calibration_limit": "empirical error penalty, with no formal confidence coverage claim",
        "fallback": "when split modeling is unready, choose the static 50/50 split for "
                    "always-split and hold for gating; gate also holds without error calibration",
        "coverage": "menu selection uses decision-visible metadata and forecasts. Missing later "
                    "returns remain in outer decisions and only limit training and matched scoring.",
    }


def _outcome(action):
    if action is None:
        return None
    path = action.get("net_path")
    if path is None or len(path) != 5 or any(value is None or not isfinite(value) for value in path):
        return None
    return np.array([max(0.0, -min(path)), path[-1]], dtype=float)


def _metrics(outcome):
    if outcome is None:
        return None
    downside, terminal = (float(value) for value in outcome)
    return {
        "downside": downside, "terminal": terminal,
        "recovery": terminal + downside, "utility": terminal - downside,
    }


def _utility(outcome):
    return float(outcome[1] - outcome[0])


def _validate(rows):
    clocks, ends, actions = [], [], []
    for row in rows:
        decision = _time(row["decision_at"])
        entry = _time(row["entry_at"])
        valuation = _time(row["valuation_at"])
        end = _time(row["end_at"])
        if not decision <= entry < valuation <= end < CUTOFF:
            raise ValueError("T7 split clocks must respect decision, entry, valuation, maturity and development cutoff")
        if clocks and decision <= clocks[-1]:
            raise ValueError("T7 split decisions must be strictly chronological")
        clocks.append(decision)
        ends.append(end)
        by_id = {action["action_id"]: action for action in row["actions"]}
        if len(by_id) != len(row["actions"]) or set(by_id) - {"hold", *FRACTIONS}:
            raise ValueError("T7 split action identities must be unique and registered")
        if by_id and "hold" not in by_id:
            raise ValueError("T7 split alternatives require a same-account hold")
        alternatives = [action for identity, action in by_id.items() if identity in FRACTIONS]
        sizes = [action["delta_weight"] for action in alternatives]
        if sizes and (not all(isfinite(size) and size > 0 for size in sizes)
                      or max(sizes) - min(sizes) > 1e-12):
            raise ValueError("T7 split alternatives must use the same positive transfer")
        if len({action.get("donor") for action in alternatives}) > 1:
            raise ValueError("T7 split alternatives must use the same donor")
        destinations = {
            action.get("recipient") for identity, action in by_id.items()
            if identity in FRACTIONS and identity != "cash_all"
        }
        if len(destinations) > 1:
            raise ValueError("T7 split alternatives must use the same T3 recipient basket")
        actions.append(by_id)
    return clocks, ends, actions


def _hold_dates(actions, clocks, ends, anchor):
    return [
        index for index in range(anchor)
        if ends[index] < clocks[anchor] and _outcome(actions[index].get("hold")) is not None
    ]


def _realized_menu(actions):
    if not FRACTIONS.keys() <= actions.keys():
        return {}
    outcomes = {identity: _outcome(actions[identity]) for identity in FRACTIONS}
    return outcomes if all(result is not None for result in outcomes.values()) else {}


def _features(row, action, fraction, interaction):
    features = {"market/" + key: value for key, value in row["market_features"].items()}
    for key, value in action["action_features"].items():
        if key in (INTERACTION, CODOWN, "cash_fraction"):
            continue
        features["action/" + key] = value
    features["cash_fraction"] = fraction
    features["split_fraction_product"] = fraction * (1 - fraction)
    features["transfer_weight"] = action["delta_weight"]
    raw = action["action_features"]
    co_move = raw.get(CODOWN)
    features[CODOWN] = None if co_move is None else (1 - fraction) * co_move
    if interaction:
        stress = raw.get(INTERACTION)
        features[INTERACTION] = None if stress is None else (1 - fraction) * stress
    return features


def _train(rows, actions, mature):
    market, panels = [], []
    for index in mature:
        hold = _outcome(actions[index]["hold"])
        market.append((rows[index]["market_features"], hold, 1.0))
        outcomes = _realized_menu(actions[index])
        if outcomes:
            for identity, outcome in outcomes.items():
                action = actions[index][identity]
                panels.append((index, identity, (outcome - hold) / action["delta_weight"]))
    market_model = _Ridge(*zip(*market))
    split_dates = len(panels) // len(FRACTIONS)
    models = {}
    if split_dates >= MIN_SPLIT_DATES:
        for mode in FEATURE_MODES:
            examples = [
                (_features(rows[index], actions[index][identity], FRACTIONS[identity], mode),
                 outcome, 1.0 / len(FRACTIONS))
                for index, identity, outcome in panels
            ]
            models[mode] = _Ridge(*zip(*examples))
    return market_model, models, split_dates


def _forecast_hold(model, rows, indices):
    panel = model.predict([rows[index]["market_features"] for index in indices], PENALTIES[0])
    return dict(zip(indices, panel))


def _forecast_split(model, rows, actions, indices, market, mode, penalty):
    choices = [
        (index, identity, action)
        for index in indices for identity, action in actions[index].items()
        if identity in FRACTIONS
    ]
    features = [
        _features(rows[index], action, FRACTIONS[identity], mode)
        for index, identity, action in choices
    ]
    predictions = {index: {} for index in indices}
    if model is not None:
        forecasts = model.predict(features, penalty)
        for (index, identity, action), delta in zip(choices, forecasts):
            predictions[index][identity] = _prediction(market[index] + delta * action["delta_weight"])
    return predictions


def _select_split(actions, predictions):
    if not FRACTIONS.keys() <= predictions.keys():
        return "fixed_50" if "fixed_50" in actions else None
    return max(CHOICE_ORDER, key=lambda identity: predictions[identity]["utility"])


def _quantile(residuals, quantile):
    if len(residuals) < MIN_CALIBRATION_DATES:
        return None
    return max(0.0, float(np.quantile(residuals, quantile, method="higher")))


def _best_mode(entries):
    if len(entries) < MIN_SPLIT_DATES:
        return False
    return _score_options(FEATURE_MODES, entries, maximize=True)[0]


def _mature_entries(entries, ends, anchor):
    return [value for index, value in entries if ends[index] < anchor]


def _optimize(rows, actions, clocks, ends, anchor, first_train_dates, fold_dates):
    minimum = max(5, (first_train_dates + 1) // 2)
    width = min(10, fold_dates)
    start = next(
        (index for index in range(minimum, anchor)
         if len(_hold_dates(actions, clocks, ends, index)) >= minimum),
        anchor,
    )
    strength_scores, interaction_scores, margin_scores, residuals, windows = [], [], [], [], []
    for inner in range(start, anchor, width):
        mature = _hold_dates(actions, clocks, ends, inner)
        validation = [
            index for index in range(inner, min(inner + width, anchor))
            if ends[index] < clocks[anchor]
        ]
        if not validation:
            continue
        clean_strength = _mature_entries(strength_scores, ends, clocks[inner])
        causal_penalty = _score_options(PENALTIES, clean_strength)[0]
        causal_mode = _best_mode(_mature_entries(interaction_scores, ends, clocks[inner]))
        clean_residuals = _mature_entries(residuals, ends, clocks[inner])
        margins = [_quantile(clean_residuals, level) for level in QUANTILES]
        market_model, models, support = _train(rows, actions, mature)
        market = _forecast_hold(market_model, rows, validation)
        if models:
            lean = {
                penalty: _forecast_split(models[False], rows, actions, validation, market, False, penalty)
                for penalty in PENALTIES
            }
            augmented = _forecast_split(
                models[True], rows, actions, validation, market, True, causal_penalty
            )
            for index in validation:
                realized_hold = _outcome(actions[index].get("hold"))
                if realized_hold is None:
                    continue
                actual = _realized_menu(actions[index])
                if actual:
                    strength_scores.append((index, [
                        fmean(
                            sum(
                                (lean[penalty][index][identity][key] - result[column]) ** 2
                                for column, key in enumerate(("downside", "terminal"))
                            )
                            for identity, result in actual.items()
                        )
                        for penalty in PENALTIES
                    ]))
                model_paths = (lean[causal_penalty][index], augmented[index])
                if not all(FRACTIONS.keys() <= path.keys() for path in model_paths):
                    continue
                identities = [_select_split(actions[index], prediction) for prediction in model_paths]
                realized = [_outcome(actions[index][identity]) for identity in identities]
                hold_utility = _utility(realized_hold)
                if all(outcome is not None for outcome in realized):
                    interaction_scores.append((index, [_utility(outcome) - hold_utility for outcome in realized]))
                if realized[causal_mode] is None:
                    continue
                identity = identities[causal_mode]
                transfer = actions[index][identity]["delta_weight"]
                forecast = model_paths[causal_mode][identity]["utility"] - _prediction(market[index])["utility"]
                actual_gain = _utility(realized[causal_mode]) - hold_utility
                if margins[0] is not None:
                    margin_scores.append((index, [
                        actual_gain if forecast > transfer * margin else 0.0 for margin in margins
                    ]))
                residuals.append((index, (forecast - actual_gain) / transfer))
        windows.append({
            "validation_start": rows[validation[0]]["decision_at"],
            "validation_end": rows[validation[-1]]["decision_at"],
            "mature_hold_dates": len(mature), "complete_split_training_dates": support,
            "causal_split_penalty": causal_penalty, "causal_interaction": causal_mode,
            "causal_calibration_dates": len(clean_residuals),
        })
    strength = [value for _, value in strength_scores]
    effect = [value for _, value in interaction_scores]
    margin = [value for _, value in margin_scores]
    penalty, strength_details = _score_options(PENALTIES, strength)
    mode = _best_mode(effect)
    _, effect_details = _score_options(FEATURE_MODES, effect, maximize=True)
    quantile, margin_details = _score_options(QUANTILES, margin, maximize=True)
    errors = [value for _, value in residuals]
    rounds = [
        {"round": 1, "winner": penalty, "paired_days": len(strength), "candidates": strength_details},
        {"round": 2, "winner": mode, "paired_days": len(effect), "candidates": effect_details},
        {"round": 3, "winner": quantile, "paired_days": len(margin), "candidates": margin_details},
    ]
    return penalty, mode, quantile, errors, rounds, windows


def _row_result(row, actions, fold, market, lean, chosen_predictions, optimism, count):
    hold = "hold" if "hold" in actions else None
    always = _select_split(actions, chosen_predictions)
    lean_choice = _select_split(actions, lean)
    hold_forecast = _prediction(market)
    forecast = chosen_predictions.get(always)
    gain = forecast["utility"] - hold_forecast["utility"] if forecast is not None else None
    penalty = optimism * actions[always]["delta_weight"] if always is not None and optimism is not None else None
    gated = always if gain is not None and penalty is not None and gain > penalty else hold
    predictions = []
    for identity, action in actions.items():
        estimate = hold_forecast if identity == hold else chosen_predictions.get(identity)
        predictions.append({
            "action_id": identity,
            "cash_fraction": FRACTIONS.get(identity),
            "net_utility_delta": estimate["utility"] - hold_forecast["utility"] if estimate is not None else None,
            "predicted": estimate, "realized": _metrics(_outcome(action)),
        })
    if forecast is not None:
        status = "scored"
    elif always is not None:
        status = "fixed_50_fallback"
    else:
        status = "no_split_inputs"
    return {
        **row,
        "fold": fold, "status": status, "market_risk": hold_forecast["downside"],
        "chosen_action_id": gated,
        "choices": {
            "hold": hold, "fixed_50": "fixed_50" if "fixed_50" in actions else None,
            "dynamic_always": always, "dynamic_gated": gated, "dynamic_no_interaction": lean_choice,
            "rotate_all": "rotate_all" if "rotate_all" in actions else None,
            "cash_all": "cash_all" if "cash_all" in actions else None,
        },
        "predictions": predictions,
        "gate": {
            "calibration_dates": count,
            "optimism_per_transfer": optimism,
            "account_net_utility_penalty": penalty,
            "predicted_net_utility_gain": gain,
        },
    }


def fit(rows, *, first_train_dates, fold_dates):
    """Yield a fitted fold receipt and every outer decision, including missing labels."""
    if first_train_dates < 5 or fold_dates < 1:
        raise ValueError("T7 split needs at least five training dates and a positive fold width")
    clocks, ends, actions = _validate(rows)
    start = next(
        (index for index in range(first_train_dates, len(rows))
         if len(_hold_dates(actions, clocks, ends, index)) >= first_train_dates),
        None,
    )
    if start is None:
        raise ValueError("no T7 split outer window after the minimum mature hold history")
    for fold, anchor in enumerate(range(start, len(rows), fold_dates), start=1):
        indices = range(anchor, min(anchor + fold_dates, len(rows)))
        mature = _hold_dates(actions, clocks, ends, anchor)
        penalty, mode, quantile, residuals, rounds, windows = _optimize(
            rows, actions, clocks, ends, anchor, first_train_dates, fold_dates
        )
        market_model, models, support = _train(rows, actions, mature)
        market = _forecast_hold(market_model, rows, indices)
        lean = _forecast_split(models.get(False), rows, actions, indices, market, False, penalty)
        selected = (
            _forecast_split(models.get(True), rows, actions, indices, market, True, penalty)
            if mode else lean
        )
        optimism = _quantile(residuals, quantile)
        results = [
            _row_result(rows[index], actions[index], fold, market[index],
                        lean[index], selected[index], optimism, len(residuals))
            for index in indices
        ]
        yield {
            "fold": fold, "validation_start": results[0]["decision_at"],
            "validation_end": results[-1]["decision_at"], "outer_days": len(results),
            "prior_sessions": anchor, "prior_mature_sessions": len(mature),
            "latest_mature_training_label": rows[max(mature, key=ends.__getitem__)]["end_at"],
            "complete_split_training_dates": support,
            "inner_windows": windows, "rounds": rounds,
            "scored_round_count": sum(bool(item["paired_days"]) for item in rounds),
            "selected_params": {"ridge_penalty": penalty, "stress_codown_interaction": mode,
                                "optimism_quantile": quantile},
            "calibration": {"dates": len(residuals), "optimism_per_transfer": optimism},
            "fitted_models": {
                "hold_absolute": market_model.receipt(PENALTIES[0]),
                "split_relative_per_transfer": {
                    "with_interaction" if key else "without_interaction": model.receipt(penalty)
                    for key, model in models.items()
                },
            },
        }, results

