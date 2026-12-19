"""Nested, causal T7 development fitter for defensive allocation choices."""
from datetime import datetime, timezone
from math import isfinite
from statistics import fmean

import numpy as np


PENALTIES = (0.3, 0.03, 3.0)
MARGINS = (0.0, 0.00025, 0.0005, 0.001)
ALTERNATIVES = ("cash", "rotate")
CUTOFF = datetime(2026, 1, 1, tzinfo=timezone.utc)
MIN_KIND_DATES = 5


def protocol():
    """Describe the complete development choice before opening observations."""
    return {
        "target": "T7",
        "design": "same-donor three-action defense with three nested optimization rounds",
        "scope": "development",
        "cutoff_exclusive": CUTOFF.isoformat(),
        "evidence": "exploratory development; April and May 2025 remain exposed",
        "flow_policy": "no fund-flow feed, proxy or claim; no external cash flows in path evaluation",
        "friction_policy": "gross path objective only; turnover-based friction is a later sensitivity",
        "action_comparison": "one hold plus cash and eligible T3 basket rotations with the same donor "
                             "and transfer; deterministic action identity resolves ties and orders matched comparators "
                             "with no fitted forecast",
        "fit": "date-balanced ridge with fit-only weighted imputation/standardization and missingness "
               "indicators; each candidate uses only labels available strictly before its anchor",
        "market": "estimate absolute hold downside and terminal returns from point-in-time market/breadth inputs",
        "sector": "separate cash and rotate fits learn action-minus-hold path differences per unit "
                  "transferred; add them to absolute hold forecasts and preserve common selloff exposure",
        "outcomes": {
            "downside": "max(0, negative of the lowest five-close cumulative gross return)",
            "terminal": "cumulative gross return on the fifth close",
            "recovery": "terminal return minus the worst return including initial zero",
        },
        "objective": "study-only terminal gross return minus one times downside; "
                     "this fixed objective is not a production utility or trade authorization",
        "inner_policy": "expanding forward windows up to 10 dates; minimum half of outer training "
                        "dates rounded up, with a floor of five; earlier-round settings in each "
                        "inner validation window use only already-mature earlier inner scores",
        "scoring": "each date equal; action prediction error averaged over observed alternatives "
                   "within date; margin candidates compared on common dates with realized hold "
                   "and all candidate selections evaluable",
        "rounds": [
            {"round": 1, "name": "absolute market downside", "ridge_penalties": list(PENALTIES),
             "criterion": "minimum squared downside error on inner forward hold outcomes"},
            {"round": 2, "name": "action downside and recovery estimates", "ridge_penalties": list(PENALTIES),
             "criterion": "minimum summed squared absolute downside and terminal errors; "
                          "recovery is derived consistently from the two heads"},
            {"round": 3, "name": "hold margin", "minimum_utility_improvements": list(MARGINS),
             "criterion": "maximum realized fixed-objective improvement over hold; hold on ties"},
        ],
        "minimum_dates_per_alternative": MIN_KIND_DATES,
        "fallback": "default candidate on an unscorable inner round; withhold predictions for "
                    "action kinds with insufficient fitted labels; keep hold as the default choice",
    }


def _time(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("T7 clocks require explicit time zones")
    return stamp


def _validate(sessions):
    clocks, maturities = [], []
    for row in sessions:
        decision = _time(row["decision_at"])
        entry = _time(row["entry_at"])
        valuation = _time(row["valuation_at"])
        end = _time(row["end_at"])
        if not decision <= entry < valuation <= end < CUTOFF:
            raise ValueError("T7 invalid decision, entry, valuation, maturity or cutoff")
        if clocks and decision <= clocks[-1]:
            raise ValueError("T7 decision timestamps must strictly increase")
        clocks.append(decision)
        maturities.append(end)
        identities = [action["action_id"] for action in row["actions"]]
        if len(identities) != len(set(identities)):
            raise ValueError("T7 decision has duplicate action identities")
        if identities and sum(action["kind"] == "hold" for action in row["actions"]) != 1:
            raise ValueError("T7 actionable decision requires exactly one hold from the same start")
    return clocks, maturities


def _outcome(action):
    path = action.get("gross_path")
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


def _prediction(outcome):
    downside, terminal = outcome
    terminal = max(-1.0, float(terminal))
    return _metrics((min(1.0, max(0.0, float(downside), -terminal)), terminal))


def _hold(row):
    return next((action for action in row["actions"] if action["kind"] == "hold"), None)


def _mature(sessions, clocks, maturities, start):
    return [
        index for index in range(start)
        if maturities[index] < clocks[start]
        and (hold := _hold(sessions[index])) is not None
        and _outcome(hold) is not None
    ]


def _matrix(features, keys):
    return np.array([
        [item[key] if item.get(key) is not None else np.nan for key in keys]
        for item in features
    ], dtype=float)


class _Ridge:
    def __init__(self, features, outcomes, weights):
        self.keys = tuple(sorted({key for example in features for key in example}))
        weights = np.asarray(weights, dtype=float)
        weights /= weights.sum()
        x = _matrix(features, self.keys)
        observed = np.isfinite(x)
        observed_mass = weights @ observed
        observed_mass[observed_mass == 0] = 1.0
        self.mean = (weights @ np.where(observed, x, 0.0)) / observed_mass
        squared = np.where(observed, np.square(x - self.mean), 0.0)
        self.scale = np.sqrt((weights @ squared) / observed_mass)
        self.scale[self.scale < 1e-12] = 1.0
        self.indicators = observed.any(axis=0) & ~observed.all(axis=0)
        design = self._transform(x)
        self.center = weights @ design
        design -= self.center
        y = np.asarray(outcomes, dtype=float)
        self.intercept = weights @ y
        self.gram = design.T @ (weights[:, None] * design)
        self.cross = design.T @ (weights[:, None] * (y - self.intercept))

    def _transform(self, x):
        missing = ~np.isfinite(x)
        normalized = np.where(missing, 0.0, (x - self.mean) / self.scale)
        return np.column_stack((normalized, missing[:, self.indicators]))

    def _coefficients(self, penalty):
        return np.linalg.solve(self.gram + penalty * np.eye(self.gram.shape[0]), self.cross)

    def predict(self, features, penalty):
        if not features:
            return np.empty((0, self.intercept.size))
        design = self._transform(_matrix(features, self.keys)) - self.center
        return self.intercept + design @ self._coefficients(penalty)

    def receipt(self, penalty):
        return {
            "features": list(self.keys),
            "imputation_mean": self.mean.tolist(),
            "feature_scale": self.scale.tolist(),
            "missing_indicator_features": [key for key, keep in zip(self.keys, self.indicators) if keep],
            "design_center": self.center.tolist(),
            "outcomes": ["downside", "terminal"],
            "intercept": self.intercept.tolist(),
            "coefficients": self._coefficients(penalty).tolist(),
            "ridge_penalty": penalty,
        }


def _action_features(row, action):
    features = {"market/" + key: value for key, value in row["market_features"].items()}
    features.update({"action/" + key: value for key, value in action["action_features"].items()})
    features["transfer_weight"] = action["delta_weight"]
    return features


def _estimate(rows, mature):
    market, action_groups = [], {kind: [] for kind in ALTERNATIVES}
    for index in mature:
        row = rows[index]
        hold = _outcome(_hold(row))
        market.append((row["market_features"], hold, 1.0))
        for kind in ALTERNATIVES:
            examples = [
                (_action_features(row, action), (outcome - hold) / action["delta_weight"])
                for action in row["actions"]
                if action["kind"] == kind and action["delta_weight"] > 0
                and (outcome := _outcome(action)) is not None
            ]
            if examples:
                action_groups[kind].append(examples)
    models = {}
    for kind, days in action_groups.items():
        if len(days) >= MIN_KIND_DATES:
            panels = [(features, target, 1.0 / len(day)) for day in days for features, target in day]
            models[kind] = _Ridge(*zip(*panels))
    return _Ridge(*zip(*market)), models, {kind: len(days) for kind, days in action_groups.items()}


def _market_batch(model, rows, indices, penalty):
    forecasts = model.predict([rows[index]["market_features"] for index in indices], penalty)
    return {index: forecasts[offset] for offset, index in enumerate(indices)}


def _action_batch(models, rows, indices, penalty):
    result = {index: {} for index in indices}
    for kind, model in models.items():
        panel = [
            (index, action) for index in indices for action in rows[index]["actions"]
            if action["kind"] == kind and action["delta_weight"] > 0
        ]
        feature_rows = [_action_features(rows[index], action) for index, action in panel]
        forecasts = model.predict(feature_rows, penalty)
        for (index, action), delta in zip(panel, forecasts):
            result[index][action["action_id"]] = delta * action["delta_weight"]
    return result


def _prediction_panel(row, market, deltas):
    predictions = {}
    for action in row["actions"]:
        identity = action["action_id"]
        if action["kind"] == "hold":
            predictions[identity] = _prediction(market)
        elif identity in deltas:
            predictions[identity] = _prediction(market + deltas[identity])
    return predictions


def _best(row, predictions, *, kind=None, reference=None, require_forecast=True):
    eligible = [
        action for action in row["actions"]
        if action["kind"] in ALTERNATIVES
        and (not require_forecast or action["action_id"] in predictions)
        and (kind is None or action["kind"] == kind)
        and (reference is None or (
            action.get("donor") == reference.get("donor")
            and abs(action["delta_weight"] - reference["delta_weight"]) < 1e-12
        ))
    ]
    return min(
        eligible,
        key=lambda action: (
            -predictions.get(action["action_id"], {}).get("utility", float("-inf")), action["action_id"]
        ),
        default=None,
    )


def _choose(row, predictions, margin):
    hold = _hold(row)
    if hold is None:
        return None
    alternative = _best(row, predictions)
    hold_forecast = predictions.get(hold["action_id"])
    if hold_forecast is None or alternative is None:
        return hold
    improvement = predictions[alternative["action_id"]]["utility"] - hold_forecast["utility"]
    return alternative if improvement > margin else hold


def _score_options(options, entries, *, maximize=False):
    if not entries:
        return options[0], [{"candidate": option, "score": None} for option in options]
    values = [fmean(item[position] for item in entries) for position in range(len(options))]
    rank = max if maximize else min
    best = rank(range(len(options)), key=values.__getitem__)
    return options[best], [{"candidate": option, "score": score} for option, score in zip(options, values)]


def _eligible(entries, anchor, maturities):
    return [scores for index, scores in entries if maturities[index] < anchor]


def _selected(sessions, clocks, maturities, outer, first_train_dates, fold_dates):
    minimum = max(5, (first_train_dates + 1) // 2)
    width = min(10, fold_dates)
    entries = [[], [], []]
    windows = []
    start = next(
        (index for index in range(minimum, outer) if len(_mature(sessions, clocks, maturities, index)) >= minimum),
        outer,
    )
    for inner in range(start, outer, width):
        mature = _mature(sessions, clocks, maturities, inner)
        dates = [
            index for index in range(inner, min(inner + width, outer))
            if maturities[index] < clocks[outer] and _hold(sessions[index]) is not None
        ]
        if not dates:
            continue
        market_choice, _ = _score_options(PENALTIES, _eligible(entries[0], clocks[inner], maturities))
        action_choice, _ = _score_options(PENALTIES, _eligible(entries[1], clocks[inner], maturities))
        market, actions, counts = _estimate(sessions, mature)
        market_paths = {p: _market_batch(market, sessions, dates, p) for p in PENALTIES}
        action_paths = {p: _action_batch(actions, sessions, dates, p) for p in PENALTIES}
        for index in dates:
            row = sessions[index]
            hold = _hold(row)
            hold_outcome = _outcome(hold)
            if hold_outcome is None:
                continue
            hold_id = hold["action_id"]
            entries[0].append((index, [
                (_prediction(market_paths[penalty][index])["downside"] - hold_outcome[0]) ** 2
                for penalty in PENALTIES
            ]))
            realized = {
                action["action_id"]: _metrics(outcome) for action in row["actions"]
                if (outcome := _outcome(action)) is not None
            }
            panels = {
                p: _prediction_panel(row, market_paths[market_choice][index], action_paths[p][index])
                for p in PENALTIES
            }
            common = set(realized).intersection(*(set(panel) for panel in panels.values())) - {hold_id}
            if common:
                entries[1].append((index, [
                    fmean(sum((panels[p][identity][key] - realized[identity][key]) ** 2
                              for key in ("downside", "terminal"))
                          for identity in sorted(common))
                    for p in PENALTIES
                ]))
            panel = panels[action_choice]
            if len(panel) <= 1:
                continue
            choices = [_choose(row, panel, margin)["action_id"] for margin in MARGINS]
            if all(identity in realized for identity in choices):
                entries[2].append((index, [
                    realized[identity]["utility"] - realized[hold_id]["utility"] for identity in choices
                ]))
        windows.append({
            "validation_start": sessions[dates[0]]["decision_at"],
            "validation_end": sessions[dates[-1]]["decision_at"],
            "train_dates": len(mature), "trained_alternative_dates": counts,
            "causal_market_penalty": market_choice, "causal_action_penalty": action_choice,
        })
    chosen, rounds = [], []
    for round_number, (options, scores) in enumerate(zip((PENALTIES, PENALTIES, MARGINS), entries), start=1):
        winner, detail = _score_options(options, [item for _, item in scores], maximize=round_number == 3)
        chosen.append(winner)
        rounds.append({"round": round_number, "paired_days": len(scores), "winner": winner, "candidates": detail})
    return chosen, rounds, windows


def _identity(action):
    return action["action_id"] if action is not None else None


def _result(row, fold, market, deltas, margin):
    hold = _hold(row)
    predictions = _prediction_panel(row, market, deltas)
    chosen = _choose(row, predictions, margin)
    reference = chosen if chosen is not None and chosen["kind"] != "hold" else _best(row, predictions)
    cash = rotate = None
    if reference is not None:
        cash = _best(row, predictions, kind="cash", reference=reference, require_forecast=False)
        rotate = _best(row, predictions, kind="rotate", reference=reference, require_forecast=False)
    market_risk = _prediction(market)["downside"]
    predicted_hold = predictions.get(_identity(hold))
    return {
        **row, "fold": fold,
        "status": "scored" if hold is not None else "no_action_inputs",
        "chosen_action_id": _identity(chosen),
        "market_risk": market_risk,
        "predictions": [
            {
                "action_id": identity, "kind": action["kind"],
                "donor": action.get("donor"), "recipient": action.get("recipient"),
                "delta_weight": action["delta_weight"], "predicted": predicted,
                "utility_delta": (
                    predicted["utility"] - predicted_hold["utility"] if predicted and predicted_hold else None
                ),
                "realized": _metrics(_outcome(action)),
            }
            for action in row["actions"]
            for identity in [action["action_id"]]
            for predicted in [predictions.get(identity)]
        ],
        "paired": {
            "hold_action_id": _identity(hold), "cash_action_id": _identity(cash),
            "rotate_action_id": _identity(rotate),
        },
    }


def fit(sessions, *, first_train_dates, fold_dates):
    """Yield the selection receipt and every decision in each outer validation window."""
    if first_train_dates < 5 or fold_dates < 1:
        raise ValueError("T7 requires at least five training dates and a positive outer width")
    clocks, maturities = _validate(sessions)
    start = next(
        (index for index in range(first_train_dates, len(sessions))
         if len(_mature(sessions, clocks, maturities, index)) >= first_train_dates),
        None,
    )
    if start is None:
        raise ValueError("no T7 defensive outer window after the required mature hold history")
    for fold, anchor in enumerate(range(start, len(sessions), fold_dates), start=1):
        indices = range(anchor, min(anchor + fold_dates, len(sessions)))
        mature = _mature(sessions, clocks, maturities, anchor)
        settings, rounds, windows = _selected(sessions, clocks, maturities, anchor, first_train_dates, fold_dates)
        market_penalty, action_penalty, margin = settings
        market, actions, kind_counts = _estimate(sessions, mature)
        market_path = _market_batch(market, sessions, indices, market_penalty)
        relative_paths = _action_batch(actions, sessions, indices, action_penalty)
        rows = [
            _result(sessions[index], fold, market_path[index], relative_paths[index], margin)
            for index in indices
        ]
        yield {
            "fold": fold, "validation_start": rows[0]["decision_at"], "validation_end": rows[-1]["decision_at"],
            "prior_mature_sessions": len(mature), "prior_sessions": anchor, "outer_days": len(rows),
            "latest_mature_training_label": sessions[max(mature, key=maturities.__getitem__)]["end_at"],
            "alternative_training_dates": kind_counts, "inner_windows": windows, "rounds": rounds,
            "scored_round_count": sum(bool(item["paired_days"]) for item in rounds),
            "selected_params": {"market_penalty": market_penalty, "action_penalty": action_penalty, "margin": margin},
            "fitted_models": {
                "market_hold_absolute": market.receipt(market_penalty),
                "alternatives_relative_per_transfer": {
                    kind: model.receipt(action_penalty) for kind, model in actions.items()
                },
            },
        }, rows

