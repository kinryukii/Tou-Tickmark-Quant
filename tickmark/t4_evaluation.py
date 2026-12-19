"""Score paired T4 decisions on saved, side-specific walk-forward predictions."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import date
from itertools import groupby
from statistics import fmean

from .labels import number
from .methods import HARD_CUTOFF


def score(side, rows, predictions):
    """Rows are a validation roster; predictions are finite OOF values from fitted folds."""
    if side not in ("buy", "sell"):
        raise ValueError("Expected a single T4 order side")
    counts = Counter(dict.fromkeys((
        "orders", "predictions", "paired", "missing_current_features", "missing_future_label",
        "missing_prediction", "missing_prediction_with_features", "paired_immediate",
        "paired_wait", "paired_tie_immediate",
    ), 0))
    decision_sessions = set()
    matched = set()
    streaming = not isinstance(predictions, Mapping)
    if streaming:
        groups = groupby(predictions, key=lambda rec: rec[0])
        upcoming = next(groups, None)
        batch_day = None
        predictions = {}
    daily = defaultdict(dict)
    active_cells = {}
    active_session = None

    def add(metric, day, value):
        if value is None:
            return
        cell = active_cells.get(metric)
        if cell is None:
            cell = daily[metric].setdefault(day, [0.0, 0])
            active_cells[metric] = cell
        cell[0] += number(value)
        cell[1] += 1

    def summary(metric):
        cells = daily[metric].values()
        return {"mean": fmean(total / n for total, n in cells) if cells else None,
                "orders": sum(n for _, n in cells), "sessions": len(cells)}

    diagnostics = ("fill_fraction", "deviation_bps", "unfilled_opportunity_bps",
                   "unfilled_order_fraction", "partially_filled_order_fraction")
    policies = ("model", "always_immediate", "fixed_time")
    for row in rows:
        session = row["session"]
        if session != active_session:
            day = date.fromisoformat(session)
            if day.isoformat() >= HARD_CUTOFF:
                raise ValueError("Invalid T4 development session")
            active_session = session
            active_cells.clear()
        if streaming and session != batch_day:
            if batch_day and (session < batch_day or len(matched) != len(predictions)):
                raise ValueError("T4 validation sessions unordered or forecast missing from roster")
            batch_day = session
            matched.clear()
            predictions.clear()
            if upcoming and upcoming[0] < session:
                raise ValueError("Forecast outside T4 validation sessions")
            if upcoming and upcoming[0] == session:
                for _, key, value in upcoming[1]:
                    if key in predictions:
                        raise ValueError("Duplicate forecast in T4 session")
                    predictions[key] = value
                upcoming = next(groups, None)
        if row["side"] != side:
            raise ValueError("Incompatible T4 side or development session")
        decision_sessions.add(day)
        counts["orders"] += 1
        key = row["sample_id"]
        missing_features = row["features"] is None or bool(row.get("missing_reason"))
        y = row["y"]
        counts["missing_current_features"] += int(missing_features)
        counts["missing_future_label"] += int(y is None)
        if key not in predictions:
            counts["missing_prediction"] += 1
            counts["missing_prediction_with_features"] += int(not missing_features)
            continue
        if key in matched or missing_features:
            raise ValueError("Duplicate OOF prediction match or forecast with missing features")
        matched.add(key)
        prediction = number(predictions[key])
        counts["predictions"] += 1
        if y is None:
            continue
        advantage = number(y)
        now = prediction >= 0
        counts["paired"] += 1
        counts["paired_immediate" if now else "paired_wait"] += 1
        counts["paired_tie_immediate"] += int(prediction == 0)
        add("mae_bps", day, abs(prediction - advantage))
        add("vs_always_immediate_bps", day, 0.0 if now else -advantage)
        add("vs_fixed_time_bps", day, advantage if now else 0.0)
        add("wait_move_bps", day, row["wait_move_bps"])
        for policy, branch in zip(policies, ("now" if now else "wait", "now", "wait")):
            fraction = number(row[branch + "_fill_fraction"])
            if not 0 <= fraction <= 1:
                raise ValueError("T4 fill fraction outside [0, 1]")
            values = (fraction, row[branch + "_deviation_bps"],
                      row[branch + "_unfilled_opportunity_bps"], fraction == 0, 0 < fraction < 1)
            for field, value in zip(diagnostics, values):
                add((policy, field), day, value)
    if len(matched) != len(predictions) or (streaming and upcoming is not None):
        raise ValueError("OOF prediction outside the supplied validation roster")

    return {
        "side": side, "session_weighting": "equal_session_means",
        "fixed_time": "scheduled_decision_plus_10_minutes", "zero_prediction_action": "immediate",
        "counts": dict(counts), "validation_sessions": len(decision_sessions),
        "mae_bps": summary("mae_bps"),
        "paired_net_savings_bps": {policy: summary("vs_" + policy + "_bps") for policy in policies[1:]},
        "wait_move_bps": summary("wait_move_bps"),
        "execution": {policy: {field: summary((policy, field)) for field in diagnostics}
                      for policy in policies},
    }
