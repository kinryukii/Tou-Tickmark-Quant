"""Date-weighted intercept calibration for the as-of T6 rolling history."""
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from math import fsum, isfinite, lcm

from . import data, labels


MIN_ERROR_DATES = 30
MIN_SELECTION_DATES = 20
FOLD_DATES = 20


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    lookback_dates: int | None = None
    shrinkage: float = 1.
    max_offset: float | None = None


POLICIES = (
    Policy("R1"),
    Policy("R2", lookback_dates=45),
    Policy("R3", lookback_dates=30),
    Policy("R4", shrinkage=.5),
    Policy("R5", max_offset=.01),
)


@dataclass(frozen=True, slots=True)
class _Error:
    decision: datetime
    day: date
    maturity: datetime
    baseline: float
    actual: float


def plan():
    """Declare the five policies and selection procedure before loading observations."""
    return {
        "target": "T6",
        "model": "additive_day_equal_residual_quantile",
        "quantiles": [.1, .9],
        "error": "realization minus the A prediction made at the decision",
        "weighting": "one total weight per decision date split equally between its mature errors",
        "weighted_quantile": "smallest residual whose cumulative weight reaches alpha",
        "label_cutoff": "strictly before the fold anchor and development cutoff",
        "fold_dates": FOLD_DATES,
        "min_error_dates": MIN_ERROR_DATES,
        "warmup": "retain A; retain missing when A is missing",
        "rounds": [{"policy": p.name, "lookback_dates": p.lookback_dates, "shrinkage": p.shrinkage,
                    "max_absolute_offset": p.max_offset} for p in POLICIES],
        "selection": {
            "loss": "date-equal paired pinball on earlier forward predictions",
            "min_common_active_dates": MIN_SELECTION_DATES,
            "fallback_policy": POLICIES[0].name,
            "tie_break": "registration order",
        },
        "clip": {"downside": [-1., 0.], "upside": [0., None]},
    }


def _check_alpha(alpha):
    if alpha not in (.1, .9):
        raise ValueError("T6 calibration supports q10 and q90")


def _anchor(value):
    result = labels.timestamp(value)
    day = date.fromisoformat(data.HARD_STOP)
    if result.date() > day or (result.date() == day and result.time() != datetime.min.time()):
        raise ValueError("T6 calibration anchor exceeds the development cutoff")
    return result


def _known(history, cutoff, alpha):
    """Only inspect errors with an origin and a directional maturity before the anchor."""
    known = []
    decision_by_day = {}
    for decision_at, label_available_at, baseline, actual in history:
        decision = labels.timestamp(decision_at)
        if decision >= cutoff or baseline is None or actual is None or label_available_at is None:
            continue
        maturity = labels.timestamp(label_available_at)
        if maturity >= cutoff:
            continue
        if maturity <= decision:
            raise ValueError("T6 calibration requires a label maturing after its decision")
        before = decision_by_day.setdefault(decision.date(), decision)
        if before != decision:
            raise ValueError("A T6 decision date must have one common decision time")
        q, y = float(baseline), float(actual)
        valid = all(isfinite(x) and (-1. <= x <= 0. if alpha == .1 else x >= 0.) for x in (q, y))
        if not valid:
            raise ValueError("T6 calibration expects finite predictions and labels within signed bounds")
        known.append(_Error(decision, decision.date(), maturity, q, y))
    return known


def _quantile(errors, counts, alpha):
    # Integer weights are proportional to 1/n, so exact CDF boundaries stay exact
    # even when different trading dates have different numbers of eligible stocks.
    units = lcm(*set(counts.values()))
    weights = {day: units // count for day, count in counts.items()}
    target = (1 if alpha == .1 else 9) * len(counts) * units
    cumulative = 0
    for residual, day in sorted((r.actual - r.baseline, r.day) for r in errors):
        cumulative += weights[day]
        if 10 * cumulative >= target:
            return residual
    raise RuntimeError("T6 calibration could not locate its residual quantile")


def _fits(known, alpha, policies):
    history_dates = sorted({r.day for r in known})
    windows = {}
    fitted = {}
    for policy in policies:
        window = policy.lookback_dates
        if window not in windows:
            dates = history_dates[-window:] if window is not None else history_dates
            date_set = set(dates)
            rows = known if window is None else [r for r in known if r.day in date_set]
            counts = Counter(r.day for r in rows)
            active = len(dates) >= MIN_ERROR_DATES
            raw = _quantile(rows, counts, alpha) if active else None
            latest = max((r.maturity for r in rows), default=None)
            windows[window] = {
                "active": active, "rows": len(rows), "dates": len(dates), "mature_dates": len(history_dates),
                "first_date": dates[0].isoformat() if dates else None,
                "last_date": dates[-1].isoformat() if dates else None,
                "latest_label_maturity": latest.isoformat() if latest else None,
                "raw_offset": raw,
            }
        detail = windows[window]
        offset = detail["raw_offset"] * policy.shrinkage if detail["active"] else 0.
        if policy.max_offset is not None:
            offset = max(-policy.max_offset, min(policy.max_offset, offset))
        fitted[policy.name] = {**detail, "policy": policy.name, "offset": offset}
    return fitted


def fit(history, anchor, alpha, policy="R1"):
    """Fit one predeclared policy to (decision, maturity, original A, actual) tuples."""
    _check_alpha(alpha)
    policies = tuple(p for p in POLICIES if p.name == policy)
    if not policies:
        raise ValueError("Unknown T6 calibration policy: " + str(policy))
    cutoff = _anchor(anchor)
    return _fits(_known(history, cutoff, alpha), alpha, policies)[policy]


def predict(baseline, offset, alpha):
    _check_alpha(alpha)
    if baseline is None:
        return None
    value = baseline + offset
    return max(-1., min(0., value)) if alpha == .1 else max(0., value)


def _pinball(actual, prediction, alpha):
    error = actual - prediction
    return max(alpha * error, (alpha - 1.) * error)


def select(history, anchor, alpha, *, anchors=None):
    """Choose a policy using forward predictions, scored on labels mature before this anchor.

    When supplied, anchors are decision times from the registered fold calendar,
    including dates with no qualified rows. The outer anchor is the score cutoff.
    """
    _check_alpha(alpha)
    cutoff = _anchor(anchor)
    known = _known(history, cutoff, alpha)
    if anchors is None:
        decisions = sorted({r.decision for r in known})
        inner = decisions[MIN_ERROR_DATES::FOLD_DATES]
    else:
        inner = sorted({_anchor(value) for value in anchors} - {cutoff})
        inner = [start for start in inner if start < cutoff]

    fold_losses = {p.name: [] for p in POLICIES}
    baseline_losses = []
    scored_rows = 0
    scored_folds = 0
    by_decision = sorted(known, key=lambda r: r.decision)
    next_row = 0
    for start, stop in zip(inner, (*inner[1:], cutoff)):
        fitted = _fits([r for r in known if r.maturity < start], alpha, POLICIES)
        if not all(details["active"] for details in fitted.values()):
            continue
        while next_row < len(by_decision) and by_decision[next_row].decision < start:
            next_row += 1
        stop_row = next_row
        while stop_row < len(by_decision) and by_decision[stop_row].decision < stop:
            stop_row += 1
        fold_rows = by_decision[next_row:stop_row]
        if not fold_rows:
            continue
        next_row = stop_row
        scored_folds += 1
        scored_rows += len(fold_rows)

        date_counts = Counter(r.day for r in fold_rows)
        baseline_total = fsum(_pinball(r.actual, r.baseline, alpha) / date_counts[r.day] for r in fold_rows)
        baseline_losses.append((baseline_total, len(date_counts)))
        for name, details in fitted.items():
            offset = details["offset"]
            loss = fsum(_pinball(r.actual, predict(r.baseline, offset, alpha), alpha) / date_counts[r.day]
                        for r in fold_rows)
            fold_losses[name].append(loss)

    scored_dates = sum(count for _, count in baseline_losses)
    baseline_mean = fsum(total for total, _ in baseline_losses) / scored_dates if scored_dates else None
    rounds = {}
    for name, daily in fold_losses.items():
        mean = fsum(daily) / scored_dates if scored_dates else None
        rounds[name] = {"mean_pinball": mean, "gain_vs_a": baseline_mean - mean if scored_dates else None}

    can_select = scored_dates >= MIN_SELECTION_DATES
    winner = min(rounds, key=lambda name: rounds[name]["mean_pinball"]) if can_select else POLICIES[0].name
    return {
        "policy": winner, "rounds": rounds, "scored_rounds": len(rounds) if scored_dates else 0,
        "scored_dates": scored_dates, "scored_rows": scored_rows, "scored_folds": scored_folds,
        "selection_active": can_select, "baseline_mean_pinball": baseline_mean,
    }

