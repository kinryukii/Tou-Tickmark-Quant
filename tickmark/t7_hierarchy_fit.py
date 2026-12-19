"""Causal five-round parameter selection for the T7 allocation research."""
from datetime import datetime
from itertools import product
from math import isfinite
from statistics import fmean


BASELINE = {
    "market_mode": "signal",
    "market_threshold": 0.01,
    "fixed_equity": 1.0,
    "sector_mode": "softmax",
    "sector_scale": 0.01,
    "stock_mode": "power",
    "stock_exponent": 1.0,
}
CONTROLS = {
    "baseline": {},
    "fixed_t1": {"market_mode": "fixed"},
    "equal_sectors": {"sector_mode": "equal"},
    "all_scored_equal": {"stock_mode": "all_equal"},
    "positive_equal": {"stock_mode": "positive_equal"},
    "legacy_fixed_equal": {
        "market_mode": "fixed", "sector_mode": "equal", "stock_mode": "positive_equal",
    },
}
MARKET_THRESHOLDS = (0.0025, 0.005, 0.015, 0.02)
SECTOR_SCALES = (0.0025, 0.005, 0.015, 0.02, 0.04)
STOCK_EXPONENTS = (0.5, 0.75, 1.5, 2.0)
STOCK_RULES = ("positive_equal", "positive_rank")
JOINT_FACTORS = (0.8, 1.25)
ROUND_NAMES = (
    "T1 full equity threshold",
    "T2 sector softmax scale",
    "T3 positive score exponent",
    "T3 positive eligibility weighting rule",
    "joint T1 and T2 neighborhood",
)
SIGNAL_FIELDS = ("decision_at", "market", "sectors", "universe", "scores")


def protocol():
    """Describe the entire parameter search before reading observations."""
    return {
        "baseline": dict(BASELINE),
        "controls": {name: BASELINE | changes for name, changes in CONTROLS.items()},
        "control_notes": {
            "legacy_fixed_equal": "fixed-total/equal-sector/positive-equal proxy on the new input "
                                  "and missing-data rules; original legacy release remains distinct",
            "all_scored_equal_vs_positive_equal": "same market and sector rules; compare T3 selection",
            "positive_equal_vs_baseline": "same positive T3 names; compare weights",
        },
        "rounds": [
            {
                "name": ROUND_NAMES[0], "market_thresholds": list(MARKET_THRESHOLDS),
            },
            {
                "name": ROUND_NAMES[1], "sector_scales": list(SECTOR_SCALES),
            },
            {
                "name": ROUND_NAMES[2], "stock_exponents": list(STOCK_EXPONENTS),
            },
            {
                "name": ROUND_NAMES[3], "stock_modes": list(STOCK_RULES),
            },
            {
                "name": ROUND_NAMES[4], "market_and_sector_scale_factors": list(JOINT_FACTORS),
                "combine_both_axes": True, "decimal_rounding_places": 8,
            },
        ],
        "outer": "expanding date windows starting with the configured number of mature joint-signal "
                 "decisions; label maturity must precede the next validation start",
        "inner": "all preceding mature joint-signal decisions in ordered windows of the configured fold width; "
                 "candidate rules make causal allocations without a model fit within an inner window",
        "selection": "maximize equal-day mean of paired gross return delta vs incumbent on dates "
                     "scorable for every candidate in that round; incumbent first on ties, "
                     "retain incumbent when there are no paired dates",
        "return": "five-session total asset returns and corresponding cash return, weighted at the "
                  "decision; missing return on any positive weight or an unavailable joint signal makes "
                  "the daily path return unavailable",
        "position_state": "each fixed candidate starts in cash and advances over every prior decision; "
                          "outer paths start in cash and persist targets across missing days and folds",
        "evidence": "paired expanding-window development evaluation of a pre-registered search procedure",
    }


def _time(value):
    value = datetime.fromisoformat(value)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("T7 decision and valuation timestamps require time zones")
    return value


def _clocks(sessions):
    clocks = []
    maturities = []
    for row in sessions:
        decision = _time(row["decision_at"])
        entry = _time(row["entry_at"])
        end = _time(row["end_at"])
        maturity = _time(row.get("label_available_at", row["end_at"]))
        valuation = _time(row.get("valuation_at", row["end_at"]))
        if not decision <= entry < valuation <= end <= maturity:
            raise ValueError("T7 clocks must satisfy decision <= entry < valuation <= end <= label availability")
        if clocks and decision <= clocks[-1]:
            raise ValueError("T7 sessions must be strictly ordered by decision time")
        clocks.append(decision)
        maturities.append(maturity)
    return clocks, maturities


def _candidates(round_number, incumbent):
    if round_number == 1:
        variants = ({"market_threshold": value} for value in MARKET_THRESHOLDS)
    elif round_number == 2:
        variants = ({"sector_scale": value} for value in SECTOR_SCALES)
    elif round_number == 3:
        variants = ({"stock_exponent": value} for value in STOCK_EXPONENTS)
    elif round_number == 4:
        variants = ({"stock_mode": value} for value in STOCK_RULES)
    else:
        variants = (
            {
                "market_threshold": round(incumbent["market_threshold"] * market_factor, 8),
                "sector_scale": round(incumbent["sector_scale"] * sector_factor, 8),
            }
            for market_factor, sector_factor in product(JOINT_FACTORS, repeat=2)
        )
    configurations = [incumbent]
    for changes in variants:
        candidate = incumbent | changes
        if candidate not in configurations:
            configurations.append(candidate)
    return configurations


def _gross_return(session, target):
    terms = []
    missing = []
    for asset, weight in target["asset_weights"].items():
        if weight <= 0:
            continue
        result = session["returns"].get(asset)
        if result is None or not isfinite(result):
            missing.append(asset)
        else:
            terms.append(weight * result)
    if target["cash_weight"] > 0:
        cash_return = session.get("cash_return", 0.0)
        if cash_return is None or not isfinite(cash_return):
            missing.append("__cash__")
        else:
            terms.append(target["cash_weight"] * cash_return)
    return (None if missing else sum(terms)), sorted(missing)


def _path_score(params, sessions, inputs, allocate, histories, mature, stop):
    key = tuple(params.items())
    processed, previous, pending, scores = histories.get(key, (0, None, {}, {}))
    for index in range(processed, stop):
        previous = allocate(inputs[index], params, previous)
        if sessions[index].get("joint_signal", True):
            pending[index] = previous
    for index in mature:
        if index in pending:
            scores[index] = _gross_return(sessions[index], pending.pop(index))[0]
    histories[key] = (stop, previous, pending, scores)
    return scores


def _select(sessions, inputs, allocate, histories, mature, start, width):
    incumbent = dict(BASELINE)
    summary = []
    for number, name in enumerate(ROUND_NAMES, start=1):
        params = _candidates(number, incumbent)
        scores = [
            _path_score(candidate, sessions, inputs, allocate, histories, mature, start)
            for candidate in params
        ]
        paired = [index for index in mature if all(score[index] is not None for score in scores)]
        averages = [fmean(score[index] for index in paired) if paired else None for score in scores]
        deltas = [
            fmean(score[index] - scores[0][index] for index in paired) if paired else None
            for score in scores
        ]
        winner = max(range(len(params)), key=deltas.__getitem__) if paired else 0
        incumbent = params[winner]
        windows = []
        paired_index = set(paired)
        for beginning in range(0, len(mature), width):
            dates = mature[beginning:beginning + width]
            joined = [index for index in dates if index in paired_index]
            windows.append({
                "start": sessions[dates[0]]["decision_at"],
                "end": sessions[dates[-1]]["decision_at"],
                "mature_days": len(dates),
                "paired_days": len(joined),
                "winning_delta": (
                    fmean(scores[winner][index] - scores[0][index] for index in joined)
                    if joined else None
                ),
            })
        summary.append({
            "round": number,
            "name": name,
            "winner": winner,
            "winning_params": incumbent,
            "paired_days": len(paired),
            "inner_windows": windows,
            "candidates": [
                {"params": candidate, "mean_gross_return": average, "delta_vs_incumbent": delta}
                for candidate, average, delta in zip(params, averages, deltas)
            ],
        })
    return incumbent, summary


def fit(sessions, *, allocate, first_train_dates, fold_dates):
    """Yield one summary and all out-of-fold target rows for each outer block."""
    if first_train_dates < 1 or fold_dates < 1:
        raise ValueError("T7 fit and validation window sizes must be positive")
    clocks, maturities = _clocks(sessions)
    if len(sessions) <= first_train_dates:
        raise ValueError("no T7 validation sessions after the minimum training window")
    inputs = [{name: session[name] for name in SIGNAL_FIELDS} for session in sessions]
    # Seed the first fold using joint-signal dates with already mature labels.
    qualified = [row.get("joint_signal", True) for row in sessions]
    start = next(
        (index for index in range(first_train_dates, len(sessions))
         if sum(qualified[prior] and maturities[prior] < clocks[index]
                for prior in range(index)) >= first_train_dates),
        None,
    )
    if start is None:
        raise ValueError("no T7 validation session has the minimum matured training history")
    histories = {}
    previous_targets = {}
    controls = {name: BASELINE | changes for name, changes in CONTROLS.items()}
    for fold, beginning in enumerate(range(start, len(sessions), fold_dates), start=1):
        stop = min(beginning + fold_dates, len(sessions))
        mature = [
            index for index in range(beginning)
            if qualified[index] and maturities[index] < clocks[beginning]
        ]
        selected, rounds = _select(sessions, inputs, allocate, histories, mature, beginning, fold_dates)
        rows = []
        for index in range(beginning, stop):
            session = sessions[index]
            weights = {
                name: allocate(inputs[index], params, previous_targets.get(name))
                for name, params in {"optimized": selected, **controls}.items()
            }
            returns = {
                name: _gross_return(session, target) if qualified[index] else (None, [])
                for name, target in weights.items()
            }
            rows.append({
                "fold": fold,
                "decision_at": session["decision_at"],
                "entry_at": session["entry_at"],
                "end_at": session["end_at"],
                "valuation_at": session.get("valuation_at", session["end_at"]),
                "allocation_status": "joint_signal" if qualified[index] else "joint_signal_unavailable",
                "label_available_at": session.get("label_available_at", session["end_at"]),
                "targets": weights,
                "gross_returns": {name: result for name, (result, _) in returns.items()},
                "missing_return_assets": {name: gaps for name, (_, gaps) in returns.items()},
            })
            previous_targets = weights
        yield {
            "fold": fold,
            "validation_start": rows[0]["decision_at"],
            "validation_end": rows[-1]["decision_at"],
            "prior_sessions": beginning,
            "prior_mature_sessions": len(mature),
            "rounds": rounds,
            "selected_params": selected,
            "outer_days": len(rows),
            "scored_round_count": sum(bool(item["paired_days"]) for item in rounds),
        }, rows

