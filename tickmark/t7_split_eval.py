"""Coverage and paired action-path reports for the T7 fixed-notional split study."""
from collections import Counter
from math import fsum, isclose, isfinite
from statistics import fmean

from . import t7_defense_eval as defense
from .account import COST_SCENARIOS


SPLIT_ACTIONS = ("fixed_50", "dynamic_always", "rotate_all", "cash_all", "hold")
COMPARISONS = {
    "dynamic_vs_fixed_50": ("dynamic_always", "fixed_50"),
    "dynamic_vs_mean_equity_fixed": ("dynamic_always", "mean_equity_fixed"),
    "dynamic_vs_cash_all": ("dynamic_always", "cash_all"),
    "dynamic_vs_rotate_all": ("dynamic_always", "rotate_all"),
    "dynamic_vs_hold": ("dynamic_always", "hold"),
    "fixed_50_vs_hold": ("fixed_50", "hold"),
    "gated_vs_hold": ("dynamic_gated", "hold"),
    "interaction_ablation": ("dynamic_always", "dynamic_no_interaction"),
}
COST_BPS = {
    name: float(cost["fee_bps"]) + float(cost["slippage_bps"])
    for name, cost in COST_SCENARIOS.items()
}


def protocol():
    legacy = defense.protocol()
    return {
        "comparisons": COMPARISONS,
        "main_arms": list(SPLIT_ACTIONS),
        "basis": "chronological exploratory development comparisons; no account replay",
        "coverage": "denominator is all admitted decision dates; count ex-ante eligibility and ex-post path coverage separately",
        "episode_basis": legacy["stress_episodes"],
        "prior_episode_matching": "compare legacy decline-day coverage only on identical start and trough dates",
        "exposure": legacy["known_exposure"],
        "fixed_equity_matched": "descriptive ex-post within each cohort, fixed cash split = sum(q * learned_cash_fraction) / sum(q)",
        "fairness": "all active options share donor, recipient and account transfer; actual stock-equity reflects cash split",
        "metric_units": legacy["units"],
        "metrics": legacy["metrics"],
        "costs": legacy["costs"],
        "cost_basis": legacy["cost_basis"],
        "interval": legacy["interval"] | {"scope": "all-date principal normal-net comparison only"},
        "nonoverlap": legacy["independent_window_check"],
    }


def _date(row):
    return row["decision_at"][:10]


def _check_order(rows):
    if any(_date(a) >= _date(b) for a, b in zip(rows, rows[1:])):
        raise ValueError("T7 split reports require chronological distinct decision dates")


def _episode_bounds(rows):
    calendar = [dict(decision=_date(row), market_features=row.get("market_features") or {},
                     selected_kind=None, scored={}) for row in rows]
    fields = ("start", "trough", "deepest_drawdown", "left_censored", "end", "recovered")
    return [{field: event[field] for field in fields}
            for event in defense._episodes(calendar)["episodes"]]


def _phases(rows, event):
    start, trough, end = (event[k] for k in ("start", "trough", "end"))
    return {
        "decline": [row for row in rows if start <= _date(row) <= trough],
        "recovery": [row for row in rows if trough < _date(row) <= end],
    }


def _path(action, key):
    values = action.get(key) if action else None
    if values is None or len(values) != 5 or any(x is None or not isfinite(x) for x in values):
        return None
    return (0.0, *values)


def _coverage_slice(rows):
    missing_assets = set()
    flags, primary = Counter(), Counter()
    actionable = complete = basket_risk = 0
    for row in rows:
        available = row.get("coverage") or {}
        reason = available.get("primary", available.get("reason", "unavailable"))
        flags.update(set(available.get("flags", ())))
        primary.update((reason,))
        missing_assets.update(available.get("followup_missing_assets", ()))
        actionable += bool(available.get("actionable"))
        basket_risk += bool(available.get("basket_risk_available"))
        actions = {action["action_id"]: action for action in row.get("actions", ())}
        complete += all(_path(actions.get(arm), "gross_path") is not None
                        for arm in ("hold", "fixed_50", "cash_all", "rotate_all"))
    return dict(decision_days=len(rows), primary_counts=dict(primary),
                flags_nonexclusive=dict(flags), actionable_days=actionable,
                basket_risk_available_days=basket_risk, eligible_complete_days=complete,
                missing_followup_security_count=len(missing_assets))


def coverage(rows, *, prior_decline_pairs=None):
    """Attribute path gaps on the full admitted chronology before checking predictions."""
    _check_order(rows)
    prior_decline_pairs = prior_decline_pairs or {}
    episodes = []
    for event in _episode_bounds(rows):
        parts = {name: _coverage_slice(days) for name, days in _phases(rows, event).items()}
        prior = prior_decline_pairs.get((event["start"], event["trough"]))
        if prior is not None:
            parts["decline"]["legacy_comparable_days"] = prior
            parts["decline"]["coverage_change_days"] = parts["decline"]["eligible_complete_days"] - prior
        episodes.append(event | parts)
    return dict(
        all=_coverage_slice(rows),
        exposed_april_may=_coverage_slice([
            row for row in rows if defense.APRIL_MAY[0] <= _date(row) <= defense.APRIL_MAY[1]
        ]),
        full_decline_recovery_episodes=sum(e["recovered"] and not e["left_censored"] for e in episodes),
        episodes=episodes,
    )


def _isclose(first, second):
    return isclose(first, second, rel_tol=1e-10, abs_tol=1e-10)


def _validate(rows):
    hold = rows["hold"]
    active = [rows[k] for k in ("fixed_50", "dynamic_always", "rotate_all", "cash_all")]
    rotation = rows["rotate_all"]
    amount = rotation["delta_weight"]
    if amount <= 0 or any(not _isclose(action["delta_weight"], amount) for action in active):
        raise ValueError("T7 split comparison changed the fixed positive sale notional")
    if any(action.get(key) != rotation.get(key)
           for action in active for key in ("donor", "recipient")
           if action.get(key) is not None and rotation.get(key) is not None):
        raise ValueError("T7 split comparison changed the donor or destination")
    if any(not 0 <= action["cash_fraction"] <= 1
           or not _isclose(action["equity_weight"], hold["equity_weight"] - amount * action["cash_fraction"])
           or not _isclose(action["turnover"], amount * (2 - action["cash_fraction"])) for action in active):
        raise ValueError("T7 split comparison failed stock equity or traded notional identity")


def _known_actions(row):
    by_id = {a["action_id"]: a for a in row.get("actions", ())}
    return {key: by_id.get(choice) for key, choice in row.get("choices", {}).items()}


def _counterfactual(row, arms):
    if not all(_path(arms.get(key), "net_path") is not None for key in SPLIT_ACTIONS):
        return None
    _validate(arms)
    result = {}
    for key, action in arms.items():
        if action is None or _path(action, "net_path") is None:
            continue
        gross = _path(action, "gross_path")
        if gross is None:
            continue
        result[key] = {
            "gross": gross,
            "normal": _path(action, "net_path"),
            "high": defense._net(gross, action["turnover"], COST_BPS["high"]),
            "turnover": action["turnover"],
            "mean_stock_equity": action["equity_weight"],
            "cash_fraction": action["cash_fraction"],
        }
    if not all(key in result for key in SPLIT_ACTIONS):
        return None
    return dict(decision_at=row["decision_at"], entry_at=row["entry_at"], end_at=row["end_at"],
                amount=arms["rotate_all"]["delta_weight"], arms=result)


def _same_equity(complete):
    if not complete:
        return None
    total = fsum(row["amount"] for row in complete)
    return fsum(row["amount"] * row["arms"]["dynamic_always"]["cash_fraction"] for row in complete) / total


def _fixed(arms, cash_fraction):
    cash, rotate = arms["cash_all"], arms["rotate_all"]
    return {
        **{
            scenario: tuple(cash_fraction * c + (1 - cash_fraction) * r
                            for c, r in zip(cash[scenario], rotate[scenario]))
            for scenario in COST_BPS.keys() | {"gross"}
        },
        **{
            key: cash_fraction * cash[key] + (1 - cash_fraction) * rotate[key]
            for key in ("turnover", "mean_stock_equity")
        },
        "cash_fraction": cash_fraction,
    }


def _compare(metric_rows, first, second, fraction, *, intervals=False):
    valid, serial = [], []
    for row in metric_rows:
        if row is None or first not in row["arms"]:
            serial.append(None)
            continue
        arms = row["arms"]
        left = arms[first]
        right = _fixed(arms, fraction) if second == "mean_equity_fixed" else arms.get(second)
        if right is None:
            serial.append(None)
            continue
        gross_hold = arms["hold"]["gross"]
        trough = min(range(6), key=gross_hold.__getitem__)
        deltas = {scenario: defense._deltas(left[scenario], right[scenario], trough)
                  for scenario in ("normal", "gross", "high")}
        valid.append((row, left, right, deltas))
        serial.append(deltas["normal"])
    result = dict(paired_days=len(valid))
    if not valid:
        return result
    result.update({scenario: defense._means([delta[scenario] for _, _, _, delta in valid])
                   for scenario in ("normal", "gross", "high")})
    for title, index in (("candidate", 1), ("reference", 2)):
        result[title] = {
            key: fmean(item[index][key] for item in valid if item[index][key] is not None)
            if any(item[index][key] is not None for item in valid) else None
            for key in ("turnover", "mean_stock_equity", "cash_fraction")
        }
    retained = []
    previous = None
    for row, _, _, delta in valid:
        if previous is None or row["entry_at"] > previous:
            retained.append(delta["normal"])
            previous = row["end_at"]
    result["nonoverlap_normal"] = dict(paired_days=len(retained), mean=defense._means(retained))
    if intervals:
        result["normal_95_interval_by_block"] = defense._block_ranges(serial)
    return result


def _segment(rows, counterfactuals, *, intervals=False):
    comparable = [None if row is None else counterfactuals.get(_date(row)) for row in rows]
    observed = [row for row in rows if row is not None]
    complete = [row for row in comparable if row is not None]
    fixed = _same_equity(complete)
    gated = Counter(
        "unavailable" if not row.get("choices", {}).get("dynamic_gated") else
        "hold" if row["choices"]["dynamic_gated"] == row["choices"].get("hold") else "trade"
        for row in observed
    )
    return dict(
        decision_days=len(observed), common_complete_days=len(complete), gated_action_days=dict(gated),
        chosen_cash_share_counts=dict(Counter(str(row["arms"]["dynamic_always"]["cash_fraction"])
                                              for row in complete)),
        fixed_cash_fraction_for_equity_match=fixed,
        comparisons={
            name: _compare(comparable, first, second, fixed,
                           intervals=intervals and name == "dynamic_vs_fixed_50")
            for name, (first, second) in COMPARISONS.items()
        },
    )


def summarize(coverage_rows, oos_rows, *, prior_decline_pairs=None):
    """Return two publishable reports with consistent coverage and paired episode clocks."""
    _check_order(oos_rows)
    coverage_report = coverage(coverage_rows, prior_decline_pairs=prior_decline_pairs)
    counterfactuals = {_date(row): _counterfactual(row, _known_actions(row)) for row in oos_rows}
    periods = {
        "all": oos_rows,
        "exposed_april_may": [
            row if defense.APRIL_MAY[0] <= _date(row) <= defense.APRIL_MAY[1] else None for row in oos_rows
        ],
        "outside_april_may_and_label_overlap": [
            row if row["end_at"][:10] < defense.APRIL_MAY[0] or _date(row) > defense.APRIL_MAY[1] else None
            for row in oos_rows
        ],
        "exposed_highlight": [
            row if defense.EXPOSED[0] <= _date(row) <= defense.EXPOSED[1] else None for row in oos_rows
        ],
    }
    episodes = []
    for event in coverage_report["episodes"]:
        descriptor = {k: v for k, v in event.items() if k not in ("decline", "recovery")}
        parts = {phase: _segment(rows, counterfactuals) for phase, rows in _phases(oos_rows, event).items()}
        episodes.append(descriptor | parts)
    return dict(
        coverage=coverage_report,
        comparison={
            "periods": {name: _segment(rows, counterfactuals, intervals=name == "all")
                        for name, rows in periods.items()},
            "episodes": episodes,
            "scope": "exploratory development five-session results at fixed notional; later stages conditional",
        },
    )
