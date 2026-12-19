"""Evaluate frozen T7 destination choices on fixed funding and account snapshots."""
from collections import Counter
from math import fsum, isclose, isfinite

from . import t7_defense, t7_defense_eval as defense, t7_split_eval
from .account import COST_SCENARIOS


BASELINES = ("t2_top", "equal_sectors")
PRIMARY = ("model", *BASELINES)
COST_BPS = {
    name: float(cost["fee_bps"]) + float(cost["slippage_bps"])
    for name, cost in COST_SCENARIOS.items()
}
EPISODES = {
    "march_decline": ("2025-03-05", "2025-03-14"),
    "march_recovery": ("2025-03-17", "2025-04-03"),
    "april_decline": ("2025-04-04", "2025-04-09"),
    "april_recovery": ("2025-04-10", "2025-04-30"),
}


def protocol():
    previous = defense.protocol()
    return dict(
        evidence="previously exposed exploratory development; five-close paths, not continuous account returns",
        objective="compare only destination at identical holdings, donor sales, 50/50 split, equity and turnover",
        donor_sale_fraction=t7_defense.TRANSFER, sale_to_cash_fraction=.5,
        main_arms=list(PRIMARY), ablation="model versus refitted model without stress/basket downside interaction",
        coverage="both principal comparisons require the same complete model, original T2, equal-sector and hold paths",
        missing_paths="freeze all eligible choices before checking five-close paths; never backfill a different pick",
        cohorts=["all, including single eligible sector and registered model fallback",
                 "at least two pre-observation eligible sectors", "at least two sectors, learned model action only"],
        ablation_coverage="show available model/ablation pairs and the intersection with the main complete cohort",
        exposure={"march_and_april_events": EPISODES, **previous["known_exposure"]},
        metrics=previous["metrics"], units=previous["units"],
        costs=previous["costs"], cost_basis=previous["cost_basis"],
        intervals=previous["interval"] | {"scope": "normal cost on principal all-period comparisons"},
        nonoverlap=previous["independent_window_check"],
    )


def _weights(action):
    weights = action["weights"]
    if any(not isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("T7 destination action requires finite long-only weights")
    if not _close(fsum(weights.values()), action["equity_weight"]):
        raise ValueError("T7 destination action stock weights differ from the recorded equity")
    if not 0 <= action["equity_weight"] <= 1 + 1e-10:
        raise ValueError("T7 destination action stock equity is outside the unlevered account")
    if "cash_weight" in action and not _close(action["cash_weight"], 1 - action["equity_weight"]):
        raise ValueError("T7 destination action cash does not reconcile to stock equity")
    return weights


def _close(a, b):
    return isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def _funding(row, eligible):
    hold = row["hold"]
    hold_weights = _weights(hold)
    if not _close(hold["turnover"], 0):
        raise ValueError("T7 destination hold reference has a trade")
    if not eligible:
        return
    arms = row["actions"]
    anchor = arms[row["choices"]["t2_top"]]
    amount, donor, equity = anchor["delta_weight"], anchor["donor"], hold["equity_weight"]
    if amount <= 0 or not donor:
        raise ValueError("T7 destination slice is missing the frozen donor or sale amount")
    sales = None
    for action in arms.values():
        weights = _weights(action)
        if (action["donor"] != donor or not _close(action["delta_weight"], amount)
                or not _close(action["cash_fraction"], .5)
                or not _close(action["equity_weight"], equity - amount / 2)
                or not _close(action["turnover"], amount * 1.5)
                or ("initial_equity" in action and not _close(action["initial_equity"], equity))):
            raise ValueError("T7 destination variants must use the same donor, funding, cash and turnover")
        delta = {a: weights.get(a, 0.0) - hold_weights.get(a, 0.0)
                 for a in weights.keys() | hold_weights.keys()}
        sold = {a: -w for a, w in delta.items() if w < -1e-12}
        if not _close(fsum(sold.values()), amount) or not _close(fsum(w for w in delta.values() if w > 0), amount / 2):
            raise ValueError("T7 destination variant does not reconcile asset-level sales and buys")
        if any(not _close(w, hold_weights[a] * t7_defense.TRANSFER) for a, w in sold.items()):
            raise ValueError("T7 destination variant did not sell the frozen fraction of each donor holding")
        if sales is None:
            sales = sold
        elif sold.keys() != sales.keys() or any(not _close(w, sales[a]) for a, w in sold.items()):
            raise ValueError("T7 destination variant sells different original holdings")
    equal_arm = arms[row["choices"]["equal_sectors"]]
    equal = _weights(equal_arm)
    for asset in set(equal) | {a for key in eligible for a in arms[key]["weights"]}:
        average = fsum(arms[key]["weights"].get(asset, 0.0) for key in eligible) / len(eligible)
        if not _close(equal.get(asset, 0.0), average):
            raise ValueError("T7 equal-sector variant does not fund its eligible T3 baskets equally")
    if len(eligible) == 1:
        single, pooled = defense._path(arms[eligible[0]]), defense._path(equal_arm)
        if (single is None) != (pooled is None) or (single and any(not _close(a, b) for a, b in zip(single, pooled))):
            raise ValueError("One eligible sector must produce the same path as its equal-sector control")


def _eligible(row):
    choices = row["choices"]
    eligible = tuple(sorted(key for key in row["actions"] if key != choices["equal_sectors"]))
    if (eligible and (choices["t2_top"] not in eligible or choices["equal_sectors"] not in row["actions"])
            or not eligible and (choices["t2_top"] is not None or choices["equal_sectors"] is not None)):
        raise ValueError("T7 destination inputs lack the frozen paired comparator choice")
    return eligible


def _compact(row, prediction, eligible):
    chosen = prediction["choices"]
    if any(chosen.get(key) != row["choices"][key] for key in BASELINES):
        raise ValueError("T7 destination predictions differ from frozen benchmark choices")
    if any(chosen.get(key) is not None and chosen[key] not in row["actions"]
           for key in ("model", "ablated")):
        raise ValueError("T7 destination prediction selects an ineligible arm")
    hold_path = defense._path(row["hold"])
    arms = {name: row["actions"].get(chosen.get(name)) for name in (*PRIMARY, "ablated")}
    paths = {name: defense._path(action) if action is not None else None for name, action in arms.items()}
    full = hold_path is not None and all(paths[key] is not None for key in PRIMARY)
    statuses = prediction.get("selection_status") or {}
    decisions = {key: action["industry"] for key, action in arms.items() if action is not None}
    return dict(decision_at=row["decision_at"], entry_at=row["entry_at"], end_at=row["end_at"],
                eligible_count=len(eligible), common=full, choices=decisions, statuses=statuses,
                fit_status=prediction.get("fit_status"),
                paths={name: {
                    "gross": path,
                    **{scenario: defense._net(path, arms[name]["turnover"], bps) for scenario, bps in COST_BPS.items()},
                } for name, path in paths.items() if path is not None},
                hold_trough=min(range(6), key=hold_path.__getitem__) if hold_path is not None else None)


def _pairs(rows, comparator, *, require_primary, interval=False):
    chronology = []
    retained = []
    previous = None
    valid = []
    for row in rows:
        if (not row or row["hold_trough"] is None or (require_primary and not row["common"])
                or any(arm not in row["paths"] for arm in ("model", comparator))):
            chronology.append(None)
            continue
        paths = row["paths"]
        deltas = {scope: defense._deltas(paths["model"][scope], paths[comparator][scope], row["hold_trough"])
                  for scope in ("normal", "high", "gross")}
        chronology.append(deltas["normal"])
        valid.append(deltas)
        if previous is None or row["entry_at"] > previous:
            retained.append(deltas["normal"])
            previous = row["end_at"]
    result = dict(paired_days=len(valid),
                  nonoverlap_normal=dict(paired_days=len(retained), mean=defense._means(retained)),
                  **{scope: defense._means([v[scope] for v in valid]) for scope in ("normal", "high", "gross")})
    if interval:
        result["normal_95_interval_by_block"] = defense._block_ranges(chronology)
    return result


def _cohort(rows, *, intervals):
    admitted = [r for r in rows if r is not None]
    complete = [r for r in admitted if r["common"]]
    result = dict(
        decisions=len(admitted), common_complete_days=len(complete),
        fitted_decision_days=sum(r["fit_status"] == "fitted" for r in admitted),
        learned_model_decision_days=sum(r["statuses"].get("model") == "model_choice" for r in admitted),
        learned_model_paired_days=sum(r["statuses"].get("model") == "model_choice" for r in complete),
        no_eligible_sector_days=sum(r["eligible_count"] == 0 for r in admitted),
        single_sector_days=sum(r["eligible_count"] == 1 for r in admitted),
        multiple_sector_days=sum(r["eligible_count"] > 1 for r in admitted),
        selection_status_by_arm={arm: dict(Counter(r["statuses"].get(arm, "missing") for r in admitted))
                                 for arm in ("model", "ablated")},
        chosen_sector_by_arm={arm: dict(Counter(r["choices"][arm] for r in admitted if arm in r["choices"]))
                              for arm in ("model", "ablated", "t2_top")},
        scored_sector_by_arm={arm: dict(Counter(r["choices"][arm] for r in complete if arm in r["choices"]))
                              for arm in ("model", "ablated", "t2_top")},
    )
    comparisons = {
        f"model_vs_{key}": _pairs(rows, key, require_primary=True, interval=intervals)
        for key in BASELINES
    }
    comparisons["model_vs_ablated"] = _pairs(rows, "ablated", require_primary=False)
    comparisons["model_vs_ablated_on_primary"] = _pairs(rows, "ablated", require_primary=True)
    return result | {"comparisons": comparisons}


def _period(rows, predicate, *, intervals=False):
    selected = [r if predicate(r) else None for r in rows]
    multiple = [r if r and r["eligible_count"] >= 2 else None for r in selected]
    learned = [r if r and r["statuses"].get("model") == "model_choice" else None for r in multiple]
    return dict(all=_cohort(selected, intervals=intervals), at_least_two=_cohort(multiple, intervals=False),
                learned_at_least_two=_cohort(learned, intervals=False))


def summarize(sessions, frozen_predictions):
    """Pair from frozen decisions and price paths without selecting by outcome availability."""
    sessions, frozen_predictions = tuple(sessions), tuple(frozen_predictions)
    t7_split_eval._check_order(sessions)
    t7_split_eval._check_order(frozen_predictions)
    predictions = {r["decision_at"]: r for r in frozen_predictions}
    compact, eligible_counts, flags = [], Counter(), Counter()
    for row in sessions:
        eligible = _eligible(row)
        _funding(row, eligible)
        eligible_counts[str(len(eligible))] += 1
        flags.update(set(row.get("coverage", {}).get("flags", ())))
        prediction = predictions.pop(row["decision_at"], None)
        if prediction:
            compact.append(_compact(row, prediction, eligible))
    if predictions:
        raise ValueError("T7 destination predictions lack their matching frozen decision sessions")
    periods = {
        "all": _period(compact, lambda _: True, intervals=True),
        "exposed_april_may": _period(compact, lambda r: defense.APRIL_MAY[0] <= r["decision_at"][:10]
                                    <= defense.APRIL_MAY[1]),
        "outside_april_may_and_label_overlap": _period(compact, lambda r: r["end_at"][:10] < defense.APRIL_MAY[0]
                                                     or r["decision_at"][:10] > defense.APRIL_MAY[1]),
    }
    episodes = {}
    for name, (start, end) in EPISODES.items():
        measure = _period(compact, lambda r: start <= r["decision_at"][:10] <= end)
        episodes[name] = measure | {"window": [start, end]}
    return dict(coverage=dict(admitted_decisions=len(sessions), validation_decisions=len(compact),
                              eligible_sector_count_days=dict(eligible_counts), flags_nonexclusive=dict(flags)),
                periods=periods, episodes=episodes)
