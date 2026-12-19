"""Evaluate paired five-session T7 action counterfactuals in development."""
from collections import Counter
from math import fsum, isclose, isfinite
from random import Random
from statistics import fmean

from .account import COST_SCENARIOS


EXPOSED = ("2025-04-21", "2025-05-16")
APRIL_MAY = ("2025-04-01", "2025-05-31")
STRESS_ENTRY = -0.05
STRESS_EXIT = -0.02
BLOCK_LENGTHS = (5, 10)
DRAWS = 999
SEED = 782906
METRICS = ("worst_close_improvement", "day_five_delta", "post_hold_trough_delta")
COMPARISONS = {
    "policy_vs_hold": ("chosen", "hold"),
    "rotation_vs_hold": ("rotate", "hold"),
    "cash_vs_hold": ("cash", "hold"),
    "rotation_vs_cash": ("rotate", "cash"),
}


def protocol():
    return {
        "evidence": "exploratory out-of-fold development counterfactuals; overlapping paths are not account equity",
        "comparison": COMPARISONS,
        "observations": "paired on identical dates with complete five-close cumulative total return paths",
        "units": "fraction of starting account value",
        "metrics": {
            "worst_close_improvement": "difference in minimum of zero and five cumulative close returns",
            "day_five_delta": "difference in the cumulative fifth-close return",
            "post_hold_trough_delta": "difference in recovery from same hold-trough close to fifth close",
        },
        "fairness": "rotation and hold have equal starting stock equity; cash uses exactly the rotation's donor and sale",
        "costs": COST_SCENARIOS,
        "cost_basis": "additive one-time fractional NAV charge on traded notional; no fills, tax or cash settlement",
        "interval": {
            "type": "exploratory 95% percentile moving-block intervals on paired chronological decision rows",
            "decision_block_lengths": list(BLOCK_LENGTHS),
            "draws": DRAWS, "seed": SEED, "minimum_complete_pairs": 20,
            "reassessment": "after the registered development run",
        },
        "independent_window_check": "first eligible pair, then next entry strictly after the previous label end",
        "stress_episodes": {
            "feature": "signed decision-visible SPY 20-session-close drawdown",
            "enter": STRESS_ENTRY, "exit": STRESS_EXIT,
            "basis": "nonoverlapping stress spells on observed decision days; a spell open at the final row is right-censored",
        },
        "known_exposure": {
            "highlight_days": list(EXPOSED), "april_may_days": list(APRIL_MAY),
            "strict_exclusion": "omit a decision when its day through label maturity overlaps the highlighted block",
            "all_windows": "previously visible development history; splits remain exploratory",
        },
    }


def _path(action):
    path = action.get("gross_path")
    if path is None or len(path) != 5 or any(v is None or not isfinite(v) for v in path):
        return None
    return (0.0, *path)


def _equity(action):
    return fsum(action["weights"].values())


def _close(a, b):
    return isclose(a, b, abs_tol=1e-10, rel_tol=1e-9)


def _balance(hold, rotate, cash):
    if hold and rotate and not _close(_equity(rotate), _equity(hold)):
        raise ValueError("paired T7 rotation and hold must have equal equity")
    if not (rotate and cash):
        return
    transfer = rotate["delta_weight"]
    if (rotate["donor"] != cash["donor"] or not _close(transfer, cash["delta_weight"])
            or not _close(rotate["turnover"], 2 * transfer) or not _close(cash["turnover"], transfer)
            or (hold and not _close(_equity(cash) + transfer, _equity(hold)))):
        raise ValueError("paired T7 actions must rotate or sell the exact same donor notional")


def _net(path, turnover, bps):
    fee = turnover * bps / 10000
    return (0.0, *(close - fee for close in path[1:]))


def _deltas(first, second, trough):
    return min(first) - min(second), first[-1] - second[-1], (
        (first[-1] - first[trough]) - (second[-1] - second[trough])
    )


def _row(row):
    paired = row.get("paired", {})
    actions = {action["action_id"]: action for action in row["actions"]}
    groups = {key: actions.get(paired.get(f"{key}_action_id"))
              for key in ("hold", "rotate", "cash", "chosen")}
    if groups["chosen"] is None:
        groups["chosen"] = actions.get(row.get("chosen_action_id"))
    hold, rotate, cash = (groups[key] for key in ("hold", "rotate", "cash"))
    _balance(hold, rotate, cash)
    rates = {"gross": 0.0} | {
        scenario: float(cost["fee_bps"]) + float(cost["slippage_bps"])
        for scenario, cost in COST_SCENARIOS.items()
    }
    gross = {key: _path(action) if action else None for key, action in groups.items()}
    hold_path = gross["hold"]
    trough = min(range(6), key=hold_path.__getitem__) if hold_path else None
    results = {}
    if trough is not None:
        for compare, (first, second) in COMPARISONS.items():
            if gross[first] is not None and gross[second] is not None:
                results[compare] = {
                    scenario: _deltas(_net(gross[first], groups[first]["turnover"], bps),
                                      _net(gross[second], groups[second]["turnover"], bps), trough)
                    for scenario, bps in rates.items()
                }
    action = groups["chosen"]
    return dict(decision=row["decision_at"][:10], entry_at=row["entry_at"],
                end_at=row["end_at"], selected_kind=action["kind"] if action else None,
                turnover=action["turnover"] if action else None,
                hold_worst=min(hold_path) if hold_path else None,
                market_features=row.get("market_features") or {},
                matched_actions=all(groups[k] for k in ("hold", "rotate", "cash")),
                matched_paths=all(gross[k] is not None for k in ("hold", "rotate", "cash")),
                scored=results)


def _means(items):
    return dict(zip(METRICS, (fmean(values) for values in zip(*items)))) if items else {}


def _block_ranges(values):
    if sum(value is not None for value in values) < 20:
        return {}
    size = len(values)
    result = {}
    for block in BLOCK_LENGTHS:
        rng = Random(SEED)
        repeats = []
        for _ in range(DRAWS):
            indices = [rng.randrange(size) for _ in range((size + block - 1) // block)]
            draw = [values[(index + offset) % size] for index in indices for offset in range(block)][:size]
            observed = [item for item in draw if item is not None]
            if observed:
                repeats.append(tuple(fmean(v) for v in zip(*observed)))
        if repeats:
            result[str(block)] = {
                name: [ordered[int(.025 * (len(ordered) - 1))], ordered[int(.975 * (len(ordered) - 1))]]
                for name, series in zip(METRICS, zip(*repeats))
                for ordered in [sorted(series)]
            }
    return result


def _nonoverlap(complete, key):
    retained = []
    end = None
    for row in complete:
        if end is None or row["entry_at"] > end:
            retained.append(row["scored"][key]["gross"])
            end = row["end_at"]
    return {"paired_days": len(retained), "mean": _means(retained)}


def _comparisons(rows, *, intervals=False):
    result = {}
    for name in COMPARISONS:
        complete = [row for row in rows if row and name in row["scored"]]
        scenarios = ("gross", *COST_SCENARIOS)
        info = {scenario: _means([row["scored"][name][scenario] for row in complete])
                for scenario in scenarios}
        info.update(paired_days=len(complete), nonoverlapping_gross=_nonoverlap(complete, name),
                    worse_hold_days=sum(row["hold_worst"] < 0 for row in complete))
        if intervals:
            gross = [row["scored"][name]["gross"] if row and name in row["scored"] else None for row in rows]
            info["gross_95_interval_by_block"] = _block_ranges(gross)
        result[name] = info
    return result


def _segment(rows, *, intervals=False):
    observed = [row for row in rows if row is not None]
    actions = Counter(row["selected_kind"] or "unavailable" for row in observed)
    decided = len(observed) - actions["unavailable"]
    notionals = [row["turnover"] for row in observed if row["turnover"] is not None]
    return dict(decision_days=len(observed), action_counts=dict(actions),
                no_action_share=actions["hold"] / decided if decided else None,
                mean_turnover=fmean(notionals) if notionals else None,
                matched_action_dates=sum(row["matched_actions"] for row in observed),
                complete_three_action_dates=sum(row["matched_paths"] for row in observed),
                comparisons=_comparisons(rows, intervals=intervals))


def _drawdown(features):
    return features.get("spy_drawdown_20")


def _episodes(rows):
    episodes, active, previous = [], None, None
    stress_days = set()
    for row in rows:
        drawdown = _drawdown(row["market_features"])
        if drawdown is None:
            continue
        stamp = row["decision"]
        if active is None and drawdown <= STRESS_ENTRY:
            active = dict(start=stamp, trough=stamp, deepest_drawdown=drawdown,
                          left_censored=previous is None)
        if active is not None:
            if drawdown >= STRESS_EXIT:
                active["end"] = stamp
                active["recovered"] = True
                episodes.append(active)
                active = None
            else:
                stress_days.add(stamp)
                if drawdown < active["deepest_drawdown"]:
                    active.update(trough=stamp, deepest_drawdown=drawdown)
        previous = stamp
    if active is not None:
        active["end"] = previous
        active["recovered"] = False
        episodes.append(active)
    episode_rows = []
    for episode in episodes:
        stamp = episode["trough"]
        phases = {
            "decline": [row for row in rows if episode["start"] <= row["decision"] <= stamp],
            "recovery": [row for row in rows if stamp < row["decision"] <= episode["end"]],
        }
        episode_rows.append(episode | {
            phase: {"decision_days": len(items), "comparisons": _comparisons(items)}
            for phase, items in phases.items()
        })
    calm = [row for row in rows if _drawdown(row["market_features"]) is not None
            and row["decision"] not in stress_days]
    return dict(
        observed_features_days=sum(_drawdown(row["market_features"]) is not None for row in rows),
        starts=len(episode_rows),
        full_decline_recovery_spells=sum(e["recovered"] and not e["left_censored"] for e in episode_rows),
        episodes=episode_rows,
        calm_decision_days=len(calm),
        calm_trade_days=sum(row["selected_kind"] in ("cash", "rotate") for row in calm),
    )


def summarize(rows):
    """Keep original decision chronology for paired, blocked development comparisons."""
    compact = [_row(row) for row in rows]
    if any(a["decision"] >= b["decision"] for a, b in zip(compact, compact[1:])):
        raise ValueError("T7 defense evaluation requires one ordered decision per day")
    subsets = {
        "all": compact,
        "exposed_highlight": [r if EXPOSED[0] <= r["decision"] <= EXPOSED[1] else None for r in compact],
        "outside_highlight_and_label_overlap": [
            r if r["end_at"][:10] < EXPOSED[0] or r["decision"] > EXPOSED[1] else None for r in compact
        ],
        "exposed_april_may": [r if APRIL_MAY[0] <= r["decision"] <= APRIL_MAY[1] else None for r in compact],
    }
    return dict(periods={name: _segment(items, intervals=name == "all") for name, items in subsets.items()},
                stress=_episodes(compact))
