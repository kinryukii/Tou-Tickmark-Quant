"""Score saved T3 out-of-fold forecasts against the same eligible population."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from math import sqrt
from statistics import mean


def _ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    left = 0
    while left < len(values):
        right = left + 1
        while right < len(values) and values[ordered[right]] == values[ordered[left]]:
            right += 1
        for i in ordered[left:right]:
            ranks[i] = (left + right - 1) / 2
        left = right
    return ranks


def rank_ic(pairs):
    if len(pairs) < 2:
        return None
    a = _ranks([p for p, _ in pairs])
    b = _ranks([y for _, y in pairs])
    a0, b0 = mean(a), mean(b)
    denom = sqrt(sum((x - a0) ** 2 for x in a) * sum((x - b0) ** 2 for x in b))
    return sum((x - a0) * (y - b0) for x, y in zip(a, b)) / denom if denom else None


def _sign(value):
    return (value > 0) - (value < 0)


def _mean_or_none(values):
    return mean(values) if values else None


def _summary(rows, *, absolute_error=True):
    reasons = Counter()
    pairs = []
    panels = defaultdict(list)
    for r in rows:
        p, y = r.get("prediction"), r.get("y")
        if p is None or y is None:
            reason = r.get("missing_reason") if p is None else r.get("label_missing_reason")
            reasons[reason or ("no_label" if y is None else "no_prediction")] += 1
            continue
        pair = float(p), float(y)
        pairs.append(pair)
        panels[(r["decision_at"], r["benchmark"])].append(pair)
    acc = {}
    for name, side in (("bullish", 1), ("bearish", -1), ("flat", 0)):
        selected = [(p, y) for p, y in pairs if _sign(p) == side]
        actual = [(p, y) for p, y in pairs if _sign(y) == side]
        hits = sum(_sign(y) == side for _, y in selected)
        acc[name] = {"calls": len(selected), "realized": len(actual), "correct": hits,
                     "false_calls": len(selected) - hits, "missed": len(actual) - hits,
                     "precision": hits / len(selected) if selected else None,
                     "recall": hits / len(actual) if actual else None}
    ics = [s for p in panels.values() if (s := rank_ic(p)) is not None]
    predictions = sum(r.get("prediction") is not None for r in rows)
    labels = sum(r.get("y") is not None for r in rows)
    values = {"universe_rows": len(rows), "scored_rows": len(pairs),
              "predicted_rows": predictions, "labelled_rows": labels,
              "prediction_coverage": predictions / len(rows) if rows else None,
              "label_coverage": labels / len(rows) if rows else None,
              "coverage": len(pairs) / len(rows) if rows else None,
              "missing_reasons": dict(sorted(reasons.items())), "direction": acc,
              "mean_within_peer_rank_ic": _mean_or_none(ics), "usable_rank_panels": len(ics)}
    if absolute_error:
        values["mae"] = _mean_or_none([abs(p - y) for p, y in pairs])
    return values


def primary_stability(a, b):
    """Paired loss differential by decision date. Overlapping five-session labels share observations."""
    by_day = {}
    for key, ra in a.items():
        rb = b[key]
        if not (ra.get("model_ready", True) and rb.get("model_ready", True)):
            continue
        if ra.get("y") != rb.get("y"):
            raise ValueError("Mismatched outcomes in primary comparison")
        decision, start, end = [datetime.fromisoformat(ra[k]).astimezone(timezone.utc)
                                for k in ("decision_at", "available_at", "end_at")]
        day = decision.date()
        group = by_day.setdefault(day, {"fold": ra["fold"], "start": start, "end": end, "deltas": []})
        if group["fold"] != ra["fold"]:
            raise ValueError("Decision date split across validation folds")
        group["start"], group["end"] = min(start, group["start"]), max(end, group["end"])
        y, pa, pb = ra["y"], ra["prediction"], rb["prediction"]
        if None not in (y, pa, pb):
            group["deltas"].append(abs(y-pa) - abs(y-pb))
    dates = sorted(by_day)
    daily = {d: mean(g["deltas"]) for d, g in by_day.items() if g["deltas"]}
    folds = defaultdict(list)
    for d, delta in sorted(daily.items()):
        folds[str(by_day[d]["fold"])].append(delta)
    fold_stats = {f: {"days": len(values), "mean_delta": mean(values)} for f, values in folds.items()}
    phases = []
    for offset in range(min(5, len(dates))):
        previous_end = None
        observations = []
        scheduled = 0
        for d in dates[offset:]:
            panel = by_day[d]
            if previous_end is not None and panel["start"] <= previous_end:
                continue
            scheduled += 1
            previous_end = panel["end"]
            if d in daily:
                observations.append(daily[d])
        phases.append({"start_offset": offset, "scheduled_dates": scheduled, "scored_dates": len(observations),
                       "mean_delta": _mean_or_none(observations)})
    return {"metric": "daily mean paired MAE(A) minus MAE(B); positive favours B",
            "scheduled_dates": len(dates), "paired_dates": len(daily),
            "mean_delta": _mean_or_none(list(daily.values())), "by_fold": fold_stats,
            "folds_favouring_B": sum(f["mean_delta"] > 0 for f in fold_stats.values()),
            "scored_folds": len(fold_stats), "disjoint_label_windows_by_start_offset": phases}


def prediction_report(variants, meta):
    """Report full-universe and common support; retain warmup/excluded rows separately."""
    indexes = {}
    full = {}
    for name, rows in variants.items():
        index = {r["sample_id"]: r for r in rows}
        if len(index) != len(rows) or set(index) != set(meta):
            raise ValueError(f"{name} and shared sample roster have different coverage")
        indexes[name] = index
        full[name] = _summary(rows)
    common = {k for k in meta if all(m[k].get("prediction") is not None
                                      and m[k].get("y") is not None for m in indexes.values())}
    by_name = {}
    for name, index in indexes.items():
        partitions = defaultdict(list)
        industries = defaultdict(list)
        markets = defaultdict(list)
        for row in index.values():
            m = meta[row["sample_id"]]
            partitions[str(row.get("fold"))].append(row)
            industries[str(m.get("sector", "unclassified"))].append(row)
            markets[str(m.get("market", "unclassified"))].append(row)
        periods = {k: _summary(group) for k, group in sorted(partitions.items())}
        errs = [p["mae"] for p in periods.values() if p["mae"] is not None]
        by_name[name] = {
            "full": full[name], "common": _summary([index[k] for k in sorted(common)]),
            "folds": periods, "fold_mae_min_max": [min(errs), max(errs)] if errs else [],
            "sectors": {k: _summary(v) for k, v in industries.items()},
            "markets": {k: _summary(v) for k, v in markets.items()},
        }
    baseline = []
    for key in sorted(common):
        row = dict(indexes["A"][key])
        row["prediction"] = meta[key].get("baseline")
        baseline.append(row)
    examples = []
    for k in common:
        a, b = indexes["A"][k], indexes["B"][k]
        if a["y"] != b["y"]:
            raise ValueError(f"label mismatch for {k}")
        delta = abs(a["prediction"] - a["y"]) - abs(b["prediction"] - b["y"])
        examples.append((delta, k))
    case = {}
    for label, valid, pick in (("B_improved", lambda x: x > 0, max),
                               ("B_worsened", lambda x: x < 0, min)):
        choices = [(d, k) for d, k in examples if valid(d)]
        if choices:
            d, k = pick(choices)
            case[label] = {"sample_id": k, "asset": meta[k]["asset"],
                           "decision_at": meta[k]["decision_at"], "y": indexes["A"][k]["y"],
                           "A": indexes["A"][k]["prediction"], "B": indexes["B"][k]["prediction"],
                           "reduction_in_absolute_error": d}
        else:
            case[label] = None
    return {"methods": by_name, "common_rows": len(common),
            "primary_stability": primary_stability(indexes["A"], indexes["B"]),
            "paired_20_session_relative_strength": _summary(baseline, absolute_error=False),
            "examples": case}


def account_differences(replays):
    """Decompose the tax-after difference arithmetically on each own trading path."""
    base = replays["A"]["metrics"]
    output = {}
    for name, replay in replays.items():
        m = replay["metrics"]
        if any(x.get("evaluation_status") == "not_evaluable" for x in (m, base)):
            output[name] = {"status": "not_evaluable", "issues": {
                "A": base.get("evaluation_issues", []), name: m.get("evaluation_issues", [])}}
            continue
        gross = float(m["nav_gross"]) - float(base["nav_gross"])
        net = float(m["nav_after_cost"]) - float(base["nav_after_cost"])
        taxed = float(m["nav_after_tax"]) - float(base["nav_after_tax"])
        output[name] = {"before_cost_delta": gross, "execution_cost_effect": net - gross,
                        "tax_effect": taxed - net, "after_tax_delta": taxed}
    return output


def decision_differences(a, b):
    """Account effects, excluding unique IDs and model names when the economic events coincide."""
    keys = sorted(set(a["legs"]) | set(b["legs"]))
    plans = starts = fills = orders = 0
    first = None
    for clock, asset in keys:
        def path(branch):
            key = clock, asset
            _, leg = branch["legs"].get(key, (None, {}))
            events = branch["events"].get(key, ())
            return (tuple(leg.get(k) for k in ("side", "planned_quantity", "limit_price")),
                    [(e["at"], e["side"], e.get("batch"), e.get("ordered_quantity")) for e in events if e.get("order_id")
                     and (e.get("window_minute") or 0) == 0],
                    [(e["at"], e["side"], e["filled_quantity"], e["execution_price"]) for e in events if e.get("fill_id")])
        left, right = path(a), path(b)
        if left[1] or right[1] or left[0][0] in ("sell", "buy") or right[0][0] in ("sell", "buy"):
            orders += 1
        plans += left[0] != right[0]
        starts += left[1] != right[1]
        fills += left[2] != right[2]
        if first is None and left[1:] != right[1:]:
            first = dict(decision_at=clock, asset=asset, complete=left[1:], reference=right[1:])
    return dict(plan_legs=len(keys), intended_legs=orders, changed_plans=plans, changed_starts=starts,
                changed_fills=fills, start_change_fraction=starts/orders if orders else None,
                fill_change_fraction=fills/orders if orders else None,
                first_execution_divergence=first)
