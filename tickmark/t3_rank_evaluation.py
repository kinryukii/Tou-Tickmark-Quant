"""Paired T3 decision diagnostics on the development replay."""
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean

from .evaluation import _ranks, rank_ic


def percentiles(rows, field):
    usable = [(row["asset"], row[field]) for row in rows if row.get(field) is not None]
    ranks = _ranks([value for _, value in usable])
    count = len(ranks)
    return {asset: (rank / (count - 1) if count > 1 else 0.5)
            for (asset, _), rank in zip(usable, ranks, strict=True)}


def daily_scores(rows):
    a, b, v = (percentiles(rows, name) for name in ("A", "B", "votes"))
    industries = defaultdict(list)
    for row in rows:
        asset = row["asset"]
        for key, signal in (("C", a), ("D", b)):
            row[key] = (signal[asset] + v[asset]) / 2 if asset in signal and asset in v else None
        if row["industry"]:
            industries[row["industry"]].append(row)
    for group in industries.values():
        strength, old = (percentiles(group, name) for name in ("A", "frozen_three"))
        for row in group:
            asset = row["asset"]
            row["equal_rank_blend"] = (strength[asset] + old[asset]) / 2 if asset in strength and asset in old else None
    return rows


def ordering(rows, method):
    # Equal scores use the permanent identifier. Outcomes never enter the decision.
    return sorted(rows, key=lambda row: (-row[method], row["asset"]))


def _avg(values):
    return mean(values) if values else None


def _bands(path, names, *, comparison_count=None, one_sided=False):
    """Synchronous date-block bootstrap and Bonferroni coverage within one endpoint."""
    import numpy as np
    values = np.asarray(path, dtype=float)
    if not len(values) or not names:
        return {}
    n = len(values)
    reports = {}
    for length in (5, 20, 40):
        if n < length * 2:
            continue
        rng = np.random.default_rng(173)
        rolls = rng.integers(0, n - length + 1, size=(999, (n + length - 1) // length))
        indexes = (rolls[:, :, None] + np.arange(length)).reshape(len(rolls), -1)[:, :n]
        usable = np.isfinite(values)
        observed = np.where(usable, values, 0.0)
        totals, counts = observed[indexes].sum(axis=1), usable[indexes].sum(axis=1)
        sample = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
        alpha = (0.05 if one_sided else 0.025) / (len(names) if comparison_count is None else comparison_count)
        reports[str(length)] = {
            method: (float(np.quantile(col[np.isfinite(col)], alpha)) if one_sided else
                     [float(q) for q in np.quantile(col[np.isfinite(col)], [alpha, 1-alpha])])
            if np.isfinite(col).sum() >= 950 else None
            for method, col in zip(names, sample.T, strict=True)
        }
    return reports


def score(rows, methods, dates, *, by_quarter=False, bands=True):
    """Pick heads and tails before looking at their outcomes and align all methods' supports."""
    summaries = {m: defaultdict(list) for m in methods}
    changes = {m: Counter() for m in methods[1:]}
    coverage, ties, change_periods = Counter(), Counter(), defaultdict(Counter)
    days = {}
    peers = (r for r in rows if r["industry"])
    for (day, industry), group in groupby(peers, key=lambda r: (r["day"], r["industry"])):
        candidates = list(group)
        pool = [r for r in candidates if all(r.get(m) is not None for m in methods)]
        coverage["candidate_industry_days"] += 1
        coverage["candidate_rows"] += len(candidates)
        coverage["score_eligible_rows"] += len(pool)
        usable = [r for r in pool if r["y"] is not None]
        coverage["observed_common_rows"] += len(usable)
        if len(pool) < 2:
            coverage["zero_or_one_choice"] += 1
            continue
        coverage["two_choices"] += int(len(pool) == 2)
        orders = [ordering(pool, m) for m in methods]
        heads, tails = [o[0] for o in orders], [o[-1] for o in orders]
        coverage["choice_industry_days"] += 1
        for index, method in enumerate(methods):
            ties[method] += int(orders[index][0][method] == orders[index][1][method])
        ic = [rank_ic([(r[m], r["y"]) for r in usable]) for m in methods]
        if all(e is not None for e in ic):
            for method, value in zip(methods, ic, strict=True):
                summaries[method]["ic", day].append(value)
        for name, selections in (("top", heads), ("bottom", tails)):
            if all(r["y"] is not None for r in selections):
                for method, r in zip(methods, selections, strict=True):
                    summaries[method][name, day].append(r["y"] * 10000)
        if all(r["y"] is not None for r in heads + tails):
            for method, head, tail in zip(methods, heads, tails, strict=True):
                summaries[method]["head_tail", day].append((head["y"] - tail["y"]) * 10000)
        for method, r in zip(methods[1:], heads[1:], strict=True):
            if r["asset"] == heads[0]["asset"]:
                continue
            stat = changes[method]
            stat["different_top"] += 1
            if r["y"] is None or heads[0]["y"] is None:
                continue
            increment = (r["y"] - heads[0]["y"]) * 10000
            stat["scored_differences"] += 1
            stat["delta_sum_bps"] += increment
            if by_quarter and r["quarter"] and r["effective"]:
                from datetime import date
                lag = (date.fromisoformat(day) - date.fromisoformat(r["effective"])).days
                for segment in ("quarter/" + r["quarter"], "days_since/" + ("0-29" if lag < 30 else "30+")):
                    bucket = change_periods[method, segment]
                    bucket["n"] += 1
                    bucket["sum_bps"] += increment
    metrics = {}
    for name, grouped in summaries.items():
        metrics[name] = {}
        for endpoint in ("ic", "top", "bottom", "head_tail"):
            series = {day: mean(values) for (kind, day), values in grouped.items() if kind == endpoint}
            days[name, endpoint] = series
            metrics[name][endpoint] = {"date_equal_mean": _avg(list(series.values())), "days": len(series),
                                       "sector_days": sum(len(v) for (kind, _), v in grouped.items() if kind == endpoint)}
    comparisons = list(methods[1:])
    intervals = {}
    if bands and comparisons:
        for endpoint, direction in (("top", 1), ("bottom", -1), ("head_tail", 1)):
            base = days[methods[0], endpoint]
            path = [[direction * (days[m, endpoint][d] - base[d])
                     if d in base and d in days[m, endpoint] else float("nan")
                     for m in comparisons] for d in dates]
            intervals[endpoint] = _bands(path, comparisons)
    return {
        "coverage": coverage, "top_tie_counts": ties, "metrics": metrics,
        "top_differences": {m: {**d, "mean_bps": d["delta_sum_bps"] / d["scored_differences"]
                                  if d["scored_differences"] else None} for m, d in changes.items()},
        "top_differences_by_disclosure": {
            f"{name}/{segment}": {"count": values["n"], "mean_bps": values["sum_bps"] / values["n"]}
            for (name, segment), values in sorted(change_periods.items())
        },
        "paired_bootstrap_bps_vs_first_method": intervals,
    }


def shadow_holdings(rows, dates, alternative):
    """Four independent non-overlapping gross marks using decisions on available signal rows."""
    marks = Counter()
    choices = {name: {} for name in ("A_top", "A_hold_two", "candidate_top", "candidate_hold_two")}
    reviews = set(dates[::5])
    for day, buckets in groupby(rows, key=lambda r: r["day"]):
        if day not in reviews:
            continue
        current = {name: {} for name in choices}
        all_picks = defaultdict(dict)
        for industry, group in groupby((r for r in buckets if r["industry"]), key=lambda r: r["industry"]):
            eligible = [r for r in group if r["A"] is not None]
            if not eligible:
                continue
            marks["two_candidate_industry_dates"] += int(len(eligible) == 2)
            candidate = alternative if all(row.get(alternative) is not None for row in eligible) else "A"
            for name, prior in choices.items():
                method = "A" if name.startswith("A_") else candidate
                lineup = ordering(eligible, method)
                old = prior.get(industry)
                present = next((r for r in lineup[:2] if r["asset"] == old), None)
                picked = present if present is not None and name.endswith("hold_two") else lineup[0]
                current[name][industry] = picked["asset"]
                all_picks[industry][name] = picked
                marks[name + "_changed"] += int(old is not None and old != picked["asset"])
        for picks in all_picks.values():
            if not all(r["y"] is not None for r in picks.values()):
                continue
            marks["paired_gross_marks"] += 1
            for name, row in picks.items():
                marks[name + "_total_bps"] += row["y"] * 10000
        choices = current
    n = marks["paired_gross_marks"]
    return {"rows": n, "industry_days_with_two_choices": marks["two_candidate_industry_dates"],
            "state_rule": "independent_target_selections_every_fifth_exchange_session",
            "score_fallback": "switch entire industry to A if any eligible asset lacks a candidate score",
            "methods": {name: {"gross_five_day_mark_bps": marks[name + "_total_bps"] / n if n else None,
                               "changes": marks[name + "_changed"]} for name in choices}}
