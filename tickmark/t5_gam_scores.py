"""Paired, single-review USD effects on the exposed T5 development window."""
from collections import Counter, defaultdict

import numpy as np


def _interval(rows, sessions):
    """Sample consecutive five-session blocks within each scored fold."""
    folds = defaultdict(dict)
    for row, delta in rows:
        day = row["decision_at"][:10]
        sums = folds[row["fold"]].setdefault(day, [0., 0])
        sums[0] += delta
        sums[1] += 1
    if len(folds) < 2 or sum(len(f) for f in folds.values()) < 10:
        return None
    rng = np.random.default_rng(47)
    totals = np.zeros((2000, 2))
    for values in folds.values():
        calendar = [day for day in sessions if min(values) <= day <= max(values)]
        if len(calendar) < 5:
            return None
        panel = np.array([values.get(day, (0., 0)) for day in calendar])
        starts = rng.integers(len(panel), size=(2000, (len(panel) + 4) // 5))
        indices = ((starts[:, :, None] + np.arange(5)) % len(panel)).reshape(2000, -1)[:, :len(panel)]
        totals += panel[indices].sum(axis=1)
    valid = totals[:, 1] > 0
    if not np.all(valid):
        return None
    return np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()


def _summary(pairs, sessions, *, interval=True):
    if not pairs:
        return {"rows": 0, "mean_delta_usd": None}
    changed = [(r, d) for r, d in pairs if r["changed"]]
    dates = {r["decision_at"][:10] for r, _ in pairs}
    return {
        "rows": len(pairs), "dates": len(dates), "folds": len({r["fold"] for r, _ in pairs}),
        "mean_delta_usd": sum(d for _, d in pairs) / len(pairs),
        "changed_rows": len(changed), "changed_dates": len({r["decision_at"][:10] for r, _ in changed}),
        "changed_known_holdings": len({r["holding_id"] for r, _ in changed if r["holding_id"]}),
        "changed_without_holding_id": sum(r["holding_id"] is None for r, _ in changed),
        "positive_rows": sum(d > 0 for _, d in changed), "positive_usd": sum(max(0, d) for _, d in changed),
        "negative_rows": sum(d < 0 for _, d in changed), "negative_usd": sum(min(0, d) for _, d in changed),
        "block_95_usd": _interval(pairs, sessions) if interval else None,
    }


def compare(rows, sessions):
    result = {}
    methods = ("base_gam", "base_tree", "state_gam", "state_tree")
    for method in methods:
        available = [r for r in rows if r[method] is not None and r["y"] is not None]
        result[method] = {"scored_rows": len(available), "mae_usd": (
            sum(abs(r[method] - r["y"]) for r in available) / len(available) if available else None)}
    comparisons = [("base_gam", "fixed"), ("base_tree", "fixed"), ("base_gam", "base_tree"),
                   ("state_gam", "fixed"), ("state_tree", "fixed"), ("state_gam", "state_tree"),
                   ("state_gam", "base_gam"), ("state_tree", "base_tree")]
    if rows and "matched_gam" in rows[0]:
        comparisons.extend([("state_gam","matched_gam"), ("state_tree","matched_tree")])
    for candidate, other in comparisons:
        pairs = []
        for row in rows:
            a, b, y = row[candidate], row[other], row["y"]
            if any(v is None for v in (a, b, y)):
                continue
            action = int(a > 0) - int(b > 0)
            pairs.append(({**row, "changed": bool(action)}, action * y))
        by_fold = defaultdict(list)
        by_phase = defaultdict(list)
        for row, delta in pairs:
            by_fold[row["fold"]].append((row, delta))
            by_phase[row["phase"]].append((row, delta))
        result[candidate + "_vs_" + other] = {
            "all": _summary(pairs, sessions),
            "by_phase": {k: _summary(by_phase[k], sessions) for k in
                         ("before_due", "at_due", "past_due", "unknown")},
            "by_fold": {str(k): _summary(v, sessions, interval=False) for k, v in by_fold.items()},
        }
    return result
