"""Point-in-time industry clustering on the frozen T2 residual correlation matrices."""
from collections import defaultdict, deque
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.covariance import ledoit_wolf_shrinkage

from . import data, t2_etf_models as relationship


WINDOW = 60
HORIZON = 20
GROUPS = 3
STABILITY = (40, 80)
DESIGN = {
    "input": "published Ledoit-Wolf residual correlation, with SPY removed and daily bars lagged one session",
    "distance": "sqrt((1 - correlation) / 2)",
    "method": "average linkage, fixed three groups (at most n-1); ordered ETF ticker ties",
    "stability": "same ETF set, alternate 40- and 80-session histories; pairwise co-membership agreement",
    "unstable_pair": "at least one alternate window flips today's grouping",
    "previous_group": "clusters frozen 20 trading sessions ago",
    "evaluation": "next 20 trading sessions' residual correlations, on the same sector pairs and origin beta",
    "comparison": "mean within-cluster correlation minus mean between-cluster correlation; common support vs prior grouping",
    "time_blocks": "calendar years and one fixed, non-overlapping 20-session phase",
}


@lru_cache(maxsize=32)
def _upper(size):
    return np.triu_indices(size, k=1)


@lru_cache(maxsize=32)
def _packed_columns(size):
    packed = ((i, j) for i in range(size) for j in range(i, size))
    return tuple(k for k, (i, j) in enumerate(packed) if i < j)


def _assign(symbols, correlations):
    if len(symbols) < 3 or not np.isfinite(correlations).all():
        return None
    distance = np.sqrt(np.maximum(0.0, (1 - correlations) / 2))
    labels = cut_tree(linkage(distance, method="average"), n_clusters=min(GROUPS, len(symbols)-1)).ravel()
    by_id = defaultdict(list)
    for symbol, index in zip(symbols, labels, strict=True):
        by_id[int(index)].append(symbol)
    return sorted(by_id.values())


def _pair_flags(groups):
    return {tuple(sorted(pair)) for group in groups for pair in combinations(group, 2)}


def _alternate(history, market, ids, stage):
    block = history[:, [market, *ids]]
    if not np.isfinite(block).all():
        return None
    fitted = relationship._market_fit(block, 0, np.arange(1, len(ids) + 1), stage)
    if fitted is None:
        return None
    residual = fitted[2]
    covariance = relationship._covariance(residual)
    shrink = ledoit_wolf_shrinkage(residual, assume_centered=True)
    target = (1 - shrink) * covariance
    target.flat[::len(ids) + 1] += shrink * np.mean(np.diag(covariance))
    correlations = relationship._correlation(target)
    return correlations[_upper(len(ids)) if stage else np.triu_indices(len(ids), k=1)]


def _spread(observed, flags):
    if not flags.any() or flags.all():
        return None
    return float(np.mean(observed[flags]) - np.mean(observed[~flags]))


def _metrics(records):
    return {name: {"count": len(values), "mean": float(np.mean(values))}
            for name, values in sorted(records.items()) if values}


def evaluate(loaded, signals, *, cutoff, stage=2, forecast_sink=None, evaluation_sink=None):
    returns = np.asarray(loaded["returns"], dtype=float)
    days, symbols = tuple(loaded["sessions"]), tuple(loaded["symbols"])
    limit = data._day(cutoff)
    if limit > data.HARD_STOP or not days or days[-1] >= limit or any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("Industry clustering requires ordered development sessions")
    if returns.shape != (len(days), len(symbols)) or stage not in (0, 1, 2):
        raise ValueError("Invalid industry clustering data shape or implementation")
    index = {s: i for i, s in enumerate(symbols)}
    market = index["SPY"]
    prior = deque(maxlen=HORIZON + 1)
    totals = defaultdict(list)
    year = defaultdict(lambda: defaultdict(list))
    blocks = defaultdict(list)
    coverage = {"calendar_sessions": len(days), "cluster_dates": 0, "stable_comparison_dates": 0,
                "scored_cluster_dates": 0, "paired_previous_dates": 0, "nonoverlap_paired_dates": 0}
    last = None
    for i, (day, signal) in enumerate(zip(days, signals, strict=True)):
        if signal["session"] != day:
            raise ValueError("T2 frozen relation and cluster clock mismatch")
        prior.append(None)
        observed = signal.get("relationship")
        if not observed:
            continue
        sectors = tuple(observed["symbols"])
        if len(sectors) < 3 or tuple(sorted(set(sectors))) != sectors:
            continue
        packed = observed["residual_ledoit_wolf_corr"]
        tri = _packed_columns(len(sectors)) if stage else tuple(k for k, pair in enumerate(
            zip(*np.triu_indices(len(sectors)), strict=True)) if pair[0] != pair[1])
        correlations = np.asarray([packed[k] for k in tri], dtype=float)
        groups = _assign(sectors, correlations)
        if groups is None:
            continue
        ids = [index[s] for s in sectors]
        today = _pair_flags(groups)
        prior[-1] = (set(sectors), today)
        coverage["cluster_dates"] += 1
        pairs = list(combinations(sectors, 2))
        stable = {}
        changed = set()
        for width in STABILITY:
            if i < width:
                continue
            alternate = _alternate(returns[i-width:i], market, ids, stage)
            alt_groups = _assign(sectors, alternate) if alternate is not None else None
            if alt_groups is not None:
                flipped = today.symmetric_difference(_pair_flags(alt_groups))
                changed.update(flipped)
                stable[str(width)] = 1 - len(flipped) / len(pairs)
        if len(stable) == len(STABILITY):
            coverage["stable_comparison_dates"] += 1
            totals["agreement_40"].append(stable["40"])
            totals["agreement_80"].append(stable["80"])
        output = {"session": day, "groups": groups, "alternate_window_agreement": stable,
                  "unstable_pairs": sorted(changed), "new_same_group": [], "ceased_same_group": []}
        if last:
            common = last[0] & set(sectors)
            output["new_same_group"] = sorted(pair for pair in today - last[1] if set(pair) <= common)
            output["ceased_same_group"] = sorted(pair for pair in last[1] - today if set(pair) <= common)
        last = (set(sectors), today)
        if forecast_sink:
            forecast_sink(output)
        if i + HORIZON >= len(days):
            continue
        future = returns[i+1:i+HORIZON+1]
        if not np.isfinite(future[:, [market, *ids]]).all():
            continue
        beta = np.asarray(observed["market_beta"], dtype=float)
        residual = future[:, ids] - future[:, [market]] * beta
        corr = relationship._correlation(relationship._covariance(residual - residual.mean(axis=0)))
        values = corr[_upper(len(sectors))]
        finite = np.isfinite(values)
        is_today = np.asarray([pair in today for pair in pairs])
        current = _spread(values[finite], is_today[finite])
        if current is None:
            continue
        coverage["scored_cluster_dates"] += 1
        scores = {"current_group_spread_all": current}
        if len(prior) == HORIZON + 1 and prior[0] is not None:
            old_sectors, old_pairs = prior[0]
            match = finite & np.asarray([a in old_sectors and b in old_sectors for a, b in pairs])
            first = _spread(values[match], is_today[match])
            earlier = _spread(values[match], np.asarray([pair in old_pairs for pair in pairs])[match])
            if first is not None and earlier is not None:
                coverage["paired_previous_dates"] += 1
                scores.update(current_group_spread_paired=first, previous_group_spread_paired=earlier,
                              incremental_group_spread=first-earlier)
                if i % HORIZON == 0:
                    coverage["nonoverlap_paired_dates"] += 1
                    for name, value in scores.items():
                        blocks[name].append(value)
        for name, value in scores.items():
            totals[name].append(value)
            year[day[:4]][name].append(value)
        if evaluation_sink:
            evaluation_sink({"session": day, "realized_through": days[i+HORIZON], "metrics": scores})
    return {"coverage": coverage, "metrics": _metrics(totals), "nonoverlapping": _metrics(blocks),
            "by_year": {k: _metrics(v) for k, v in sorted(year.items())}}
