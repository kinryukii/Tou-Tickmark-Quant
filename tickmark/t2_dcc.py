"""Causal shrinkage-target DCC on the frozen T2 sector and residual definition."""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import t2_etf_models


ALPHA = .03
BETA = .94
EWMA_RETENTION = .94
HORIZON = 20
WARMUP = 20
METHODS = ("ledoit_wolf", "ewma", "dcc", "equal_lw_dcc")
TECH_METHODS = ("sample", "ledoit_wolf", "dcc")
TECH_REFERENCE = "XLK"
TECH_BASKET_SIZE = 10
DESIGN = {
    "target": "T2",
    "variant": "sector_dcc_shrinkage",
    "alpha": ALPHA,
    "beta": BETA,
    "ewma_retention": EWMA_RETENTION,
    "forward_sessions": HORIZON,
    "comparable_updates_before_scoring": WARMUP,
    "shrinkage_target": "origin 60-session Ledoit-Wolf residual correlation of the currently available industries",
    "clock": "prior signal's beta and sample residual volatility standardize the latest completed session's shock",
    "initialization": "reset to known origin target after an unavailable shock or a changed common universe",
    "forward_forecast": "average Q forecast across next 20 sessions with alpha+beta mean reversion, then normalize to R",
    "ewma_reference": "EWMA of standardized shocks on the same admitted industry panel",
    "fusion": "equal average of the Ledoit-Wolf and DCC correlation matrices on the same industries",
    "realized_comparison": "next 20 sessions, with the same frozen origin beta and industry set as the existing relationship report",
    "primary": "mean of date-level squared errors on the identical off-diagonal industry pairs",
    "stability": "year and all 20 origin offsets shown separately; overlapping horizons are not independent",
    "parameter_selection": "all coefficients fixed before historical outcomes; no post-evaluation tuning",
}

TECH_DESIGN = {
    **{key: value for key, value in DESIGN.items() if key not in ("ewma_retention", "ewma_reference", "fusion")},
    "variant": "tech_subsector_dcc_comparison",
    "reference": TECH_REFERENCE,
    "methods": list(TECH_METHODS),
    "basket_size": TECH_BASKET_SIZE,
    "comparison_support": "same origins and finite off-diagonal residual pairs for all three methods",
    "full_basket_support": "all ten ETF symbols and all 45 off-diagonal pairs per scored origin",
}

# The latest available (t-1) return updates the forecast for t. The primary
# evaluation starts the following session, so projection powers are 1..20.
_FORWARD_PERSISTENCE = sum((ALPHA + BETA) ** k for k in range(1, HORIZON + 1)) / HORIZON


@lru_cache(maxsize=16)
def _indices(n):
    triangle = np.triu_indices(n)
    off_diagonal = np.triu_indices(n, 1)
    diagonal = np.flatnonzero(triangle[0] == triangle[1])
    return triangle, off_diagonal, diagonal


def _unpack(packed, n):
    values = np.asarray(packed, dtype=float)
    (r, c), _, _ = _indices(n)
    if values.shape != r.shape:
        raise ValueError("Wrong sector matrix shape in frozen T2 relationship")
    full = np.empty((n, n))
    full[r, c] = values
    full[c, r] = values
    return full


def _volatility(packed, n):
    values = np.asarray(packed, dtype=float)
    triangle, _, diagonal = _indices(n)
    if values.shape != triangle[0].shape:
        raise ValueError("Wrong sector residual covariance shape in frozen T2 relationship")
    return np.sqrt(np.maximum(0, values[diagonal]))


def _normalize(q):
    known = t2_etf_models._correlation(q)
    return np.clip(known, -1, 1)


def _measure(actual, forecasts, mask, pairs):
    return {name: float(np.mean((matrix[pairs][mask] - actual[pairs][mask]) ** 2))
            for name, matrix in forecasts.items()}


def _track(block, errors, pair_count, session=None):
    block["dates"] += 1
    block["pair_observations"] += pair_count
    for name, loss in errors.items():
        block[name] += loss
    if session is not None:
        block.setdefault("first_session", session)
        block["last_session"] = session


def _summary(block, methods=METHODS, *, session_range=False):
    n = block["dates"]
    result = {
        "dates": n,
        "pair_observations": block["pair_observations"],
        "mean_pairwise_corr_mse": {name: block[name] / n for name in methods if name in block} if n else {},
    }
    if session_range:
        result["session_range"] = [block["first_session"], block["last_session"]] if n else None
    return result


def evaluate(loaded, signals, *, cutoff, forecast_sink=None, evaluation_sink=None, tech_comparison=False):
    """Compare fixed estimators; send as-of forecasts and future evaluations to distinct sinks."""
    sessions = tuple(loaded["sessions"])
    symbols = tuple(loaded["symbols"])
    decision_at = tuple(loaded["decision_at"])
    reference = loaded.get("reference") if tech_comparison else "SPY"
    if tech_comparison and (reference != TECH_REFERENCE or len(symbols) != TECH_BASKET_SIZE + 1):
        raise ValueError("T2 technology DCC requires the XLK reference and ten ETF candidates")
    returns, _, _ = t2_etf_models._check(sessions, symbols, loaded["returns"], None, None, cutoff, reference)
    if len(decision_at) != len(sessions):
        raise ValueError("T2 decision clock length differs from sessions")
    columns = {name: i for i, name in enumerate(symbols)}
    market = columns[reference]
    previous = None
    q = ewma_q = None
    count = 0
    coverage = Counter()
    complete = Counter()
    yearly = defaultdict(Counter)
    phases = defaultdict(Counter)
    frozen = Counter()
    full_baseline, full_common = Counter(), Counter()
    full_yearly, full_phases = defaultdict(Counter), defaultdict(Counter)

    for i, (day, record) in enumerate(zip(sessions, signals, strict=True)):
        if record["session"] != day or record.get("decision_at", decision_at[i]) != decision_at[i]:
            raise ValueError("Frozen T2 relationship and ETF decision calendars do not match")
        relation = record["relationship"]
        if relation is None:
            previous = None
            coverage["baseline_unavailable_dates"] += 1
            continue
        names = tuple(relation["symbols"])
        if (len(names) < 2 or len(set(names)) != len(names) or reference in names
                or any(name not in columns for name in names)):
            raise ValueError("Invalid sector universe in frozen T2 relationship")
        n = len(names)
        full_basket = tech_comparison and n == TECH_BASKET_SIZE
        sector_ids = [columns[name] for name in names]
        beta = np.asarray(relation["market_beta"], dtype=float)
        target = _unpack(relation["residual_ledoit_wolf_corr"], n)
        baselines = {"ledoit_wolf": target}
        if tech_comparison:
            baselines["sample"] = _unpack(relation["residual_sample_corr"], n)
        sigma = _volatility(relation["residual_sample_cov"], n)
        if (beta.shape != (n,) or not np.isfinite(beta).all() or not np.isfinite(target).all()
                or not np.isfinite(sigma).all() or np.any(sigma <= 0)):
            previous = None
            coverage["baseline_unavailable_dates"] += 1
            continue
        coverage["baseline_forecast_dates"] += 1
        if full_basket:
            coverage["full_basket_baseline_forecast_dates"] += 1
        current = (names, beta, sigma)
        standardized = None
        if previous is not None and previous[0] == names and i > 0:
            last_beta, last_sigma = previous[1:]
            standardized = (returns[i-1, sector_ids] - last_beta * returns[i-1, market]) / last_sigma
        if standardized is None or not np.isfinite(standardized).all():
            q = ewma_q = target
            count = 0
            coverage["reset_dates"] += 1
        else:
            shock = np.outer(standardized, standardized)
            q = (1 - ALPHA - BETA) * target + ALPHA * shock + BETA * q
            if not tech_comparison:
                ewma_q = (1 - EWMA_RETENTION) * shock + EWMA_RETENTION * ewma_q
            count += 1
        previous = current

        forecast = {}
        triangle, pairs, _ = _indices(n)
        if count >= WARMUP:
            dcc = _normalize(_FORWARD_PERSISTENCE * q + (1 - _FORWARD_PERSISTENCE) * target)
            if tech_comparison:
                forecast = {**baselines, "dcc": dcc}
                if full_basket:
                    coverage["full_basket_challenger_forecast_dates"] += 1
            else:
                forecast = {"ledoit_wolf": target, "ewma": _normalize(ewma_q), "dcc": dcc,
                            "equal_lw_dcc": (target + dcc) / 2}
            coverage["challenger_forecast_dates"] += 1
            if forecast_sink:
                forecast_sink({
                    "session": day, "decision_at": decision_at[i], "symbols": list(names),
                    "stable_updates": count,
                    "packed_correlation": {name: matrix[triangle].tolist() for name, matrix in forecast.items()},
                })
        else:
            coverage["challenger_warmup_dates"] += 1

        if i + HORIZON >= len(sessions):
            continue
        future = returns[i+1:i+HORIZON+1]
        market_future = future[:, market]
        sector_future = future[:, sector_ids]
        if not np.isfinite(market_future).all() or not np.isfinite(sector_future).all():
            continue
        residual = sector_future - market_future[:, None] * beta
        actual = t2_etf_models._correlation(
            t2_etf_models._covariance(residual - residual.mean(axis=0))
        )
        actual_pairs = actual[pairs]
        baseline_mask = np.isfinite(actual_pairs)
        for matrix in baselines.values():
            baseline_mask &= np.isfinite(matrix[pairs])
        if not baseline_mask.any():
            continue
        baseline_errors = _measure(actual, baselines, baseline_mask, pairs)
        score_session = day if tech_comparison else None
        _track(frozen, baseline_errors, int(baseline_mask.sum()), score_session)
        if full_basket and baseline_mask.all():
            _track(full_baseline, baseline_errors, len(baseline_mask), day)
        if not forecast:
            continue
        common = baseline_mask.copy()
        for matrix in forecast.values():
            common &= np.isfinite(matrix[pairs])
        if not common.any():
            continue
        errors = _measure(actual, forecast, common, pairs)
        pair_count = int(common.sum())
        year, offset = day[:4], i % HORIZON
        _track(complete, errors, pair_count, score_session)
        _track(yearly[year], errors, pair_count, score_session)
        _track(phases[offset], errors, pair_count, score_session)
        if full_basket and common.all():
            _track(full_common, errors, pair_count, day)
            _track(full_yearly[year], errors, pair_count, day)
            _track(full_phases[offset], errors, pair_count, day)
        if evaluation_sink:
            evaluation_sink({
                "session": day, "realized_through": sessions[i+HORIZON], "pairs": pair_count,
                "mean_pairwise_corr_mse": errors,
            })
    methods = TECH_METHODS if tech_comparison else METHODS

    def summary(block):
        return _summary(block, methods, session_range=tech_comparison)

    def breakdown(by_year, by_offset):
        return {
            "by_year_common_support": {key: summary(value) for key, value in sorted(by_year.items())},
            "nonoverlapping_offset_checks": {str(offset): summary(by_offset[offset]) for offset in range(HORIZON)},
        }

    result = {
        "scope": "pre-2026 exposed development",
        "coverage": {"calendar_sessions": len(sessions), **dict(coverage),
                     "baseline_score_dates_lost_on_common_support": frozen["dates"] - complete["dates"]},
        "baseline_full_support": summary(frozen),
        "common_support": summary(complete),
        **breakdown(yearly, phases),
    }
    if tech_comparison:
        result["reference"] = reference
        result["coverage"].update(
            full_basket_baseline_forecast_dates=coverage["full_basket_baseline_forecast_dates"],
            full_basket_challenger_forecast_dates=coverage["full_basket_challenger_forecast_dates"],
            full_basket_baseline_score_dates_lost_on_common_support=full_baseline["dates"] - full_common["dates"],
        )
        result["full_basket"] = {
            "symbols": [name for name in symbols if name != reference],
            "pairs_per_date": TECH_BASKET_SIZE * (TECH_BASKET_SIZE - 1) // 2,
            "baseline_full_support": summary(full_baseline),
            "common_support": summary(full_common),
            **breakdown(full_yearly, full_phases),
        }
    return result
