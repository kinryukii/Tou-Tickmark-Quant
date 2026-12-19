"""Point-in-time industry ETF relationships and paired regularized lag forecasts."""

from collections import defaultdict
from datetime import date
from functools import lru_cache

import numpy as np
from sklearn.covariance import LedoitWolf, ledoit_wolf_shrinkage
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ALPHA = 10.0
HORIZON = 5
LOOKBACKS = (1, 2, 5, 20)
DESIGN = {
    "market": "SPY",
    "feature_clock": "daily returns through the preceding completed NY session",
    "relationships": "rolling OLS beta, raw and residual population sample covariance, residual Ledoit–Wolf",
    "future_relationships": "same ETF set and origin beta on the next fixed number of NY sessions",
    "leading": "Ridge on ETF own and SPY lag features versus the same model plus all ETF peers",
    "features": ["last_completed_return", "prior_return", "last_5_compound", "last_20_compound"],
    "peer_missing": "neutral zero plus a peer-availability flag, with readiness from whole lag histories",
    "alpha": ALPHA,
    "horizon_sessions": HORIZON,
    "training": "expanding folds, fixed params, past label maturity strictly before validation",
}


def _check(sessions, symbols, returns, adjusted_open, adjusted_close, cutoff, reference="SPY"):
    limit = min(date.fromisoformat(cutoff), date(2026, 1, 1))
    days = [date.fromisoformat(day) for day in sessions]
    if date.fromisoformat(cutoff) != limit or not days or days[-1] >= limit or any(
        a >= b for a, b in zip(days, days[1:])
    ):
        raise ValueError("T2 ETF sessions must be ordered and strictly within development")
    if len(set(symbols)) != len(symbols) or reference not in symbols or len(symbols) < 2:
        raise ValueError(f"T2 ETF panels require unique symbols and the {reference} reference")
    shape = (len(sessions), len(symbols))
    returns = np.asarray(returns, dtype=np.float64)
    if returns.shape != shape or np.isinf(returns).any() or (returns < -1).any():
        raise ValueError("Invalid aligned daily total-return panel")
    if (adjusted_open is None) != (adjusted_close is None):
        raise ValueError("Next-open label requires both adjusted open and close")
    arrays = []
    for prices in (adjusted_open, adjusted_close):
        if prices is not None:
            prices = np.asarray(prices, dtype=np.float64)
            if prices.shape != shape or np.isinf(prices).any() or (prices <= 0).any():
                raise ValueError("Invalid aligned adjusted price panel")
        arrays.append(prices)
    return returns, *arrays


def _lag_features(returns, stage):
    """Four lagged features per ETF. Row i can use index i - 1 or earlier."""
    size, width = returns.shape
    features = np.full((size, width, len(LOOKBACKS)), np.nan)
    features[1:, :, 0] = returns[:-1]
    features[2:, :, 1] = returns[:-2]
    for k, lookback in enumerate(LOOKBACKS[2:], start=2):
        if size <= lookback:
            continue
        if stage == 0:
            for decision in range(lookback, size):
                features[decision, :, k] = np.prod(1 + returns[decision-lookback:decision], axis=0) - 1
        else:
            past = np.lib.stride_tricks.sliding_window_view(returns[:-1], lookback, axis=0)
            step = len(past) if stage == 1 else 128
            for first in range(0, len(past), step):
                part = past[first:first + step]
                features[lookback + first:lookback + first + len(part), :, k] = np.prod(
                    1 + part, axis=-1
                ) - 1
    return features


def _target(returns, adjusted_open, adjusted_close):
    result = np.full_like(returns, np.nan)
    if len(returns) <= HORIZON:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(returns[1:], HORIZON, axis=0)
    continuity = np.isfinite(windows).all(axis=-1)
    if adjusted_open is None:
        values = np.prod(1 + windows, axis=-1) - 1
    else:
        entry = adjusted_open[1:len(returns) - HORIZON + 1]
        values = adjusted_close[HORIZON:] / entry - 1
    result[:-HORIZON] = np.where(continuity, values, np.nan)
    return result


def _fit_ridge(x, y, *, reuse_buffer=False):
    # Buffered inputs are newly gathered subsets. Restore copying for future
    # predictions so a serialized estimator cannot modify caller-owned features.
    model = make_pipeline(StandardScaler(copy=not reuse_buffer),
                          Ridge(alpha=ALPHA, solver="cholesky", copy_X=not reuse_buffer))
    model.fit(x, y)
    if reuse_buffer:
        model.set_params(standardscaler__copy=True, ridge__copy_X=True)
    return model


def _leading(sessions, symbols, returns, adjusted_open, adjusted_close, stage, min_train, fold_dates, fit_final,
             market):
    features = _lag_features(returns, stage)
    targets = _target(returns, adjusted_open, adjusted_close)
    sectors = [i for i in range(len(symbols)) if i != market]
    available = np.isfinite(features).all(axis=2)
    if stage >= 2:
        features[~available] = 0.0
    else:
        features = np.where(available[..., None], features, 0.0)
    own_reference = ({i: np.concatenate((features[:, i], features[:, market]), axis=1) for i in sectors}
               if stage == 0 else None)

    def baseline_features(indices, sector):
        if own_reference is not None:
            return own_reference[sector][indices]
        return np.concatenate((features[indices, sector], features[indices, market]), axis=1)

    eligible = {i: available[:, i] & available[:, market] for i in sectors}
    # Own and market features already exist in the expanded matrix. The extra flags
    # identify coverage of other ETFs; target and reference flags are always 1 in fitted samples.
    expanded = np.concatenate((features.reshape((len(sessions), -1)), available.astype(float)), axis=1)
    predictions = np.full((*returns.shape, 2), np.nan)
    fold_trace = []

    def fit_split(train_stop, start, end, final=False):
        groups = defaultdict(list)
        baselines = {}
        for sector in sectors:
            take = eligible[sector][:train_stop] & np.isfinite(targets[:train_stop, sector])
            rows = np.flatnonzero(take)
            if len(rows) < min_train:
                continue
            baseline = _fit_ridge(baseline_features(rows, sector), targets[rows, sector],
                                  reuse_buffer=stage >= 2)
            baselines[symbols[sector]] = baseline
            use = np.flatnonzero(eligible[sector][start:end]) + start
            if len(use):
                predictions[use, sector, 0] = baseline.predict(baseline_features(use, sector))
            key = take.tobytes() if stage >= 1 else sector
            groups[key].append((sector, rows, use))

        augmented = []
        for entries in groups.values():
            sector_ids = [sector for sector, _, _ in entries]
            rows = entries[0][1]
            # Stage 1 shares matrix preparation for identical mature labels;
            # stage 2 shares the actual solve across the same compatible targets.
            x = expanded[rows]
            if stage < 2:
                for sector, _, use in entries:
                    model = _fit_ridge(x, targets[rows, sector])
                    if len(use):
                        predictions[use, sector, 1] = model.predict(expanded[use])
                    if final:
                        augmented.append({"symbols": [symbols[sector]], "estimator": model})
            else:
                model = _fit_ridge(x, targets[np.ix_(rows, sector_ids)], reuse_buffer=True)
                active = np.flatnonzero(np.any(available[start:end, sector_ids], axis=1)) + start
                if len(active):
                    values = model.predict(expanded[active]).reshape(len(active), len(sector_ids))
                    for j, sector in enumerate(sector_ids):
                        valid = eligible[sector][active]
                        predictions[active[valid], sector, 1] = values[valid, j]
                if final:
                    augmented.append({"symbols": [symbols[i] for i in sector_ids], "estimator": model})

        if final:
            return {"symbols": list(symbols), "market": symbols[market], "lookbacks": list(LOOKBACKS),
                    "horizon": HORIZON, "baselines": baselines, "augmented": augmented}
        return baselines

    for start in range(min_train, len(sessions), fold_dates):
        end = min(start + fold_dates, len(sessions))
        stop = max(0, start - HORIZON)
        fitted = fit_split(stop, start, end)
        fold_trace.append({
            "validation_first": sessions[start], "validation_last": sessions[end - 1],
            "latest_permitted_label_maturity": sessions[start - 1],
            "latest_permitted_training_decision": sessions[stop - 1] if stop else None,
            "target_fits_each_variant": len(fitted), "fitted_targets": list(fitted),
        })
    final_models = None
    if fit_final:
        final_models = fit_split(max(0, len(sessions)-HORIZON), len(sessions), len(sessions), final=True)
    return predictions, targets, fold_trace, final_models


def _covariance(centered):
    cov = centered.T @ centered / len(centered)
    return (cov + cov.T) / 2


def _market_fit(block, market, ids, stage):
    values = block[:, ids]
    values = values - np.mean(values, axis=0)
    ref = block[:, market] - np.mean(block[:, market])
    square = ref @ ref
    if square <= np.finfo(float).tiny:
        return None
    if stage == 0:
        beta = np.asarray([ref @ values[:, k] / square for k in range(len(ids))])
    else:
        beta = ref @ values / square
    return beta, _covariance(values), values - ref[:, None] * beta


def _correlation(cov):
    std = np.sqrt(np.maximum(0.0, np.diag(cov)))
    den = np.outer(std, std)
    return np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0)


@lru_cache(maxsize=16)
def _triangle(width):
    return np.triu_indices(width)


def _packed(matrix, stage):
    indices = _triangle(len(matrix)) if stage >= 1 else np.triu_indices(len(matrix))
    values = matrix[indices]
    if stage >= 2 and np.isfinite(values).all():
        return values.tolist()
    return [float(v) if np.isfinite(v) else None for v in values]


def _errors(actual, sample, shrunk):
    choose = np.triu_indices(len(actual), k=1)
    actual_corr, sample_corr, shrunk_corr = [_correlation(cov)[choose] for cov in (actual, sample, shrunk)]
    common = np.isfinite(actual_corr) & np.isfinite(sample_corr) & np.isfinite(shrunk_corr)
    return {
        "sample_cov_mse": float(np.mean((actual - sample)**2)),
        "ledoit_wolf_cov_mse": float(np.mean((actual - shrunk)**2)),
        "sample_corr_mse": float(np.mean((actual_corr[common]-sample_corr[common])**2)) if common.any() else None,
        "ledoit_wolf_corr_mse": float(np.mean((actual_corr[common]-shrunk_corr[common])**2)) if common.any() else None,
        "common_corr_pairs": int(np.sum(common)),
    }


def _relationship_fit(returns, i, market, rolling, stage, complete):
    if i < rolling:
        return None
    history = returns[i-rolling:i]
    mask = complete[i-rolling] == 0 if complete is not None else np.isfinite(history).all(axis=0)
    ids = np.flatnonzero(mask & (np.arange(returns.shape[1]) != market))
    if not mask[market] or len(ids) < 2:
        return None
    fitted = _market_fit(history, market, ids, stage)
    if fitted is None:
        return None
    return ids, *fitted


def _diagonal_shrinkage(residual, sample, stage):
    if stage < 2:
        model = LedoitWolf(assume_centered=True).fit(residual)
        return model.shrinkage_, model.covariance_
    shrinkage = ledoit_wolf_shrinkage(residual, assume_centered=True)
    shrunk = (1 - shrinkage) * sample
    shrunk.flat[::len(sample) + 1] += shrinkage * np.mean(np.diag(sample))
    return shrinkage, shrunk


def _realized_residual_covariance(returns, i, market, ids, beta, horizon):
    if i + horizon >= len(returns):
        return None
    future = returns[i+1:i+horizon+1]
    ref = future[:, market]
    values = future[:, ids]
    if not np.isfinite(ref).all() or not np.isfinite(values).all():
        return None
    residual = values - ref[:, None] * beta
    return _covariance(residual - np.mean(residual, axis=0))


def _relationship(returns, i, symbols, market, rolling, future_window, stage, complete):
    fitted = _relationship_fit(returns, i, market, rolling, stage, complete)
    if fitted is None:
        return None, None
    ids, beta, raw, residual = fitted
    sample = _covariance(residual)
    shrinkage, shrunk = _diagonal_shrinkage(residual, sample, stage)
    row = {
        "symbols": [symbols[j] for j in ids], "market_beta": beta.tolist(),
        "raw_sample_corr": _packed(_correlation(raw), stage), "residual_sample_corr": _packed(_correlation(sample), stage),
        "residual_ledoit_wolf_corr": _packed(_correlation(shrunk), stage),
        "residual_sample_cov": _packed(sample, stage),
        "residual_ledoit_wolf_cov": _packed(shrunk, stage), "shrinkage": float(shrinkage),
    }
    actual = _realized_residual_covariance(returns, i, market, ids, beta, future_window)
    return row, _errors(actual, sample, shrunk) if actual is not None else None


def _roll_missing(returns, rolling):
    misses = np.zeros((len(returns)+1, returns.shape[1]), dtype=np.int32)
    np.cumsum(~np.isfinite(returns), axis=0, dtype=np.int32, out=misses[1:])
    return misses[rolling:] - misses[:-rolling]


def _mean_blocks(block):
    return {key: {"n": count, "mean": total / count} for key, (total, count) in sorted(block.items()) if count}


def _add(block, key, value):
    if value is not None:
        earlier, count = block.get(key, (0.0, 0))
        block[key] = earlier + value, count + 1


def evaluate(sessions, symbols, total_returns, *, adjusted_open=None, adjusted_close=None,
             cutoff="2026-01-01", stage=2, rolling=60, future_window=20,
             min_train_dates=252, fold_dates=63, fit_final=True, record_sink=None, reference="SPY"):
    """Fit and score all admitted development dates. Sink keeps output memory bounded."""
    sessions, symbols = tuple(sessions), tuple(symbols)
    if stage not in (0, 1, 2) or min(rolling, future_window, min_train_dates) < 2 or fold_dates < 1:
        raise ValueError("Invalid T2 ETF evaluation controls")
    returns, adjusted_open, adjusted_close = _check(
        sessions, symbols, total_returns, adjusted_open, adjusted_close, cutoff, reference
    )
    market = symbols.index(reference)
    baseline_key = f"own_{reference.lower()}"
    peer_key = f"{baseline_key}_peer"
    records = []
    emit = records.append if record_sink is None else record_sink
    relationship_all, lead_all = {}, {}
    relationship_year, lead_year, lead_symbol = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    coverage = dict(sessions=len(sessions), relationship_dates=0, scored_relationship_dates=0,
                    paired_lead_rows=0, lead_forecast_rows=0)
    complete = _roll_missing(returns, rolling) if stage >= 1 and len(sessions) >= rolling else None
    with threadpool_limits(limits=1):
        predictions, targets, folds, final = _leading(
            sessions, symbols, returns, adjusted_open, adjusted_close, stage, min_train_dates, fold_dates, fit_final,
            market,
        )
        for i, day in enumerate(sessions):
            relationship, relationship_score = _relationship(
                returns, i, symbols, market, rolling, future_window, stage, complete
            )
            if relationship:
                coverage["relationship_dates"] += 1
            if relationship_score:
                coverage["scored_relationship_dates"] += 1
                for key, value in relationship_score.items():
                    _add(relationship_all, key, value)
                    _add(relationship_year[day[:4]], key, value)
                relationship_score["through"] = sessions[i + future_window]
            lead, actual = {}, {}
            for j in np.flatnonzero(np.isfinite(predictions[i]).all(axis=1)):
                symbol = symbols[j]
                base, augmented = map(float, predictions[i, j])
                lead[symbol] = {baseline_key: base, peer_key: augmented}
                coverage["lead_forecast_rows"] += 1
                y = float(targets[i, j])
                if np.isfinite(y):
                    actual[symbol] = y
                    coverage["paired_lead_rows"] += 1
                    b, a = abs(base - y), abs(augmented - y)
                    for table in (lead_all, lead_year[day[:4]], lead_symbol[symbol]):
                        for key, value in ((f"{baseline_key}_mae", b), (f"{peer_key}_mae", a),
                                           ("mae_gain", b-a), (f"{baseline_key}_mse", (base-y)**2),
                                           (f"{peer_key}_mse", (augmented-y)**2)):
                            _add(table, key, value)
            realized = {"matures_on": sessions[i + HORIZON], "returns": actual} if actual else None
            emit({"session": day, "relationship": relationship, "lead_forecast": lead,
                  "outcomes": {"relationship": relationship_score, "lead_realized": realized}})
    summary = {
        "coverage": coverage,
        "relationships": {"rolling_sessions": rolling, "future_sessions": future_window,
                          "metrics": _mean_blocks(relationship_all),
                          "by_year": {k: _mean_blocks(v) for k, v in sorted(relationship_year.items())}},
        "leading": {"target": "next_open_to_fifth_close" if adjusted_open is not None
                              else "asof_close_to_fifth_close",
                    "metrics": _mean_blocks(lead_all), "by_year": {k: _mean_blocks(v) for k, v in sorted(lead_year.items())},
                    "by_symbol": {k: _mean_blocks(v) for k, v in sorted(lead_symbol.items())}, "fold_trace": folds,
                    "final_fit_targets": list(final["baselines"]) if final else []},
    }
    return summary, records, final

