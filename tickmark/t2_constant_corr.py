"""Development-only study of constant-correlation T2 sector covariance."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
import gzip
from importlib.metadata import version
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t2_dcc, t2_etf_data, t2_etf_models as etf
from . import t2_daynight, t2_rank1
from .layout import safe_child
from .resources import JobMeter


VARIANT = "sector_constant_correlation"
LOOKBACK, HORIZON = 60, t2_dcc.HORIZON
INNER_DATES, OUTER_DATES, FOLD = 126, 378, 63
METHODS = ("full_target", "analytic", "global", "half_analytic", "scaled_analytic", "blend")
ROUNDS = ((0,), (1,), (2,), (3, 4), (5,))
BASELINES = ("diagonal_lw", "sample", "dcc_60")
BLOCKS = (20, 60, 120)
TOL = 1e-10
FILES = {"training": ("fit.json",),
         "results": ("asof.jsonl.gz", "evaluation.jsonl.gz", "summary.json"),
         "analysis": ("report.json",)}
PROTOCOL = {
    "target": "T2", "variant": VARIANT, "scope": "development",
    "evidence": "previously exposed historical development; adjusted-return and early calendar proxies",
    "reference": "SPY",
    "clock": "returns on the 60 completed sessions before decision session i; realized i+1 through i+20",
    "label": "Pearson correlations of the common industry residuals, using the origin SPY beta",
    "dcc": {"alpha": t2_dcc.ALPHA, "beta": t2_dcc.BETA, "initial_q": "same-window diagonal LW correlation",
            "shocks": "60 origin-beta centered residuals scaled by their own standard deviations",
            "projection": t2_dcc.DESIGN["forward_forecast"]},
    "baselines": BASELINES,
    "rounds": [[METHODS[j] for j in group] for group in ROUNDS],
    "scaled_analytic": [0.5, 1.5],
    "metric": "MSE of upper-triangle off-diagonal pairs, with pairs and then decision dates equally weighted",
    "selection": {"inner_mature_dates": INNER_DATES, "outer_mature_dates": OUTER_DATES,
                  "fold_sessions": FOLD, "label_end": "strictly before fit session",
                  "tie": "incumbent wins within 1e-14 MSE",
                  "final": "select on all mature inner OOF dates, then fit parameters on all mature dates"},
    "retention": {"minimum_mse_gain": 0.0, "interval": "paired two-sided 95% circular block bootstrap",
                  "primary_block": 60, "blocks": BLOCKS, "draws": t2_rank1.N_BOOT,
                  "seed": t2_rank1.PROTOCOL["inference"]["seed"], "invalid_covariances": 0},
    "universe": "same SPY sector membership and trailing complete-case cohort as T2 industry observation",
}


@dataclass
class Origin:
    i: int
    ids: np.ndarray
    sample: np.ndarray
    target: np.ndarray
    diagonal: np.ndarray
    dcc: np.ndarray
    analytic: float
    score: tuple | None


def _constant_target(residual, sample):
    std = np.sqrt(np.diag(sample))
    corr = etf._correlation(sample)
    average = corr[np.triu_indices(len(sample), 1)].mean()
    target = average * np.outer(std, std)
    np.fill_diagonal(target, np.diag(sample))
    gap = np.sum((target - sample)**2)
    if gap <= np.finfo(float).eps * np.sum(sample**2):
        return target, 0.0
    squared = residual**2
    pi = squared.T @ squared / len(residual) - sample**2
    theta = (squared * residual).T @ residual / len(residual) - np.diag(sample)[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(pi) + average * np.sum(theta * (std[None, :] / std[:, None]))
    intensity = (pi.sum() - rho) / (len(residual) * gap)
    return target, float(np.clip(intensity, 0.0, 1.0))


def _dcc(residual, sample, diagonal):
    """Use the deployed DCC dynamics with state restricted to the shared 60 sessions."""
    standardized = residual / np.sqrt(np.diag(sample))
    target = etf._correlation(diagonal)
    retention = t2_dcc.BETA ** np.arange(len(residual) - 1, -1, -1)
    q = (1.0 - t2_dcc.ALPHA * retention.sum()) * target
    q += t2_dcc.ALPHA * (standardized.T * retention) @ standardized
    persistence = t2_dcc._FORWARD_PERSISTENCE
    return etf._correlation(persistence * q + (1.0 - persistence) * target)


def _matrix_valid(matrix, variances):
    if not np.isfinite(matrix).all() or not np.all(variances > 0):
        return False
    if not np.allclose(np.diag(matrix), variances, rtol=TOL, atol=0):
        return False
    corr = etf._correlation(matrix)
    return bool(np.allclose(corr, corr.T, rtol=0, atol=TOL)
                and np.max(np.abs(corr)) <= 1 + TOL and np.linalg.eigvalsh(corr)[0] >= -TOL)


def _covariance(origin, intensity):
    return origin.sample + intensity * (origin.target - origin.sample)


def _origins(panel, cutoff):
    days, symbols = panel["sessions"], panel["symbols"]
    returns, _, _ = etf._check(days, symbols, panel["returns"], None, None, cutoff)
    if any(clock[:10] >= cutoff for clock in panel["decision_at"]):
        raise ValueError("Decision clock crosses the T2 development boundary")
    market = symbols.index("SPY")
    origins, coverage = [], Counter(calendar_sessions=len(days))
    for i in range(LOOKBACK, len(days)):
        fitted = etf._relationship_fit(returns, i, market, LOOKBACK, 2, None)
        if fitted is None:
            coverage["history_unavailable"] += 1
            continue
        ids, beta, _, residual = fitted
        sample = etf._covariance(residual)
        _, diagonal = etf._diagonal_shrinkage(residual, sample, 2)
        if np.any(np.diag(sample) <= 0):
            coverage["baseline_degenerate"] += 1
            continue
        target, analytic = _constant_target(residual, sample)
        dcc = _dcc(residual, sample, diagonal)
        if (not _matrix_valid(sample, np.diag(sample)) or not _matrix_valid(target, np.diag(sample))
                or not _matrix_valid(diagonal, np.diag(diagonal)) or not _matrix_valid(dcc, np.ones(len(ids)))
                or not np.isfinite(analytic)):
            raise ValueError(f"Invalid T2 comparison matrix on {days[i]}")
        realized = etf._realized_residual_covariance(returns, i, market, ids, beta, HORIZON)
        actual = None if realized is None else etf._correlation(realized)
        score = None
        if actual is not None and np.isfinite(actual).all():
            pairs = np.triu_indices(len(ids), 1)
            sample_corr = etf._correlation(sample)[pairs]
            delta = etf._correlation(target)[pairs] - sample_corr
            error = actual[pairs] - sample_corr
            sample_loss = np.mean(error**2)
            score = (float(np.mean(error * delta)), float(np.mean(delta**2)), float(sample_loss),
                     float(np.mean((etf._correlation(diagonal)[pairs] - actual[pairs])**2)),
                     float(np.mean((dcc[pairs] - actual[pairs])**2)))
        elif i + HORIZON < len(days):
            coverage["label_unavailable"] += 1
        else:
            coverage["label_not_mature_by_cutoff"] += 1
        origins.append(Origin(i, ids, sample, target, diagonal, dcc, analytic, score))
    coverage["forecastable_origins"] = len(origins)
    coverage["qualified_mature_origins"] = sum(o.score is not None for o in origins)
    coverage["qualified_mature_full_basket"] = sum(o.score is not None and len(o.ids) == len(symbols) - 1
                                                  for o in origins)
    return origins, coverage


def _bounded_fit(numerator, denominator):
    return float(np.clip(numerator / denominator, 0, 1)) if denominator > 0 else 0.0


def _parameters(stats, analytic):
    xy, xx = stats[:, 0], stats[:, 1]
    constant = _bounded_fit(xy.sum(), xx.sum())
    change = analytic - constant
    mixture = _bounded_fit(change @ (xy - constant * xx), (change**2) @ xx)
    return constant, mixture


def _weights(analytic, params):
    constant, mixture = params
    return np.stack((np.ones_like(analytic), analytic, np.full_like(analytic, constant),
                     0.5 * analytic, np.minimum(1.5 * analytic, 1),
                     constant + mixture * (analytic - constant)), axis=-1)


def _loss(stats, weights):
    xy, xx, sample_loss = (stats[..., j, None] for j in range(3))
    return np.maximum(sample_loss - 2 * xy * weights + xx * weights**2, 0)


def _winners(inner_losses):
    means = inner_losses.mean(axis=0)
    winner = 0
    winners = []
    for group in ROUNDS:
        for challenger in group:
            if means[challenger] < means[winner] - 1e-14:
                winner = challenger
        winners.append(winner)
    return np.asarray(winners)


def _nested(days, origins):
    qualified = [o for o in origins if o.score is not None]
    if len(qualified) <= OUTER_DATES:
        raise ValueError("Too few common mature T2 origins for nested validation")
    positions = np.asarray([o.i for o in qualified])
    stats = np.asarray([o.score for o in qualified])
    analytic = np.asarray([o.analytic for o in qualified])
    inner = np.full((len(qualified), len(METHODS)), np.nan)
    inner_first = int(positions[INNER_DATES - 1]) + HORIZON + 1
    for start in range(inner_first, len(days), FOLD):
        fit = np.searchsorted(positions, start - HORIZON)
        lo, hi = np.searchsorted(positions, [start, start + FOLD])
        params = _parameters(stats[:fit], analytic[:fit])
        inner[lo:hi] = _loss(stats[lo:hi], _weights(analytic[lo:hi], params))
    outer_first = int(positions[OUTER_DATES - 1]) + HORIZON + 1
    folds = []
    selected = {}
    scored, asof = [], []
    invalid = 0
    for start in range(outer_first, len(days), FOLD):
        fit = np.searchsorted(positions, start - HORIZON)
        past = inner[:fit]
        past = past[np.isfinite(past[:, 0])]
        if not len(past):
            raise ValueError("Outer fold has no mature inner OOF selection rows")
        winners = _winners(past)
        params = _parameters(stats[:fit], analytic[:fit])
        fold = {"start": days[start], "trained_mature": int(fit), "inner_scored": len(past),
                "fit_label_end": days[positions[fit-1] + HORIZON], "params": params,
                "winners": [METHODS[j] for j in winners], "scored": 0}
        folds.append(fold)
        selected[start] = (winners, params, fold)
    for o in origins:
        if o.i < outer_first:
            continue
        start = outer_first + ((o.i - outer_first) // FOLD) * FOLD
        winners, params, fold = selected[start]
        weights = _weights(np.asarray(o.analytic), params)[winners]
        cov = _covariance(o, weights[-1])
        invalid += not _matrix_valid(cov, np.diag(o.sample))
        asof.append((o, days[start], weights, cov))
        if o.score is not None:
            _, _, sample, diagonal, dcc = o.score
            scores = _loss(np.asarray(o.score), weights)
            losses = np.concatenate(([diagonal, sample, dcc], scores))
            scored.append((o.i, len(o.ids) * (len(o.ids) - 1) // 2, losses))
            fold["scored"] += 1
    if not scored:
        raise ValueError("No mature outer OOF scores")
    final = _winners(inner[np.isfinite(inner[:, 0])])
    params = _parameters(stats, analytic)
    fit = {"folds": folds, "final_round_winners": [METHODS[j] for j in final],
           "global_intensity": params[0], "analytic_mix_weight": params[1],
           "first_mature_origin": days[positions[0]], "last_mature_origin": days[positions[-1]],
           "last_mature_label": days[positions[-1] + HORIZON], "final_fit_origins": len(qualified)}
    # Validate the final refit across all eligible inputs, including origins with an immature label.
    for o in origins:
        intensity = _weights(np.asarray(o.analytic), params)[final[-1]]
        invalid += not _matrix_valid(_covariance(o, intensity), np.diag(o.sample))
    return fit, asof, scored, invalid


def _summarize(days, scored, invalid):
    pos = np.asarray([i for i, _, _ in scored])
    pairs = np.asarray([n for _, n, _ in scored])
    scores = np.stack([loss for _, _, loss in scored])
    names = (*BASELINES, *(f"round_{i}" for i in range(1, 6)))

    def summary(mask):
        values = scores[mask]
        return {"dates": len(values), "pairs": int(pairs[mask].sum()),
                "mse": dict(zip(names, values.mean(axis=0).tolist(), strict=True))}

    gains = np.zeros((pos[-1] - pos[0] + 1, len(BASELINES)))
    weights = np.zeros(len(gains))
    gains[pos-pos[0]] = scores[:, :len(BASELINES)] - scores[:, -1, None]
    weights[pos-pos[0]] = 1
    intervals = {name: {str(block): t2_rank1._interval(gains[:, j], weights, block) for block in BLOCKS}
                 for j, name in enumerate(BASELINES)}
    years = np.asarray([days[i][:4] for i in pos])
    return {"paired": summary(slice(None)), "oof_first": days[pos[0]], "oof_last": days[pos[-1]],
            "gain_over_diagonal": float(np.mean(scores[:, 0] - scores[:, -1])),
            "gain_95_interval": intervals,
            "by_year": {str(y): summary(years == y) for y in np.unique(years)},
            "by_nonoverlapping_offset": {str(k): summary(pos % HORIZON == k)
                                         for k in np.unique(pos % HORIZON)},
            "full_basket": summary(pairs == 55) if np.any(pairs == 55) else None,
            "invalid_covariance_checks": invalid,
            "retained": invalid == 0 and intervals["diagonal_lw"]["60"][0] > 0}


def _acceptance():
    rng = np.random.default_rng(308)
    days = tuple((date(2000, 1, 1) + timedelta(days=i)).isoformat() for i in range(720))
    values = rng.normal(0, 0.01, size=(len(days), 6))
    values[:, 1:] += values[:, :1] * 0.6 + rng.normal(0, 0.01, size=(len(days), 1))
    panel = {"sessions": days, "symbols": ("SPY", "A", "B", "C", "D", "E"),
             "returns": values, "decision_at": days}
    origins, _ = _origins(panel, "2026-01-01")
    fit, _, scores, invalid = _nested(days, origins)
    assert fit["final_fit_origins"] == len(days) - LOOKBACK - HORIZON and invalid == 0
    assert all(fold["fit_label_end"] < fold["start"] for fold in fit["folds"])
    assert len(scores) > 200
    early = origins[0]
    rel, _ = etf._relationship(values, LOOKBACK, panel["symbols"], 0, LOOKBACK, HORIZON, 2, None)
    assert np.allclose(etf._packed(early.diagonal, 2), rel["residual_ledoit_wolf_cov"])
    _, _, _, residual = etf._relationship_fit(values, LOOKBACK, 0, LOOKBACK, 2, None)
    target = etf._correlation(early.diagonal)
    q = target.copy()
    for shock in residual / np.sqrt(np.diag(early.sample)):
        q = ((1 - t2_dcc.ALPHA - t2_dcc.BETA) * target + t2_dcc.ALPHA * np.outer(shock, shock)
             + t2_dcc.BETA * q)
    persist = t2_dcc._FORWARD_PERSISTENCE
    assert np.allclose(early.dcc, etf._correlation(persist * q + (1 - persist) * target))
    shocked = values.copy()
    shocked[LOOKBACK:, 2] += 0.025 * (-1.0) ** np.arange(len(days) - LOOKBACK)
    changed, _ = _origins({**panel, "returns": shocked}, "2026-01-01")
    assert np.array_equal(early.target, changed[0].target) and np.array_equal(early.dcc, changed[0].dcc)
    assert early.score != changed[0].score
    try:
        _origins(panel, "2026-01-02")
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted a cutoff beyond the hard development boundary")
    return {"synthetic_sessions": len(days), "candidate_rounds": len(ROUNDS), "synthetic_scored": len(scores)}


def _write_rows(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as stream:
        for row in rows:
            stream.write(storage.encode(row) + b"\n")


def train(project, config):
    delivery = t2_etf_data.preflight(project, config, returns_only=True)
    if not delivery["ready"]:
        raise ValueError(delivery["missing"])
    spec = {"protocol": PROTOCOL, "cutoff": delivery["cutoff"], "delivery": delivery["delivery_id"],
            "implementation": pipeline._implementation("t2_constant_corr", "t2_etf_data", "t2_etf_models", "t2_dcc"),
            "packages": {name: version(name) for name in ("numpy", "scikit-learn", "pyarrow")}}
    key = storage.digest(spec)
    paths = {role: project.path(role, "development", "t2", VARIANT, key) for role in FILES}
    scope = project.scope("training", "development")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    meter = JobMeter()
    with study.track(scope, "fit", spec) as trial, threadpool_limits(limits=1):
        if all(path.is_dir() for path in paths.values()):
            for role, path in paths.items():
                t2_rank1._verify(path, key, FILES[role])
            created = dict.fromkeys(paths, False)
        else:
            preflight = _acceptance()
            preflight["resources"] = meter.snapshot()
            t2_daynight._resources(project, meter, preflight)
            panel = t2_etf_data.load(project, delivery, returns_only=True)
            days = panel["sessions"]
            origins, coverage = _origins(panel, delivery["cutoff"])
            fit, asof, scored, invalid = _nested(days, origins)
            summary = _summarize(days, scored, invalid)
            summary["coverage"] = {**coverage, "outer_forecastable": len(asof)}
            chosen = fit["final_round_winners"][-1] if summary["retained"] else "diagonal_lw"
            report = {"run": key, "cutoff": delivery["cutoff"], "delivery": delivery["delivery_id"],
                      "evidence": PROTOCOL["evidence"], "retained_method": chosen,
                      "fit": str(paths["training"] / "fit.json"), "evaluation": str(paths["results"] / "summary.json")}
            t2_daynight._resources(project, meter, preflight)

            def save_fit(folder):
                storage.write(folder / "fit.json", {"run": key, "spec": spec, "fit": fit, "coverage": coverage,
                                                     "input_audit": panel["audit"], "preflight": preflight})

            def save_results(folder):
                _write_rows(folder / "asof.jsonl.gz",
                            ({"session": days[o.i], "decision_at": panel["decision_at"][o.i],
                              "horizon_sessions": HORIZON, "unit": "daily_residual_covariance",
                              "fold": fold, "symbols": [panel["symbols"][j] for j in o.ids],
                              "round_intensities": weights.tolist(),
                              "sample_cov": etf._packed(o.sample, 2), "diagonal_lw_cov": etf._packed(o.diagonal, 2),
                              "constant_target_cov": etf._packed(o.target, 2),
                              "selected_round_cov": etf._packed(cov, 2), "dcc_60_corr": etf._packed(o.dcc, 2)}
                             for o, fold, weights, cov in asof))
                _write_rows(folder / "evaluation.jsonl.gz",
                            ({"session": days[i], "label_end": days[i + HORIZON], "pairs": pairs,
                              "mse_diagonal_sample_dcc_then_rounds": losses.tolist()} for i, pairs, losses in scored))
                storage.write(folder / "summary.json", summary)

            build = {"training": save_fit, "results": save_results,
                     "analysis": lambda folder: storage.write(folder / "report.json", report)}
            created = {role: t2_rank1._publish(path, key, FILES[role], build[role]) for role, path in paths.items()}
        trial.result = {"run": key, "fit": str(paths["training"] / "fit.json"),
                        "summary": str(paths["results"] / "summary.json"),
                        "report": str(paths["analysis"] / "report.json")}
    return {**trial.result, "created": created, "attempt": trial.attempt, "resources": meter.snapshot()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acceptance", "train"))
    result = (train(pipeline.LAYOUT, pipeline.CONFIG) if parser.parse_args().action == "train"
              else _acceptance())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

