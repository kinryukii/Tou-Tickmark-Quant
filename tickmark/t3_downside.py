"""T3 five-session downside probabilities from mature forecast errors."""

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import methods, pipeline, storage, study
from . import t3_downside_inputs as inputs, t3_downside_metrics as metrics
from .resources import JobMeter


DESIGN = "t3-five-session-downside-v1"
ENTRY = "python -B -m tickmark.t3_downside train"
REVIEW = "2025-01-01"
THRESHOLDS = np.array(metrics.THRESHOLDS)
SCALES = inputs.VOL_NAMES
MIN_HISTORY = 60
MIN_LOCAL = 20
MIN_GAIN = 0.00001
HISTORY = "history_frequency"
METHODS = (HISTORY, "industry_raw", "industry_ab_raw", "industry_adjusted", "industry_ab_adjusted")
COMPARISONS = (
    (HISTORY, "industry_raw"), (HISTORY, "industry_ab_raw"),
    (HISTORY, "industry_adjusted"), (HISTORY, "industry_ab_adjusted"),
    ("industry_raw", "industry_ab_raw"), ("industry_raw", "industry_adjusted"),
    ("industry_ab_raw", "industry_ab_adjusted"), ("industry_adjusted", "industry_ab_adjusted"),
)
ROUNDS = (
    ("residual weighting", "date_weight", (True, False)),
    ("volatility estimator and five-day floor", "scale_floor", (
        ("sd20", .005), ("sd20", .01), ("ewma20", .005), ("ewma20", .01),
        ("sd60", .005), ("sd60", .01),
    )),
    ("recency half-life in exchange sessions", "half_life", (0, 63, 126, 252)),
    ("industry shrinkage in mature decision days", "local_shrink", (0, 30, 90, 180)),
    ("probability shrinkage to historical frequency", "base_mix", (0., .10, .25, .50)),
)
PROTOCOL = {
    "target": "T3", "design": DESIGN, "target_label": "own total return from next open to fifth close",
    "events": ["return < 0", "return < -0.001"], "centers": ["industry", "industry + frozen 50/50 A/B"],
    "probability": "weighted ECDF of mature OOF residuals divided by their own forecast-time volatility,"
                   " evaluated at (threshold - current center) / current forecast-time volatility",
    "history_frequency": "all mature common-support outcomes, dates equally weighted",
    "raw_control": "same selected recipe and residual archive with volatility scale fixed to one",
    "minimum_mature_dates": MIN_HISTORY, "minimum_local_dates": MIN_LOCAL,
    "five_day_volatility": "sqrt(5) times visible daily volatility, floored before forming residual ratios",
    "decay": "25% full historical weight plus 75% exponential decay",
    "support": "fixed complete volatility support for paired development selection and scoring;"
               " terminal fit admits all eligible rows for its selected scale",
    "rounds": ROUNDS, "selection_cutoff_exclusive": REVIEW,
    "selection": "greedy five-round search; mean zero-threshold Brier across both centers with equal-date"
                 " weights; incumbent wins within minimum gain. Only labels mature before selection cutoff.",
    "minimum_selection_gain": MIN_GAIN, "comparisons": COMPARISONS,
    "folds": "daily forward prediction with strictly earlier mature residuals; frozen recipe throughout 2025",
    "exposure": "previously exposed historical development; 2025 is a locked-recipe development review",
    "scoring": "stock means within date, equally weighted dates; Brier and fixed-bin reliability",
    "reliability_bin_edges": metrics.BIN_EDGES,
    "bootstrap": {"block_sessions": metrics.BLOCK_DAYS, "samples": metrics.BOOTSTRAP_REPEATS, "seed": 173},
}


@dataclass(frozen=True)
class Recipe:
    date_weight: bool = True
    scale_floor: tuple = ("sd20", .005)
    half_life: int = 0
    local_shrink: int = 0
    base_mix: float = 0.


@dataclass
class Panel:
    own: np.ndarray
    centers: np.ndarray
    volatility: np.ndarray
    decision: np.ndarray
    maturity: np.ndarray
    day: np.ndarray
    sector: np.ndarray
    session: np.ndarray

    def block(self, idx):
        return Panel(*(column[idx] for column in vars(self).values()))


def _panel(rows, calendar, limit):
    if not rows:
        raise ValueError("No mature frozen T3 forecast records")
    dates = {d: i for i, d in enumerate(calendar)}
    decision = np.array([r["sample"][2] for r in rows])
    maturity = np.array([r["maturity"] for r in rows])
    day = np.array([r["day"] for r in rows])
    if (np.any(decision >= maturity) or np.any(maturity >= limit)
            or not np.array_equal(decision.astype("U10"), day) or np.any(day[:-1] > day[1:])):
        raise ValueError("T3 downside panel violates chronological development boundaries")
    for value in (decision, maturity):
        if set(value) != {methods._utc(v).isoformat() for v in np.unique(value)}:
            raise ValueError("Expected normalized UTC decision and maturity clocks")
    own = np.array([r["own"] for r in rows], dtype=float)
    centers = np.array([r["centers"] for r in rows], dtype=float)
    volatility = np.array([r["volatility"] for r in rows], dtype=float)
    if (centers.shape != (len(rows), 2) or volatility.shape != (len(rows), len(SCALES))
            or not np.isfinite(own).all() or not np.isfinite(centers).all()):
        raise ValueError("Invalid frozen own-return outcomes, centers or forecast-time volatility")
    return Panel(own, centers, volatility, decision, maturity, day,
                 np.array([r["sample"][5] for r in rows]), np.array([dates[d] for d in day]))


def _sigma(volatility, recipe):
    name, floor = recipe.scale_floor
    if name == "raw":
        return np.ones(len(volatility))
    daily = volatility[:, SCALES.index(name)]
    return np.where(daily >= 0., np.maximum(np.sqrt(5) * daily, floor), np.nan)


def _grids(errors, weights):
    grids = []
    for values in errors.T:
        order = np.argsort(values, kind="stable")
        cumulative = np.r_[0., np.cumsum(weights[order])]
        grids.append((values[order], cumulative / cumulative[-1]))
    return grids


def _fit_state(past, residual, sigma, recipe, origin_session):
    dates, idx, counts = np.unique(past.session, return_inverse=True, return_counts=True)
    if len(dates) < MIN_HISTORY:
        return None
    date_weights = 1. / counts[idx]
    observed = past.own[:, None] < THRESHOLDS
    base_rate = np.average(observed, weights=date_weights, axis=0)
    weights = date_weights.copy() if recipe.date_weight else np.ones(len(idx))
    if recipe.half_life:
        weights *= .25 + .75 * np.exp2(-(origin_session - past.session) / recipe.half_life)
    standardized = residual / sigma[:, None]
    local = {}
    if recipe.local_shrink:
        for group in np.unique(past.sector):
            here = past.sector == group
            local_days = len(np.unique(past.session[here]))
            if local_days >= MIN_LOCAL:
                strength = local_days / (local_days + recipe.local_shrink)
                local[group] = (strength, _grids(standardized[here], weights[here]))
    return {"base_rate": base_rate, "global": _grids(standardized, weights), "local": local,
            "days": len(dates), "rows": len(idx)}


def _cdf(grids, queries):
    return np.stack([np.asarray(mass)[np.searchsorted(values, q, side="left")]
                     for (values, mass), q in zip(grids, queries.transpose(1, 0, 2), strict=True)], axis=1)


def _predict(state, centers, sigma, sector, mix):
    queries = (THRESHOLDS - centers[:, :, None]) / sigma[:, None, None]
    predicted = _cdf(state["global"], queries)
    for group, (strength, grids) in state["local"].items():
        here = sector == group
        if here.any():
            predicted[here] = (1. - strength) * predicted[here] + strength * _cdf(grids, queries[here])
    return (1. - mix) * predicted + mix * np.asarray(state["base_rate"])


def _forecast(panel, recipe, *, through=None):
    probability = np.full((len(panel.own), 2, 2), np.nan)
    frequency = np.full((len(panel.own), 2), np.nan)
    sigma = _sigma(panel.volatility, recipe)
    residual = panel.own[:, None] - panel.centers
    order = np.argsort(panel.maturity, kind="stable")
    ordered_maturity = panel.maturity[order]
    for date in np.unique(panel.day):
        if through is not None and date >= through:
            break
        indices = np.flatnonzero(panel.day == date)
        origin = panel.decision[indices[0]]
        if not np.all(panel.decision[indices] == origin):
            raise ValueError("Expected the same decision timestamp for a daily T3 cross-section")
        history = order[:np.searchsorted(ordered_maturity, origin, side="left")]
        state = _fit_state(panel.block(history), residual[history], sigma[history], recipe, panel.session[indices[0]])
        if state:
            probability[indices] = _predict(state, panel.centers[indices], sigma[indices], panel.sector[indices],
                                            recipe.base_mix)
            frequency[indices] = state["base_rate"]
    return probability, frequency


def _score(panel, probabilities, score_mask):
    scores = (probabilities[score_mask, :, 0] - (panel.own[score_mask, None] < 0.0)) ** 2
    _, day, n = np.unique(panel.day[score_mask], return_inverse=True, return_counts=True)
    by_center = np.average(scores, axis=0, weights=1. / n[day])
    return {"mean_brier": float(by_center.mean()), "brier_by_center": by_center.tolist()}


def _optimize(panel):
    lock = methods._utc(REVIEW, cutoff=True).isoformat()
    current = Recipe()
    scores = {}
    baseline, frequency = _forecast(panel, current, through=REVIEW)
    score_mask = (panel.maturity < lock) & np.isfinite(baseline[:, 0, 0])
    if len(np.unique(panel.day[score_mask])) < MIN_HISTORY:
        raise ValueError("Not enough mature pre-review date blocks for downside recipe selection")
    scores[current] = _score(panel, baseline, score_mask)
    raw = _forecast(panel, replace(current, scale_floor=("raw", 1.)), through=REVIEW)[0]
    anchors = {"unadjusted_residuals": _score(panel, raw, score_mask),
               "historical_frequency": _score(panel, np.repeat(frequency[:, None, :], 2, axis=1), score_mask)}
    evidence = []
    for number, (title, field, options) in enumerate(ROUNDS, 1):
        start = perf_counter()
        candidates = [current, *(replace(current, **{field: value}) for value in options)]
        candidates = list(dict.fromkeys(candidates))
        if field == "base_mix":
            unshrunk, frequency = _forecast(panel, current, through=REVIEW)
        for candidate in candidates:
            if candidate not in scores:
                if field == "base_mix":
                    p = (1. - candidate.base_mix) * unshrunk + candidate.base_mix * frequency[:, None, :]
                else:
                    p = _forecast(panel, candidate, through=REVIEW)[0]
                scores[candidate] = _score(panel, p, score_mask)
        best = min(candidates, key=lambda c: scores[c]["mean_brier"])
        incumbent = current
        if scores[incumbent]["mean_brier"] - scores[best]["mean_brier"] > MIN_GAIN:
            current = best
        evidence.append({"round": number, "change": title, "incumbent": asdict(incumbent),
                         "selected": asdict(current), **scores[current], "elapsed_s": perf_counter() - start,
                         "candidates": [{"recipe": asdict(c), **scores[c]} for c in candidates]})
        print(f"round={number} brier={scores[current]['mean_brier']:.8f} {title}", flush=True)
    return current, evidence, {"rows": int(score_mask.sum()), "days": len(np.unique(panel.day[score_mask])),
                               "baseline_scores": anchors}


def _json_state(state):
    def grids(items):
        return [(v.tolist(), w.tolist()) for v, w in items]
    return {**state, "base_rate": state["base_rate"].tolist(), "global": grids(state["global"]),
            "local": {g: [s, grids(items)] for g, (s, items) in state["local"].items()}}


def _terminal(panel, recipe, origin_session):
    sigma = _sigma(panel.volatility, recipe)
    admissible = np.isfinite(sigma)
    history = panel.block(admissible)
    residual = history.own[:, None] - history.centers
    fitted = _fit_state(history, residual, sigma[admissible], recipe, origin_session)
    raw_recipe = replace(recipe, scale_floor=("raw", 1.))
    raw = _fit_state(history, residual, np.ones(len(residual)), raw_recipe, origin_session)
    if fitted is None or raw is None:
        raise ValueError("Not enough qualified observations for terminal downside fit")
    return {"recipe": asdict(recipe), "adjusted": _json_state(fitted), "raw": _json_state(raw),
            "training_rows": fitted["rows"], "training_days": fitted["days"],
            "latest_label_maturity": str(max(history.maturity)), "thresholds": THRESHOLDS.tolist()}


def predict(model, centers, volatility, sector, *, adjusted=True):
    """Return [row, forecast center, event threshold] probabilities for a frozen model."""
    recipe = Recipe(**model["recipe"])
    if not adjusted:
        recipe = replace(recipe, scale_floor=("raw", 1.))
    sigma = _sigma(np.asarray(volatility), recipe)
    centers = np.asarray(centers)
    if not np.isfinite(centers).all() or not np.isfinite(sigma).all():
        raise ValueError("Missing decision-time forecast center or selected volatility")
    return _predict(model["adjusted" if adjusted else "raw"], centers, sigma, np.asarray(sector), recipe.base_mix)


def _output_rows(rows, forecasts, version):
    for i, row in enumerate(rows):
        yield {**dict(zip(inputs.SAMPLE_KEY, row["sample"], strict=True)),
               "label_available_at": row["maturity"], "fold": row["fold"], "unit": "probability",
               "method_version": version, "target": "T3_OWN_FIVE_SESSION_DOWNSIDE",
               "missing_reason": "" if np.isfinite(forecasts[HISTORY][i]).all() else "insufficient_mature_history",
               "probabilities": {name: p[i].tolist() if np.isfinite(p[i]).all() else None
                                 for name, p in forecasts.items()}}


def _run(layout, cutoff, source_run, direction_run):
    admission = inputs.admit(layout, cutoff, source_run, direction_run)
    folder = Path(__file__).parent
    spec = {"protocol": PROTOCOL, "cutoff": admission.limit, "dependencies": admission.spec,
            "implementation": {p.name: storage.file_hash(p) for p in (
                Path(__file__), folder / "t3_downside_inputs.py", folder / "t3_downside_metrics.py")}}
    with study.track(layout.scope("training", "development"), "fit", spec) as trial, threadpool_limits(1):
        report_path = layout.path("analysis", "development", "t3", DESIGN, trial.key, "report.json")
        if report_path.is_file():
            report = storage.read(report_path)
            for path, expected in report["artifact_sha256"].items():
                if storage.file_hash(path) != expected:
                    raise ValueError("Published T3 downside artifacts failed checksum verification")
            trial.result = {"run": trial.key, "report": str(report_path), "reused": True}
            print(f"reused {trial.key} {report_path}", flush=True)
            return report
        print(f"registered {trial.key}", flush=True)
        meter = JobMeter()
        rows, coverage = inputs.load(layout, admission)
        calendar = coverage.pop("calendar")
        panel = _panel(rows, calendar, admission.limit)
        joint = np.all(np.isfinite(panel.volatility) & (panel.volatility >= 0), axis=1)
        common = panel.block(joint)
        joint_rows = [r for r, valid in zip(rows, joint, strict=True) if valid]
        coverage.update(eligible_own_residual_rows=len(rows), comparable_volatility_rows=len(joint_rows),
                        excluded_incomplete_volatility_rows=int((~joint).sum()), historical_sessions=len(calendar))
        print(f"admitted rows={len(rows)} common={len(joint_rows)} resources={meter.snapshot()}", flush=True)
        recipe, rounds, selection = _optimize(common)
        adjusted, frequency = _forecast(common, recipe)
        raw, raw_frequency = _forecast(common, replace(recipe, scale_floor=("raw", 1.)))
        np.testing.assert_array_equal(frequency, raw_frequency)
        forecasts = dict(zip(METHODS, (frequency, raw[:, 0], raw[:, 1], adjusted[:, 0], adjusted[:, 1]), strict=True))
        three_class = {name: np.array([r.get("three_class", {}).get(name, np.nan) for r in joint_rows])
                       for name in sorted({name for r in joint_rows for name in r.get("three_class", {})})}
        evaluation = metrics.evaluate(common.own, forecasts, common.day, common.sector, COMPARISONS,
                                      three_class=three_class, calendar=calendar)
        model = _terminal(panel, recipe, len(calendar))
        model.update({"run": trial.key, "cutoff_exclusive": admission.limit, "upstream": admission.spec,
                      "volatility_order": list(SCALES), "forecast_centers": PROTOCOL["centers"]})
        training = layout.path("training", "development", "t3", DESIGN, trial.key, "final")
        results = layout.path("results", "development", "t3", DESIGN, trial.key, "oof")
        model_path = training / "model.json"
        prediction_path = results / "predictions.jsonl"
        storage.publish(training, lambda p: storage.write(p / model_path.name, model))
        saved = storage.read(model_path)
        if storage.digest(saved) != storage.digest(model):
            raise ValueError("Published model differs from terminal fit")
        for adjusted_flag in (True, False):
            probe = predict(saved, common.centers[-5:], common.volatility[-5:], common.sector[-5:],
                            adjusted=adjusted_flag)
            if not np.all((0. <= probe) & (probe <= 1.) & (probe[:, :, :1] >= probe[:, :, 1:])):
                raise ValueError("Frozen predictions violate probability or threshold ordering")
        storage.publish(results, lambda p: storage.write_lines(
            p / prediction_path.name, _output_rows(joint_rows, forecasts, trial.key)))
        for actual, expected in zip(methods._read_rows(prediction_path),
                                    _output_rows(joint_rows, forecasts, trial.key), strict=True):
            if actual != expected:
                raise ValueError("Published development predictions differ from forward replay")
        report = {"run": trial.key, "classification": PROTOCOL["exposure"], "protocol": PROTOCOL,
                  "admission": admission.spec, "coverage": coverage, "cutoff_exclusive": admission.limit,
                  "five_rounds": rounds, "selection_coverage": selection, "evaluation": evaluation,
                  "terminal": {key: model[key] for key in ("recipe", "training_rows", "training_days",
                                                             "latest_label_maturity")},
                  "resources": meter.snapshot(), "report_path": str(report_path),
                  "artifact_sha256": {str(p): storage.file_hash(p) for p in (model_path, prediction_path)}}
        storage.atomic_write(report_path, report)
        trial.result = {"run": trial.key, "report": str(report_path)}
        return report


def _acceptance():
    # The exact cut and its nearby values belong on opposite sides of a strict ECDF.
    cuts = np.array([-.001, 0., .01])
    grid = _grids(np.column_stack((cuts, cuts)), np.ones(3))
    state = {"base_rate": [2/3, 1/3], "global": grid, "local": {}}
    p = _predict(state, np.zeros((1, 2)), np.ones(1), np.array(["XLK"]), 0.)
    np.testing.assert_allclose(p, [[[1/3, 0.], [1/3, 0.]]])
    date = np.arange("2024-01-01", "2024-04-01", dtype="datetime64[D]")
    days = date.astype(str)
    clock = np.char.add(days, "T21:05:00+00:00")
    maturity = np.char.add((date + 5).astype(str), "T21:05:00+00:00")
    n = len(days)
    panel = Panel(np.linspace(-.01, .01, n), np.zeros((n, 2)), np.full((n, 3), .02),
                  clock, maturity, days, np.full(n, "XLK"), np.arange(n))
    p, freq = _forecast(panel, Recipe())
    assert np.isfinite(p[65]).all() and np.isnan(p[64]).all()
    raw, raw_freq = _forecast(panel, replace(Recipe(), scale_floor=("raw", 1.)))
    np.testing.assert_array_equal(freq, raw_freq)
    np.testing.assert_allclose(p, raw)
    original = panel.own[60:].copy()
    panel.own[60:] = .8
    unchanged, _ = _forecast(panel, Recipe())
    np.testing.assert_array_equal(p[:66], unchanged[:66])
    panel.own[60:] = original
    fitted = _terminal(panel, Recipe(local_shrink=30, base_mix=.25), n + 5)
    assert fitted["training_rows"] == n and "XLK" in fitted["adjusted"]["local"]
    final = predict(fitted, panel.centers, panel.volatility, panel.sector)
    assert np.isfinite(final).all() and (final[:, :, 0] >= final[:, :, 1]).all()
    print("strict cutoff, mature-date warmup, future perturbation, constant-scale equivalence, and fit passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("acceptance", "train"))
    parser.add_argument("--source-run", default=inputs.SOURCE_RUN)
    parser.add_argument("--direction-run", default=inputs.DIRECTION_RUN)
    args = parser.parse_args()
    if args.command == "acceptance":
        _acceptance()
        return
    report = _run(pipeline.LAYOUT, pipeline.CUTOFF, args.source_run, args.direction_run)
    print(storage.encode({key: report[key] for key in ("run", "report_path", "terminal", "coverage")}).decode())


if __name__ == "__main__":
    main()
