"""Nested historical comparison of five-session T2 split and direct Ridge forecasts."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

from . import t2_etf_models as old


HORIZON = old.HORIZON
WINDOWS = ((1, 2, 5, 20), (1, 2, 3, 5), (1, 5, 10, 20))
SUMMARIES = ("sum", "sum_std", "sum_range")
WEIGHT_HALFLIVES = (None, 1260, 504)
ALPHAS = (old.ALPHA, 1.0, 30.0, 100.0)
CAPS = (None, 0.10, 0.05)
ROUNDS = (("windows", WINDOWS), ("summary", SUMMARIES), ("half_life", WEIGHT_HALFLIVES),
          ("alpha", ALPHAS), ("cap", CAPS))
INNER_FOLDS = 3
PARITY_ATOL = 1e-10


@dataclass(frozen=True)
class Specification:
    windows: tuple = WINDOWS[0]
    summary: str = SUMMARIES[0]
    half_life: int | None = None
    cap: float | None = None


def _labels(returns, opened, closed):
    intraday = np.log(closed) - np.log(opened)
    overnight = np.full_like(intraday, np.nan)
    overnight[1:] = np.log(opened[1:]) - np.log(closed[:-1])
    legacy = old._target(returns, opened, closed)
    legs = np.full((*legacy.shape, 2), np.nan)
    if len(legacy) > HORIZON:
        legs[:-HORIZON, :, 0] = np.lib.stride_tricks.sliding_window_view(
            intraday[1:], HORIZON, axis=0
        ).sum(axis=-1)
        legs[:-HORIZON, :, 1] = np.lib.stride_tricks.sliding_window_view(
            overnight[2:], HORIZON - 1, axis=0
        ).sum(axis=-1)
    available = np.isfinite(legacy) & np.isfinite(legs).all(axis=2)
    legs[~available] = np.nan
    log_total = np.where(available, np.log1p(legacy), np.nan)
    np.testing.assert_allclose(legs.sum(axis=2)[available], log_total[available],
                               rtol=0, atol=PARITY_ATOL)
    return (intraday, overnight), np.dstack((legs, log_total)), legacy


def _features(history, spec):
    if spec.cap is not None:
        history = np.clip(history, -spec.cap, spec.cap)
    values = []
    for lookback in spec.windows:
        total = np.zeros_like(history)
        ready = np.zeros_like(history, dtype=bool)
        extra = np.zeros_like(history)
        if len(history) > lookback:
            windows = np.lib.stride_tricks.sliding_window_view(history[:-1], lookback, axis=0)
            observed = np.isfinite(windows).all(axis=-1)
            ready[lookback:] = observed
            total[lookback:] = np.where(observed, windows.sum(axis=-1), 0)
            if lookback == spec.windows[-1]:
                if spec.summary == "sum_std":
                    extra[lookback:] = np.where(observed, windows.std(axis=-1), 0)
                elif spec.summary == "sum_range":
                    extra[lookback:] = np.where(observed, np.ptp(windows, axis=-1), 0)
        values.append(total)
        if lookback > 1:
            values.append(ready)
        if lookback == spec.windows[-1] and spec.summary != "sum":
            values.append(extra)
    return np.stack(values, axis=-1)


def _linear(moment, indices, output, alpha, count):
    """Solve weighted, centered, standardized Ridge using sufficient statistics."""
    mean = moment[:, 0, indices] / moment[:, :1, 0]
    expected = moment[:, 0, output] / moment[:, 0, 0]
    covariance = moment[:, indices, :][:, :, indices] / moment[:, 0, 0, None, None]
    covariance -= mean[:, :, None] * mean[:, None, :]
    spread = np.sqrt(np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0))
    spread[spread <= 1e-12] = 1
    system = covariance / spread[:, :, None] / spread[:, None, :]
    diagonal = np.arange(len(indices))
    system[:, diagonal, diagonal] += (alpha / count)[:, None]
    rhs = moment[:, indices, output] / moment[:, :1, 0] - mean * expected[:, None]
    coef = np.linalg.solve(system, (rhs / spread)[..., None])[..., 0] / spread
    return coef, expected - np.einsum("ij,ij->i", mean, coef)


class Comparison:
    def __init__(self, panel, cutoff, min_train, fold_dates):
        self.sessions = tuple(panel["sessions"])
        self.symbols = tuple(panel["symbols"])
        self.market = self.symbols.index("SPY")
        self.sectors = np.flatnonzero(np.arange(len(self.symbols)) != self.market)
        self.industries = tuple(self.symbols[i] for i in self.sectors)
        self.min_train = min_train
        self.fold_dates = fold_dates
        returns, opened, closed = old._check(self.sessions, self.symbols, panel["returns"],
                                              panel["adjusted_open"], panel["adjusted_close"], cutoff)
        if opened is None:
            raise ValueError("T2 split labels require adjusted open and close")
        self.history, labels, original = _labels(returns, opened, closed)
        ready = np.zeros_like(returns, dtype=bool)
        ready[1:] = np.isfinite(self.history[0][:-1]) & np.isfinite(self.history[1][:-1])
        self.ready = ready[:, self.sectors] & ready[:, self.market, None]
        self.labels = labels[:, self.sectors]
        self.targets = np.where(np.isfinite(labels[..., 2]), original, np.nan)
        self.targets[:, self.market] = np.nan
        self.original_count = int(np.isfinite(original[:, self.sectors]).sum())
        self.eligible = self.ready & np.isfinite(self.labels[..., 2])
        self.count = np.vstack((np.zeros(len(self.sectors), dtype=np.int64),
                                self.eligible.cumsum(axis=0)))
        self._feature_bank = lru_cache(maxsize=12)(self._make_features)
        self._moment_bank = defaultdict(dict)
        self._inner_loss = lru_cache(maxsize=192)(self._fold_loss)

    def _make_features(self, spec):
        return tuple(_features(history, spec) for history in self.history)

    def design(self, spec, start, stop):
        day, night = self._feature_bank(replace(spec, half_life=None))
        parts = []
        for leg in (day[start:stop], night[start:stop]):
            own = leg[:, self.sectors]
            market = np.broadcast_to(leg[:, self.market, None], own.shape)
            parts.extend((own, market))
        return np.concatenate(parts, axis=-1)

    def moment(self, spec, stop):
        cache = self._moment_bank[spec]
        if stop in cache:
            return cache[stop]
        start = max((key for key in cache if key < stop), default=0)
        design = self.design(spec, start, stop)
        labels = np.nan_to_num(self.labels[start:stop], nan=0.0)
        columns = np.concatenate((np.ones_like(labels[..., :1]), design, labels), axis=-1)
        columns = np.moveaxis(columns, 1, 0)
        weight = self.eligible[start:stop].T.astype(float)
        if spec.half_life is not None:
            age = len(self.sessions) - 1 - np.arange(start, stop)
            weight *= np.exp2(-age / spec.half_life)
        value = columns.transpose(0, 2, 1) @ (columns * weight[..., None])
        if start:
            value += cache[start]
        cache[stop] = value
        if len(cache) > INNER_FOLDS + 3:
            del cache[min(cache)]
        return value

    def fit(self, spec, alphas, stop, minimum):
        active = np.flatnonzero(self.count[stop] >= minimum)
        if not len(active):
            return active, None, None
        moment = self.moment(spec, stop)[active]
        day, night, total = range(moment.shape[-1] - 3, moment.shape[-1])
        all_features = np.arange(1, day)
        day_features, night_features = np.split(all_features, 2)
        count = self.count[stop, active]
        direct = _linear(moment, all_features, total, alphas[0], count)
        day_model = _linear(moment, day_features, day, alphas[1], count)
        night_model = _linear(moment, night_features, night, alphas[1], count)
        return active, (direct, day_model, night_model), (moment, all_features, (day, night), count)

    @staticmethod
    def _predict(design, model):
        coef, intercept = model
        return np.einsum("ijk,jk->ij", design, coef) + intercept

    def _forecast(self, active, models, design, start, end):
        direct, day, night = models
        day_x, night_x = np.split(design, 2, axis=2)
        direct_log = self._predict(design, direct)
        split_log = self._predict(day_x, day) + self._predict(night_x, night)
        ready = self.ready[start:end, active]
        return np.where(ready[..., None], np.expm1(np.stack((direct_log, split_log), axis=-1)), np.nan)

    def _fold_loss(self, spec, alphas, start, end):
        active, models, _ = self.fit(spec, alphas, start - HORIZON, max(2, self.min_train // 2))
        if not len(active):
            return np.zeros(2), 0
        design = self.design(spec, start, end)[:, active]
        forecasts = self._forecast(active, models, design, start, end)
        target = self.targets[start:end, self.sectors[active]]
        valid = np.isfinite(target) & np.isfinite(forecasts).all(axis=-1)
        return np.abs(forecasts[valid] - target[valid, None]).sum(axis=0), int(valid.sum())

    def select(self, before):
        upper = before - HORIZON
        earliest = max(2, self.min_train // 2) + HORIZON
        folds = []
        for _ in range(INNER_FOLDS):
            start = max(earliest, upper - self.fold_dates)
            if start >= upper:
                break
            folds.insert(0, (start, upper))
            upper = start

        def loss(spec, alphas):
            trials = [self._inner_loss(spec, alphas, start, end) for start, end in folds]
            rows = sum(rows for _, rows in trials)
            mae = np.stack([values for values, _ in trials]).sum(axis=0) / rows if rows else None
            return {"rows": rows, "mae": None if mae is None else mae.tolist()}

        def best(trials, index=None):
            def key(trial):
                mae = trial["mae"]
                if mae is None:
                    return float("inf")
                return sum(mae) if index is None else mae[index]

            return min(range(len(trials)), key=lambda i: key(trials[i]))

        spec, alphas, rounds = Specification(), (old.ALPHA, old.ALPHA), []
        for field, values in ROUNDS:
            if field == "alpha":
                trials = [{"value": value, **loss(spec, (value, value))} for value in values]
                alphas = tuple(values[best(trials, i)] for i in range(2))
                winner = alphas
            else:
                trials = [{"value": value, **loss(replace(spec, **{field: value}), alphas)}
                          for value in values]
                winner = values[best(trials)]
                spec = replace(spec, **{field: winner})
            rounds.append({"field": field, "winner": winner, "trials": trials})
        selection = {"specification": spec.__dict__, "alphas": dict(zip(("direct", "split"), alphas)),
                     "inner_folds": [{"first": self.sessions[start], "last": self.sessions[end - 1],
                                      "last_maturity": self.sessions[end - 1 + HORIZON]}
                                     for start, end in folds],
                     "rounds": rounds}
        return spec, alphas, selection

    def parity(self, fitted, alphas, design):
        active, models, (moment, features, (day, night), count) = fitted
        direct = models[0]
        same_x_day = _linear(moment, features, day, alphas[0], count)
        same_x_night = _linear(moment, features, night, alphas[0], count)
        residual = (self._predict(design, same_x_day) + self._predict(design, same_x_night)
                    - self._predict(design, direct))
        return active, np.abs(residual)


def evaluate(panel, *, cutoff="2026-01-01", first_train=252, fold_dates=63, min_train=None,
             fit_final=True):
    """Return aligned historical predictions, fold choices, final fits and identity diagnostics."""
    minimum = first_train if min_train is None else min_train
    if minimum < 2 or first_train <= HORIZON or fold_dates < 1:
        raise ValueError("T2 folds require two fit rows, a five-session purge and positive validation length")
    comparison = Comparison(panel, cutoff, minimum, fold_dates)
    returns = np.asarray(panel["returns"], dtype=float)
    size = len(returns)
    upper = max(0, size - HORIZON)
    predictions = {method: np.full_like(returns, np.nan) for method in ("direct", "split", "legacy")}
    legacy_x = old._lag_features(returns, 2)
    trace = []
    parity = {"rows": 0, "max_abs_log_error": 0.0, "absolute_tolerance": PARITY_ATOL}

    with threadpool_limits(limits=1):
        for start in range(first_train, upper, fold_dates):
            stop = start - HORIZON
            end = min(start + fold_dates, upper)
            spec, alphas, selection = comparison.select(start)
            fitted = comparison.fit(spec, alphas, stop, minimum)
            active, models, _ = fitted
            ids = comparison.sectors[active]
            if len(ids):
                design = comparison.design(spec, start, end)[:, active]
                forecasts = comparison._forecast(active, models, design, start, end)
                predictions["direct"][start:end, ids] = forecasts[..., 0]
                predictions["split"][start:end, ids] = forecasts[..., 1]
                _, residual = comparison.parity(fitted, alphas, design)
                valid = comparison.ready[start:end, active]
                parity["rows"] += int(valid.sum())
                parity["max_abs_log_error"] = max(parity["max_abs_log_error"],
                                                   float(residual[valid].max(initial=0)))
                legacy_spy = legacy_x[:, comparison.market]
                for i, symbol_id in zip(active, ids):
                    x = np.column_stack((legacy_x[:, symbol_id], legacy_spy))
                    ready = np.isfinite(x).all(axis=1)
                    train = np.flatnonzero(ready[:stop] & comparison.eligible[:stop, i])
                    test = np.flatnonzero(ready[start:end] & comparison.ready[start:end, i]) + start
                    if len(train) >= minimum and len(test):
                        model = old._fit_ridge(x[train], comparison.targets[train, symbol_id],
                                               reuse_buffer=True)
                        predictions["legacy"][test, symbol_id] = model.predict(x[test])
            trace.append({"validation_first": comparison.sessions[start],
                          "validation_last": comparison.sessions[end - 1],
                          "latest_permitted_label_maturity": comparison.sessions[start - 1],
                          "training_rows": {comparison.industries[i]: int(comparison.count[stop, i])
                                            for i in active}, "selection": selection})

        selection = {}
        final = {}
        final_rows = {}
        if fit_final:
            spec, alphas, selection = comparison.select(size)
            active, models, _ = comparison.fit(spec, alphas, upper, minimum)
            if len(active):
                for pos, i in enumerate(active):
                    symbol = comparison.industries[i]
                    final_rows[symbol] = int(comparison.count[upper, i])
                    final[symbol] = {name: {"coefficient": coefficient[pos].tolist(),
                                            "intercept": float(intercept[pos])}
                                     for name, (coefficient, intercept) in
                                     zip(("direct", "intraday", "overnight"), models)}
    parity["passed"] = bool(parity["rows"] and parity["max_abs_log_error"] <= PARITY_ATOL)
    if parity["rows"] and not parity["passed"]:
        raise ArithmeticError(f"T2 same-design Ridge predictions violate linear additivity: {parity}")
    coverage = {"mature_original_rows": comparison.original_count,
                "mature_split_label_rows": int(np.isfinite(comparison.targets).sum()),
                "mature_eligible_rows": int(comparison.count[upper].sum()),
                "mature_eligible_by_symbol": dict(zip(comparison.industries,
                                                       comparison.count[upper].astype(int).tolist())),
                "final_rows_by_symbol": final_rows, "final_training_rows": sum(final_rows.values()),
                "latest_mature_session": comparison.sessions[-1] if upper else None}
    return {"predictions": predictions, "targets": comparison.targets, "trace": trace,
            "models": {"specification": selection.get("specification"), "by_symbol": final},
            "selection": selection, "parity": parity, "coverage": coverage}


def model_receipt(models):
    """The model payload consists entirely of JSON-specification and coefficient values."""
    return models


def predict_final(panel, models, *, cutoff="2026-01-01"):
    """Predict from the serialized final fits with the original per-row information clock."""
    comparison = Comparison(panel, cutoff, 2, 1)
    size = len(comparison.sessions)
    forecasts = {name: np.full(comparison.targets.shape, np.nan) for name in ("direct", "split")}
    active = np.array([i for i, symbol in enumerate(comparison.industries) if symbol in models["by_symbol"]])
    if len(active):
        spec = {**models["specification"], "windows": tuple(models["specification"]["windows"])}
        design = comparison.design(Specification(**spec), 0, size)[:, active]
        fitted = [models["by_symbol"][comparison.industries[i]] for i in active]
        estimators = tuple((np.array([model[part]["coefficient"] for model in fitted]),
                            np.array([model[part]["intercept"] for model in fitted]))
                           for part in ("direct", "intraday", "overnight"))
        values = comparison._forecast(active, estimators, design, 0, size)
        for i, name in enumerate(forecasts):
            forecasts[name][:, comparison.sectors[active]] = values[..., i]
    return forecasts
