"""Mature-only T3 sector histories and matched-shrinkage healthcare heads."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from . import t3_direction_models as direction
from . import t3_gam
from .methods import HARD_CUTOFF, _utc


MEDICAL = "XLV"
PARAMS = {
    "classes": direction.CLASSES,
    "flat_abs_return": direction.PARAMS["flat_abs_return"],
    "historical_probability": "empirical frequency by sector, equal dates and then equal mature securities",
    "targets": {"up": "max(own five day total return,0)", "down": "max(-own five day total return,0)"},
    "weights": "equal dates and equal eligible securities per date for scaling and fitting",
    "logistic": {**direction.PARAMS["logistic"], "mean_loss_l2": t3_gam.PARAMS["mean_logloss_l2"]},
    "spline": t3_gam.PARAMS["spline"],
    "min_rows_per_class": direction.PARAMS["minimum_rows_per_direction_class"],
    "probability_comparison": "shrink both heads to the smaller raw L2 distance from same sector prior",
    "ridge": direction.PARAMS["ridge"],
    "round1_features": t3_gam.FEATURES,
    "round2_features": (*t3_gam.FEATURES, "known_signal", "log1p_signal_age", "up_signal",
                        "down_signal", "realized_own", "realized_relative", "known_realized_own",
                        "known_realized_relative", "past_relative_10", "past_relative_20",
                        "known_relative_10", "known_relative_20"),
}

_clock = lru_cache(maxsize=16000)(_utc)


@dataclass(frozen=True)
class History:
    probability: tuple
    up: float
    down: float
    rows: int
    dates: int
    through: str

    def forecast(self):
        return {"probability": list(self.probability), "up": self.up, "down": self.down,
                "own": self.up - self.down, "history_rows": self.rows, "history_dates": self.dates,
                "history_through": self.through}


@dataclass(frozen=True)
class Medical:
    linear_transform: t3_gam._Transform
    spline_transform: t3_gam._Transform | None
    logistic: LogisticRegression | None
    gam: LogisticRegression | None
    magnitude: Ridge


@dataclass(frozen=True)
class Bundle:
    histories: dict
    medical: Medical | None
    round_number: int


def _mature(row, origin):
    decision = _clock(row["decision_at"])
    if decision >= origin or row.get("own_return") is None:
        return False
    end, available = row.get("end_at"), row.get("own_label_available_at")
    if end is None or available is None or not decision < _clock(end) <= _clock(available):
        raise ValueError("Sector own label has invalid endpoint or maturity")
    if _clock(available) >= origin:
        return False
    if not np.isfinite(row["own_return"]):
        raise ValueError("Sector own label is non-finite")
    return True


def _weights(rows):
    dates = Counter(row["decision_at"][:10] for row in rows)
    scale = len(rows) / len(dates)
    return np.asarray([scale / dates[row["decision_at"][:10]] for row in rows]), len(dates)


def _histories(sectors, origin):
    histories, audit = {}, {}
    for name, sector in sectors.items():
        if name in (None, "", "unclassified"):
            continue
        mature = [row for row in sector if _mature(row, origin)]
        evidence = audit[name] = {"own_rows": len(mature), "own_dates": 0}
        if not mature:
            continue
        w, dates = _weights(mature)
        values = np.asarray([row["own_return"] for row in mature])
        categories = direction.classify(values)
        probabilities = np.bincount(categories, weights=w, minlength=3) / w.sum()
        up = np.average(np.maximum(values, 0.), weights=w)
        down = np.average(np.maximum(-values, 0.), weights=w)
        through = max(_clock(row["own_label_available_at"]) for row in mature).isoformat()
        histories[name] = History(tuple(map(float, probabilities)), float(up), float(down), len(mature), dates, through)
        evidence.update(own_dates=dates, own_mature_through=through,
                        classes=dict(zip(direction.CLASSES, map(int, np.bincount(categories, minlength=3)),
                                         strict=True)),
                        without_full_base_features=sum(row.get("base_features") is None for row in mature))
    return histories, audit


def _features(row, round_number):
    values, available = row.get("gam_features"), row.get("gam_features_available_at")
    if values is None:
        values = t3_gam.extract(row.get("base_features"))
        available = row.get("features_available_at")
    if values is None:
        return None
    values = t3_gam._three_features(values)
    if values is None:
        return None
    if available and _clock(available) > _clock(row["decision_at"]):
        raise ValueError("Medical features published after decision")
    if round_number == 1:
        return values
    event, strength = row.get("signal_event") or {}, row.get("rank_predictions", {})
    first, age, side = (event.get(key) for key in ("signal_at", "signal_age_sessions", "signal_direction"))
    known = first is not None and age is not None and side in (-1, 1)
    if known and (_clock(first) > _clock(row["decision_at"]) or age < 0):
        raise ValueError("Medical signal begins after decision")
    optional = (event.get("signal_realized_change") if known else None,
                event.get("signal_realized_relative_change") if known else None,
                strength.get("relative_10"), strength.get("relative_20"))
    own, relative, ten, twenty = optional
    return (*values, float(known), np.log1p(age) if known else 0., float(known and side == 1),
            float(known and side == -1), own or 0., relative or 0., float(own is not None),
            float(relative is not None), ten or 0., twenty or 0., float(ten is not None), float(twenty is not None))


def _weighted_transform(values, weights, *, additive):
    active = np.ptp(values, axis=0) > t3_gam.PARAMS["constant_feature_span"]
    design = values[:, active]
    if design.shape[1] == 0:
        return t3_gam._Transform(active, None, None, 1.), design
    spline = SplineTransformer(**PARAMS["spline"]).fit(design, sample_weight=weights) if additive else None
    basis = spline.transform(design) if spline is not None else design
    divisor = float(np.sqrt(basis.shape[1] / design.shape[1]))
    scaler = StandardScaler().fit(basis, sample_weight=weights)
    transform = t3_gam._Transform(active, spline, scaler, divisor)
    return transform, scaler.transform(basis) / divisor


def _with_intercept_only_for_empty(design):
    # sklearn requires at least one input column; a zero column leaves the regularized slopes at zero.
    return design if design.shape[1] else np.zeros((len(design), 1))


def _fit_medical(rows, origin, minimum, round_number):
    candidates = []
    for row in rows:
        if _mature(row, origin):
            features = _features(row, round_number)
            if features is not None:
                candidates.append((row, features))
    dates = len({row["decision_at"][:10] for row, _ in candidates})
    audit = {"feature_own_rows": len(candidates), "feature_own_dates": dates,
             "direction_status": "insufficient_feature_dates", "magnitude_status": "insufficient_feature_dates"}
    if dates < minimum:
        return None, audit
    selected, inputs = zip(*candidates, strict=True)
    w, _ = _weights(selected)
    values = np.asarray([row["own_return"] for row in selected])
    categories = direction.classify(values)
    class_counts = np.bincount(categories, minlength=3)
    audit["classes"] = dict(zip(direction.CLASSES, map(int, class_counts), strict=True))
    audit["own_mature_through"] = max(_clock(row["own_label_available_at"]) for row in selected).isoformat()
    x = np.asarray(inputs, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Medical features must be finite")
    linear_transform, linear = _weighted_transform(x, w, additive=False)
    linear = _with_intercept_only_for_empty(linear)
    magnitude = Ridge(**PARAMS["ridge"]).fit(linear, np.column_stack(
        (np.maximum(values, 0.), np.maximum(-values, 0.))), sample_weight=w)
    audit["magnitude_status"] = "fitted"
    spline_transform, logistic, gam = None, None, None
    if class_counts.min() >= PARAMS["min_rows_per_class"]:
        options = dict(PARAMS["logistic"])
        mean_loss_penalty = options.pop("mean_loss_l2")
        options["C"] = 1 / (mean_loss_penalty * w.sum())
        spline_transform, spline = _weighted_transform(x, w, additive=True)
        logistic = LogisticRegression(**options).fit(linear, categories, sample_weight=w)
        gam = LogisticRegression(**options).fit(_with_intercept_only_for_empty(spline), categories, sample_weight=w)
        audit.update(direction_status="fitted", effective_C=float(options["C"]))
    else:
        audit["direction_status"] = "insufficient_direction_classes"
    return Medical(linear_transform, spline_transform, logistic, gam, magnitude), audit


# The two rounds share all-sector historical heads and their sample identity.
_HISTORY_CACHE = {}


def fit(sectors, start, minimum, cutoff, round_number):
    origin, limit = _utc(start, cutoff=True), _utc(cutoff, cutoff=True)
    if round_number not in (1, 2) or minimum < 1 or origin > limit or limit > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("Invalid registered sector training round or cutoff")
    if _HISTORY_CACHE.get("sectors") is not sectors:
        _HISTORY_CACHE.clear()
        _HISTORY_CACHE["sectors"] = sectors
    if origin not in _HISTORY_CACHE:
        _HISTORY_CACHE[origin] = _histories(sectors, origin)
    histories, audit = _HISTORY_CACHE[origin]
    with threadpool_limits(limits=1):
        medical, medical_audit = _fit_medical(sectors.get(MEDICAL, ()), origin, minimum, round_number)
    return Bundle(histories, medical, round_number), {"histories": audit, "medical": medical_audit,
                                                    "historical_heads_cached_across_rounds": True}


def _matched(linear, spline, prior):
    first, second = linear - prior, spline - prior
    first_distance, second_distance = np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1)
    distance = np.minimum(first_distance, second_distance)
    weight_linear = np.divide(distance, first_distance, out=np.zeros_like(distance), where=first_distance > 0.)
    weight_spline = np.divide(distance, second_distance, out=np.zeros_like(distance), where=second_distance > 0.)
    return (prior + weight_linear[:, None] * first, prior + weight_spline[:, None] * second,
            weight_linear, weight_spline, distance)


def predict(bundle, rows):
    if bundle is None:
        return {}
    output, selected, inputs = {}, [], []
    for row in rows:
        name, sample = row["industry"], row["sample_id"]
        history = bundle.histories.get(name)
        if history is None:
            continue
        output[sample] = {"historical": history.forecast()}
        if name == MEDICAL and bundle.medical is not None:
            inputs_for_row = _features(row, bundle.round_number)
            if inputs_for_row is not None:
                selected.append(sample)
                inputs.append(inputs_for_row)
    if not inputs:
        return output

    model, values = bundle.medical, np.asarray(inputs, dtype=float)
    linear_design = _with_intercept_only_for_empty(model.linear_transform.apply(values))
    magnitudes = np.maximum(model.magnitude.predict(linear_design), 0.)
    for sample, (up, down) in zip(selected, magnitudes, strict=True):
        output[sample]["health_ud"] = {"up": float(up), "down": float(down), "own": float(up - down)}
    if model.logistic is None:
        return output

    spline_design = _with_intercept_only_for_empty(model.spline_transform.apply(values))
    raw_linear, raw_spline = model.logistic.predict_proba(linear_design), model.gam.predict_proba(spline_design)
    prior = np.asarray(bundle.histories[MEDICAL].probability)
    matched_linear, matched_spline, weight_linear, weight_spline, distance = _matched(raw_linear, raw_spline, prior)
    for index, sample in enumerate(selected):
        for key, raw, shrunk, weight in (
            ("health_linear", raw_linear, matched_linear, weight_linear),
            ("health_gam", raw_spline, matched_spline, weight_spline),
        ):
            output[sample][key] = {"probability": shrunk[index].tolist(), "raw_probability": raw[index].tolist(),
                                   "shrink_weight": float(weight[index]), "prior_distance": float(distance[index])}
    return output

