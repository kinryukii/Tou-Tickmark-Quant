"""Sector-local T3 direction, own-return and relative-return estimators."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import math
from time import perf_counter
import tracemalloc
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .methods import HARD_CUTOFF, PARAMS as SHARED_PARAMS, _utc


CLASSES = ("down", "flat", "up")
OWN_VIEWS = ("base", "enhanced")
VIEWS = (*OWN_VIEWS, "signal_path", "peer_context")
PARAMS = {
    "flat_abs_return": 0.001,
    "minimum_rows_per_direction_class": 5,
    "historical_additive_count": 1,
    "stock_weights": "equal_within_each_industry_and_fit_support",
    "logistic": {"C": 1.0, "solver": "lbfgs", "max_iter": 200, "tol": 1e-6},
    "ridge": {**SHARED_PARAMS["ridge"], "solver": "cholesky"},
    "elastic_net": dict(SHARED_PARAMS["elastic_net"]),
    "shallow_gbr": dict(SHARED_PARAMS["shallow_gbr"]),
    "negative_magnitude_predictions": "clip_to_zero",
}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MICROSECOND = timedelta(microseconds=1)


def classify(outcomes):
    outcome = np.asarray(outcomes)
    limit = PARAMS["flat_abs_return"]
    return np.where(outcome < -limit, 0, np.where(outcome > limit, 2, 1))


def _clock_key(stamp):
    return (stamp - EPOCH) // MICROSECOND


def _clock_iso(key):
    return (EPOCH + timedelta(microseconds=int(key))).isoformat()


@dataclass(frozen=True)
class _Block:
    matrix: np.ndarray | None
    outcomes: np.ndarray
    maturity: np.ndarray
    date_counts: np.ndarray

    def before(self, start):
        return int(self.maturity.searchsorted(start, side="left"))

    def describe(self, size):
        return {
            "rows": size,
            "dates": int(self.date_counts[size - 1]) if size else 0,
            "labels_mature_through": _clock_iso(self.maturity[size - 1]) if size else None,
        }


def _pack_block(items, matrix=None):
    seen = set()
    date_counts = []
    for _, _, day, _, _ in items:
        seen.add(day)
        date_counts.append(len(seen))
    return _Block(
        matrix, np.fromiter((entry[3] for entry in items), dtype=float, count=len(items)),
        np.fromiter((entry[0] for entry in items), dtype=np.int64, count=len(items)),
        np.asarray(date_counts, dtype=np.int32),
    )


def _pack_sector(outcomes):
    historic = None
    blocks, matrices, shapes = {}, {}, {}
    for target, items in outcomes.items():
        items.sort(key=lambda entry: (entry[0], entry[1]))
        labels = _pack_block(items)
        if target == "own":
            historic = labels

        for view in OWN_VIEWS if target == "own" else VIEWS:
            selected = [entry for entry in items if entry[4][view] is not None]
            if not selected:
                continue
            identity = (view, tuple(entry[1] for entry in selected))
            matrix = matrices.get(identity)
            if matrix is None:
                matrix = np.asarray([entry[4][view] for entry in selected], dtype=float)
                if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid T3 feature vectors for {view}")
                if shapes.setdefault(view, matrix.shape[1]) != matrix.shape[1]:
                    raise ValueError(f"Inconsistent T3 feature width for {view}")
                matrix.setflags(write=False)
                matrices[identity] = matrix
            packed = labels if len(selected) == len(items) else _pack_block(selected)
            blocks[view, target] = _Block(matrix, packed.outcomes, packed.maturity, packed.date_counts)
    return historic, blocks


def pack(rows, *, cutoff=HARD_CUTOFF):
    """Prepack admitted rows by sector and target clock for expanding-prefix fits."""
    limit = _utc(cutoff, cutoff=True)
    if limit > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("T3 direction input exceeds the development cutoff")
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    clock = lru_cache(maxsize=2048)(_utc)
    for row in rows:
        industry = row.get("industry")
        if not industry:
            continue
        decision = clock(row["decision_at"])
        if decision >= limit:
            continue
        key = row["sample_id"]
        clocks = {}
        for target, label, available in (("own", "own_return", "own_label_available_at"),
                                         ("relative", "y", "label_available_at")):
            raw_clock = row.get(available)
            outcome = row.get(label)
            if outcome is None:
                continue
            if not raw_clock:
                raise ValueError(f"Observed {target} outcome lacks its label availability: {key}")
            maturity = clock(raw_clock)
            if maturity >= limit:
                continue
            endpoint = clock(row["end_at"])
            if not decision < endpoint <= maturity or not math.isfinite(float(outcome)):
                raise ValueError(f"Invalid {target} label time or value: {key}")
            clocks[target] = (_clock_key(maturity), float(outcome))
        if not clocks:
            continue
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or duplicate T3 direction sample ID: {key}")
        seen.add(key)
        features = {view: row.get(view + "_features") for view in VIEWS}
        if any(values is not None for values in features.values()):
            published = row.get("features_available_at")
            if not published or clock(published) > decision:
                raise ValueError(f"Invalid T3 direction feature availability: {key}")
        day = decision.date().toordinal()
        for target, (maturity, outcome) in clocks.items():
            groups[industry][target].append((maturity, key, day, outcome, features))

    sectors = {industry: _pack_sector(outcomes) for industry, outcomes in sorted(groups.items())}
    return SectorTraining(limit, sectors)


@dataclass
class SectorView:
    own_scaler: StandardScaler | None = None
    relative_scaler: StandardScaler | None = None
    logistic: LogisticRegression | None = None
    ridge: Ridge | None = None
    elastic_net: ElasticNet | None = None
    shallow_gbr: GradientBoostingRegressor | None = None

    def predict(self, features):
        direction, rank = {}, {}
        own_x = self.own_scaler.transform(features) if self.own_scaler is not None else None
        if self.logistic is not None:
            direction["logistic"] = {"probabilities": self.logistic.predict_proba(own_x)}
        if self.ridge is not None:
            positive, negative, direct = self.ridge.predict(own_x).T
            gain, loss = np.maximum(positive, 0), np.maximum(negative, 0)
            direction["double_ridge"] = {"gain": gain, "loss": loss, "return": gain - loss}
            direction["direct_ridge"] = {"return": direct}
        if self.elastic_net is not None:
            relative_x = (own_x if self.relative_scaler is self.own_scaler else
                          self.relative_scaler.transform(features))
            rank["elastic_net"] = self.elastic_net.predict(relative_x)
            rank["shallow_gbr"] = self.shallow_gbr.predict(features)
        return {"direction_predictions": direction, "rank_predictions": rank}


@dataclass
class SectorModel:
    historical_probabilities: tuple[float, ...] | None
    views: dict


@dataclass
class SectorTraining:
    cutoff: datetime
    sectors: dict

    def fit(self, validation_start, *, min_train_dates):
        """Fit each supported view training only on labels mature before validation_start."""
        start = _utc(validation_start, cutoff=True)
        if start > self.cutoff or type(min_train_dates) is not int or min_train_dates < 1:
            raise ValueError("Invalid T3 direction fold start or minimum training dates")
        models, history = {}, {}
        with threadpool_limits(limits=1):
            for industry, (historic, blocks) in self.sectors.items():
                model, report = _fit_sector(historic, blocks, _clock_key(start), min_train_dates)
                if model.historical_probabilities is not None or model.views:
                    models[industry] = model
                history[industry] = report
        return models, history


def _fit_sector(historic, blocks, start, min_dates):
    statistics = {"historical_own": None, "views": {}}
    historical_probabilities = None
    if historic is not None:
        size = historic.before(start)
        counts = np.bincount(classify(historic.outcomes[:size]), minlength=len(CLASSES))
        statistics["historical_own"] = {
            **historic.describe(size), "direction_counts": dict(zip(CLASSES, map(int, counts), strict=True)),
        }
        if size:
            smoothed = counts + PARAMS["historical_additive_count"]
            historical_probabilities = tuple(map(float, smoothed / smoothed.sum()))

    views, transforms = {}, {}
    for (view_name, target), block in blocks.items():
        view_stats = statistics["views"].setdefault(view_name, {})
        size = block.before(start)
        evidence = view_stats[target] = block.describe(size)
        if target == "own":
            categories = classify(block.outcomes[:size])
            counts = np.bincount(categories, minlength=len(CLASSES))
            evidence["direction_counts"] = dict(zip(CLASSES, map(int, counts), strict=True))
        if size < 2 or evidence["dates"] < min_dates:
            evidence["status"] = "insufficient_mature_training"
            continue

        view = views.setdefault(view_name, SectorView())
        features, outcomes = block.matrix[:size], block.outcomes[:size]
        key = (id(block.matrix), size)
        if key not in transforms:
            scaler = StandardScaler()
            transforms[key] = scaler, scaler.fit_transform(features)
        scaler, standardized = transforms[key]
        if target == "own":
            view.own_scaler = scaler
            targets = np.column_stack((np.maximum(outcomes, 0), np.maximum(-outcomes, 0), outcomes))
            view.ridge = Ridge(**PARAMS["ridge"]).fit(standardized, targets)
            if counts.min() >= PARAMS["minimum_rows_per_direction_class"]:
                view.logistic = LogisticRegression(**PARAMS["logistic"]).fit(standardized, categories)
            evidence["logistic"] = "fitted" if view.logistic is not None else "insufficient_direction_classes"
        else:
            view.relative_scaler = scaler
            # Zero is an exact centered solution for a constant target.
            with warnings.catch_warnings():
                if np.ptp(outcomes) == 0:
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                view.elastic_net = ElasticNet(**PARAMS["elastic_net"]).fit(standardized, outcomes)
            view.shallow_gbr = GradientBoostingRegressor(**PARAMS["shallow_gbr"]).fit(features, outcomes)
        evidence["status"] = "fitted"
    return SectorModel(historical_probabilities, views), statistics

def benchmark():
    """Measure fixed synthetic prepacking and verify retained model outputs before real fitting."""
    from io import BytesIO

    import joblib

    rng = np.random.default_rng(12)
    first = datetime(2025, 1, 2, 21, tzinfo=timezone.utc)
    rows = []
    for day in range(52):
        decision = first + timedelta(days=day)
        endpoint = decision + timedelta(days=5)
        for sector in ("A", "B", "C", "D"):
            for asset in range(16):
                features = rng.normal(size=9)
                own = (asset % 4 - 2) * 0.007 + features[0] * 0.0002
                rows.append({
                    "sample_id": f"{day}/{sector}/{asset}", "industry": sector,
                    "decision_at": decision, "end_at": endpoint,
                    "own_label_available_at": endpoint if asset % 7 else endpoint + timedelta(days=1),
                    "label_available_at": endpoint if asset % 5 else endpoint + timedelta(days=2),
                    "own_return": own, "y": own - features[1] * 0.003,
                    "features_available_at": decision, "base_features": features[:5],
                    "enhanced_features": features if asset % 8 else None,
                    "signal_path_features": features[:7], "peer_context_features": features[:6],
                })
    starts = [first + timedelta(days=day) for day in range(18, 61, 6)]

    def snapshot(dataset, start):
        digest = hashlib.sha256()
        cut = _clock_key(start)
        for historic, pools in dataset.sectors.values():
            for block in (historic, *pools.values()):
                size = block.before(cut)
                for values in (block.maturity, block.outcomes, block.date_counts, block.matrix):
                    if values is not None:
                        digest.update(memoryview(values[:size]).cast("B"))
        return digest.hexdigest()

    def matrix_bytes(dataset):
        arrays = {id(block.matrix): block.matrix for _, pools in dataset.sectors.values()
                  for block in pools.values()}
        return sum(array.nbytes for array in arrays.values())

    def repeated():
        payload_bytes, snapshots = 0, []
        for start in starts:
            dataset = pack(rows, cutoff=start)
            payload_bytes += matrix_bytes(dataset)
            snapshots.append(snapshot(dataset, start))
            del dataset
        return payload_bytes, snapshots

    def retained():
        dataset = pack(rows, cutoff=starts[-1])
        return matrix_bytes(dataset), [snapshot(dataset, start) for start in starts]

    def measured(run):
        tracemalloc.start()
        start = perf_counter()
        try:
            payload_bytes, results = run()
            return ({
                "elapsed_seconds": perf_counter() - start, "traced_peak_bytes": tracemalloc.get_traced_memory()[1],
                "materialized_matrix_bytes": payload_bytes,
            }, results)
        finally:
            tracemalloc.stop()

    baseline, baseline_snapshots = measured(repeated)
    optimized, optimized_snapshots = measured(retained)
    if baseline_snapshots != optimized_snapshots:
        raise RuntimeError("T3 retained training blocks differ from repeatedly materialized folds")

    probe = starts[-3]
    a, history_a = pack(rows, cutoff=probe).fit(probe, min_train_dates=10)
    retained_dataset = pack(rows, cutoff=starts[-1])
    b, history_b = retained_dataset.fit(probe, min_train_dates=10)
    if not a or history_a != history_b or a.keys() != b.keys():
        raise RuntimeError("T3 retained training block histories differ")
    buffer = BytesIO()
    joblib.dump(b, buffer)
    buffer.seek(0)
    b = joblib.load(buffer)
    maximum_delta = 0.0
    for key, sector in a.items():
        other = b[key]
        if sector.historical_probabilities != other.historical_probabilities or sector.views.keys() != other.views.keys():
            raise RuntimeError("T3 retained sector probabilities or views differ")
        for view_name, view in sector.views.items():
            features = np.stack([row[view_name + "_features"] for row in rows[1:5]])
            one = view.predict(features)
            two = other.views[view_name].predict(features)
            for name, outputs in one["direction_predictions"].items():
                for output, scores in outputs.items():
                    maximum_delta = max(maximum_delta, float(np.max(np.abs(
                        scores - two["direction_predictions"][name][output]))))
            for name, scores in one["rank_predictions"].items():
                maximum_delta = max(maximum_delta, float(np.max(np.abs(scores - two["rank_predictions"][name]))))
    if not math.isfinite(maximum_delta) or maximum_delta > 1e-12:
        raise RuntimeError("T3 retained block predictions differ after serialization")
    return {
        "kind": "synthetic_prepacking_only",
        "rows": len(rows), "folds": len(starts), "fixed_stock_weights": PARAMS["stock_weights"],
        "repeated_build": baseline, "retained_slices": optimized,
        "identical_training_prefixes": True, "identical_fit_histories": True,
        "serialized_prediction_max_abs_delta": maximum_delta,
    }

