"""Registered two-round T3 daily sector research with independent forecast heads."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from time import perf_counter
import argparse

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import data, methods, pipeline, storage, study
from . import t3_direction, t3_direction_features, t3_expanded_input, t3_refit, t3_tech_refit
from . import t3_latest_challenges as archive
from .resources import JobMeter
from .t3_direction_models import classify, PARAMS as COMMON
from .t3_rank_study import _old_reference, _old_scores, _report

DESIGN = "t3-daily-sector-tech-five-v1"
REFIT = "67c605c1424e7fcb03e23c440eee96ce4db184cb47b249c2dbd3f1ecdbf29f0d"
FAMILIES = ("qrf", "pls", "krr", "knn", "mixed")
RAW_CALIBRATION = ("pls", "krr")
HEADS = ("probability", "up", "down", "relative")
CUTOFF = data.HARD_STOP
ROUNDS = (1, 2)
PARAMS = {"target": "T3", "seed": 271828, "minimum_history_dates": 30,
          "model_options": "two fixed points registered together; no adaptive outer selection",
          "features": "same tech_r2 feature view plus masked 10/20-session strength for every tech family",
          "residual_max_depth": [1, 2], "industrial_max_depth": 2,
          "calibration_minimum_class_rows": 5, "calibration_fallback": "industry frequency",
          "fusion_minimum_dates": 20, "fusion_equal_anchor": 0.10,
          "date_block_lengths": [5, 20, 40], "random_trials": 10000,
          "risk_note": "exploratory; after-cost account and minimum economic effect not established"}


def _parts():
    from . import t3_distribution_models, t3_joint_models, t3_sector_heads, t3_sector_five_evaluation
    return t3_distribution_models, t3_joint_models, t3_sector_heads, t3_sector_five_evaluation


def status(layout, cutoff):
    modules = _parts()
    if cutoff != CUTOFF:
        raise ValueError("This T3 run must use the registered development freeze")
    admitted = t3_refit.status(layout, cutoff)
    design = layout.path("training", "development", "t3", "designs", "daily-sector-tech-five-v1",
                         "T3日频分行业完整设计.html")
    refit = layout.path("analysis", "development", "t3", "refit", REFIT, "report.json")
    completed = storage.read(refit)
    if (completed["status"], completed["cutoff"], completed["identity"]) != ("complete", cutoff, REFIT):
        raise ValueError("The frozen industrial and consumer comparison is incompatible")
    rounds = {}
    for number in ROUNDS:
        rounds[number] = {}
        for fold, plan in admitted["direction"]["folds"].items():
            previous = layout.path("training", "development", "t3", "refit", REFIT,
                                   f"round-{number}", fold, "receipt.json")
            receipt = storage.read(previous)
            if (receipt["start"], receipt["round"], receipt["n"]) != (
                    plan["start"], number, plan["n_validation"]):
                raise ValueError("Prior refit is not on the frozen decision plan")
            rounds[number][fold] = receipt["predictions_sha256"]
    roots = {role: str(layout.path(role, "development", "t3", "sector-five"))
             for role in ("training", "results", "analysis")}
    return {"design_sha256": storage.file_hash(design), "parent": admitted, "roots": roots,
            "previous_refit": REFIT, "previous_refit_report": storage.file_hash(refit),
            "previous_predictions": rounds,
            "models": {m.__name__: getattr(m, "PARAMS", {}) for m in modules},
            "options": {k: list(v) for m in modules for k, v in getattr(m, "OPTIONS", {}).items()}}


def _weights(days):
    _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
    weights = 1. / counts[inverse]
    return weights / weights.mean()


def _scaler():
    return StandardScaler()


def _early(rows, label, start):
    return [r for r in rows if r[label] is not None and r[label] < start]


def _path_values(row):
    signal = row.get("signal_event") or {}
    values = [row["rank_predictions"].get("relative_10"), row["rank_predictions"].get("relative_20")]
    values.extend(signal.get(f) for f in ("signal_direction", "signal_age_sessions", "signal_realized_change",
                                         "signal_realized_relative_change", "prior_other_peers"))
    return tuple(x for v in values for x in (float(v) if v is not None else 0., float(v is not None)))


def _tech(row):
    vector = row.get("tech_r2_features")
    return (*vector, *_path_values(row)[:4]) if vector is not None else None


def _industrial(row, number):
    base = row["base_features"]
    if base is None or number == 1:
        return base
    return (*base, *_path_values(row))


def _training_arrays(rows, start):
    permitted = [r for r in rows if r["_tech"] is not None and (
        r["_own_maturity"] is not None and r["_own_maturity"] < start or
        r["_relative_maturity"] is not None and r["_relative_maturity"] < start)]
    targets = np.full((len(permitted), 6), np.nan)
    for i, row in enumerate(permitted):
        if row["_own_maturity"] is not None and row["_own_maturity"] < start:
            own = row["own_return"]
            targets[i, :3] = np.eye(3)[int(classify([own])[0])]
            targets[i, 3:5] = max(own, 0.), max(-own, 0.)
        if row["_relative_maturity"] is not None and row["_relative_maturity"] < start:
            targets[i, -1] = row["y"]
    return np.asarray([r["_tech"] for r in permitted], dtype=float), targets, np.asarray([r["asset"] for r in permitted]), np.asarray(
        [r["decision_at"][:10] for r in permitted])


def _fit_with_scaler(estimator, x, y, days):
    w = _weights(days)
    model = make_pipeline(_scaler(), estimator)
    with np.errstate(invalid="ignore"):
        model.fit(x, y, standardscaler__sample_weight=w,
                  **{model.steps[-1][0] + "__sample_weight": w})
    if not np.isfinite(model[0].scale_).all():
        raise ValueError("T3 estimator produced a nonfinite feature transform")
    return model


def _tree(number, *, industrial=False):
    return GradientBoostingRegressor(**{
        **COMMON["shallow_gbr"], "max_depth": 2 if industrial else PARAMS["residual_max_depth"][number - 1]})


def _relative_fit(rows, feature, target, minimum, estimator, *, tree=False):
    ready = [(r, x, y) for r in rows if (x := feature(r)) is not None and (y := target(r)) is not None]
    days = [r["decision_at"][:10] for r, _, _ in ready]
    coverage = {"rows": len(ready), "dates": len(set(days))}
    if coverage["dates"] < minimum:
        return None, coverage
    x = [x for _, x, _ in ready]
    y = [y for _, _, y in ready]
    if tree:
        return estimator.fit(x, y, sample_weight=_weights(days)), coverage
    return _fit_with_scaler(estimator, x, y, days), coverage


def _own_reference(rows, start, minimum):
    ready = [r for r in _early(rows, "_own_maturity", start) if r["base_features"] is not None]
    days = [r["decision_at"][:10] for r in ready]
    counts = {"rows": len(ready), "dates": len(set(days))}
    if counts["dates"] < minimum:
        return {}, counts
    x = [r["base_features"] for r in ready]
    y = np.asarray([r["own_return"] for r in ready])
    classes = classify(y)
    estimators = {head: _fit_with_scaler(ElasticNet(**COMMON["elastic_net"]), x, np.maximum(side*y, 0.), days)
                  for head, side in (("up", 1), ("down", -1))}
    if np.bincount(classes, minlength=3).min() >= PARAMS["calibration_minimum_class_rows"]:
        estimators["probability"] = _fit_with_scaler(LogisticRegression(**COMMON["logistic"]), x, classes, days)
    return estimators, counts


def _fit(sectors, prior, start_iso, minimum, cutoff, number, modules):
    dist, joint, sector, _ = modules
    start = methods._utc(start_iso)
    bundle, audit = {}, {}
    bundle["sector"], audit["sector"] = sector.fit(sectors, start_iso, minimum, cutoff, number)
    tech = sectors.get("XLK", ())
    x, y, assets, dates = _training_arrays(tech, start)
    own = np.isfinite(y[:, 0])
    rel = np.isfinite(y[:, -1])
    audit["tech_cohort"] = {"own_rows": int(own.sum()), "relative_rows": int(rel.sum()),
                           "both_rows": int((own & rel).sum()), "own_only_rows": int((own & ~rel).sum()),
                           "relative_only_rows": int((rel & ~own).sum()),
                           "own_dates": len(set(dates[own])), "relative_dates": len(set(dates[rel]))}
    fit_targets = y.copy()
    for mask, columns in ((own, slice(None, 5)), (rel, slice(5, 6))):
        if len(set(dates[mask])) < minimum:
            fit_targets[:, columns] = np.nan
    eligible = np.isfinite(fit_targets).any(axis=1)
    for name in FAMILIES:
        impl = dist if name in dist.OPTIONS else joint
        options = impl.OPTIONS[name]
        option = options[min(number-1, len(options)-1)]
        model = impl.fit(name, x[eligible], fit_targets[eligible], assets[eligible], dates[eligible],
                         option) if eligible.any() else None
        bundle[name] = model
        audit[name] = {"option": option, "detail": getattr(model, "audit", {}) if model is not None
                      else "insufficient_mature_dates"}
    if number == 1:
        bundle["own_reference"], audit["own_reference"] = _own_reference(tech, start, minimum)
    else:
        bundle["own_reference"], audit["own_reference"] = {}, {"reference": "same fold round-1"}
    residual_rows = _early(prior.get("XLK", ()), "_relative_maturity", start)
    def residual(row):
        en = row["rank_predictions"].get("base_elastic_net")
        return row["y"] - en if en is not None else None
    bundle["residual"], audit["residual"] = _relative_fit(
        residual_rows, lambda r: r["_tech"], residual, minimum, _tree(number), tree=True)
    bundle["industry"], audit["sector_relative"] = {}, {}
    for name, rows in sectors.items():
        mature = _early(rows, "_relative_maturity", start)
        if name in ("XLK", None):
            continue
        if number == 1:
            model, statistics = _relative_fit(mature, lambda r: r["base_features"], lambda r: r["y"],
                                             minimum, ElasticNet(**COMMON["elastic_net"]))
            bundle["industry"][name, "date_en"] = model
            audit["sector_relative"][name] = {"date_en": statistics}
        if name == "XLI":
            model, statistics = _relative_fit(mature, lambda r: _industrial(r, number), lambda r: r["y"],
                                             minimum, _tree(number, industrial=True), tree=True)
            bundle["industry"][name, "industrial_path"] = model
            audit["sector_relative"].setdefault(name, {})["industrial_path"] = statistics
    return bundle, audit


def _plain(value):
    if isinstance(value, np.ndarray):
        return list(map(float, value)) if np.isfinite(value).all() else None
    return float(value) if np.isfinite(value) else None


def _frozen(row):
    points = {}
    for name, original in (("strength10", "relative_10"), ("strength20", "relative_20"),
                           ("frozen_en", "base_elastic_net"), ("frozen_tree", "base_shallow_gbr"),
                           ("frozen_three", "frozen_three"), ("frozen_peer_tree", "peer_context_shallow_gbr"),
                           ("frozen_extra_trees", "extra_trees")):
        if (value := row["rank_predictions"].get(original)) is not None:
            points[name] = {"relative": value}
    return points


def _raw(bundle, rows, number, modules):
    dist, joint, sector, _ = modules
    by_sector = defaultdict(list)
    forecast = sector.predict(bundle["sector"], rows)
    output = {}
    for row in rows:
        key = row["sample_id"]
        output[key] = {**_frozen(row), **forecast.get(key, {})}
        by_sector[row["industry"]].append(row)
    tech = [r for r in by_sector.get("XLK", ()) if r["_tech"] is not None]
    if tech:
        x, assets = np.asarray([r["_tech"] for r in tech]), np.asarray([r["asset"] for r in tech])
        for name in FAMILIES:
            if bundle[name] is None:
                continue
            impl = dist if name in dist.OPTIONS else joint
            prediction = impl.predict(bundle[name], x, assets)
            for i, r in enumerate(tech):
                scores = {k: clean for k, values in prediction.items() if (clean := _plain(values[i])) is not None}
                if scores:
                    point = output[r["sample_id"]][name] = scores
                    if name in RAW_CALIBRATION and "probability" in point:
                        point["raw_probability"] = point.pop("probability")
        reference = bundle["own_reference"]
        x_base = [r["base_features"] for r in tech]
        ref = {head: m.predict_proba(x_base) if head == "probability" else np.maximum(m.predict(x_base), 0.)
               for head, m in reference.items()}
        correction = bundle["residual"].predict(x) if bundle["residual"] is not None else None
        for i, r in enumerate(tech):
            points = output[r["sample_id"]]
            ref_score = {k: _plain(v[i]) for k, v in ref.items()}
            en = points.get("frozen_en", {}).get("relative")
            if en is not None:
                points["en_reference"] = dict(ref_score, relative=en)
                if correction is not None:
                    points["residual_tree"] = dict(ref_score, relative=float(en + correction[i]),
                                                   relative_correction=float(correction[i]))
            elif ref_score:
                points["en_reference"] = ref_score
    for (industry, name), model in bundle["industry"].items():
        group = [r for r in by_sector.get(industry, ()) if r["base_features"] is not None]
        if not group or model is None:
            continue
        x = [r["base_features"] if name == "date_en" else _industrial(r, number) for r in group]
        for r, y in zip(group, model.predict(x), strict=True):
            output[r["sample_id"]][name] = {"relative": float(y)}
    return output


def _raw_unit(train, predictions, rows, start, build):
    name = "raw.jsonl"
    def create(work):
        bundle, audit, scores = build()
        weights = work / "models.joblib"
        joblib.dump(bundle, weights, compress=2)
        path = predictions / name
        rows_out = [{"sample_id": r["sample_id"], "methods": scores[r["sample_id"]]} for r in rows]
        storage.publish(predictions, lambda folder: storage.write_lines(folder/name, rows_out))
        if storage.digest(storage.read_lines(path)) != storage.digest(rows_out):
            raise ValueError("Resumed T3 raw predictions differ from the registered calculation")
        storage.write(work/"receipt.json", {"start": start, "rows": len(rows), "audit": audit,
                      "weights_sha256": storage.file_hash(weights), "raw_sha256": storage.file_hash(path)})
    fresh = storage.publish(train, create)
    receipt = storage.read(train/"receipt.json")
    path = predictions/name
    if (receipt["start"], receipt["rows"], receipt["raw_sha256"], receipt["weights_sha256"]) != (
            start, len(rows), storage.file_hash(path), storage.file_hash(train/"models.joblib")):
        raise ValueError("T3 five-family raw fold checksum failed")
    payload = storage.read_lines(path)
    if any(row["sample_id"] != point["sample_id"] for row, point in zip(rows, payload, strict=True)):
        raise ValueError("Raw forecast cohort mismatch")
    return fresh, receipt, payload


def _event_target(row, head):
    if head == "relative":
        return row["y"]
    if row["own_return"] is None:
        return None
    if head == "probability":
        return np.eye(3)[int(classify([row["own_return"]])[0])]
    return max((1. if head == "up" else -1.) * row["own_return"], 0.)


class _Past:
    """Only forecasts from completed earlier folds enter this chronological stack."""
    def __init__(self):
        self.raw = defaultdict(list)
        self.fusion = defaultdict(list)

    def calibrators(self, before):
        result = {}
        for name, records in self.raw.items():
            old = [n for n in records if n[0] < before]
            if not old:
                continue
            _, day, x, cat = zip(*old)
            if (len(set(day)) < PARAMS["fusion_minimum_dates"]
                    or np.bincount(cat, minlength=3).min() < PARAMS["calibration_minimum_class_rows"]):
                continue
            result[name] = LogisticRegression(**COMMON["logistic"]).fit(x, cat, sample_weight=_weights(day))
        return result

    def weights(self, before):
        fitted = {}
        equal = np.full(len(FAMILIES), 1/len(FAMILIES))
        for head, records in self.fusion.items():
            old = [n for n in records if n[0] < before]
            if not old:
                continue
            _, day, members, outcome = zip(*old)
            if len(set(day)) < PARAMS["fusion_minimum_dates"]:
                continue
            p, y, w = np.asarray(members), np.asarray(outcome), _weights(day)
            if head == "probability":
                p, y, w = p.transpose(0, 2, 1).reshape(-1, len(FAMILIES)), y.ravel(), np.repeat(w, 3)
            d = p-y[:, None]
            gram = (d.T*w)@d / w.sum()
            eps = PARAMS["fusion_equal_anchor"] * max(float(np.mean(np.diag(gram))), 1e-12)
            def loss(v):
                return float(v@gram@v + eps*np.sum((v-equal)**2))
            fit = minimize(loss, equal, jac=lambda v: 2*(gram@v + eps*(v-equal)),
                           bounds=[(0., 1.)]*len(equal),
                           constraints={"type": "eq", "fun": lambda v: v.sum()-1., "jac": lambda v: np.ones_like(v)},
                           method="SLSQP", options={"ftol": 1e-12})
            if fit.success and np.isfinite(fit.x).all():
                clipped = np.maximum(fit.x, 0.)
                fitted[head] = clipped / clipped.sum()
        return fitted

    def append(self, row, points):
        own, relative = row["_own_maturity"], row["_relative_maturity"]
        if own is not None:
            cat = int(classify([row["own_return"]])[0])
            for name in RAW_CALIBRATION:
                score = points.get(name, {}).get("raw_probability")
                if score is not None:
                    self.raw[name].append((own, row["decision_at"][:10], score, cat))
        for head in HEADS:
            clock = relative if head == "relative" else own
            values = [points.get(m, {}).get(head) for m in FAMILIES]
            if clock is not None and all(v is not None for v in values):
                if head != "probability" or all(points[m].get("probability_state") != "historical_fallback"
                                               for m in RAW_CALIBRATION):
                    self.fusion[head].append((clock, row["decision_at"][:10], values, _event_target(row, head)))


def _adjust(rows, raw, past, start, number, previous):
    calibrators, learned = past.calibrators(start), past.weights(start)
    refits = {}
    if number == 2 and previous is not None:
        refits = previous
    output = []
    for row, forecast in zip(rows, raw, strict=True):
        points = forecast["methods"]
        if number == 2:
            old = refits.get(row["sample_id"], {})
            for name in ("date_en", "en_reference"):
                if name in old:
                    points[name] = {k: v for k, v in old[name].items() if k != "rank"}
            if "residual_tree" in points and "en_reference" in points:
                points["residual_tree"].update({k: v for k,v in points["en_reference"].items()
                                               if k in ("probability","up","down")})
        if row["industry"] == "XLK":
            for name in RAW_CALIBRATION:
                point = points.get(name, {})
                score = point.get("raw_probability")
                if score is None:
                    continue
                point["probability_state"] = "prior_mature_oof_calibrated" if name in calibrators else "historical_fallback"
                if name in calibrators:
                    point["probability"] = calibrators[name].predict_proba([score])[0].tolist()
                elif points.get("historical", {}).get("probability") is not None:
                    point["probability"] = points["historical"]["probability"]
            for head in HEADS:
                values = [points.get(m, {}).get(head) for m in FAMILIES]
                if any(v is None for v in values):
                    continue
                if head == "probability" and any(points[m].get("probability_state") == "historical_fallback"
                                                for m in RAW_CALIBRATION):
                    continue
                matrix = np.asarray(values)
                avg = matrix.mean(axis=0)
                val = learned.get(head)
                points.setdefault("equal", {})[head] = _plain(avg)
                points.setdefault("learned", {})[head] = _plain(avg if val is None else val@matrix)
            past.append(row, points)
        state = row.get("signal_event") or {}
        meta = {key: row[key] for key in ("asset", "industry", "decision_at", "available_at", "end_at",
                                         "features_available_at", "rank")}
        for key in ("signal_age_sessions","signal_direction","signal_realized_change",
                    "signal_realized_relative_change"):
            meta[key] = state.get(key)
        for name in ("strength10", "strength20"):
            meta[name] = points.get(name, {}).get("relative")
        meta["feature_version"] = "t3-direction-path-and-peer-v1+frozen-etf-prior-bar"
        output.append({"sample_id": row["sample_id"], "cohort": meta, "methods": points})
    pools = defaultdict(list)
    for point in output:
        meta = point["cohort"]
        for name, heads in point["methods"].items():
            if "relative" in heads:
                pools[meta["decision_at"],meta["industry"],name].append(
                    (heads["relative"],meta["asset"],heads))
            if "up" in heads and "down" in heads:
                heads["own"] = heads["up"] - heads["down"]
    for pool in pools.values():
        for position, (_, _, heads) in enumerate(sorted(pool,key=lambda v:(-v[0],v[1])),1):
            heads["rank"] = position
    return output, calibrators, learned


def _write_verified(folder, item, payload):
    target = folder/item
    if not target.exists():
        storage.publish(folder, lambda work: storage.write_lines(work/item, payload))
    if storage.digest(storage.read_lines(target)) != storage.digest(payload):
        raise ValueError("T3 decoded calibrated predictions or decision trace mismatch")
    return storage.file_hash(target)


def _prepare(layout, status_, cutoff):
    loaded, data_id = t3_expanded_input.load(
        layout.data, cutoff, expected_inventory=status_["parent"]["direction"]["daily_inventory"],
        include_unclassified=True)
    context = t3_tech_refit.project(loaded, layout, cutoff)
    frozen = _old_scores(*_old_reference(layout, cutoff))
    def extra(raw, _):
        if raw["benchmark"] == "XLK":
            return t3_tech_refit.features(raw, context)
        if raw["benchmark"] == "XLV":
            g = archive._gam_features(raw, loaded[-1])
            return {"gam_features": g, "gam_features_available_at": raw["decision_at"] if g is not None else None}
        return {}
    rows, calendar, digest, coverage, missing = t3_direction._project(loaded, frozen, enrich=extra)
    context_audit = context.audit
    del loaded, context, frozen
    t3_refit._bounds(rows, cutoff)
    frozen_dir = layout.path("training", "development", "t3", "direction", archive.PARENT)
    windows = archive._windows(status_["parent"]["direction"]["folds"], rows, frozen_dir, cutoff)
    t3_refit._join_challenges(layout, status_["parent"], windows)
    sectors = defaultdict(list)
    for r in rows:
        sectors[r["industry"]].append(r)
        r["_own_maturity"] = methods._utc(r["own_label_available_at"]) if r["own_return"] is not None else None
        r["_relative_maturity"] = methods._utc(r["label_available_at"]) if r["y"] is not None else None
        if r["industry"] == "XLK":
            r["_tech"] = _tech(r)
    return sectors, windows, calendar, digest, data_id, coverage, missing, context_audit


def _bind_previous(layout, admission, windows):
    for number in ROUNDS:
        for fold, rows in windows.items():
            p = layout.path("results", "development", "t3", "refit", REFIT, f"round-{number}", fold, "predictions.jsonl")
            if storage.file_hash(p) != admission["previous_predictions"][number][fold]:
                raise ValueError("Frozen XLI/XLY scores changed")
            for row, pred in zip(rows, storage.read_lines(p), strict=True):
                if row["sample_id"] != pred["sample_id"]:
                    raise ValueError("Frozen action score cohort differs")
                if row["industry"] in ("XLI", "XLY"):
                    row.setdefault("new_scores", {})[number] = pred["scores"]


def _round(layout, windows, sectors, admission, identity, number, previous, cutoff, minimum, meter, modules):
    training = layout.path("training", "development", "t3", "sector-five", identity, f"round-{number}")
    results = layout.path("results", "development", "t3", "sector-five", identity, f"round-{number}")
    clocks = admission["parent"]["direction"]["folds"]
    past, prior, receipts = _Past(), defaultdict(list), {}
    last = next(reversed(windows))
    for fold, rows in windows.items():
        if fold == last:
            break
        for r in rows:
            prior[r["industry"]].append(r)
    fresh_count = 0
    def run_unit(fold, rows, start):
        def fit():
            estimators, audit = _fit(sectors, prior, start, minimum, cutoff, number, modules)
            return estimators, audit, _raw(estimators, rows, number, modules)
        return _raw_unit(training/fold, results/fold/"raw", rows, start, fit)
    clock = perf_counter()
    rep, receipt, _ = run_unit(last, windows[last], clocks[last]["start"])
    fresh_count += int(rep)
    probe = {"fold": last, "elapsed": round(perf_counter()-clock,3), "resources": meter.snapshot(),
             "weight_bytes": (training/last/"models.joblib").stat().st_size}
    archive._progress("representative_fold_complete", round=number, **probe)
    prior.clear()
    for pos, (fold, rows) in enumerate(windows.items(), 1):
        start = clocks[fold]["start"]
        fresh, fit_receipt, raw = run_unit(fold, rows, start)
        fresh_count += int(fresh)
        previous_fold = None
        if previous is not None:
            prior_file = previous/fold/"calibrated"/"forecasts.jsonl"
            previous_fold = {p["sample_id"]: {k:v for k,v in p["methods"].items() if k in ("en_reference","date_en")}
                             for p in storage.read_lines(prior_file)}
        calibrated, _, fusion = _adjust(rows, raw, past, methods._utc(start), number, previous_fold)
        for point in calibrated:
            point["cohort"].update({"fold":fold,"round":number,"evidence":"exploratory_development",
                                    "trial_input":identity})
        fitted_hash = _write_verified(results/fold/"calibrated", "forecasts.jsonl", calibrated)
        receipts[fold] = {"calibrated_sha256": fitted_hash, "raw_sha256": fit_receipt["raw_sha256"], "rows": len(rows),
                          "fusion_by_target": {k: dict(zip(FAMILIES, map(float, v), strict=True)) for k, v in fusion.items()}}
        for r in rows:
            prior[r["industry"]].append(r)
        if pos % 15 == 0:
            archive._progress("walk_forward_checkpoint", round=number, folds=pos, total=len(windows))
    end = methods._utc(cutoff, cutoff=True)
    fresh, terminal, _ = run_unit("final", (), end.isoformat())
    fresh_count += int(fresh)
    if set(joblib.load(training/"final"/"models.joblib")) != {*FAMILIES, "sector", "own_reference", "residual", "industry"}:
        raise ValueError("Final T3 sector bundle failed reload")
    terminal_stacks = past.calibrators(end), past.weights(end)
    stack_folder = training/"terminal-stack"
    storage.publish(stack_folder, lambda folder: joblib.dump(terminal_stacks, folder/"calibration-fusion.joblib"))
    stack_path = stack_folder/"calibration-fusion.joblib"
    check = joblib.load(stack_path)
    if (set(check[0]) != set(terminal_stacks[0]) or set(check[1]) != set(terminal_stacks[1])
            or any(not np.array_equal(v, check[1][k]) for k,v in terminal_stacks[1].items())):
        raise ValueError("Final T3 stack failed validation")
    archive._progress("round_complete", round=number, folds=len(windows), new_units=fresh_count)
    return ({"round": number, "folds": receipts, "model_root": str(training), "result_root": str(results),
             "terminal": terminal, "terminal_stack_sha256": storage.file_hash(stack_path)},
            results, {"new_units": fresh_count, "probe": probe})


def run(layout, config, meter):
    cutoff, minimum = config["development_end_exclusive"], config["first_train_dates"]
    modules = _parts()
    from . import t3_action_refit, t3_rank_evaluation, t3_direction_models, t3_gam, t3_sector_own_evaluation
    admission = status(layout, cutoff)
    spec = {"input": admission, "protocol": {**PARAMS, "design": DESIGN, "minimum_history_dates": minimum,
        "training_rank": t3_direction.TRAIN_RANK, "scoring_rank": t3_direction.TRADE_RANK,
        "clock": "decision after close; next open to fifth session close; maturity strictly before fit",
        "labels": ["own classes −0.001/+0.001 inclusive flat", "max(own,0)", "max(-own,0)", "own-industry"],
        "train_weight": "each sector decision date equal within each label support; frozen models original",
        "common_models": COMMON, "source_hashes": {m.__name__: storage.file_hash(m.__file__) for m in (
            *modules, t3_action_refit, t3_rank_evaluation, t3_direction_models, t3_gam, t3_direction,
            t3_sector_own_evaluation,
            t3_direction_features, t3_tech_refit, t3_expanded_input, t3_refit, methods)},
        "runner": storage.file_hash(__file__)}}
    with study.track(layout.scope("training", "development"), "fit", spec) as trial, threadpool_limits(1):
        archive._progress("registered_and_loading", study=trial.key[:16])
        sectors, windows, calendar, projection, delivery, coverage, missing, context = _prepare(layout, admission, cutoff)
        _bind_previous(layout, admission, windows)
        identity = storage.digest([trial.key, projection, delivery["delivery_id"]])
        archive._progress("development_panel_ready", run=identity, rows=sum(map(len,sectors.values())), folds=len(windows))
        outputs, forecasts, telemetry = [], {}, []
        for number in ROUNDS:
            receipt, points, resources = _round(layout, windows, sectors, admission, identity, number,
                                                 forecasts.get(1), cutoff, minimum, meter, modules)
            outputs.append(receipt)
            forecasts[number] = points
            telemetry.append(resources)
        _, _, _, evaluator = modules
        summary, evidence = evaluator.evaluate(windows, forecasts, sorted(calendar), cutoff)
        folder = layout.path("results", "development", "t3", "sector-five", identity)
        evidence_hash = {k: _write_verified(folder/k, f"{k}.jsonl", v) for k, v in evidence.items()}
        report = layout.path("analysis", "development", "t3", "sector-five", identity, "report.json")
        _report(report, {"status": "complete", "classification": "exploratory_development_exposed",
                         "run": identity, "design": DESIGN, "cutoff": cutoff, "data_id": delivery["delivery_id"],
                         "decision_dates": [min(calendar),max(calendar)], "projection_sha256": projection,
                         "coverage": coverage, "missing": missing, "tech_context": context, "rounds": outputs,
                         "metrics": summary, "evidence_root": str(folder), "evidence_sha256": evidence_hash,
                         "account": admission["parent"]["direction"]["account"]})
        trial.result = {"run": identity, "report": str(report), "rounds": telemetry, "resources": meter.snapshot()}
    return trial.result


def main():
    request = argparse.ArgumentParser(description=__doc__)
    request.add_argument("command", choices=("status", "train"))
    if request.parse_args().command == "status":
        spec = status(pipeline.LAYOUT, pipeline.CUTOFF)
        print(storage.encode({"roots": spec["roots"], "options": spec["options"],
                              "folds": len(spec["parent"]["direction"]["folds"]),
                              "cutoff": pipeline.CUTOFF}).decode())
    else:
        print(storage.encode(run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter())).decode())


if __name__ == "__main__":
    main()
