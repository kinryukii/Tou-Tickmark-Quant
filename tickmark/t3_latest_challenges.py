"""Scoped T3 GAM, industrial tree and consumer tail-loss walk-forward experiments."""
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import islice
from statistics import mean, pstdev
from time import perf_counter
import hashlib
import json
import sys
import tracemalloc

from . import data, methods, storage, study, t3_direction, t3_expanded_input
from . import t3_direction_calibration as calibration
from . import t3_rank_evaluation as paired
from . import t3_consumer_tail, t3_gam, t3_industrial_trees
from .t3_rank_study import FROZEN_RUN, _old_reference, _old_scores, _report

DESIGN = "historical-t3-additive-industrial-tail-v1"
PARENT = "0490edd77e9ff8e7b4cc4c0f55a2bf85f8d9284a2e42fabb23bad4aa63b8f1e3"
QKEYS = ("gam", "linear_three_offset", "restricted_historical", "full_historical", "original_logistic")
SECTORS = frozenset(("XLC", "XLF", "XLI", "XLK", "XLV", "XLY"))
TRAIN_RANK, TRADE_RANK = t3_direction.TRAIN_RANK, t3_direction.TRADE_RANK
_CALIBRATION_SETS = ("gam", "linear_three_offset", "original_logistic")


def _progress(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)


def _copy(row):
    event = {k: row.get(k) for k in ("signal_at", "signal_age_sessions",
                                    "signal_directional_realized_relative_change")} if row.get("signal_at") else None
    out = {k: row.get(k) for k in ("sample_id", "asset", "rank", "decision_at", "end_at",
            "features_available_at", "own_label_available_at", "label_available_at",
            "own_return", "y", "base_features", "peer_context_features", "enhanced_features")}
    out.update(industry=row["benchmark"], signal_event=event, rank_predictions={
        "relative_10": row["strength10"], "relative_20": row["strength20"]})
    return out


def _eligible(row):
    return row["benchmark"] in SECTORS and 1 <= row["rank"] <= TRAIN_RANK


class Prefix:
    """Chronologically indexed references. Each fold iterates a view of its mature rows."""
    def __init__(self, rows, time_field, value_field):
        ready = (row for row in rows if row[value_field] is not None)
        self.rows = tuple(sorted(ready, key=lambda row: (row[time_field], row["sample_id"])))
        self.times = tuple(row[time_field] for row in self.rows)

    def before(self, start):
        return islice(self.rows, bisect_left(self.times, start))


def _benchmarks():
    def source():
        for i in range(30000):
            day = f"2025-{i//2500+1:02}-01"
            yield dict(benchmark=("XLK", "XLI", "XLY", "XLB", "XLU", "XLRE")[i%6],
                       rank=i%300+1, asset=str(i), sample_id=str(i), decision_at=day,
                       own_label_available_at=day, label_available_at=day, own_return=i/1e5,
                       y=i/7e5, strength10=.01, strength20=.02,
                       base_features=(0.,)*8, peer_context_features=(0.,)*16, enhanced_features=(0.,)*34)

    def measure(builder, verify):
        from statistics import median
        seconds, peaks = [], []
        for _ in range(3):
            tracemalloc.start()
            started = perf_counter()
            try:
                result = builder()
                seconds.append(perf_counter() - started)
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
            del result
        count, checksum = verify()
        return {"seconds": median(seconds), "peak_python_bytes": int(median(peaks)),
                "n": count, "digest": checksum}

    def fingerprint(rows):
        h = hashlib.sha256()
        count = 0
        for row in rows:
            count += 1
            h.update(storage.encode(row))
        return count, h.hexdigest()

    def eager():
        full = [_copy(row) for row in source()]
        return [r for r in full if r["industry"] in SECTORS and r["rank"] <= TRAIN_RANK]

    def selected():
        return [_copy(row) for row in source() if _eligible(row)]

    one, two = (measure(builder, lambda b=builder: fingerprint(b())) for builder in (eager, selected))
    evidence = [{"round": 1, "experiment": "scope_before_projection", "baseline": one, "optimized": two}]
    stock = tuple(source())
    starts = [f"2025-{month:02}-{day:02}" for month in range(1, 13) for day in (1, 5, 10, 15, 20, 25)]

    def fold_fingerprint(windows):
        h, count = hashlib.sha256(), 0
        for window in windows:
            h.update(b"|")
            for row in window:
                h.update(row["sample_id"].encode() + b",")
                count += 1
        return count, h.hexdigest()

    def rebuild():
        return (sorted([r for r in stock if r["own_label_available_at"] < start],
                       key=lambda r: (r["own_label_available_at"], r["sample_id"])) for start in starts)

    def prefix():
        indexed = Prefix(stock, "own_label_available_at", "own_return")
        return (indexed.before(start) for start in starts)

    one, two = (measure(lambda b=builder: sum(sum(1 for _ in window) for window in b()),
                        lambda b=builder: fold_fingerprint(b())) for builder in (rebuild, prefix))
    evidence.append({"round": 2, "experiment": "reused_maturity_prefix", "baseline": one, "optimized": two})
    for item in evidence:
        before, after = item["baseline"], item["optimized"]
        _progress("optimization_measured", **item)
        if (before["digest"], before["n"]) != (after["digest"], after["n"]):
            raise ValueError("Optimization changed projected rows or fold training support")
        if not (after["seconds"] < before["seconds"] and after["peak_python_bytes"] < before["peak_python_bytes"]):
            raise ValueError(f"Optimization round {item['round']} requires lower time and measured peak memory")
    return evidence


def status(layout, cutoff):
    _old_reference(layout, cutoff)
    report = layout.path("analysis", "development", "t3", "direction", PARENT, "report.json")
    frozen = storage.read(report)
    if frozen["status"] != "complete" or frozen["fold_count"] != 76 or frozen["cutoff"] != cutoff:
        raise ValueError("Incompatible predecessor T3 fold plan")
    root = layout.path("training", "development", "t3", "direction", PARENT)
    plans = {}
    for i in range(1, frozen["fold_count"] + 1):
        name = f"fold-{i:04d}"
        r = storage.read(root / name / "receipt.json")
        if methods._utc(r["start"]) >= methods._utc(cutoff, cutoff=True):
            raise ValueError("Parent fold begins outside development")
        plans[name] = {k: r[k] for k in ("start", "predictions_sha256", "n_validation")}
    if sorted(plans, key=lambda n: plans[n]["start"]) != list(plans):
        raise ValueError("Parent folds are out of order")
    return {"cutoff": cutoff, "design": DESIGN, "parent": PARENT, "folds": plans,
            "parent_report_sha256": storage.file_hash(report), "frozen_ensemble": FROZEN_RUN,
            "training_rank": TRAIN_RANK, "evaluation_rank": TRADE_RANK,
            "daily_inventory": t3_expanded_input.inventory(layout.data, cutoff),
            "account": data.preflight(layout.data, cutoff=cutoff)}


def _gam_features(raw, prices):
    if raw["base_features"] is not None:
        return t3_gam.extract(raw["base_features"])
    clock = raw["decision_at"]
    index = prices.index[clock[:10]]
    if index < 20:
        return None
    try:
        bars = [data._asof(prices, raw["asset"], day, clock) for day in prices.days[index-20:index+1]]
        if bars[0]["tri_segment"] != bars[-1]["tri_segment"]:
            return None
        returns = [data.total_return(a["tri_close"], b["tri_close"]) for a, b in zip(bars, bars[1:])]
        return (data.total_return(bars[-6]["tri_close"], bars[-1]["tri_close"]), pstdev(returns),
                data.total_return(bars[-2]["tri_close"], bars[-1]["tri_open"]))
    except LookupError:
        return None


def _project(loaded, old):
    rows, counts, digest = [], Counter(), hashlib.sha256()
    prices = loaded[-1]
    for raw in t3_direction.features.iter_rows(loaded):
        if not _eligible(raw):
            continue
        row = _copy(raw)
        score = old.get(row["sample_id"])
        if score is not None and score[1] != row["y"]:
            raise ValueError("Frozen ensemble label mismatch")
        row["rank_predictions"]["frozen_three"] = score[0] if score else None
        x = _gam_features(raw, prices)
        row["gam_features"] = x
        row["gam_features_available_at"] = row["decision_at"] if x is not None else None
        counts[row["industry"]] += 1
        if row["industry"] != "XLI":
            row["peer_context_features"] = None
        if row["industry"] != "XLY":
            row["enhanced_features"] = None
        digest.update(storage.encode(row) + b"\n")
        rows.append(row)
    return rows, digest.hexdigest(), dict(counts)


def _windows(plans, rows, parent, cutoff):
    scoped = {row["sample_id"]: row for row in rows if row["rank"] <= TRADE_RANK}
    seen = set()
    out = {}
    for name, spec in plans.items():
        path = parent / name / "predictions.jsonl"
        if storage.file_hash(path) != spec["predictions_sha256"]:
            raise ValueError("Frozen fold forecast checksum mismatch")
        matched = []
        count = 0
        for forecast in storage.read_lines(path):
            count += 1
            key = forecast["sample_id"]
            row = scoped.get(key)
            if row is None:
                continue
            if key in seen or not spec["start"] <= row["decision_at"] < cutoff:
                raise ValueError("Frozen fold forecast appears more than once or before its origin")
            seen.add(key)
            row["old_logistic"] = forecast["direction_predictions"].get("base_logistic", {}).get("probabilities")
            row["old_historical"] = forecast.get("historical_probabilities")
            row["rank_predictions"].update(forecast["rank_predictions"])
            matched.append(row)
        if count != spec["n_validation"]:
            raise ValueError("Frozen fold is incomplete")
        out[name] = matched
    first = next(iter(plans.values()))["start"]
    if seen != {sample_id for sample_id, row in scoped.items() if row["decision_at"] >= first}:
        raise ValueError("Scoped validation support differs from the frozen fold population")
    return out


def _fit_new(gam, xli, xly, start, minimum, cutoff):
    gm, gh = gam.fit(start, min_train_dates=minimum)
    data_xli = [r for r in xli.before(start) if r["peer_context_features"] is not None]
    extra = (t3_industrial_trees.fit(data_xli, validation_start=start)
             if len({r["decision_at"][:10] for r in data_xli}) >= minimum else None)
    tail = t3_consumer_tail.fit_fold(xly.before(start), start, cutoff=cutoff)
    return {"gam": gm, "industrial": extra, "tail": tail}, {
        "gam": gh, "industrial_train_rows": len(data_xli),
        "industrial_mature_through": max((r["label_available_at"] for r in data_xli), default=None),
        "tail": tail.audit,
    }


def _forecast(bundle, rows):
    import numpy as np
    out = {r["sample_id"]: {"sample_id": r["sample_id"]} for r in rows}
    sectors = defaultdict(list)
    for r in rows:
        sectors[r["industry"]].append(r)
    for industry, group in sectors.items():
        gm = bundle["gam"].get(industry)
        use = [r for r in group if r["gam_features"] is not None]
        if gm is not None and use:
            guess = gm.predict(np.asarray([r["gam_features"] for r in use], dtype=float))
            for i, row in enumerate(use):
                out[row["sample_id"]]["prob"] = {m: values[i].tolist() for m, values in guess.items()}
        if industry == "XLI" and bundle["industrial"] is not None:
            use = [r for r in group if r["peer_context_features"] is not None]
            if use:
                results = bundle["industrial"].predict(np.asarray([r["peer_context_features"] for r in use]))
                for i, row in enumerate(use):
                    out[row["sample_id"]]["rank"] = {m: float(values[i]) for m, values in results.items()}
        if industry == "XLY":
            for sample, preds in bundle["tail"].predict(group).items():
                out[sample]["tail"] = preds
    return out.values()


def _unit(folder, start, rows, fit):
    import joblib
    def create(work):
        bundle, audit = fit(start)
        weights, predictions = work / "models.joblib", work / "forecasts.jsonl"
        joblib.dump(bundle, weights, compress=3)
        storage.write_lines(predictions, _forecast(bundle, rows))
        storage.write(work / "receipt.json", {"start": start, "n": len(rows), "audit": audit,
                      "weights": storage.file_hash(weights), "predictions": storage.file_hash(predictions)})
    created = storage.publish(folder, create)
    r = storage.read(folder / "receipt.json")
    p, w = folder / "forecasts.jsonl", folder / "models.joblib"
    if (r["start"], r["n"], r["weights"], r["predictions"]) != (
            start, len(rows), storage.file_hash(w), storage.file_hash(p)):
        raise ValueError("Saved challenge fold differs from its registered cohort or checksum")
    predictions = list(storage.read_lines(p))
    if any(a["sample_id"] != b["sample_id"] for a, b in zip(rows, predictions, strict=True)):
        raise ValueError("Challenge prediction row identity differs from frozen sample")
    return r, predictions, bool(created)


def _merge(rows, forecasts, historic, start):
    calibrators = historic.fit(start)
    for row, score in zip(rows, forecasts, strict=True):
        out = score.get("prob", {})
        if row["old_logistic"] is not None:
            out["original_logistic"] = row["old_logistic"]
        direction = {key: {"probabilities": value} for key, value in out.items()
                     if key in _CALIBRATION_SETS}
        calibrated = calibration.apply(direction, calibrators.get(row["industry"], {}))
        row["prob_raw"] = out
        row["prob_calibrated"] = {
            key: calibrated[key + "_calibrated"]["probabilities"] if key in _CALIBRATION_SETS else value
            for key, value in out.items() if key not in _CALIBRATION_SETS or key + "_calibrated" in calibrated
        }
        row["direction_predictions"] = direction
        historic.remember(row)
        row["rank_predictions"].update(score.get("rank", {}))
        row["tail_predictions"] = score.get("tail", {})


def _prob_report(rows, calendar):
    import numpy as np
    names = ("raw_common", "raw_on_calibration_support", "calibrated_common", "gam_vs_history_available")
    data_by_sector = {name: defaultdict(list) for name in names}
    for row in rows:
        y = row["own_return"]
        if y is None:
            continue
        down_flat_up = int(y > 0.001) - int(y < -0.001) + 1
        raw = row.get("prob_raw", {})
        cal = row.get("prob_calibrated", {})
        industry, day = row["industry"], row["decision_at"][:10]
        matched = all(m in cal and m in raw for m in QKEYS)
        if all(m in raw for m in QKEYS):
            data_by_sector["raw_common"][industry].append((day, down_flat_up, raw))
        if matched:
            data_by_sector["raw_on_calibration_support"][industry].append((day, down_flat_up, raw))
            data_by_sector["calibrated_common"][industry].append((day, down_flat_up, cal))
        if {"gam", "full_historical"} <= raw.keys():
            data_by_sector["gam_vs_history_available"][industry].append((day, down_flat_up, raw))
    result = {}
    for name, by_sector in data_by_sector.items():
        chosen = QKEYS if name != "gam_vs_history_available" else ("gam", "full_historical")
        daily_delta = {}
        sectors = {}
        for sector, cohort in sorted(by_sector.items()):
            estimates = {}
            classes = np.asarray([a for _, a, _ in cohort])
            actual = np.eye(3)[classes]
            loss = {}
            for method in chosen:
                p = np.asarray([prob[method] for _, _, prob in cohort], dtype=float)
                if (not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1)):
                    raise ValueError("Invalid direction probabilities")
                loss[method] = np.sum((p-actual) ** 2, axis=1)
                bands = {}
                for i, target in enumerate(("down", "flat", "up")):
                    memberships = np.minimum((p[:, i] * 5).astype(int), 4)
                    stats = []
                    for bin in range(5):
                        member = memberships == bin
                        n = int(np.sum(member))
                        if n:
                            stats.append({"bin": [bin/5, (bin+1)/5], "count": n,
                                          "predicted": float(p[member, i].mean()),
                                          "observed": float(actual[member, i].mean())})
                    bands[target] = stats
                estimates[method] = {"brier": float(loss[method].mean()), "reliability": bands}
            delta = loss["full_historical"] - loss["gam"]
            by_day = defaultdict(list)
            for (day, _, _), value in zip(cohort, delta, strict=True):
                by_day[day].append(float(value))
            daily_delta[sector] = {day: mean(v) for day, v in by_day.items()}
            sectors[sector] = {
                "matched_stock_days": len(cohort), "matched_decision_dates": len(by_day),
                "brier_history_minus_gam_stock_equal": float(delta.mean()),
                "brier_history_minus_gam_date_equal": mean(daily_delta[sector].values()),
                "scores": estimates,
            }
        path = [[d.get(day, float("nan")) for d in daily_delta.values()] for day in calendar]
        result[name] = {"by_industry": sectors, "paired_date_block_ci95_family": paired._bands(path, tuple(daily_delta))
                       if daily_delta else {}}
    return result


def _audit_labels(bundle, rows, terminal):
    import numpy as np
    sample = {}
    for row in rows:
        if row["industry"] not in sample and row["gam_features"] is not None:
            sample[row["industry"]] = row
    count = 0
    for industry, mdl in bundle["gam"].items():
        forecast = mdl.predict(np.asarray([sample[industry]["gam_features"]], float))
        if not forecast or any(not np.isfinite(points).all() for points in forecast.values()):
            raise ValueError("Reloaded additive probability model failed")
        count += int("gam" in forecast)
    if bundle["industrial"] is None:
        raise ValueError("Missing terminal industrial weights")
    a = next(r for r in rows if r["industry"] == "XLI" and r["peer_context_features"] is not None)
    extra = bundle["industrial"].predict(np.asarray([a["peer_context_features"]]))
    b = next(r for r in rows if r["industry"] == "XLY" and r["enhanced_features"] is not None)
    tail = bundle["tail"]
    if tail.scaler is None or tail.quantile is None or tail.ridge is None:
        raise ValueError("Missing terminal consumer-loss weights")
    x = tail.scaler.transform(np.asarray([b["enhanced_features"]], float))
    numeric_probe = (tail.quantile.predict(x)[0], tail.ridge.predict(x)[0], tail.audit["historical_q90"])
    if not extra or any(not np.isfinite(v).all() for v in extra.values()) or not np.isfinite(numeric_probe).all():
        raise ValueError("Reloaded industrial or consumer model failed")
    return {"gam_industries": count, "industrial_models": len(extra), "consumer_models": 2,
            "terminal_checksum": terminal["weights"]}


def run(layout, config, meter):
    import joblib
    cutoff = config["development_end_exclusive"]
    minimum = config["first_train_dates"]
    admitted = status(layout, cutoff)
    optimizations = _benchmarks()
    spec = {
        "input": admitted,
        "protocol": {"target": "T3", "design": DESIGN, "minimum": minimum, "gam": t3_gam.PARAMS,
                     "industrial": t3_industrial_trees.PARAMS, "tail": t3_consumer_tail.PARAMS,
                     "calibration": calibration.RULES,
                     "registered_holdouts": {"cutoff": cutoff, "trade_rank": TRADE_RANK, "train_rank": TRAIN_RANK},
                     "source_code": {m.__name__: storage.file_hash(m.__file__) for m in
                                     (data, t3_direction.features, t3_expanded_input, t3_gam,
                                      t3_industrial_trees, t3_consumer_tail, calibration, paired)},
                     "runner": storage.file_hash(__file__)},
    }
    scope = layout.scope("training", "development")
    with study.track(scope, "fit", spec) as trial:
        _progress("scoped_input_projection", registered=trial.key[:12])
        loaded, daily = t3_expanded_input.load(layout.data, cutoff, expected_inventory=admitted["daily_inventory"],
                                              include_unclassified=True)
        previous = _old_scores(*_old_reference(layout, cutoff))
        rows, source, coverage = _project(loaded, previous)
        sessions = [day for day in sorted(loaded[2]) if loaded[0]["first_decision"] <= day <= loaded[0]["last_decision"]]
        del loaded, previous
        old = layout.path("training", "development", "t3", "direction", PARENT)
        windows = _windows(admitted["folds"], rows, old, cutoff)
        gam = t3_gam.pack(rows, cutoff=cutoff)
        xli = Prefix((r for r in rows if r["industry"] == "XLI"), "label_available_at", "y")
        xly = Prefix((r for r in rows if r["industry"] == "XLY" and r["own_return"] is not None and r["own_return"] < 0),
                     "own_label_available_at", "own_return")
        identity = storage.digest([trial.key, source, daily["delivery_id"]])
        root = layout.path("training", "development", "t3", "challenges", identity)
        root.mkdir(parents=True, exist_ok=True)
        fit = lambda start: _fit_new(gam, xli, xly, start, minimum, cutoff)

        last = next(reversed(windows))
        t = perf_counter()
        rep, _, new = _unit(root / last, admitted["folds"][last]["start"], windows[last], fit)
        probe = {"fold": last, "seconds": round(perf_counter()-t, 3), "validation_stock_days": rep["n"],
                 "resources": meter.snapshot()}
        _progress("representative_fold_complete", **probe)
        historic = calibration.History()
        fitted = int(new)
        all_rows = []
        for i, (name, window) in enumerate(windows.items(), 1):
            start = admitted["folds"][name]["start"]
            _, forecasts, new = _unit(root / name, start, window, fit)
            _merge(window, forecasts, historic, start)
            all_rows.extend(window)
            fitted += int(new)
            if i % 20 == 0:
                _progress("walk_forward_checkpoint", folded=i, total=len(windows))
        end = cutoff + "T00:00:00+00:00"
        terminal, _, new = _unit(root / "final", end, (), fit)
        fitted += int(new)
        bundle = joblib.load(root / "final" / "models.joblib")
        proof = _audit_labels(bundle, rows, terminal)
        _report(root / "final-calibration.json", historic.fit(end))

        all_rows.sort(key=lambda r: (r["decision_at"], r["industry"], r["asset"]))
        probability = _prob_report(all_rows, sessions)
        industrial = t3_industrial_trees.evaluate((r for r in all_rows if r["industry"] == "XLI"), cutoff=cutoff)
        consumer, trace = t3_consumer_tail.evaluate(
            (r for r in all_rows if r["industry"] == "XLY"), cutoff=cutoff, trade_rank=TRADE_RANK, calendar=sessions)
        trace_parent = layout.path("results", "development", "t3", "challenges", identity)
        trace_parent.parent.mkdir(parents=True, exist_ok=True)
        storage.publish(trace_parent, lambda folder: storage.write_lines(folder / "consumer_decisions.jsonl", trace))
        trace_file = trace_parent / "consumer_decisions.jsonl"
        if list(storage.read_lines(trace_file)) != trace:
            raise ValueError("Stored consumer decisions differ from verified folds")
        traces = {trace_file.name: storage.file_hash(trace_file)}
        report = layout.path("analysis", "development", "t3", "challenges", identity, "report.json")
        _report(report, {"status": "complete", "classification": "exploratory_development_exposed",
                         "design": DESIGN, "parent": PARENT, "cutoff": cutoff, "source": source,
                         "folds": len(windows), "coverage": coverage, "terminal": terminal, "reload": proof,
                         "probability": probability, "industrial": industrial, "consumer": consumer,
                         "traces": {"folder": str(trace_parent), "sha256": traces}, "account": admitted["account"]})
        trial.result = {"report": str(report), "new_fold_units": fitted, "optimization": optimizations,
                        "representative": probe, "resources": meter.snapshot()}
    return {"status": "complete", "report": str(report), "models": str(root), "folds": len(windows),
            "new_fold_units": fitted, "reload": proof, "resources": meter.snapshot()}
