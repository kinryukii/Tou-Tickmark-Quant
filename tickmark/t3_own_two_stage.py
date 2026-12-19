"""Two-stage T3 stock-return study on the registered historical development delivery."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from . import data, methods, pipeline, storage, study, t3_challenger, t3_expanded_input, t3_history
from .layout import market_data_directory, safe_child
from .t1_history_daily import _bounds
from .t3_rank_study import FROZEN_RUN as BASE_RUN, _old_reference
from .resources import JobMeter

DESIGN = "t3-own-return-two-stage-v1"
BASE_FINAL = "2b68fae99b62c916847df3728100ca0e2eb286a796fbdde78ba7588eebf3efde"
KEY = ("sample_id", "asset", "decision_at", "available_at", "end_at", "benchmark")
ROUNDS = ("expanding_mean", "mean_252", "shrunk_mean", "industry_ridge", "industry_spy_ridge")
COLUMNS = ("direct_ridge", *ROUNDS, "causal_selection", "selected_A", "selected_B")
MINIMUM = 30
PROTOCOL = {
    "target": "T3", "design": DESIGN, "weight_A": .5, "rounds": ROUNDS,
    "clock": "completed day +5min; next open through fifth close; strictly mature before fit",
    "industry": "same frozen peer ETF and contiguous historical TRI; one row per peer and decision",
    "selection": "all earlier mature OOF daily MAE; prefer earliest on ties; minimum 20 days",
    "direct": methods.PARAMS["ridge"], "industry_ridge_alpha": 25,
    "mean_lookback": 252, "shrink_prior_windows": 60, "minimum_history_dates": MINIMUM,
    "score": "stock-paired MAE and prediction minus actual; equal decision dates; bp",
    "bootstrap": {"block": 20, "replicates": 2000, "seed": 47},
    "spy": "same provider adjustment and calendar; only previously mature 5-session SPY returns as features",
}


def _admit(layout, cutoff):
    inventory = t3_expanded_input.inventory(layout.data, cutoff)
    source = _old_reference(layout, cutoff)
    _, manifest = t3_history._manifest(layout.data, cutoff)
    final = safe_child(source[0].parent.parent, "final", BASE_FINAL)
    receipt = storage.read(safe_child(final, "receipt.json"))
    if (storage.digest(receipt["design"]) != BASE_FINAL
            or receipt["design"]["source_oof_run"] != BASE_RUN
            or _clock(receipt["last_label_available"]) >= methods._utc(manifest["cutoff"], cutoff=True).isoformat()):
        raise ValueError("Frozen A/B refit provenance mismatch")
    for method in methods.DEFAULT_PAIR:
        if storage.file_hash(safe_child(final, method + ".joblib")) != receipt["model_sha256"][method]:
            raise ValueError("Frozen A/B refit hash mismatch")
    spy_paths = (
        ("session", ("session", "adj_open", "adj_close"),
         safe_child(market_data_directory(layout.data, "etf_daily"), "tiingo-adj-open-close", "SPY.parquet")),
        ("ex_date", ("ex_date", "cash_per_share_usd", "split_factor"),
         safe_child(market_data_directory(layout.data, "etf_actions"), "tiingo-eod", "SPY.parquet")),
    )
    if any(not path.is_file() or _bounds(path, clock)[1] >= manifest["cutoff"]
           for clock, _, path in spy_paths):
        spy_paths = ()
    inventory["spy"] = [{"clock": clock, "fields": fields, "path": str(path),
                         "size": path.stat().st_size, "modified": path.stat().st_mtime_ns}
                        for clock, fields, path in spy_paths]
    return inventory, source, manifest, spy_paths


def _spy_prices(paths, sessions, cutoff):
    if not paths:
        return None
    panel = t3_history.PricePanel(sessions)
    actions = set()
    for clock, fields, path in reversed(paths):
        for batch in t3_history._parquet(path, clock, fields, cutoff):
            for row in batch.to_pylist():
                day = str(row[clock])[:10]
                if clock == "ex_date":
                    if row["cash_per_share_usd"] or row["split_factor"] not in (None, 1):
                        actions.add(day)
                else:
                    panel.put("SPY", day, row["adj_open"], row["adj_close"], 0, 0, 1, 3, day in actions)
    panel.finish()
    return panel


@lru_cache(maxsize=8192)
def _clock(value):
    return methods._utc(value).isoformat()


def _id(row):
    return tuple(_clock(row[key]) if key in KEY[2:5] else row[key] for key in KEY)


def _peer_panel(loaded, groups, spy_prices=None):
    _, cutoff, calendar, _, prices = loaded
    days = sorted(calendar)
    records = {}
    for group in (*groups, "SPY") if spy_prices is not None else groups:
        sequence = []
        panel = spy_prices if group == "SPY" else prices
        for i, day in enumerate(days[:-5]):
            _, _, decision = calendar[day]
            outcome = {}
            data._own_stock_outcome(panel, group, day, decision, days[i + 1], days[i + 5],
                                    cutoff, outcome)
            value = outcome.get("own_return")
            if value is not None:
                sequence.append((_clock(outcome["own_label_available_at"]), _clock(decision), value))
        sequence.sort()
        records[group] = sequence
    return records


def _group_features(panel, decisions):
    output = {}
    times = {group: [row[0] for row in history] for group, history in panel.items()}
    numeric = {group: np.array([row[2] for row in history]) for group, history in panel.items()}
    spy_times = times.pop("SPY", [])
    spy_returns = numeric.pop("SPY", np.array([]))
    market = {}
    for decision in decisions:
        spy = spy_returns[:bisect_left(spy_times, decision)]
        if len(spy) >= MINIMUM:
            market[decision] = [spy[-5:].mean(), spy[-20:].mean(), spy[-20:].std()]
        known = {group: values[:bisect_left(times[group], decision)]
                 for group, values in numeric.items()}
        global_mean = np.mean([values.mean() for values in known.values() if len(values)]) if any(
            len(values) for values in known.values()) else 0.
        for index, (group, history) in enumerate(known.items()):
            count = len(history)
            if count < MINIMUM:
                continue
            mean = history.mean()
            recent = history[-252:].mean()
            shrunk = (count * mean + 60 * global_mean) / (count + 60)
            x = np.zeros(4 + len(known))
            x[:4] = mean, recent, history[-20:].mean(), history[-60:].std()
            x[4 + index] = 1
            output[group, decision] = (x, (float(mean), float(recent), float(shrunk)))
    return output, market


def _fit_peer(panel, context, origin, market=None):
    rows = []
    for group, seq in panel.items():
        for maturity, decision, value in seq:
            if maturity >= origin or (group, decision) not in context:
                continue
            vector = context[group, decision][0]
            if market is not None:
                if decision not in market:
                    continue
                vector = np.concatenate((vector, market[decision]))
            rows.append((vector, value))
    if not rows:
        return None, 0
    x, y = zip(*rows)
    return Ridge(alpha=25).fit(np.stack(x) * 100, y), len(rows)


def _fit_direct(matrix, feature, label, maturity, dates, origin):
    mask = np.logical_and(maturity < origin, np.isfinite(label))
    mask &= feature < origin
    if len(np.unique(dates[mask])) < MINIMUM:
        return None, 0
    _, inverse, counts = np.unique(dates[mask], return_inverse=True, return_counts=True)
    weight = 1. / counts[inverse]
    model = methods._model("ridge").fit(matrix[mask], label[mask],
                                        standardscaler__sample_weight=weight,
                                        ridge__sample_weight=weight)
    return model, int(mask.sum())


def _expanded_rows(loaded):
    rows = []
    coverage = Counter()
    for row in data._iter_loaded(loaded, 32, member_items=t3_challenger._member_items(loaded),
                                 independent_own=True):
        coverage["candidate_stock_days"] += 1
        coverage["own_label_stock_days"] += row["own_return"] is not None
        if row["missing_reason"]:
            coverage["feature_missing_stock_days"] += 1
        coverage["feature_and_own_label_stock_days"] += (
            not row["missing_reason"] and row["own_return"] is not None)
        rows.append({key: row[key] for key in (*KEY, "unit", "features", "features_available_at",
                                              "missing_reason", "own_return", "y",
                                              "own_label_available_at", "label_available_at")})
    return rows, coverage


def _pick(history, origin, allow_spy):
    by_date = defaultdict(list)
    for row in history:
        if row["maturity"] < origin:
            by_date[row["day"]].append(row["errors"][1:6 if allow_spy else 5])
    if len(by_date) < 20:
        return 0
    means = np.mean([np.abs(errors).mean(axis=0) for errors in by_date.values()], axis=0)
    return int(np.argmin(means))


def _frozen_folds(source):
    run, result_store = source[:2]
    yield from methods.iter_evaluation_folds(run, result_store=result_store)


def _evaluate(history):
    by_date = defaultdict(list)
    for row in history:
        by_date[row["day"]].append(row["errors"])
    if not by_date:
        raise ValueError("No jointly scorable stock-days")
    day_mae = np.array([np.abs(by_date[day]).mean(axis=0) for day in sorted(by_date)])
    day_bias = np.array([np.mean(by_date[day], axis=0) for day in sorted(by_date)])
    diff = (day_mae[:, [0]] - day_mae[:, 1:]) * 10000
    rng = np.random.default_rng(47)
    block = min(20, len(diff))
    starts = rng.integers(0, len(diff) - block + 1, (2000, (len(diff) + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)).reshape(2000, -1)[:, :len(diff)]
    ci = np.quantile(diff[indices].mean(axis=1), [.025, .975], axis=0)
    return {
        "paired_rows": len(history), "decision_days": len(by_date),
        "first_last": [min(by_date), max(by_date)],
        "metrics_bps": {
            name: {"mae": float(day_mae[:, i].mean() * 10000),
                   "bias": float(day_bias[:, i].mean() * 10000),
                   **({"mae_improvement_over_direct": float(diff[:, i - 1].mean()),
                       "paired_95_interval": ci[:, i - 1].tolist()} if i else {})}
            for i, name in enumerate(COLUMNS)
        },
    }


def _run(layout, config):
    cutoff = config["development_end_exclusive"]
    inventory, source, manifest, spy_paths = _admit(layout, cutoff)
    spec = {"cutoff": manifest["cutoff"], "input": inventory, "base_run": BASE_RUN, "base_final": BASE_FINAL,
            "protocol": {**PROTOCOL, "runner": storage.file_hash(__file__)}}
    with study.track(layout.scope("training", "development"), "fit", spec) as trial, threadpool_limits(1):
        known_report = layout.path("analysis", "development", "t3", DESIGN, trial.key, "report.json")
        if known_report.is_file():
            cached = storage.read(known_report)
            for item, expected in cached["artifact_sha256"].items():
                if storage.file_hash(Path(item)) != expected:
                    raise ValueError("Existing artifact checksum differs")
            trial.result = {"report": str(known_report), "run": trial.key, "reused": True}
            return cached
        print("registered", trial.key, flush=True)
        meter = JobMeter()
        tick = perf_counter()
        expanded_inventory = {key: val for key, val in inventory.items() if key != "spy"}
        loaded, delivery = t3_expanded_input.load(layout.data, cutoff, expected_inventory=expanded_inventory,
                                                 include_unclassified=True)
        rows, coverage = _expanded_rows(loaded)
        calendar = loaded[2]
        spy_prices = _spy_prices(spy_paths, calendar, manifest["cutoff"])
        panel = _peer_panel(loaded, sorted(manifest["etf"]), spy_prices)
        context, market = _group_features(panel, [_clock(calendar[d][2]) for d in sorted(calendar)])
        del loaded, spy_prices
        print("development_panel", len(rows), "seconds", round(perf_counter() - tick, 1), flush=True)
        lookup = {row["sample_id"]: i for i, row in enumerate(rows)}
        vectors = np.asarray([row["features"] for row in rows], dtype=float)
        labels = np.asarray([row["own_return"] for row in rows], dtype=float)
        dates = np.array([_clock(row["decision_at"])[:10] for row in rows])
        maturity = np.array([_clock(row["own_label_available_at"]) if row["own_label_available_at"]
                             else "9999" for row in rows])
        available = np.array([_clock(row["features_available_at"]) if not row["missing_reason"]
                              and row["features_available_at"] and _clock(row["features_available_at"])
                              <= _clock(row["decision_at"]) and np.isfinite(vectors[i]).all()
                              else "9999" for i, row in enumerate(rows)])
        scored = []
        folds = []
        for fold in _frozen_folds(source):
            predictions = fold["predictions"]
            left, right = predictions["A"], predictions["B"]
            if not any(row["prediction"] is not None and row["y"] is not None for row in left):
                continue
            start = _clock(left[0]["decision_at"])
            fitted_at = perf_counter()
            direct, n_direct = _fit_direct(vectors, available, labels, maturity, dates, start)
            peer, n_peer = _fit_peer(panel, context, start)
            peer_spy, n_spy = _fit_peer(panel, context, start, market)
            if direct is None or peer is None:
                continue
            selected = _pick(scored, start, bool(n_spy))
            joined = []
            for a, b in zip(left, right, strict=True):
                if a["prediction"] is None or b["prediction"] is None or a["y"] is None:
                    continue
                i = lookup.get(a["sample_id"])
                if i is None or _id(a) != _id(rows[i]) or not np.isclose(
                        a["y"], rows[i]["y"] if rows[i]["y"] is not None else np.nan, rtol=0., atol=1e-10):
                    raise ValueError("Expanded history or target disagrees with frozen A/B: " + a["sample_id"])
                row = rows[i]
                peer_context = context.get((row["benchmark"], _clock(row["decision_at"])))
                if peer_context is not None and available[i] != "9999" and np.isfinite(labels[i]):
                    joined.append((i, a["prediction"], b["prediction"], peer_context,
                                   market.get(_clock(row["decision_at"]))))
            if joined:
                own_pred = direct.predict(vectors[[item[0] for item in joined]])
                peer_pred = peer.predict(np.stack([item[3][0] for item in joined]) * 100)
                market_positions = [j for j, item in enumerate(joined) if item[4] is not None]
                market_pred = {}
                if peer_spy is not None and market_positions:
                    features = [np.concatenate((joined[j][3][0], joined[j][4]))
                                for j in market_positions]
                    market_pred = dict(zip(market_positions, peer_spy.predict(np.stack(features) * 100),
                                           strict=True))
                coverage["aligned_spy_paired_stock_days"] += len(market_pred)
                for j, ((i, a, b, (_, simple), _), d, p) in enumerate(
                        zip(joined, own_pred, peer_pred, strict=True)):
                    row = rows[i]
                    stages = (*simple, float(p), float(market_pred.get(j, p)))
                    frozen = (a + b) / 2.
                    forecast = (float(d), *(frozen + q for q in stages),
                                frozen + stages[selected], a + stages[selected], b + stages[selected])
                    scored.append({"sample": _id(row), "day": dates[i].item(),
                                   "maturity": _clock(row["label_available_at"]),
                                   "own_maturity": maturity[i].item(), "own": float(labels[i]),
                                   "predictions": forecast, "selected": ROUNDS[selected],
                                   "spy_active": j in market_pred,
                                   "errors": (np.array(forecast) - labels[i]).tolist()})
            folds.append({"fold": left[0]["fold"], "origin": start, "direct_train": n_direct,
                          "industry_train": n_peer, "industry_spy_train": n_spy, "paired": len(joined),
                          "selected": ROUNDS[selected], "seconds": round(perf_counter() - fitted_at, 3)})
            if len(folds) == 1:
                folds[-1]["representative_resources"] = meter.snapshot()
            if len(folds) == 1 or len(folds) % 10 == 0:
                print("scored_folds", len(folds), "paired", len(scored), flush=True)
        evaluation = _evaluate(scored)
        final_origin = methods._utc(manifest["cutoff"], cutoff=True).isoformat()
        terminal_direct, terminal_stock = _fit_direct(vectors, available, labels, maturity, dates, final_origin)
        terminal_industry, terminal_peer = _fit_peer(panel, context, final_origin)
        terminal_spy, terminal_market = _fit_peer(panel, context, final_origin, market)
        final_choice = _pick(scored, final_origin, bool(terminal_market))
        if terminal_direct is None or terminal_industry is None:
            raise ValueError("Missing terminal fit")
        final_test = vectors[np.flatnonzero(np.isfinite(labels) & (available != "9999"))[-1:]]
        train = layout.path("training", "development", "t3", DESIGN, trial.key, "final")
        result = layout.path("results", "development", "t3", DESIGN, trial.key, "oof")
        final_peer_state, final_market_state = _group_features(panel, [final_origin])
        bundle = {"direct": terminal_direct, "industry": terminal_industry, "selection": ROUNDS[final_choice],
                  "industry_spy": terminal_spy,
                  "sector_order": sorted(set(panel) - {"SPY"}), "origin": final_origin, "frozen_ab_run": BASE_RUN,
                  "frozen_ab_refit": BASE_FINAL, "last_industry_state": final_peer_state,
                  "last_spy_state": final_market_state,
                  "feature_names": data.FEATURES}
        storage.publish(train, lambda pending: joblib.dump(bundle, pending / "model.joblib"))
        terminal = joblib.load(train / "model.joblib")
        np.testing.assert_allclose(terminal["direct"].predict(final_test), terminal_direct.predict(final_test))
        storage.publish(result, lambda pending: storage.write_lines(pending / "predictions.jsonl", scored))
        by_year = {year: _evaluate(list(group)) for year, group in
                   groupby(scored, key=lambda row: row["day"][:4])}
        paths = (train / "model.joblib", result / "predictions.jsonl")
        report = {"run": trial.key, "classification": "exploratory_development_exposed",
                  "cutoff_exclusive": manifest["cutoff"], "delivery": delivery,
                  "base_run": BASE_RUN, "base_final": BASE_FINAL, "coverage": dict(coverage), "folds": folds,
                  "common_oof": evaluation, "annual": by_year, "columns": COLUMNS,
                  "spy_aligned_oof": _evaluate([row for row in scored if row["spy_active"]])
                  if coverage["aligned_spy_paired_stock_days"] else None,
                  "terminal": {"rule": ROUNDS[final_choice], "direct_fit_stock_days": terminal_stock,
                               "industry_fit_windows": terminal_peer, "industry_spy_fit_windows": terminal_market,
                               "directory": str(train)},
                  "evidence": str(result), "resources": meter.snapshot(),
                  "artifact_sha256": {str(path): storage.file_hash(path) for path in paths}}
        storage.atomic_write(known_report, report)
        trial.result = {"report": str(known_report), "run": trial.key}
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("acceptance", "status", "train"))
    command = parser.parse_args().command
    if command == "acceptance":
        test_panel = {"ETF": [(f"{i:02d}", f"{i:02d}", .01) for i in range(30)] + [("30", "30", 9.)]}
        early, _ = _group_features(test_panel, ["29", "30"])
        assert ("ETF", "29") not in early
        np.testing.assert_allclose(early["ETF", "30"][1], [.01, .01, .01])
        assert _pick([], "30", True) == 0
        print("maturity, same-group adjustment and cold-start checks passed")
    elif command == "status":
        inventory, _, manifest, _ = _admit(pipeline.LAYOUT, pipeline.CUTOFF)
        print(storage.encode({"protocol": PROTOCOL, "frozen_ab": BASE_RUN, "inventory": inventory,
                              "cutoff": manifest["cutoff"]}).decode())
    else:
        report = _run(pipeline.LAYOUT, pipeline.CONFIG)
        print(storage.encode({k: report[k] for k in
                              ("run", "cutoff_exclusive", "common_oof", "terminal", "coverage")}).decode())


if __name__ == "__main__":
    main()
