"""T6 overnight quantile development using frozen historical daily-bar proxies."""
import argparse
from functools import lru_cache
import gzip
import json
import math

from . import data, pipeline, storage, study, t1_history_daily, t6_open_history, t6_overnight_coverage
from . import t6_roster, t6_vintage, t6_vintage_delivery
from .layout import safe_child
from .resources import JobMeter


METHOD = "t6-next-open-daily-proxy-v1"
QUANTILES = (.05, .90, .95)
EXPOSURE = "2025_exposed_development_daily_bar_proxy"


def _day_bar(versions):
    # Fix the earliest complete price revision. Later corrections cannot rewrite the proxy.
    return next((r for r in versions if all(r[field] is not None
                 for field in ("open", "close", "split_ratio"))), None)


def _close_return(previous, current):
    if previous is None or current is None:
        return None
    return current["split_ratio"] * current["close"] / previous["close"] - 1.


def _ewma(values):
    sample = [(value, .94 ** lag) for lag, value in enumerate(reversed(values[-20:])) if value is not None]
    if len(sample) < 15:
        return None
    total = sum(weight for _, weight in sample)
    mean = sum(value * weight for value, weight in sample) / total
    vol = math.sqrt(sum(weight * (value - mean) ** 2 for value, weight in sample) / total)
    downside = math.sqrt(sum(weight * min(0., value) ** 2 for value, weight in sample) / total)
    return vol, downside, len(sample)


def _environment(gaps, returns):
    recent = _ewma(gaps)
    if recent is None or len(returns) < 5 or None in returns[-5:]:
        return None
    return (*recent[:2], math.prod(1. + value for value in returns[-5:]) - 1.)


def _ridge(features, target):
    import numpy as np

    matrix = np.asarray(features, dtype=float)
    response = np.asarray(target, dtype=float)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0.] = 1.
    x = (matrix - mean) / scale
    y = response - response.mean()
    beta = np.linalg.solve(x.T @ x / len(x) + .01 * np.eye(x.shape[1]), x.T @ y / len(x))
    return y - x @ beta, beta / scale


def _exposures(stock, sector, market):
    import numpy as np

    aligned = [(s, p, m) for s, p, m in zip(stock, sector, market) if None not in (s, p, m)]
    if len(aligned) < 60:
        return None
    s, p, m = np.asarray(aligned).T
    industry_residual, industry_beta = _ridge(m[:, None], p)
    residual, beta = _ridge(np.column_stack((m, industry_residual)), s)
    return (float(industry_beta[0]), float(beta[0]), float(beta[1]),
            float(residual.std()), float(abs(beta[0]) * m.std()),
            float(abs(beta[1]) * industry_residual.std()))


def _etf_sources(root, cutoff):
    folder = safe_child(t1_history_daily._base(root), t1_history_daily.ADJUSTED)
    receipt_path = safe_child(folder, "source.json")
    receipt = storage.read(receipt_path)
    catalog = {entry["symbol"]: entry for entry in receipt["files"]}
    if len(catalog) != len(receipt["files"]):
        raise ValueError("Duplicate ETF archive identities")
    records = {}
    for symbol in t1_history_daily.SYMBOLS:
        if symbol == "QQQ":
            continue
        path = safe_child(folder, symbol + ".parquet")
        item = catalog[symbol]
        first, last = t1_history_daily._bounds(path, "session")
        if first != item["start"] or last != item["end"] or last >= cutoff:
            raise ValueError("ETF archive differs from declared pre-cutoff date bounds")
        records[symbol] = {"file": path.relative_to(root).as_posix(), "sha256": storage.file_hash(path)}
    return {"receipt_sha256": storage.file_hash(receipt_path), "files": records}


def _etf_bars(root, evidence, sessions, cutoff):
    first, last = min(sessions), max(sessions)
    if first > last or last >= cutoff:
        raise ValueError("Invalid historical ETF projection interval")
    prices = {}
    for symbol, item in evidence["files"].items():
        path = safe_child(root, item["file"])
        if t1_history_daily._bounds(path, "session")[1] >= cutoff or storage.file_hash(path) != item["sha256"]:
            raise ValueError("Bounded ETF archive changed after registration")
        for record in t1_history_daily._batches(path, "session", ["session", "adj_open", "adj_close"], first, last):
            day = record["session"].isoformat()
            if day not in sessions:
                continue
            key = symbol, day
            if key in prices:
                raise ValueError("Duplicate retrospective ETF session")
            opening, close = record["adj_open"], record["adj_close"]
            if all(value is not None and math.isfinite(value) and value > 0 for value in (opening, close)):
                prices[key] = {"open": opening, "close": close, "split_ratio": 1.}
    return prices


def make_panel(sessions, members, peers, prices, first, last, cutoff, *, benchmarks=None):
    days = sorted(sessions)
    daily = {key: bar for key, versions in prices.items() if (bar := _day_bar(versions)) is not None}
    assets_with_bars = {asset for asset, _ in daily}
    benchmarks = benchmarks or {}
    benchmark_assets = {asset for asset, _ in benchmarks}

    @lru_cache(maxsize=300)
    def daily_series(asset, is_benchmark):
        source = benchmarks if is_benchmark else daily
        records = [source.get((asset, d)) for d in days]
        return ([None, *[t6_open_history.signed_gap(p, c) for p, c in zip(records, records[1:])]],
                [None, *[_close_return(p, c) for p, c in zip(records, records[1:])]])

    @lru_cache(maxsize=8000)
    def features(asset, pos, is_benchmark=False):
        gaps, returns = daily_series(asset, is_benchmark)
        start = max(0, pos - 119)
        part = gaps[start:pos + 1]
        close_returns = returns[start:pos + 1]
        ordered = sorted(value for value in part if value is not None)
        enough = len(ordered) >= 60 and any(value is not None for value in part[-5:])
        anchor = tuple(t6_open_history._quantile(ordered, q) for q in QUANTILES) if enough else None
        gap_vol, close_vol = _ewma(part), _ewma(close_returns)
        recent = None if gap_vol is None or close_vol is None else (
            gap_vol[0], close_vol[0], gap_vol[1], len(ordered), gap_vol[2], close_vol[2])
        return anchor, recent, _environment(part, close_returns), part

    rows = []
    group = []
    for i, (day, next_day) in enumerate(zip(days, days[1:])):
        if not first <= day <= last:
            continue
        group.append(day)
        clock = t6_overnight_coverage._at_freeze(sessions[day][1])
        for asset, versions in members.items():
            if data._membership(versions, day, clock) is None:
                continue
            peer = data._membership(peers.get(asset, ()), day, clock)
            row = {"day": day, "label_day": next_day, "maturity_day": None, "asset": asset,
                   "sector": peer["sector"] if peer else None, "gap": None, "anchor": None,
                   "close": None, "features": {}}
            rows.append(row)
            if asset not in assets_with_bars:
                continue
            close = daily.get((asset, day))
            opening = daily.get((asset, next_day))
            row["close"] = close["close"] if close is not None else None
            if close is not None and opening is not None:
                maturity = max(next_day, close["published_at"][:10], opening["published_at"][:10])
                if maturity < cutoff:
                    row["gap"] = t6_open_history.signed_gap(close, opening)
                    row["maturity_day"] = maturity
            anchor, recent, _, stock_gaps = features(asset, i)
            row["anchor"] = anchor
            if anchor is None or recent is None:
                continue
            row["features"]["A"] = recent
            if not peer or peer["benchmark"] not in benchmark_assets:
                continue
            _, _, sector_env, sector_gaps = features(peer["benchmark"], i, True)
            if sector_env is None:
                continue
            row["features"]["B"] = (*recent, *sector_env)
            if "SPY" not in benchmark_assets:
                continue
            _, _, market_env, market_gaps = features("SPY", i, True)
            exposures = _exposures(stock_gaps, sector_gaps, market_gaps) if market_env is not None else None
            if exposures is not None:
                row["features"]["C"] = (*row["features"]["B"], *market_env, *exposures)
    return rows, group


def _coverage(rows):
    flags = {
        "candidate": lambda r: True,
        "price_pair": lambda r: r["gap"] is not None,
        "E": lambda r: r["anchor"] is not None and r["gap"] is not None,
        **{name: lambda r, name=name: name in r["features"] and r["gap"] is not None for name in "ABC"},
    }
    metrics = {}
    for method, select in flags.items():
        eligible = [row for row in rows if select(row)]
        lower = {r["day"] for r in eligible if r["anchor"] and r["gap"] is not None
                 and r["gap"] < r["anchor"][0]}
        upper = {r["day"] for r in eligible if r["anchor"] and r["gap"] is not None
                 and r["gap"] > r["anchor"][2]}
        metrics[method] = {"stock_days": len(eligible), "stocks": len({r["asset"] for r in eligible}),
                           "dates": len({r["day"] for r in eligible}),
                           "lower_tail_dates": len(lower), "upper_tail_dates": len(upper)}
    return metrics


def _registered(project, state, first, last, action, etfs):
    path = safe_child(project.source, "docs", "target-contracts.md")
    text = path.read_text(encoding="utf-8")
    start = text.index(t6_overnight_coverage.SECTION_START)
    end = text.index(t6_overnight_coverage.SECTION_END, start)
    protocol = {
        "target": "T6", "method": METHOD, "scope": EXPOSURE, "action": action,
        "first_decision": first, "last_decision": last, "cutoff": state["cutoff"],
        "candidate_policy": "all four original admitted 13F cohorts",
        "price_clock": "chronological first complete archived raw daily bar; close plus five minutes is a proxy",
        "publication_selection": "earliest complete frozen pre-cutoff revision; later revisions ignored",
        "label": "adjacent regular-session open/previous close minus 1 with split normalization; dividend unadjusted",
        "label_maturity": "latest actual archived source publication date of both daily bars",
        "share_units": "as-traded raw bars; output levels in previous-day units; execution unscored",
        "quantiles": QUANTILES, "history": [120, 60, 5], "recent": [20, 15, .94],
        "shared_fit": {"mature_dates": 60, "dates_per_tail_side": 10, "alphas": [.001, .01, .1],
                       "outer_fold_sessions": 20, "date_weight": "equal", "blocks": [10, 5, 20]},
        "variants": ["E", "A", "B", "C"],
        "benchmark_basis": "Tiingo retrospective dividend and split adjusted returns only; no ETF quote levels used",
    }
    modules = ["t6_overnight_proxy", "t6_overnight_coverage", "t6_open_history", "t6_roster",
               "t6_vintage_delivery", "t6_vintage", "t1_history_daily", "data"]
    if action == "train":
        modules.extend(["t6_overnight_proxy_fit", "t6_gap_fit"])
    return {"protocol": protocol, "protocol_id": storage.digest(protocol), "fit_identity": None,
            "delivery_id": state["delivery_id"], "etfs": etfs, "contract_sha256": storage.digest(text[start:end]),
            "implementation": pipeline._implementation(*modules)}


def _write_predictions(path, rows):
    count = 0
    with path.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
        for row in rows:
            zipped.write(storage.encode(row) + b"\n")
            count += 1
    return count


def _run(action):
    project, meter = pipeline.LAYOUT, JobMeter()
    source = project.data
    state, roster, files, _, _ = t6_vintage_delivery._snapshot(
        source, pipeline.CUTOFF, expanded=True, earlier_roster=True)
    calendar = t6_roster.read_calendar(source, roster)
    first = state["daily_training_first_decision"]
    last = min(sorted(calendar)[-2], max(item["last"] for item in roster["quarters"]))
    etfs = _etf_sources(source, state["cutoff"])
    spec = _registered(project, state, first, last, action, etfs)
    stage = "fit" if action == "train" else "evaluation"
    with study.track(project.scope("training", "development"), stage, spec) as trial:
        out = project.path("results", "development", "t6", "overnight-daily-proxy", trial.key)
        receipt_path = safe_child(out, "receipt.json")
        training = project.path("training", "development", "t6", "overnight-daily-proxy", trial.key)
        registration = safe_child(training, "registration.json")
        if not registration.exists():
            storage.atomic_write(registration, spec)
        if storage.encode(storage.read(registration)) != storage.encode(spec):
            raise ValueError("T6 proxy registration changed")

        def build(temp):
            sessions, members = t6_roster.read(source, roster, state["cutoff"])
            prices, peers = t6_vintage_delivery.load_daily(
                safe_child(source, "T6"), files, expanded=True, include_peers=True)
            prices = t6_vintage._bounded_prices(prices, sessions, state["cutoff"])
            benchmarks = _etf_bars(source, etfs, sessions, state["cutoff"])
            rows, days = make_panel(sessions, members, peers, prices, first, last, state["cutoff"],
                                    benchmarks=benchmarks)
            coverage = _coverage(rows)
            status, summary, outputs = "coverage_complete", {}, []
            if action == "train":
                from . import t6_overnight_proxy_fit

                fitted = t6_overnight_proxy_fit.fit_oof(rows, days, cutoff=state["cutoff"])
                folds_path = safe_child(training, "folds.json")
                storage.atomic_write(folds_path, fitted["folds"])
                oof_rows = _write_predictions(temp / "oof.jsonl.gz", fitted["predictions"])
                storage.write(temp / "scores.json", fitted["scores"])
                outputs = ["oof.jsonl.gz", "scores.json"]
                methods = ("A", "B", "C")
                summary = {"folds": len(fitted["folds"]), "oof_rows": oof_rows,
                           "native_fitted_folds": {method: sum(fold["methods"][method]["status"] == "fit"
                                                   for fold in fitted["folds"]) for method in methods},
                           "folds_sha256": storage.file_hash(folds_path)}
                status = "development_proxy_oof_complete"
            storage.write(temp / "receipt.json", {
                "run": trial.key, "spec": spec, "status": status, "coverage": coverage, "summary": summary,
                "training_registration": str(registration), "resources": meter.snapshot(),
                "outputs": {name: storage.file_hash(temp / name) for name in outputs},
            })

        reused = not storage.publish(out, build)
        receipt = storage.read(receipt_path)
        if (receipt["run"] != trial.key or storage.encode(receipt["spec"]) != storage.encode(spec)
                or any(storage.file_hash(safe_child(out, name)) != digest
                       for name, digest in receipt["outputs"].items())):
            raise ValueError("T6 proxy receipt or its payload differs from registration")
        if action == "train" and storage.file_hash(safe_child(training, "folds.json")) != receipt["summary"]["folds_sha256"]:
            raise ValueError("T6 proxy folds failed integrity verification")
        trial.result = {"run": trial.key, "receipt": str(receipt_path), "reused": reused,
                        "status": receipt["status"], "coverage": receipt["coverage"],
                        "summary": receipt["summary"], "resources": receipt["resources"]}
        return trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage", "train"))
    args = parser.parse_args()
    print(json.dumps(_run(args.action), ensure_ascii=False))


if __name__ == "__main__":
    main()
