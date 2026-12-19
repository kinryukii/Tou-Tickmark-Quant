"""Narrow development reconstruction of April T3 sector-benchmark forecast gaps."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import date, datetime, timezone
from math import fsum, isfinite
import json
import re
import sys

from . import data, methods, pipeline, storage, study, t3_history, t5_oof, t7_defense, t7_hierarchy
from .layout import safe_child


SCOPE = "development"
ROLE = ("t7_position", "april_t3_backfill")
MODE = "t7-april-adjusted-sector-benchmark-proxy-v1"
DAYS = {
    "2025-04-04": "2025-04-03",
    "2025-04-07": "2025-04-04",
    "2025-04-08": "2025-04-07",
    "2025-04-09": "2025-04-08",
}
MISSING = "incomplete continuous benchmark return history"


def _bridge_path(project, bridge_id):
    return safe_child(project.data, "T7", "forecast-repairs", "etf-bridge", t5_oof._sha(bridge_id))


def _recipe(project, cutoff, base_run, bridge_id):
    t5_oof._sha(base_run)
    if max(DAYS) >= cutoff or cutoff > data.HARD_STOP:
        raise ValueError("April reconstruction is outside the approved development cutoff")
    record = project.path("training", SCOPE, "t7_position", "split_training", base_run, "registration.json")
    reference = storage.read(record)
    if storage.digest(reference) != base_run or reference["cutoff"] != cutoff:
        raise ValueError("Original T7 split registration failed identity check")
    binding = reference["source_binding"]["upstream"]["upstream"]
    t5_oof._sources(project, SCOPE, binding["runs"], binding["deliveries"],
                     methods._utc(cutoff, cutoff=True), historical_replay=True)
    version, manifest = t3_history._manifest(project.data, cutoff)
    if version != binding["t3_daily_manifest"]:
        raise ValueError("Frozen T3 daily vintage changed")
    bridge = _bridge_path(project, bridge_id)
    bridge_receipt = storage.read(bridge / "receipt.json")
    if (bridge_receipt["id"] != bridge_id or bridge_receipt["daily_vintage"] != version
            or bridge_receipt["base_run_id"] != base_run
            or bridge_receipt["bridge_sessions"] != ["2025-03-21", "2025-03-24"]
            or bridge_receipt["errors"]):
        raise ValueError("April ETF bridge receipt fails its predeclared identity or coverage")
    release = project.path("results", SCOPE, "t7_position", "split_training", base_run, "receipt.json")
    receipt = storage.read(release)
    if receipt["run_id"] != base_run or receipt["scope"] != SCOPE:
        raise ValueError("Original T7 split release failed identity check")
    return {
        "target": "T7", "mode": MODE, "scope": SCOPE, "cutoff": cutoff,
        "evidence": "exposed April 2025 development reconstruction with restated historical vendor data",
        "base_run": base_run, "base_release": storage.file_hash(release), "binding": binding,
        "verified_etf_bridge": {"id": bridge_id, "receipt_sha256": storage.file_hash(bridge / "receipt.json"),
                                "payload_sha256": bridge_receipt["payload_sha256"],
                                "symbols": sorted(bridge_receipt["symbols"])},
        "decision_to_original_forecast_date": DAYS, "original_missing_reason": MISSING,
        "forecast_basis": "only benchmark-history nulls in both original OOF methods; reuse the exact "
                          "saved fold estimators, fixed equal weights, original clock proxy and expiry",
        "benchmark_basis": "same Tiingo adjusted-open/close archive across an identified cash-only event "
                           "with complete adjacent adjusted bars. Quote gaps and split events still break continuity.",
        "inputs": "read only frozen native stock rows for affected CUSIPs and required return lookback, "
                  "matched sector ETF bars/actions, and decision-effective 13F rows",
        "qualification": "historical adjusted-price signal proxy; raw trade prices, first public "
                         "availability and live membership/vendor versions are outside the evidence",
        "cash_and_baskets": "use original hold book, frozen T2 relative forecasts, positive linear T3 "
                            "eligibility, distinct donor and recipient sectors, original 25% transfer",
        "exclusion": "no fitting or outcome selection, no files are substituted into the original release",
        "implementation": {
            "backfill": storage.file_hash(__file__),
            "history": storage.file_hash(t3_history.__file__),
            "features": storage.file_hash(data.__file__),
            "weights": storage.file_hash(t7_hierarchy.__file__),
        },
    }


def _calendar(root, manifest):
    first = "2024-12-01"
    last = max(DAYS)
    sessions = {}
    for relative, digest in manifest["calendar"]:
        path = safe_child(root, relative)
        bounds = data.PARTITION_NAME.fullmatch(path.stem)
        if bounds is None:
            raise ValueError("Frozen calendar partition has no physical bounds")
        low, high, knowledge = bounds.groups()
        if low > last or high < first:
            continue
        if knowledge >= manifest["cutoff"] or storage.file_hash(path) != digest:
            raise ValueError("Frozen calendar failed its cutoff or integrity check")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                when = row["session"]
                if first <= when <= last:
                    clocks = tuple(data._stamp(row[key]) for key in ("open_at", "close_at", "decision_at"))
                    data._insert(sessions, when, clocks)
    dates = sorted(sessions)
    needed = dates.index(min(DAYS.values())) - 60
    if needed < 0 or not (DAYS.keys() | set(DAYS.values())) <= sessions.keys():
        raise ValueError("Incomplete frozen calendar for the April feature lookback")
    return {day: sessions[day] for day in dates[needed:]}


def _bounded_parquet(path, clock, columns, first, last, cutoff, *, assets=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    file = pq.ParquetFile(path)
    index = file.schema.names.index(clock)
    for group in range(file.num_row_groups):
        stats = file.metadata.row_group(group).column(index).statistics
        if not stats or not stats.has_min_max or str(stats.max)[:10] >= cutoff:
            raise ValueError("Source parquet may contain rows outside the frozen development end")
    as_key = date.fromisoformat if pa.types.is_date(file.schema_arrow.field(clock).type) else str
    filters = [(clock, ">=", as_key(first)), (clock, "<=", as_key(last))]
    if assets is not None:
        filters.append(("cusip", "in", sorted(assets)))
    return pq.read_table(path, columns=list(columns), filters=filters, use_threads=False).to_pylist()


def _panel(root, calendar, manifest, assets, sectors, bridges):
    prices = t3_history.PricePanel(calendar)
    first, last = min(calendar), max(DAYS.values())
    cutoff = manifest["cutoff"]
    fingerprints = {}
    for relative, _ in manifest["native_daily"]:
        path = safe_child(root, relative)
        if path.parent.name not in {str(year) for year in range(int(first[:4]), int(last[:4]) + 1)}:
            continue
        rows = _bounded_parquet(path, "date", t3_history.NATIVE, first, last, cutoff, assets=assets)
        fingerprints[relative] = storage.digest([{**row, "date": str(row["date"])} for row in rows])
        for row in rows:
            asset = row["cusip"]
            if row["traded_cusip"] and row["traded_cusip"] != asset:
                continue
            basis = row["price_basis"]
            cash, split = row["divCash"], row["splitFactor"]
            if basis not in ("as_traded", "vendor_split_adjusted") or cash is None or split is None:
                continue
            adjusted = basis == "vendor_split_adjusted"
            unresolved = (
                cash != 0 or bool(row["dividend_event_ids"]) or split != 1 or bool(row["split_event_id"])
            ) if adjusted else (
                (cash == 0 and bool(row["dividend_event_ids"])) or (split == 1 and bool(row["split_event_id"]))
            )
            prices.put(asset, str(row["date"])[:10], row["open"], row["close"], row["volume"],
                       0 if adjusted else cash, 1 if adjusted else split, 1 if adjusted else 2, unresolved)
    if manifest["stock_supplement"] is not None:
        _, stocks = t3_history._paths(root)
        named = sorted(assets)
        query = ("SELECT cusip,symbol,session,open,close,volume,div_cash,split_factor FROM daily_bars "
                 "WHERE session BETWEEN ? AND ? AND cusip IN (" + ",".join("?" for _ in named) + ") "
                 "ORDER BY cusip,session")
        with closing(t3_history._db(stocks)) as db:
            rows = db.execute(query, (first, last, *named)).fetchall()
        fingerprints["stock_supplement_projection"] = storage.digest(rows)
        for asset, _, day, op, close, volume, cash, split in rows:
            prices.put(asset, day, op, close, volume, cash, split, 2)
    basis = _add_benchmark_prices(root, prices, manifest, sectors, first, last, fingerprints, bridges)
    prices.finish()
    return prices, basis, fingerprints


def _add_benchmark_prices(root, panel, manifest, sectors, first, last, fingerprints, bridges):
    import pyarrow.parquet as pq
    basis = {}
    for symbol in sorted(sectors):
        if symbol not in bridges:
            raise ValueError("No verified adjacent-session bridge for " + symbol)
        bridge = bridges[symbol]
        (quotes, _), (actions, _) = manifest["etf"][symbol]
        quote_path = safe_child(root, quotes)
        supplier = json.loads(pq.ParquetFile(quote_path).schema_arrow.metadata[b"receipt"])
        if (supplier["symbol"] != symbol or supplier["request_params"]["columns"] != "date,adjOpen,adjClose"
                or not supplier["source_url"].startswith("https://api.tiingo.com/tiingo/daily/")
                or supplier["missing_adjusted_inputs"]):
            raise ValueError("No verified same-source dividend-adjusted quote basis for " + symbol)
        q = _bounded_parquet(quote_path, "session", ("session","adj_open","adj_close"),
                             first, last, manifest["cutoff"])
        a = _bounded_parquet(safe_child(root, actions), "ex_date", ("ex_date","cash_per_share_usd","split_factor"),
                             first, last, manifest["cutoff"])
        by_date = {row["session"].isoformat(): row for row in q}
        event_basis = {}
        for event in a:
            day = event["ex_date"].isoformat()
            split = float(event["split_factor"])
            cash = float(event["cash_per_share_usd"])
            if not (isfinite(split) and isfinite(cash) and split > 0 and cash >= 0) or day in event_basis:
                raise ValueError("Unresolved adjusted ETF event for " + symbol)
            event_basis[day] = (cash, split)
        if event_basis.get(bridge["to_session"]) != (float(bridge["cash_per_share_usd"]), 1.0):
            raise ValueError("Verified dividend differs from the frozen adjustment event for " + symbol)
        for day, row in by_date.items():
            previous = panel.days[panel.index[day] - 1] if day in panel.index and panel.index[day] else None
            cash, split = event_basis.get(day, (0.0, 1.0))
            break_before = split != 1 or (cash > 0 and (day != bridge["to_session"] or previous != bridge["from_session"] or previous not in by_date))
            panel.put(symbol, day, row["adj_open"], row["adj_close"], 0.0, 0.0, 1.0, 3, break_before)
        basis[symbol] = {
            "quotes": quotes, "actions": actions, "known_corporate_actions": event_basis,
            "vendor_adjusted_quote_response_sha256": supplier["raw_response_sha256"],
            "bridged_event": bridge["to_session"], "bridge_payload_ticker": bridge["ticker"],
        }
        fingerprints[quotes] = storage.digest([{**row,"session":str(row["session"])} for row in q])
        fingerprints[actions] = storage.digest([{**row,"ex_date":str(row["ex_date"])} for row in a])
    return basis


def _subset(path, clock_key, dates):
    date_list = "|".join(sorted(dates)).encode("ascii")
    prefix = re.compile(b'"' + clock_key.encode("ascii") + b'":"(?:' + date_list + b')T')
    with path.open("rb") as stream:
        for line in stream:
            if prefix.search(line):
                yield json.loads(line)


def _upstream(project, recipe):
    scope = recipe["scope"]
    binding = recipe["binding"]
    src = t5_oof._sources(project, scope, binding["runs"], binding["deliveries"],
                          methods._utc(recipe["cutoff"], cutoff=True), historical_replay=True)
    earliest, latest = min(DAYS.values()), max(DAYS.values())
    records, models = {}, {}
    for target in ("T2", "T3"):
        run, store, plan, cap, feature, label, evidence = src[target]
        names = methods.list_methods(target)
        all_starts = [
            storage.read(safe_child(run, names[0], f"fold-{fold:05d}", "receipt.json"))["validation_start"][:10]
            for fold in range(plan["fold_count"])
        ]
        aligned = defaultdict(dict)
        for fold, lower in enumerate(all_starts):
            upper = all_starts[fold + 1] if fold + 1 < len(all_starts) else cap.date().isoformat()
            if lower > latest or upper <= earliest:
                continue
            for method in names:
                folder = safe_child(run, method, f"fold-{fold:05d}")
                receipt, path = methods._read_fold(folder,run.name,method,fold,
                                                  check_model=(target == "T3"),result_store=store)
                if not receipt["fit_count"] or plan["method_params"][method] != receipt["params"]:
                    raise ValueError("Original fold identity or fitted model could not be verified")
                for row in _subset(path, "decision_at", DAYS.values()):
                    if (row["target"] != target or row["feature_version"] != feature or row["label_version"] != label
                            or row["fold"] != fold or row["method"] != method
                            or row["method_version"] != plan["implementation"] or row["unit"] != "return"):
                        raise ValueError("Original April forecast row differs from its registration")
                    known = max(
                        methods._utc(value)
                        for part in (row, receipt)
                        for key in ("available_at", "prediction_published_at", "model_available_at")
                        if (value := part.get(key))
                    )
                    if not methods._utc(row["decision_at"]) < known < methods._utc(row["end_at"]) < cap:
                        raise ValueError("Reconstructed April forecast clock is outside its frozen window")
                    cell = aligned[row["sample_id"]]
                    if method in cell:
                        raise ValueError("Duplicate original April OOF row")
                    cell[method] = row | {"available_by": known.isoformat()}
                if target == "T3":
                    models[fold, method] = (folder / "model.joblib", receipt["model_sha256"])
        records[target] = []
        for cell in aligned.values():
            if cell.keys() != set(names):
                raise ValueError("Original April OOF pair is incomplete")
            ordered = [cell[name] for name in names]
            exemplar = ordered[0]
            for row in ordered:
                if any(row[key] != exemplar[key] for key in
                       ("sample_id", "asset", "benchmark", "decision_at", "available_at", "end_at", "fold")):
                    raise ValueError("April OOF methods are misaligned")
            records[target].append((exemplar | {"available_by": max(row["available_by"] for row in ordered)}, ordered))
    return records, models


def _scores(panel, old, models, run_id):
    from joblib import load
    import numpy as np
    from threadpoolctl import threadpool_limits
    fitted, candidate_rows = {}, defaultdict(list)
    for exemplar, pair in old:
        if all(row["missing_reason"] == MISSING and row["prediction"] is None for row in pair):
            session = exemplar["decision_at"][:10]
            features, _, known = data._features(panel, exemplar["asset"], exemplar["benchmark"],
                                                panel.days, panel.index[session], exemplar["decision_at"])
            if known > exemplar["decision_at"]:
                raise ValueError("Reconstructed feature is late to original decision")
            candidate_rows[exemplar["fold"]].append((exemplar, features, known))
    corrected = []
    for fold, entries in sorted(candidate_rows.items()):
        matrix = np.asarray([features for _, features, _ in entries], dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Reconstructed benchmark features are nonfinite")
        values = {}
        with threadpool_limits(limits=1):
            for method in methods.DEFAULT_PAIR:
                model_path, digest = models[fold, method]
                if storage.file_hash(model_path) != digest:
                    raise ValueError("Saved model changed during reconstruction")
                model = load(model_path)
                values[method] = model.predict(matrix)
                fitted[fold, method] = digest
        for index, (item, _, feature_time) in enumerate(entries):
            components = {method: float(values[method][index]) for method in methods.DEFAULT_PAIR}
            repaired = fsum(components.values()) / len(components)
            if not isfinite(repaired):
                raise ValueError("Old fold model gave a nonfinite reconstructed score")
            corrected.append({
                "sample_id": item["sample_id"], "asset": item["asset"], "benchmark": item["benchmark"],
                "decision_at": item["decision_at"], "available_at": item["available_by"], "end_at": item["end_at"],
                "features_available_at": feature_time, "fold": fold, "original_prediction": None,
                "original_missing_reason": MISSING, "prediction": repaired, "component_predictions": components,
                "scope": SCOPE, "basis": MODE, "source_correction": run_id,
            })
    return corrected, {f"{fold}/{method}": value for (fold, method), value in fitted.items()}


def _universe(root, clock, date_key, allowed):
    member, _ = t3_history._paths(root)
    rows = defaultdict(list)
    query = ("SELECT quarter,cusip,rank,start_utc,end_utc,status,benchmark FROM candidate_intervals "
             "WHERE julianday(start_utc)<=julianday(?) AND julianday(end_utc)>julianday(?)")
    with closing(t3_history._db(member)) as db:
        for quarter, asset, rank, start, end, status, sector in db.execute(query, (clock, clock)):
            start, end = data._stamp(start), data._stamp(end)
            rows[asset].append(dict(valid_from=start[:10], valid_to=end[:10], valid_until_at=end, published_at=start,
                                    membership_id=quarter + "|" + start, trade_eligible=True,
                                    sector=sector if status == "single_sector" and sector in allowed else None))
    return {asset: match["sector"] for asset, records in rows.items()
            if (match := data._membership(records, date_key, clock)) is not None}


def _coverage(project, recipe, calendar, original, corrected):
    base = project.path("results", SCOPE, "t7_position", "split_training", recipe["base_run"])
    receipt = storage.read(base / "receipt.json")
    hold_path, decisions = base / "targets.jsonl", base / "decisions.jsonl"
    for path in (hold_path, decisions):
        if storage.file_hash(path) != receipt["files"][path.name]:
            raise ValueError("T7 original release failed integrity verification")
    holds = {row["as_of"][:10]: row for row in _subset(hold_path, "as_of", DAYS) if row["action_id"] == "hold"}
    daily = {row["decision_at"][:10]: row for row in _subset(decisions, "decision_at", DAYS)}
    sectors_allowed = set(recipe["binding"]["sectors"])
    result = []
    for day, source_date in DAYS.items():
        clock = methods._utc(daily[day]["decision_at"]).isoformat()
        if "no_t3_destination" not in daily[day]["coverage"]["flags"]:
            raise ValueError("Original T7 date is not an observed benchmark reconnection gap")
        universe = _universe(project.data, clock, day, sectors_allowed)
        if not methods._utc(calendar[day][0]).isoformat() < clock < methods._utc(calendar[day][1]).isoformat():
            raise ValueError("Corrected coverage has invalid reference decision clock")
        sectors = {row["asset"]: row["prediction"] for row, _ in original["T2"]
                   if row["decision_at"][:10] == source_date and row["benchmark"] == "SPY"
                   and row["available_by"] <= clock < row["end_at"] and row["prediction"] is not None}
        scores = {item["asset"]: item["prediction"] for item in corrected
                  if item["decision_at"][:10] == source_date and item["available_at"] <= clock < item["end_at"]
                  and universe.get(item["asset"]) == item["benchmark"]}
        donor_weights = defaultdict(float)
        for asset, weight in holds[day]["asset_weights"].items():
            if weight > 0:
                sector = universe.get(asset)
                if sector is None:
                    raise ValueError("Could not confirm original holding industry at the decision")
                donor_weights[sector] += weight
        normal = t7_hierarchy.allocate({
            "decision_at": clock, "market": None, "sectors": sectors, "universe": universe, "scores": scores,
        }, t7_defense.BASELINE)
        positive = Counter(universe[asset] for asset, weight in normal["asset_weights"].items() if weight > 0)
        candidates = [(donor, sector) for donor in donor_weights for sector in positive if sector != donor]
        choice = min(candidates, key=lambda pair: (-donor_weights[pair[0]], -sectors[pair[1]], *pair), default=None)
        chosen = None if choice is None else {
            "donor": choice[0], "recipient": choice[1], "transfer": donor_weights[choice[0]] * t7_defense.TRANSFER,
        }
        result.append({
            "date": day, "decision_at": clock, "original_forecast_date": source_date,
            "old_coverage": "no_t3_destination", "roster_members": len(universe),
            "t2_sectors": len(sectors), "scores_reconstructed": len(scores),
            "positive_t3_counts_by_sector": dict(sorted(positive.items())),
            "reference_equity": fsum(donor_weights.values()), "reference_donor_weights": dict(donor_weights),
            "distinct_donor_recipient_pairs": len(candidates), "eligible_anchor": chosen,
        })
    return result


def _build(project, recipe, run_id, output):
    binding = recipe["binding"]
    version, manifest = t3_history._manifest(project.data, recipe["cutoff"])
    if version != binding["t3_daily_manifest"]:
        raise ValueError("Original price reference changed after registration")
    calendar = _calendar(project.data, manifest)
    bridge = recipe["verified_etf_bridge"]
    bridge_dir = _bridge_path(project, bridge["id"])
    if (storage.file_hash(bridge_dir / "receipt.json") != bridge["receipt_sha256"]
            or storage.file_hash(bridge_dir / "bridges.jsonl") != bridge["payload_sha256"]):
        raise ValueError("April ETF bridge changed after registration")
    verified = {row["ticker"]: row for row in storage.read_lines(bridge_dir / "bridges.jsonl")}
    if (sorted(verified) != bridge["symbols"]
            or any(row["from_session"] != "2025-03-21" or row["to_session"] != "2025-03-24"
                   for row in verified.values())):
        raise ValueError("Verified bridge payload does not match the registered sessions or symbols")
    original, models = _upstream(project, recipe)
    candidates = [row for row, pair in original["T3"]
                  if all(item["missing_reason"] == MISSING and item["prediction"] is None for item in pair)]
    if not candidates:
        raise ValueError("No in-scope original benchmark-only null forecasts")
    panel, quote_basis, fingerprints = _panel(project.data, calendar, manifest,
                                              {row["asset"] for row in candidates},
                                              {row["benchmark"] for row in candidates}, verified)
    repaired, model_hashes = _scores(panel, original["T3"], models, run_id)
    if len(repaired) != len(candidates):
        raise ValueError("Benchmark-gap reconstruction coverage did not reconcile")
    coverage = _coverage(project, recipe, calendar, original, repaired)
    storage.write_lines(output / "forecasts.jsonl", sorted(repaired, key=lambda r: (r["decision_at"], r["asset"])))
    storage.write(output / "coverage.json", coverage)
    storage.write(output / "receipt.json", {
        "run_id": run_id, "mode": MODE, "status": "april_proxy_reconstruction_completed", "scope": SCOPE,
        "cutoff": recipe["cutoff"], "evidence": recipe["evidence"], "prior_run": recipe["base_run"],
        "forecast_rows": len(repaired), "fitted_models": 0, "selected_model_sha256": model_hashes,
        "days_with_eligible_anchor": sum(row["eligible_anchor"] is not None for row in coverage),
        "quote_basis": quote_basis, "verified_etf_bridge": bridge, "bounded_projection_sha256": fingerprints,
        "files": {name: storage.file_hash(output / name) for name in ("coverage.json", "forecasts.jsonl")},
    })


def command(action, base_run, bridge_id):
    project, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    recipe = _recipe(project, cutoff, base_run, bridge_id)
    run_id = storage.digest(recipe)
    training = project.path("training", SCOPE, *ROLE, run_id)
    results = project.path("results", SCOPE, *ROLE, run_id)
    registration, receipt = training / "registration.json", results / "receipt.json"
    if action == "status":
        return {"run_id": run_id, "registration": str(registration), "receipt": str(receipt),
                "status": "completed" if receipt.is_file() else "ready_to_register",
                "observation_rows_read": 0}
    spec = {"protocol": recipe, "protocol_id": run_id, "cutoff": cutoff,
            "fit_identity": {"source_split_run": base_run, "new_model_fits": 0}}
    with study.track(project.scope("training", SCOPE), "evaluation", spec) as trial:
        storage.publish(training, lambda folder: storage.write(folder / "registration.json", recipe))
        if storage.digest(storage.read(registration)) != run_id:
            raise ValueError("April reconstruction registration changed before source access")
        print(f"Registered April T3 proxy reconstruction {run_id}", file=sys.stderr, flush=True)
        storage.publish(results, lambda folder: _build(project, recipe, run_id, folder))
        result = storage.read(receipt)
        if result["run_id"] != run_id or any(storage.file_hash(results / path) != digest
                                              for path, digest in result["files"].items()):
            raise ValueError("April proxy publication failed integrity verification")
        trial.result = {"run_id": run_id, "receipt": str(receipt), "fitted_models": 0}
    return {"run_id": run_id, "receipt": str(receipt), "coverage": str(results / "coverage.json"),
            "forecast_rows": result["forecast_rows"], "days_with_eligible_anchor": result["days_with_eligible_anchor"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "run"))
    parser.add_argument("--base-run", required=True)
    parser.add_argument("--bridge-id", required=True)
    args = parser.parse_args()
    print(json.dumps(command(args.action, args.base_run, args.bridge_id), ensure_ascii=False, indent=2))

