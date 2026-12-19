"""Register an offline 2022 T8 price and corporate-action supply plan."""

from collections import Counter, defaultdict
import math
import re

import pyarrow.dataset as ds

from tickmark import data, layout, methods, pipeline, storage, t3_history, t4_data, t5_oof, t7_position
from tools import t4_replay_prices


RUN = "dc5e7b0b15e4b527f29da89e2cdadd8fc7b7c0888feb80b519fc8e969ca42b63"
DELIVERY = "15817c9a6e661766761b6332e795fad965ff32a0c253f0528ff7a14aaac39b4a"
START = "2022-01-01"
END = "2023-01-01"
FOLDER = ("t8_portfolio", "price_supply")
ARMS = ("t3_ab_equal", "industry_relative_20")
ACCOUNT = "t8-development-2022-supply"


def _preregister(project):
    if pipeline.CUTOFF != data.HARD_STOP or t3_history.identity(project.data, pipeline.CUTOFF) != DELIVERY:
        raise ValueError("Current T3 delivery or development cutoff differs from this registered screen")
    path = layout.safe_child(project.data, "T4", t4_data.REPLAY_MANIFEST)
    manifest, parts, cutoff = data._manifest(project.data, pipeline.CUTOFF, declaration=storage.read(path))
    if manifest["kind"] != "real" or cutoff != pipeline.CUTOFF:
        raise ValueError("The historical ticker roster is not in the registered development domain")
    roster = [(p, f) for p, f in parts if p["role"] == "universe" and p["first"] < END and p["last"] >= START]
    if not roster:
        raise ValueError("No frozen 2022 historical ticker roster")
    plan = {
        "schema": "t8-2022-offline-price-supply-v1", "scope": "development",
        "cutoff": cutoff, "session_window": [START, END], "t3_run": RUN, "t3_delivery": DELIVERY,
        "ticker_roster": [p for p, _ in roster], "allocation": "fixed_equal",
        "screen": "Finite frozen A and B and same-clock original 20-session relative-strength feature.",
        "strategy": "Each arm rebalances at the regular next open, retaining the last target on sessions without a scorable decision. Terminal marking at the last 2022 close; no forced liquidation.",
        "supply": "Require raw open for rebalance legs, prior closes for target sizing, raw daily closes and corporate-action coverage while shares could be held. Any observed raw non-neutral action requires separate qualification.",
        "tickers": "Use only a unique ticker-to-CUSIP match in the frozen T4 roster already published by the requested session open.",
        "restriction": "Offline preflight. No realised target, return, model fit, credential, provider call or formal input.",
        "implementation": {"planner": storage.file_hash(__file__), **pipeline._implementation(
            "t3_history", "t5_oof", "data", "t7_position", "account", "methods")},
    }
    identity = storage.digest(plan)
    folder = project.path("training", "development", *FOLDER, identity)
    registration = folder / "registration.json"
    storage.publish(folder, lambda stage: storage.write(stage / registration.name, plan))
    if storage.read(registration) != plan:
        raise ValueError("Supply registration identity mismatch")
    return identity, registration, roster


def _frozen_targets(project, sessions, panel):
    source = t5_oof._sources(project, "development", {"T3": RUN}, {"T3": DELIVERY},
                             methods._utc(pipeline.CUTOFF, cutoff=True), True, targets=("T3",))["T3"]
    scores = defaultdict(dict)
    counts = Counter()
    signal_days = set()
    for decision, known, _, forecast in t5_oof._forecasts("T3", *source):
        day = decision.date().isoformat()
        if day >= END:
            break
        if day < START:
            continue
        signal_days.add(day)
        entry_at = methods._utc(forecast["target_start_at"])
        entry = entry_at.date().isoformat()
        if entry >= END:
            counts["subsequent_year_execution_rows"] += 1
            continue
        if day not in sessions or entry not in sessions:
            raise ValueError("Fold clocks do not map to the registered calendar")
        if methods._utc(sessions[day][2]) != decision or methods._utc(sessions[entry][0]) != entry_at:
            raise ValueError("Fold decision/open clock differs from the registered calendar")
        if known > methods._utc(sessions[entry][0]):
            counts["late_oof_rows"] += 1
            continue
        asset, sector = forecast["subject"], forecast["benchmark"]
        counts["causal_ab_prediction_rows"] += 1
        try:
            _, strength, observed = data._features(panel, asset, sector, panel.days, panel.index[day],
                                                  sessions[day][2])
        except LookupError:
            counts["missing_simple_baseline_rows"] += 1
            continue
        if not math.isfinite(strength) or methods._utc(observed) > decision:
            raise ValueError("Industry-relative strength is invalid at decision time")
        frame = scores[day, entry]
        if asset in frame:
            raise ValueError("Duplicate asset in decision cross-section")
        frame[asset] = (forecast["prediction"], strength, sector)

    counts["causal_ab_decision_days"] = len(signal_days)
    targets = []
    for (day, entry), rows in sorted(scores.items()):
        sectors = {asset: values[2] for asset, values in rows.items()}
        funded = {}
        for index, arm in enumerate(ARMS):
            proposal = t7_position.make_target(ACCOUNT, sessions[day][2],
                                               {a: v[index] for a, v in rows.items()}, sectors=sectors)
            funded[arm] = sorted(a for a, weight in proposal["asset_weights"].items() if weight > 0)
            counts[f"{arm}_positive_rows"] += len(funded[arm])
        counts["common_score_rows"] += len(rows)
        targets.append(dict(decision=day, execution=entry, common_scores=len(rows), funded=funded))
    return targets, counts


def _security_sessions(targets, days):
    scheduled = {t["execution"]: t for t in targets}
    if len(scheduled) != len(targets):
        raise ValueError("Multiple decisions schedule the same regular opening")
    required = defaultdict(set)
    held = set()
    for day in days:
        if day in scheduled:
            target = scheduled[day]
            next_held = set().union(*target["funded"].values())
            for asset in held | next_held:
                required[asset, day].add("open")
                required[asset, target["decision"]].add("close")
            for asset in held:
                required[asset, day].add("actions")
            held = next_held
        for asset in held:
            required[asset, day].update(("close", "actions"))
    return required


def _ticker_evidence(roster, sessions):
    candidates = defaultdict(set)
    identities = defaultdict(set)
    for part, path in roster:
        if storage.file_hash(path) != part["sha256"]:
            raise ValueError("Frozen ticker roster checksum changed")
        table = ds.dataset(str(path), format="parquet")
        selected = (ds.field("valid_from") < END) & (ds.field("valid_to") >= START)
        columns = ["asset", "ticker", "valid_from", "valid_to", "published_at"]
        for batch in table.to_batches(columns=columns, filter=selected, use_threads=False):
            for row in batch.to_pylist():
                symbol = str(row["ticker"] or "").strip().upper().replace(".", "-")
                if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,11}", symbol):
                    continue
                known = methods._utc(row["published_at"])
                for day, item in sessions.items():
                    if row["valid_from"] <= day <= row["valid_to"] and known <= methods._utc(item[0]):
                        identities[symbol, day].add(row["asset"])
                        candidates[row["asset"], day].add(symbol)
    return {key: symbol for key, symbols in candidates.items() if len(symbols) == 1
            for symbol in symbols if identities[symbol, key[1]] == {key[0]}}


def _find_gaps(required, panel, tickers):
    price_gaps = set()
    flags = []
    counts = Counter()
    columns = {name: i for i, name in enumerate(t3_history.COLUMNS)}
    for (asset, day), uses in sorted(required.items(), key=lambda row: (row[0][1], row[0][0])):
        panel_rows = panel.assets.get(asset)
        record = panel_rows[panel.index[day]] if panel_rows is not None else None
        basis = int(record[columns["basis"]]) if record is not None and math.isfinite(record[columns["basis"]]) else 0
        row = {"asset": asset, "session": day, "uses": sorted(uses), "ticker": tickers.get((asset, day)),
               "price_basis": t3_history.SOURCE.get(basis, "missing")}
        missing = [field for field in ("open", "close") if field in uses and basis != 2]
        if missing:
            price_gaps.add((asset, day))
            counts["missing_raw_open"] += "open" in missing
            counts["missing_raw_close"] += "close" in missing
            row["missing_price_fields"] = missing
        if "actions" in uses:
            if basis != 2:
                action = "requires_coverage_no_raw_daily"
            elif record[columns["cash"]] > 0:
                action = "cash_distribution_pay_and_tax_unverified"
            elif record[columns["split"]] != 1:
                action = "split_effective_ratio_requires_confirmation"
            else:
                action = "no_event_reported_by_raw_daily_action_coverage_unverified"
            row["action_screen"] = action
            counts[action] += 1
        if missing or "actions" in uses:
            flags.append(row)
    counts["required_security_sessions"] = len(required)
    counts["missing_raw_security_sessions"] = len(price_gaps)
    counts["unrequestable_missing_security_sessions"] = sum(key not in tickers for key in price_gaps)
    return price_gaps, flags, counts


def _requests(gaps, tickers, sessions):
    resolved = sorted(gaps.intersection(tickers))
    by_asset = defaultdict(list)
    for asset, day in resolved:
        by_asset[asset].append((asset, day))
    requests = []
    for asset, keys in by_asset.items():
        roster = ({"asset": asset, "ticker": tickers[asset, day], "valid_from": day, "valid_to": day} for _, day in keys)
        for symbol, by_day in t4_replay_prices._identity_groups(keys, roster, sessions):
            requests.append(dict(ticker=symbol, cusip=asset, start=min(by_day), end=max(by_day),
                                 sessions=sorted(by_day), fields=["date", "open", "close", "divCash", "splitFactor"]))
    if sum(len(r["sessions"]) for r in requests) != len(resolved):
        raise ValueError("Request grouping lost an admitted CUSIP/date or crossed a ticker identity")
    return sorted(requests, key=lambda r: (r["start"], r["ticker"], r["cusip"]))


def main():
    project = pipeline.LAYOUT
    identity, registration, roster = _preregister(project)
    output = project.path("results", "development", *FOLDER, identity)

    def build(stage):
        _, _, sessions, _, panel = t3_history.load(project.data, pipeline.CUTOFF)
        calendar = {day: sessions[day] for day in panel.days if START <= day < END}
        targets, coverage = _frozen_targets(project, sessions, panel)
        if not targets or not calendar:
            raise ValueError("No scorable 2022 frozen decisions or sessions")
        required = _security_sessions(targets, calendar)
        tickers = _ticker_evidence(roster, calendar)
        gaps, flags, counts = _find_gaps(required, panel, tickers)
        requests = _requests(gaps, tickers, calendar)
        for name, rows in (("targets.jsonl", targets), ("evidence-gaps.jsonl", flags), ("requests.jsonl", requests)):
            storage.write_lines(stage / name, rows)
        hashes = {name: storage.file_hash(stage / name) for name in ("targets.jsonl", "evidence-gaps.jsonl", "requests.jsonl")}
        storage.write(stage / "summary.json", dict(identity=identity, registration=str(registration),
                      status="offline_screen_complete", sessions=len(calendar), decisions=len(targets),
                      first_decision=targets[0]["decision"], last_decision=targets[-1]["decision"],
                      first_execution=targets[0]["execution"], last_execution=targets[-1]["execution"],
                      coverage=dict(coverage), gaps=dict(counts), request_batches=len(requests),
                      request_sessions=sum(len(r["sessions"]) for r in requests),
                      first_request=requests[0] if requests else None, hashes=hashes))

    storage.publish(output, build)
    result = storage.read(output / "summary.json")
    if result["identity"] != identity or any(storage.file_hash(output / n) != h for n, h in result["hashes"].items()):
        raise ValueError("Completed supply output checksum mismatch")
    print(storage.encode({**result, "output": str(output)}).decode())


if __name__ == "__main__":
    main()
