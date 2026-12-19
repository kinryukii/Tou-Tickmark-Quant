"""Apply frozen, targeted T5 label-only minute repairs without fitting or changing the seed account."""
import argparse
from collections import Counter

from . import pipeline, storage, t5_data, t5_history_build as history, t5_replay
from .layout import safe_child
from .t5_publish import publish_reviews

MARK_GAP = "missing_terminal_mark"
QUOTE_GAP = "missing_event_coverage_or_executable_quote"
LABEL_FIELDS = {"paths", "label_missing_reason"}


def _fixes(root, demand, projection, plan):
    required = set()
    for row in demand["rows"]:
        required.update(("mark", asset, (t5_replay._time(row["end_at"]) - history.MINUTE).isoformat())
                        for asset in row["missing_marks"])
        required.update(("sell", row["asset"], at) for at in row["absent_windows"])
    records = {}
    for receipt_id in plan["minute_supplements"]:
        receipt = storage.read(safe_child(root, receipt_id, "label-minute-supplement", "receipt.json"))
        recipe_path = safe_child(root, receipt["recipe"], "label-minute-recipe", "registration.json")
        recipe = storage.read(recipe_path)
        if (storage.digest(receipt) != receipt_id or storage.digest(recipe) != receipt["recipe"]
                or recipe["protocol"] != plan["gap_protocol"]
                or recipe["demand_sha256"] != storage.digest(demand)
                or receipt["cutoff"] != recipe["cutoff"] or recipe["cutoff"] != projection.limit
                or recipe["plans"] != list(history.PLAN_IDS)):
            raise ValueError("T5 minute supplement provenance or cutoff changed")
        for record in receipt["records"]:
            key = record["purpose"], record["asset"], record["at"]
            at = t5_replay._time(record["at"])
            confirms = t5_replay._time(record["available_at"])
            if (key not in required or key in records or record["source_plan"] not in recipe["plans"]
                    or confirms != at + history.PUBLICATION or confirms.date().isoformat() >= projection.limit):
                raise ValueError("Out-of-scope or duplicate T5 supplement minute")
            records[key] = record, storage.digest([receipt_id, record])
    fixes = {}
    for row in demand["rows"]:
        endpoint = t5_replay._time(row["end_at"])
        mark_at = (endpoint - history.MINUTE).isoformat()
        marks, sell = {}, {}
        for asset in row["missing_marks"]:
            item = records.get(("mark", asset, mark_at))
            if item is not None:
                bar, digest = item
                marks[asset] = dict(asset=asset, source=projection.source_ids["minute"], at=row["end_at"],
                                    available_at=bar["available_at"], price=str(t5_replay.positive(bar["close"])),
                                    evidence=digest)
        for stamp in row["absent_windows"]:
            item = records.get(("sell", row["asset"], stamp))
            if item is not None:
                bar, digest = item
                price, volume = t5_replay.positive(bar["open"]), t5_replay.positive(bar["volume"])
                if volume != volume.to_integral_value():
                    raise ValueError("T5 supplemental sell needs an explicit share count")
                sell[row["asset"], t5_replay._time(stamp)] = (price, price, volume, digest)
        fixes[row["asset"], row["decision_at"]] = dict(marks=marks, sell=sell)
    return fixes


def _census(original, replacements, demands, header, manifest, calendars):
    recovered = []
    remaining = Counter()
    for key, before in original.items():
        projected = t5_data._project(before, header, manifest, *calendars, "preflight")
        after = replacements[key]
        checked = t5_data._project(after, header, manifest, *calendars, "preflight")
        reasons = demands[key]["missing_reason"]
        if (projected["sample_id"] != demands[key]["sample_id"] or projected["features"] is None
                or projected["y"] is not None or projected["label_missing_reason"] != reasons):
            raise ValueError("T5 original label-gap identity changed")
        if checked["y"] is not None:
            recovered.append((reasons, checked))
        else:
            remaining[reasons, checked["label_missing_reason"]] += 1
    return dict(recovered=Counter(group for group, _ in recovered),
                successful_rows=len(recovered),
                successful_dates=len({r["decision_at"][:10] for _, r in recovered}),
                successful_assets=len({r["asset"] for _, r in recovered}),
                successful_baseline_rows=sum(r["simple_baseline"] is not None for _, r in recovered),
                remaining=[dict(original=old, current=new, rows=count) for (old, new), count in sorted(remaining.items())])


def build(project, version):
    training = project.path("training", "development", "t5", "protocols", version, "protocol.json")
    plan = storage.read(training)
    if (storage.digest(plan) != version or plan["target"] != "T5" or plan["fit"] is not False
            or plan["cutoff"] != t5_data.HARD_STOP or plan["stage"] != "targeted_historical_label_publication"
            or plan["producer_sha256"] != storage.file_hash(__file__)
            or plan["seed_adapter_sha256"] != storage.file_hash(history.__file__)):
        raise ValueError("T5 label publication protocol mismatch")
    data = safe_child(project.data, "T5")
    root = safe_child(data, "reconstruction")
    demand = storage.read(safe_child(root, plan["gap_protocol"], "label-gap-demand", "coverage.json"))
    if storage.digest(demand) != plan["demand_sha256"] or demand["delivery"] != plan["parent_delivery"]:
        raise ValueError("T5 frozen label demand changed")
    seed_path = project.path("training", "development", "t5", "protocols", plan["parent_version"], "protocol.json")
    seed = storage.read(seed_path)
    if storage.digest(seed) != plan["parent_version"]:
        raise ValueError("T5 seed plan changed")
    projection = history.HistoricalFeatures(project.data, cutoff=plan["cutoff"], reference=seed["feature_coverage"])
    result = project.path("results", "development", "t5", "preparation", version, "coverage.json")
    manifest, parts, _ = t5_data._delivery(data, plan["cutoff"], project.data, True)
    if manifest["version"] == version:
        if result.is_file():
            saved = storage.read(result)
            if saved["delivery_id"] != storage.digest(manifest):
                raise ValueError("T5 published label repair no longer matches its receipt")
            return saved
        census = manifest["historical_rules"]["targeted_label_census"]
    else:
        if storage.digest(manifest) != plan["parent_delivery"] or manifest["reviews_without_next_session"]:
            raise ValueError("T5 parent delivery changed or has unhandled boundary rows")
        fixes = _fixes(root, demand, projection, plan)
        keys = {(r["asset"], r["decision_at"]):r for r in demand["rows"]}
        if fixes.keys() != keys.keys():
            raise ValueError("Invalid T5 targeted label population")
        supplements = seed.get("action_supplements", ())
        distributions = history._cash_distributions(project.data, projection, seed.get("distribution_evidence", ()), supplements)
        anchors, actions = history._daily_inputs(project.data, projection, supplements, distributions)
        print("Verified T5 native cash-event evidence, replaying frozen account", flush=True)
        quotes = history._minutes(project.data, projection, anchors)
        settlement = history.settlement_clocks(projection.sessions)
        upstream, deliveries = (manifest[k] for k in ("upstream", "upstream_deliveries"))
        _, confirmed = t5_replay.replay_equal_t3(
            project, run_id=upstream["T3"], delivery_id=deliveries["T3"], cutoff=projection.limit,
            tape=history._account_tape(projection, anchors, actions, quotes, settlement, distributions),
            initial_cash=seed["initial_cash_usd"])
        events = list(confirmed)
        account_id = storage.digest([manifest["version"], events])
        if account_id != manifest["sources"]["account"]:
            raise ValueError("T5 opening-account economic path changed")
        def raw_key(row):
            return row["asset"], row["decision_at"]

        replacements = {raw_key(row):row for row in history._rows(
            project, seed, projection, quotes, actions, settlement, manifest["sources"], events,
            upstream, deliveries, Counter(), label_window_fixes=fixes)}
        if replacements.keys() != fixes.keys():
            raise ValueError("T5 replay did not reach every registered repair")
        originals = {}
        for row, _ in t5_data._records(parts["t5_reviews"]):
            key = raw_key(row)
            if key in fixes:
                if {k:v for k,v in row.items() if k not in LABEL_FIELDS} != {
                    k:v for k,v in replacements[key].items() if k not in LABEL_FIELDS}:
                    raise ValueError("T5 label repair would change frozen holdings or features")
                originals[key] = row
        if originals.keys() != fixes.keys():
            raise ValueError("T5 review repair could not bind the old rows")
        header = dict(first=manifest["bounds"][0], last=manifest["bounds"][1], last_knowledge_date=manifest["bounds"][2])
        calendars = t5_data._calendar(parts["t5_calendar"], manifest["sources"]["calendar"])
        census = _census(originals, replacements, keys, header, manifest, calendars)
        print("T5 audited target repairs", census, flush=True)
        if not census["successful_rows"]:
            raise ValueError("T5 label repair created no validated label")
        rules = dict(manifest["historical_rules"], protocol=version, prior_delivery=plan["parent_delivery"],
                     label_minute_supplements=plan["minute_supplements"], targeted_label_census=census,
                     repair_code=plan["producer_sha256"])
        new_manifest = publish_reviews(
            project, lambda oof: (replacements.get(raw_key(row),row)
                                  for row, _ in t5_data._records(parts["t5_reviews"])),
            version=version, sources=manifest["sources"], upstream=upstream, upstream_deliveries=deliveries,
            domain_bounds=(*manifest["bounds"], projection.limit), population_id=manifest["population_id"],
            expected_rows=manifest["expected_reviews"], historical_rules=rules, supersedes_delivery=plan["parent_delivery"])
        if new_manifest["version"] != version:
            raise ValueError("Unexpected T5 label delivery version")
    readiness = history._readiness(project, projection)
    readiness.update(protocol=version, targeted_label_census=census,
                     account_census=manifest["historical_rules"]["account_census"])
    storage.publish(result.parent, lambda stage:storage.write(stage / result.name, readiness))
    return readiness


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol_id")
    args = parser.parse_args()
    print(storage.encode(build(pipeline.LAYOUT, args.protocol_id)).decode("utf-8"))
