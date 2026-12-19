"""Run the frozen T6 daily diagnostics on the admitted development delivery."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys

from . import data, pipeline, storage, study, t6_gap, t6_gap_recalibrate, t6_gap_samples
from . import t6_lines, t6_open_history, t6_roster, t6_vintage, t6_vintage_delivery
from .layout import safe_child
from .resources import JobMeter


METHOD = "t6-frozen-daily-risk-v1"
FILES = ("stop-lines.parquet", "opening-diagnostics.parquet", "scorecards.json")


def _protocol(state):
    return {
        "target": "T6", "method": METHOD, "scope": "exposed_development",
        "first_decision": state["daily_training_first_decision"], "last_decision": state["last_decision"],
        "cutoff": state["cutoff"], "universe": "all certified 13F candidates",
        "overnight": "reuse the frozen base and forward-intercept OOF, no refit or new features",
        "stop": {"line_rules": t6_gap._protocol(t6_gap_samples.FEATURES)["line_diagnostics"],
                 "horizon_sessions": 5, "economic_primary": "ES95 versus frozen best simple line",
                 "economic_guards": ["versus continued hold", "no decrease in mean net return"],
                 "executable_quote_latency_capacity_fees": "not bound: no admitted execution input"},
        "opening": {"lookback": 120, "minimum_pairs": 60, "stale_missing_sessions": 5,
                    "quantiles": [0.95, 0.90], "interpolation": "linear",
                    "comparisons": ["I-R", "T-R"], "T_clock_minutes": 10,
                    "terminal_mark": "same-session normal close",
                    "economic_guards": ["no decrease in fill rate", "no increase in tail shortfall"],
                    "executable_quote_latency_capacity_fees": "not bound: no admitted execution input"},
        "paired_bootstrap_trading_day_blocks": [10, 5, 20],
        "promotion": "no promotion without comparable execution and intervals supporting the primary and guards",
    }


def _parents(project, state, base_key, calibration_key):
    if not all(re.fullmatch(r"[a-f0-9]{64}", key) for key in (base_key, calibration_key)):
        raise ValueError("Provide both full T6 development run identities")
    base_receipt, _, _ = t6_gap_recalibrate._source(project, base_key)
    if base_receipt["delivery_id"] != state["delivery_id"] or base_receipt["cutoff"] != state["cutoff"]:
        raise ValueError("The frozen overnight run does not cover this admitted delivery")
    base = t6_gap._receipt(project, "development", base_key, state)
    cal = t6_gap_recalibrate._cached(project, calibration_key, base_key)
    if cal is None:
        raise ValueError("The frozen forward-intercept run is missing")
    cal_receipt = storage.read(cal["receipt"])
    if (cal_receipt.get("cutoff") != state["cutoff"] or cal_receipt.get("exposure") != base_receipt["exposure"]
            or cal_receipt.get("status") != "development_gap_recalibration_complete"
            or cal_receipt.get("method") != t6_gap_recalibrate.METHOD):
        raise ValueError("The frozen calibration must match the development boundary and parent")
    return {"base": base["receipt"], "calibration": cal["receipt"], "base_run": base_key,
            "calibration_run": calibration_key, "calibration_paired_rows": cal["panel"],
            "receipt_hashes": {"base": storage.file_hash(base["receipt"]),
                               "calibration": storage.file_hash(cal["receipt"])}}


def _stop_rows(asset, sessions, days, versions, prices, roster, start, stop):
    anchor = [t6_vintage._reference(prices, asset, days, i, sessions[day][2]) if prices else (None, None)
              for i, day in enumerate(days[:stop])]

    @lru_cache(maxsize=67)
    def outcome(i):
        return t6_vintage._outcome(prices, asset, days, sessions, i, *anchor[i])

    clocks = [sessions[day] for day in days]
    realized = [(t6_gap_samples._first_with(bars, "split_ratio"),
                 t6_gap_samples._first_with(bars, "open", "split_ratio"),
                 t6_gap_samples._first_with(bars, "low", "split_ratio")) for bars in versions]
    for i in range(start, stop):
        day, clock = days[i], clocks[i][2]
        if data._membership(roster, day, clock) is None:
            continue
        j, reference = anchor[i]
        close = reference["close"] if reference else None
        ratio, ewma, q10 = None, None, None
        if reference is not None:
            ewma = t6_vintage._ewma_scale(prices, asset, days, j, clock)
            q10 = t6_vintage._baselines(outcome, i, clock)[0]["downside"]
            bridge = [next((bar["split_ratio"] for bar in reversed(versions[k])
                            if bar["published_at"] <= clock), None) for k in range(j + 1, i + 1)]
            if None not in bridge:
                ratio = math.prod((Decimal(str(value)) for value in bridge), start=Decimal(1))
        vol = -2 * ewma if ewma is not None and 0 < 2 * ewma < 1 else None
        candidates = {name: t6_lines._price_lines(close, {"downside": distance, "upside": None}, ratio)["stop_loss"]
                      for name, distance in zip(t6_gap_samples.LINES, (-.05, vol, q10))}
        active = {name: line["reference_unit_price"] for name, line in candidates.items() if line["price"] is not None}
        touched, evidence = t6_gap_samples._touches(active, realized, days, i, j)
        yield {"asset": asset, "session": day, "decision_at": clock,
               "starts_at": clocks[i + 1][0], "expires_at": clocks[i + t6_gap_samples.HORIZON][1],
               "reference_session": days[j] if reference else None,
               "reference_available_at": reference["published_at"] if reference else None,
               "reference_close": close,
               **{name: {**line, "daily_touch": touched[name], "touch_evidence": evidence[name]}
                  for name, line in candidates.items()}}


def _schemas():
    import pyarrow as pa

    text, number = pa.string(), pa.float64()
    touch = pa.struct([("source", text), ("session", text), ("observed_at", text),
                       ("prior_path_complete", pa.bool_())])
    line = pa.struct([("return", number), ("reference_unit_price", number), ("price", number), ("reason", text),
                      ("daily_touch", pa.bool_()), ("touch_evidence", touch)])
    stop = pa.schema([(name, text) for name in ("asset", "session", "decision_at", "starts_at", "expires_at",
                                                "reference_session", "reference_available_at")]
                     + [("reference_close", number)] + [(name, line) for name in t6_gap_samples.LINES])
    opening = pa.schema([(name, text) for name in ("asset", "session", "threshold_as_of", "regular_close_at",
                                                   "history_missing_reason", "prior_close_available_at",
                                                   "daily_vintage_available_at")]
                        + [("history_pairs", pa.int16())]
                        + [(name, number) for name in ("q95", "q90", "prior_close", "observed_gap",
                                                       "release_in_prior_units", "postclose_release_in_as_traded_units")]
                        + [(name, pa.bool_()) for name in ("daily_abnormal", "absolute_5pct", "timely_open_confirmed")])
    return stop, opening


def _record_rows(rows, writer, schema, buffer, *, final=False):
    import pyarrow as pa

    for row in rows:
        buffer.append(row)
        if len(buffer) == 4096:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            buffer.clear()
    if final and buffer:
        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
        buffer.clear()


def _count_stop(rows, counts, dates):
    for row in rows:
        dates.add(row["session"])
        counts["candidate_rows"] += 1
        for name in t6_gap_samples.LINES:
            line = row[name]
            for field, predicate in (("reference_estimates", line["reference_unit_price"] is not None),
                                     ("priced_in_decision_units", line["price"] is not None),
                                     ("daily_touch_known", line["daily_touch"] is not None),
                                     ("daily_touch_seen", line["daily_touch"] is True)):
                counts[f"{name}_{field}"] += predicate
        yield row


def _count_open(rows, counts, dates, paired_dates):
    for row in rows:
        dates.add(row["session"])
        counts["candidate_rows"] += 1
        counts["threshold_known"] += row["q95"] is not None
        counts["daily_gap_observed"] += row["observed_gap"] is not None
        counts["daily_threshold_event_judged"] += row["daily_abnormal"] is not None
        counts["daily_threshold_abnormal"] += row["daily_abnormal"] is True
        counts["daily_absolute_5pct"] += row["absolute_5pct"] is True
        if row["daily_abnormal"] is not None:
            paired_dates.add(row["session"])
        if row["history_missing_reason"]:
            counts[row["history_missing_reason"]] += 1
        yield row


def _diagnostics(output, source, state):
    import pyarrow.parquet as pq

    def snapshot():
        return t6_vintage_delivery._snapshot(source, pipeline.CUTOFF, expanded=True, earlier_roster=True)

    current, roster, files, _, _ = snapshot()
    if current["delivery_id"] != state["delivery_id"]:
        raise ValueError("T6 delivery changed before daily observations could be read")
    sessions, members = t6_roster.read(source, roster, state["cutoff"])
    days = sorted(sessions)
    opens = [sessions[day][0] for day in days]
    start = days.index(state["daily_training_first_decision"])
    stop = days.index(state["last_decision"]) + 1
    if stop + t6_gap_samples.HORIZON > len(days) or days[-1] >= state["cutoff"]:
        raise ValueError("T6 daily calendar reaches outside the admitted development boundary")
    prices, _ = t6_vintage_delivery.load_daily(safe_child(source, "T6"), files, expanded=True, include_peers=False)
    by_asset = defaultdict(dict)
    for key, bars in prices.items():
        if key[0] in members:
            by_asset[key[0]][key] = bars
    del prices

    stops, opening = Counter(), Counter()
    stop_dates, open_dates, judged_open_dates = set(), set(), set()
    stop_schema, open_schema = _schemas()
    stop_buffer, open_buffer = [], []
    with (pq.ParquetWriter(output / FILES[0], stop_schema, compression="zstd") as stop_writer,
          pq.ParquetWriter(output / FILES[1], open_schema, compression="zstd") as open_writer):
        for asset, membership in sorted(members.items()):
            daily = t6_vintage._bounded_prices(by_asset.pop(asset, {}), sessions, state["cutoff"])
            versions = [daily.get((asset, day), ()) for day in days]
            stop_rows = _stop_rows(asset, sessions, days, versions, daily, membership, start, stop)
            _record_rows(_count_stop(stop_rows, stops, stop_dates), stop_writer, stop_schema, stop_buffer)
            open_rows = (t6_open_history.diagnose(asset, days[i], opens[i], sessions[days[i]][1], threshold,
                                                  previous, versions[i])
                         for i, (threshold, previous) in enumerate(t6_open_history.thresholds(versions, opens))
                         if start <= i < stop and data._membership(membership, days[i], opens[i]) is not None)
            _record_rows(_count_open(open_rows, opening, open_dates, judged_open_dates),
                         open_writer, open_schema, open_buffer)
        _record_rows((), stop_writer, stop_schema, stop_buffer, final=True)
        _record_rows((), open_writer, open_schema, open_buffer, final=True)

    if snapshot()[0]["delivery_id"] != state["delivery_id"]:
        raise ValueError("T6 delivery changed while daily observations were being processed")
    return ({**stops, "candidate_dates": len(stop_dates)},
            {**opening, "candidate_dates": len(open_dates), "daily_threshold_judged_dates": len(judged_open_dates)})


def run(base_key, calibration_key):
    project, meter = pipeline.LAYOUT, JobMeter()
    state = t6_gap_samples.preflight(project.data, cutoff=pipeline.CUTOFF)
    if not state["ready"] or state["kind"] != "real" or state["cutoff"] > pipeline.CUTOFF:
        raise ValueError(f"T6 daily delivery not admitted: {state.get('missing')}")
    parents = _parents(project, state, base_key, calibration_key)
    protocol = _protocol(state)
    official = project.source / "docs" / "target-contracts.md"
    contract = official.read_text(encoding="utf-8")
    section = contract[contract.index("### T6 下一轮训练计划"):contract.index("## 手算复核")]
    modules = ("t6_daily_risk", "t6_open_history", "t6_vintage_delivery", "t6_roster", "t6_vintage",
               "t6_gap_samples", "t6_lines", "t6_samples", "data", "labels")
    spec = {"protocol": protocol, "protocol_id": storage.digest(protocol), "fit_identity": parents,
            "delivery_id": state["delivery_id"], "contract_sha256": storage.digest(section),
            "sources": {name: storage.file_hash(Path(__file__).with_name(name + ".py")) for name in modules}}
    with study.track(project.scope("training", "development"), "evaluation", spec, planned_fit=base_key) as trial:
        registration = project.path("training", "development", "t6", "daily-risk", trial.key, "registration.json")
        if not registration.exists():
            storage.atomic_write(registration, spec)
        if storage.read(registration) != spec:
            raise ValueError("T6 registered daily diagnostic was modified")
        result = project.path("results", "development", "t6", "daily-risk", trial.key)

        def write(temp):
            print(f"T6 frozen daily diagnostics {trial.key}; reading admitted development input", file=sys.stderr, flush=True)
            stop, opening = _diagnostics(temp, project.data, state)
            base_folder = Path(parents["base"]).parent
            calibration_folder = Path(parents["calibration"]).parent
            base_coverage = storage.read(base_folder / "coverage.json")
            scorecards = {
                "overnight_alert": {"status": "reused_frozen_development_oof", "coverage": base_coverage,
                                    "calibration_paired_rows": parents["calibration_paired_rows"],
                                    "base_scores": str(base_folder / "scores.json"),
                                    "calibration_scores": str(calibration_folder / "scores.json")},
                "holding_stop": {"status": "daily_diagnostics_execution_unscored", "coverage": stop,
                                 "paired_executable_samples": 0, "paired_executable_dates": 0,
                                 "net_wealth_es95": None, "promotion": "not_evaluable_no_execution_evidence"},
                "abnormal_open_buy": {"status": "daily_diagnostics_execution_unscored", "coverage": opening,
                                      "known_original_buy_intents": 0, "timely_open_confirmations": 0,
                                      "paired_executable_orders": 0, "paired_executable_dates": 0,
                                      "shortfall_bps": None, "promotion": "not_evaluable_no_execution_evidence"},
            }
            if stop["candidate_rows"] != opening["candidate_rows"]:
                raise ValueError("Opening and stop diagnostics do not cover the same complete candidate panel")
            storage.write(temp / FILES[2], scorecards)
            storage.write(temp / "receipt.json", {"status": "development_daily_diagnostics_complete", "run": trial.key,
                          "admission": state, "exposure": "2025_exposed_development", "parents": parents,
                          "registration": str(registration), "new_fits": 0, "resources": meter.snapshot(),
                          "payload_sha256": {name: storage.file_hash(temp / name) for name in FILES}})

        created = storage.publish(result, write)
        receipt_path = safe_child(result, "receipt.json")
        receipt = storage.read(receipt_path)
        if (receipt["run"] != trial.key or receipt["parents"] != parents
                or any(storage.file_hash(safe_child(result, name)) != receipt["payload_sha256"][name] for name in FILES)):
            raise ValueError("T6 daily output differs from its frozen identity")
        trial.result = {"run": trial.key, "status": receipt["status"], "receipt": str(receipt_path),
                        "scores": str(safe_child(result, FILES[2])), "reused": not created,
                        "new_result_bytes": storage.tree_bytes(result) if created else 0}
        return trial.result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-run", required=True)
    cli.add_argument("--calibration-run", required=True)
    args = cli.parse_args()
    try:
        result = run(args.base_run, args.calibration_run)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=True), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
