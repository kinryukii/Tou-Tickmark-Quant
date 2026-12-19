"""Materialize a development T5-V4 historical holding panel; never fit or trade."""
import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal
import gzip
import json
from pathlib import Path
import time

from . import (account, pipeline, storage, t5_reconstruct, t5_execution_supply, t3_backtest_delivery, t3_backtest_rules,
               t5_data, t5_sector_oof, t5_replay, t5_history_build, t5_history_minutes,
               t5_history_daily, t5_v4_inputs as inputs, t5_v4_actions as value)
from .layout import safe_child
from .resources import JobMeter
from .t5_execution_supply import settlement_clocks
from .t5_history_build import MINUTE, PUBLICATION
from .t5_reconstruct import clock_pairs

STOP = "2026-01-01"


def register(project, parent):
    folder = project.path("training", "development", "t5", "protocols")
    base = storage.read(safe_child(folder, parent, "protocol.json"))
    if (storage.digest(base) != parent or base["stage"] != "T5-V4-R1-reconstruction"
            or base["scope"] != "development" or base["formal_test"] is not False
            or base["fit"] is not False or base["cutoff"] != STOP or pipeline.CONFIG["development_end_exclusive"] != STOP):
        raise ValueError("Wrong T5 development boundary")
    sector = t5_sector_oof.binding(project, base["t12_plan"])
    receipt = t3_backtest_delivery.verify(project, base["t3_plan"])
    modules = [inputs, value, account, t5_reconstruct, t5_execution_supply, t5_history_minutes, t5_history_daily, t5_replay, t5_data,
               t5_history_build, t3_backtest_rules, t5_sector_oof, t3_backtest_delivery]
    codes = {m.__name__: storage.file_hash(m.__file__) for m in modules}
    plan = dict(base, parent=parent, implementation=storage.file_hash(__file__), sources=codes,
                t3_receipt=receipt, sector_source=sector, sector_run=storage.digest(sector),
                starting_cash=pipeline.CONFIG["initial_cash_usd"], terms=value.TERMS,
                bands=list(value.BANDS), lot="1e-6; isolated sleeve; prior raw close x1.10 limit",
                admission="T5 native confirmed opening and matching original price within 0.5%. "
                          "No test of future bars. Confirmed neutral transitions only. "
                          "No fills imputed. Latest available T1/T2, original T3 nomination until expiry.",
                output="independent conditional positions, not a continuous NAV or an OOF fit")
    key = storage.digest(plan)
    dest = safe_child(folder, key)
    storage.publish(dest, lambda stage: storage.write(stage / "protocol.json", plan))
    if storage.read(dest / "protocol.json") != plan:
        raise ValueError("Changed V4 protocol")
    return plan, key


def review_mark(tape, day, minute):
    # Never use the execution bar as a feature.
    bar = inputs.quote(tape, day, minute - 2)
    return bar[1] if bar else None


def _missing(prices, day):
    rec = prices.get(day)
    if not rec:
        return "no_native_action_source"
    return rec[3]


def _hist_bar(tape, asset, clock, sessions, settlement, source):
    day = clock.date().isoformat()
    i = (clock - sessions[day][0]) // MINUTE
    bar = inputs.quote(tape, day, i)
    if not bar or day not in settlement:
        return None
    return dict(asset=asset, session=day, source=source, status="observed",
                open=bar[0], volume=bar[2], evidence=bar[3], start_at=clock.isoformat(),
                end_at=(clock+MINUTE).isoformat(), published_at=(clock+PUBLICATION).isoformat(),
                settle_at=settlement[day].isoformat())


def _target(op, asset, at, end, fixed, prices, tape, sessions, settlement, mark):
    next_day = end.date().isoformat()
    reason = _missing(prices, next_day)
    if reason:
        return dict(reason=reason)
    first, last = (_hist_bar(tape, asset, dt, sessions, settlement, op.source) for dt in (at, end))
    if not first or not last:
        return dict(reason="no_current_executable_quote" if not first else "no_next_executable_quote_or_settlement")
    # Confirm next day's neutral corporate-action evidence only after its daily close.
    mature = sessions[next_day][1] + timedelta(minutes=5)
    if mature.date().isoformat() >= STOP:
        return dict(reason="immature")
    return value.actions(op, asset, at, end, first, last, fixed, mature, mark)


def _cohort(env, asset, nomination, prices, tape, daily, key, emit):
    plan, dates, ix, sessions, clocks, settlement, panel, counts = env
    origin, day, sector, score = nomination
    i = ix[day]
    hid = storage.digest([plan["t3_plan"], "candidate", asset, origin, sector])
    record = dict(holding=hid, asset=asset, sector=sector, nomination_at=origin,
                  entry_session=day, nomination_score=score)
    def skip(reason):
        counts["entry_gap."+reason] += 1
        emit("holdings", dict(record, reason=reason))
    prior = prices.get(origin[:10])
    anchor = prices.get(day)
    if not anchor or not anchor[4] or not anchor[1]:
        return skip("no_unadjusted_open_or_disclosure")
    if not prior or not prior[4] or not prior[1] or not prior[2]:
        return skip("no_verified_previous_close")
    if _missing(prices, day):
        return skip("opening_action_unverified")
    if t5_replay._time(origin) >= sessions[day][0]:
        raise ValueError("Entry before nomination")
    first = inputs.quote(tape, day, 0)
    if not first:
        return skip("no_matched_open")
    start = sessions[day][0]
    op, events = value.buy(storage.digest([key, hid]), plan["starting_cash"], asset, start, prior[2][1], first)
    if op is None:
        return skip("unfilled_buy")
    fixed = {"baseline_missing_reason": "fixed_exit_outside_development_calendar"}
    due = None
    if i + 4 < len(dates):
        due = clocks[dates[i+4]][-1][0]
        fixed = dict(at=due.isoformat(), known_at=(start+PUBLICATION).isoformat(), evidence=hid)
    shares, basis = op.book.positions[asset], op.book.basis[asset]
    record.update(events=events, account=op.source, open_evidence=first[3], cash=op.book.cash,
                  shares=shares, basis=basis, due=fixed, prior=prior[2][1], reason="")
    emit("holdings", record)
    counts["filled_holdings"] += 1
    invalid = ""
    for age, session in enumerate(dates[i:i+7], 1):
        if age > 1:
            invalid = invalid or _missing(prices, session)
        for at, end, clock_gap in clocks[session]:
            op.advance([], as_of=at)
            offset = (at-sessions[session][0]) // MINUTE
            phase = ("no_schedule" if due is None else "early" if at < due else
                     "due" if at == due else "extension_probe")
            sample = storage.digest([hid, at.isoformat()])
            current = panel.lookup(at, sector)
            if current and (current["available_at"] > at.isoformat() or
                            current["decision_at"] >= at.isoformat() or current["end_at"] <= at.isoformat()):
                raise ValueError("Inadmissible industry forecast")
            mark = review_mark(tape, session, offset)
            window = (tape[session][3].get(at) if session in tape else None)
            missing = []
            if invalid:
                missing.append("state_unverified")
            if not current:
                missing.append("T2_not_available")
            if not mark:
                missing.append("no_visible_mark")
            if not window or window[2]:
                missing.append(window[2] if window else "no_minute_prefix")
            if session not in daily:
                missing.append("no_daily_history")
            if age > 5:
                missing.append("T3_seed_expired")
            row = dict(sample=sample, holding=hid, asset=asset, sector=sector, at=at.isoformat(),
                       phase=phase, age=age, fixed_exit=fixed.get("at"), state_gap=invalid,
                       H=shares if not invalid else None, Q=shares if not invalid else None,
                       basis=basis if not invalid else None, cash=op.book.cash if not invalid else None,
                       realized_ytd=0 if not invalid else None, pending=0 if not invalid else None,
                       mark=mark, unrealized=(Decimal(str(mark))*shares/basis-1 if mark and not invalid else None),
                       market_sector=current, t3_origin=origin, t3_at_entry=score, daily=daily.get(session),
                       minute=window[:2] if window else None, feature_gaps=missing)
            emit("reviews", row)
            counts["reviews"] += 1
            counts["t2_linked" if current else "t2_missing"] += 1
            counts["reviews."+phase] += 1
            if not current:
                counts["t2_gap."+phase] += 1
            if not invalid:
                counts["confirmed_reviews"] += 1
            if not missing:
                counts["complete_inputs"] += 1
            if invalid or clock_gap:
                label = dict(reason=invalid or clock_gap)
            else:
                label = _target(op, asset, at, end, fixed, prices, tape, sessions, settlement, mark)
            if label.get("pair_usd") is not None:
                counts["paired"] += 1
                counts["paired."+phase] += 1
                counts["paired_with_t2"] += int(bool(current))
                counts["paired_absent_only_t2"] += int(missing == ["T2_not_available"])
                all5 = len({b["target"] for b in label["actions"] if "g_bp" in b}) == len(value.BANDS)
                counts["all_five_labels"] += int(all5)
                label["fixed_comparable"] = bool(due and at <= due and (due == at or due >= end))
                label["feature_complete"] = not missing
                label["five_ready"] = bool(all5 and not missing)
                counts["fixed_comparable"] += int(label["fixed_comparable"])
                counts["paired_with_inputs"] += int(not missing)
                counts["five_ready"] += int(label["five_ready"])
            else:
                counts["label_gap."+label["reason"]] += 1
            emit("labels", dict(label, sample=sample, holding=hid, at=at.isoformat()))

def _build(project, plan, key, folder, pilot):
    import contextlib
    t0 = time.monotonic()
    meter = JobMeter()
    counts, used = Counter(), {}
    cal = plan["calendar"]
    part = t5_data.shared_calendar_parts(project.data, cal["shared_calendar"], STOP)
    sessions, succ = t5_data._calendar(part, cal["source_identity"])
    dates = sorted(sessions)
    ix = {day: i for i, day in enumerate(dates)}
    settlement = settlement_clocks(sessions)
    clocks = defaultdict(list)
    for day, start, end, gap in clock_pairs(sessions, succ):
        clocks[day].append((start, end, gap))
    panel = t5_sector_oof.load(project, plan["t12_plan"], expected_run=plan["sector_run"])
    found = inputs.nominations(project, plan, succ, counts)
    prices = inputs.daily_panel(project.data, plan, found)
    sources = inputs.minute_sources(project.data, plan, found)
    env = (plan, dates, ix, sessions, clocks, settlement, panel, counts)
    sets = defaultdict(set)
    grouped, gaps = Counter(), Counter()
    complete = []
    streams = {}
    active = {}
    def emit(name, row):
        if folder:
            streams[name].write(storage.encode(row)+b"\n")
        if name == "reviews":
            active.update(row)
            gaps.update(row["feature_gaps"])
            if not row["state_gap"]:
                sets["review_dates"].add(row["at"][:10])
                sets["review_assets"].add(row["asset"])
        if name == "labels" and row.get("pair_usd") is not None:
            if active["sample"] != row["sample"] or not row["at"] < row["available_at"] < STOP:
                raise ValueError("Review alignment/maturity")
            if row["five_ready"]:
                complete.append((row["at"][:10], row["available_at"], row["holding"], row["fixed_comparable"]))
                for field in ("asset", "holding", "sector"):
                    sets["ready_"+field].add(active[field])
                grouped[active["sector"]] += 1
                counts["ready."+active["phase"]] += 1
                counts["ready_fixed"] += int(row["fixed_comparable"])
            sets["paired_holdings"].add(row["holding"])
            sets["paired_dates"].add(row["at"][:10])
    with contextlib.ExitStack() as stack:
        if folder:
            for name in ("holdings", "reviews", "labels"):
                streams[name] = stack.enter_context(gzip.GzipFile(filename=str(folder/(name+".jsonl.gz")),
                                                                    mode="wb", compresslevel=3, mtime=0))
        print("T5-V4 projecting confirmed holdings", flush=True)
        for asset, noms in sorted(found.items()):
            px = prices[asset]
            needed = set()
            for _, day, _, _ in noms:
                if day in px and px[day][1]:
                    needed.update(dates[ix[day]:ix[day]+8])
            tape = inputs.minute_tape(project.data, sessions, px, sources[asset], needed, used, counts)
            base = inputs.completed_features(dates, px)
            for nom in noms:
                _cohort(env, asset, nom, px, tape, base, key, emit)
                if pilot and counts["filled_holdings"] >= 3:
                    break
            if pilot and counts["filled_holdings"] >= 3:
                break
            if tape:
                print("cumulative", counts["filled_holdings"], counts["paired"], counts["five_ready"], flush=True)
    if not counts["paired"] or not counts["filled_holdings"]:
        raise ValueError("No evidence-backed paired sample")
    if counts["reviews"] != counts["paired"] + sum(v for k,v in counts.items() if k.startswith("label_gap.")):
        raise ValueError("Unreconciled review counts")
    ready = sorted({v[0] for v in complete})
    folds = []
    size = pipeline.CONFIG["fold_dates"]
    for j in range(pipeline.CONFIG["first_train_dates"], len(ready), size):
        test = set(ready[j:j+size])
        mature = {d for d,m,h,k in complete if m < ready[j]}
        valid = [(h,k) for d,m,h,k in complete if d in test]
        folds.append(dict(first=ready[j], last=max(test), mature_days=len(mature),
                          possible=len(mature)>=pipeline.CONFIG["first_train_dates"],
                          holding_count=len(set(h for h,k in valid)), paired=len(valid),
                          fixed=sum(k for h,k in valid)))
    result = dict(protocol=key, parent=plan["parent"], mode="development_historical_proxy",
                  stage="preparation_only", new_fits=0, training_started=False, official_test=False,
                  counts=dict(counts), distinct={k:len(v) for k,v in sets.items()}, by_sector=dict(grouped),
                  feature_gaps=dict(gaps), ready_dates=len(ready), first=ready[:1], last=ready[-1:],
                  possible_folds=sum(v["possible"] for v in folds), fold_preview=folds,
                  retired_gap_reconciled=None, retired_reason="original review payloads retired; changed cohort",
                  seconds=round(time.monotonic()-t0, 2), resources=meter.snapshot())
    if folder:
        storage.write(folder/"evidence.json", used)
        result["files"] = {f.name:dict(sha256=storage.file_hash(f), bytes=f.stat().st_size)
                           for f in folder.iterdir() if f.is_file()}
        storage.write(folder/"manifest.json", result)
    return result


def verify(folder, key):
    result = storage.read(safe_child(folder, "manifest.json"))
    if result["protocol"] != key or result["training_started"] is not False:
        raise ValueError("Unexpected T5 receipt")
    required = {"holdings.jsonl.gz", "reviews.jsonl.gz", "labels.jsonl.gz", "evidence.json"}
    c = result["counts"]
    if (set(result["files"]) != required or c["reviews"] != c["paired"] + sum(
            n for k, n in c.items() if k.startswith("label_gap.")) or
            c["positive_nominations"] != c["filled_holdings"] + c.get("outside_t5_calendar", 0)
            + sum(n for k, n in c.items() if k.startswith("entry_gap.")) or
            c["reviews"] != c["t2_linked"] + c.get("t2_missing", 0)):
        raise ValueError("Incomplete V4 manifest or counts")
    for name, item in result["files"].items():
        path = safe_child(folder, name)
        if path.stat().st_size != item["bytes"] or storage.file_hash(path) != item["sha256"]:
            raise ValueError("Incomplete T5 release")
    return result


def run(project, parent, pilot=False):
    plan, key = register(project, parent)
    print("T5-V4", key, "pilot" if pilot else "release", flush=True)
    if pilot:
        return _build(project, plan, key, None, True)
    folder = safe_child(project.data, "T5", "reconstruction", key, "v4")
    path = project.path("results", "development", "t5", "preparation", key)
    storage.publish(folder, lambda tmp: _build(project, plan, key, tmp, False))
    result = verify(folder, key)
    storage.publish(path, lambda tmp: storage.write(tmp/"coverage.json", result))
    if storage.read(path/"coverage.json") != result:
        raise ValueError("Coverage does not match delivery")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent", required=True)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    result = run(pipeline.LAYOUT, args.parent, args.pilot)
    print(json.dumps({k:v for k,v in result.items() if k not in ("fold_preview", "files")}, ensure_ascii=False))
