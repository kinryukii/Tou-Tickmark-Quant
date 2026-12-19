"""Dimensionless T5 H2 historical return panel on the frozen T3 nominations.

No currency, executable size, holdings or account labels. This is a separate
same-scale Yahoo/Syncster proxy. Daily price levels never become dollar marks.
"""
import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import gzip
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import pipeline, storage, t5_data, t5_reconstruct, t5_v4_inputs as inputs
from .data import HARD_STOP
from .layout import safe_child
from .resources import JobMeter

SCOPE = "393ccee7ce202aa804ed34cc3ca6397407924c74293bd68bc73316ca4084333e"
PARENT = "748a7f13bc3fd957537b0732340d9da002630ff02ed88f09c487f49360488c9d"
LIMIT = 550 * 1024**2


def _bound(project, key):
    p = storage.read(project.path("training", "development", "t5", "protocols", key, "protocol.json"))
    if (storage.digest(p) != key or p["target"] != "T5" or p["scope"] != "development"
            or p["fit"] is not False or p["formal_test"] is not False
            or p["cutoff"] != HARD_STOP or HARD_STOP != "2026-01-01"
            or pipeline.CONFIG["development_end_exclusive"] != HARD_STOP):
        raise ValueError("Invalid development scope")
    return p


def register(project):
    scope, base = _bound(project, SCOPE), _bound(project, PARENT)
    if scope["parent"] != PARENT or scope["stage"] != "T5-V4-expansion-coverage-1":
        raise ValueError("Unknown scope")
    modules = (inputs, inputs.daily, inputs.minute, inputs.delivery, inputs.routes, t5_data, t5_reconstruct)
    for module in modules:
        if storage.file_hash(module.__file__) != base["sources"][module.__name__]:
            raise ValueError("Changed dependency: " + module.__name__)
    if base["calendar"]["exclusive_cutoff"] != HARD_STOP:
        raise ValueError("Calendar boundary changed")
    keys = []
    for key in base["minutes"]:
        spec = inputs.protocol(project.data, "historical-minutes", key)
        if spec["source"] == "syncster":
            if spec["exclusive_cutoff"] != HARD_STOP or spec["raw_directory"] != "美股分钟线/syncster":
                raise ValueError("Minute source mismatch")
            keys.append(key)
    if not keys:
        raise ValueError("No approved same-scale minute archive")
    plan = dict(target="T5", stage="T5-V4-relative-H2-v1", scope="development", cutoff=HARD_STOP,
                fit=False, formal_test=False, audit=SCOPE, parent=PARENT, implementation=storage.file_hash(__file__),
                minutes=keys, daily=base["daily"], t3_plan=base["t3_plan"],
                units="dimensionless historical price ratio only, no dollar label or execution",
                cohort="all candidate nomination entry day through day seven, union by asset and review",
                screen="native or disclosure-boundary Yahoo split-adjusted, same traded CUSIP and disclosure, "
                       "neutral action checks and Syncster first-minute open within 0.5 percent on each day",
                inputs="last completed daily return, volatility over 20 returns and published 30m return",
                outcome="next regular session same NY clock bar open / current review bar open - 1, "
                        "negative flag and negative part squared. Maturity at next close + 5 min or later.",
                missing="retain every review and report missing inputs and endpoints independently",
                resource=dict(workers=1, peak_working_set_limit=LIMIT))
    key = storage.digest(plan)
    dest = project.path("training", "development", "t5", "protocols", key)
    storage.publish(dest, lambda tmp: storage.write(tmp / "protocol.json", plan))
    if storage.read(dest / "protocol.json") != plan:
        raise ValueError("Changed protocol")
    return key, base, plan


def _daily_item(rec):
    if rec["traded_cusip"] != rec["cusip"]:
        return None
    if rec["price_basis"] != "vendor_split_adjusted" or rec["source"] != "Yahoo Finance":
        return None
    if not rec["full_session_within_disclosure_window"]:
        return None
    q, _, obs, gap, _ = inputs.daily_item(rec)
    # Keep a separate current-day open check. Today's close is for later days only.
    op = rec["open"]
    if not op or not math.isfinite(op) or op <= 0 or gap:
        op = None
    return q, op, obs, gap, True


def _daily(root, plan, required):
    spec = inputs.protocol(root, "historical-daily", plan["daily"])
    if spec["policy"]["cutoff_exclusive"] != HARD_STOP:
        raise ValueError("Daily freeze mismatch")
    columns = sorted(set(inputs.DAY_FIELDS) | set(inputs.ACTION_FIELDS))
    out = defaultdict(dict)
    for part in spec["parts"]:
        if part["kind"] not in ("native", "disclosure_boundary"):
            continue
        path = safe_child(root, *Path(part["path"]).parts)
        edges = part["first"], part["last"]
        if (not edges[0] <= edges[1] < HARD_STOP or inputs._bounds(path, "date") != edges
                or storage.file_hash(path) != part["sha256"]):
            raise ValueError("Daily scope or identity changed")
        pf = pq.ParquetFile(path)
        targets = [a for a, days in required.items() if any(edges[0] <= d <= edges[1] for d in days)]
        if not targets:
            continue
        for batch in pf.iter_batches(columns=columns, batch_size=4096, use_threads=False):
            ids = batch.column(batch.schema.get_field_index("cusip"))
            for rec in batch.filter(pc.is_in(ids, value_set=pa.array(targets))).to_pylist():
                asset, day = rec["cusip"], str(rec["date"])[:10]
                if day not in required[asset]:
                    continue
                item = _daily_item(rec)
                if item is None:
                    continue
                prev = out[asset].setdefault(day, item)
                if prev[:2] != item[:2] or prev[3:] != item[3:]:
                    out[asset][day] = (None, None, None, "conflicting_identity", False)
                elif prev[2] != item[2]:
                    out[asset][day] = item[:2] + (None,) + item[3:]
    return out


def _days(nominations, dates):
    index = {day: i for i, day in enumerate(dates)}
    days, history = defaultdict(set), defaultdict(set)
    for asset, events in nominations.items():
        for origin, day, _, _ in events:
            if origin[:10] >= day or day >= HARD_STOP:
                raise ValueError("Invalid T3 nomination clock")
            i = index[day]
            days[asset].update(dates[i:i+7])
            history[asset].update(dates[max(0, i-21):i+8])
    return days, history


def _missing(prices, tape, day):
    item = prices.get(day)
    if not item:
        return "no_qualified_yahoo_daily"
    if item[3]:
        return item[3]
    if not item[1]:
        return "no_daily_open"
    if day not in tape:
        return "no_matched_syncster_open"
    return ""


def _row(asset, at, end, reason, sessions, daily, prices, tape):
    day = str(at.date())
    gap = _missing(prices, tape, day)
    signal = tape[day][3].get(at) if not gap else None
    prefix = daily.get(day)
    feature_gap = gap or (signal[2] if signal else "no_minute_prefix") or ("" if prefix else "no_daily_history")
    result = dict(sample=storage.digest([asset, at.isoformat()]), asset=asset, at=at.isoformat(),
                  daily_return_1d=prefix[0] if prefix else None,
                  daily_volatility_20d=prefix[1] if prefix else None,
                  minute_return_30m=signal[0] if signal else None, feature_gap=feature_gap,
                  ready=False, r=None, loss=None, downside2=None, available_at=None,
                  entry_source=tape[day][2] if not gap else None,
                  target_at=end.isoformat() if end else None)
    if gap or reason or end is None:
        return dict(result, target_gap=gap or reason or "no_next_clock")
    following = str(end.date())
    if not at < end or following >= HARD_STOP:
        raise ValueError("Inadmissible target")
    gap = _missing(prices, tape, following)
    if gap:
        return dict(result, target_gap="next_" + gap)
    op = inputs.quote(tape, day, (at - sessions[day][0]) // inputs.MIN)
    last = inputs.quote(tape, following, (end - sessions[following][0]) // inputs.MIN)
    if not op or not last or op[0] <= 0 or last[0] <= 0:
        return dict(result, target_gap="missing_review_bar")
    mature = max(end + 2*inputs.MIN, sessions[following][1] + timedelta(minutes=5))
    if str(mature.date()) >= HARD_STOP:
        return dict(result, target_gap="immature")
    r = last[0] / op[0] - 1
    result.update(ready=not feature_gap, target_gap="", r=r, loss=int(r < 0),
                  downside2=min(0., r)**2, available_at=mature.isoformat(),
                  exit_source=tape[following][2], start_quote=op[3], exit_quote=last[3])
    return result


def _resource(meter):
    snap = meter.snapshot()
    if snap["process_peak_working_set_bytes"] > LIMIT:
        raise MemoryError("T5 relative panel exceeded 550 MiB")
    return snap


def _build(project, key, base, plan, folder=None):
    meter = JobMeter()
    counts, usable, inputs_missing, targets_missing = Counter(), Counter(), Counter(), Counter()
    p = base["calendar"]
    sessions, successor = t5_data._calendar(t5_data.shared_calendar_parts(project.data,
                                            p["shared_calendar"], HARD_STOP), p["source_identity"])
    dates = sorted(sessions)
    reviews = defaultdict(list)
    for day, at, end, reason in t5_reconstruct.clock_pairs(sessions, successor):
        reviews[day].append((at, end, reason))
    nominations = inputs.nominations(project, plan, successor, counts)
    days, required = _days(nominations, dates)
    if len(days) != 73 or counts["positive_nominations"] != 4886:
        raise ValueError("Changed T5 cohort")
    prices = _daily(project.data, plan, required)
    sources = inputs.minute_sources(project.data, plan, nominations)
    counts["cohort_assets"] = len(days)
    counts["cohort_asset_days"] = sum(map(len, days.values()))
    counts["unique_reviews"] = sum(len(reviews[day]) for asset in days for day in days[asset])
    used, ready_days, trade_dates = {}, set(), set()
    # Pilot checks the largest nominated window before running the full release.
    assets = sorted(days) if folder else [max(sorted(days), key=lambda a: len(days[a]))]
    import contextlib
    with contextlib.ExitStack() as stack:
        if folder:
            path = folder / "relative.jsonl.gz"
            f = stack.enter_context(gzip.GzipFile(filename=str(path), mode="wb", compresslevel=3, mtime=0))
        for asset in assets:
            panel = prices[asset]
            needed = days[asset] | {successor[day] for day in days[asset] if successor.get(day)}
            tape = inputs.minute_tape(project.data, sessions, panel, sources[asset], needed, used, counts)
            daily = inputs.completed_features(dates, panel)
            for day in sorted(days[asset]):
                for at, end, reason in reviews[day]:
                    row = _row(asset, at, end, reason, sessions, daily, panel, tape)
                    counts["rows"] += 1
                    if row["feature_gap"]:
                        inputs_missing[row["feature_gap"]] += 1
                    else:
                        counts["inputs"] += 1
                    if row["target_gap"]:
                        targets_missing[row["target_gap"]] += 1
                    else:
                        counts["outcomes"] += 1
                    if row["ready"]:
                        usable[asset] += 1
                        ready_days.add((asset, day))
                        trade_dates.add(day)
                    if folder:
                        f.write(storage.encode(row) + b"\n")
            del tape
            _resource(meter)
    counts.update(ready=sum(usable.values()), ready_assets=len(usable),
                  ready_asset_days=len(ready_days), ready_dates=len(trade_dates))
    out = dict(protocol=key, parent=PARENT, fit=False, formal_test=False, input_gaps=dict(inputs_missing),
               target_gaps=dict(targets_missing), by_asset=dict(usable), counts=dict(counts),
               resources=_resource(meter), role=plan["units"], pilot=folder is None)
    if folder:
        if counts["unique_reviews"] != counts["rows"] or not counts["ready"]:
            raise ValueError("Incomplete coverage")
        storage.write(folder / "evidence.json", used)
        out["files"] = {p.name: dict(sha256=storage.file_hash(p), size=p.stat().st_size)
                        for p in [path, folder / "evidence.json"]}
        storage.write(folder / "manifest.json", out)
    return out


def run(project, pilot=False):
    key, base, plan = register(project)
    if pilot:
        return _build(project, key, base, plan)
    folder = safe_child(project.data, "T5", "reconstruction", key, "v4")
    storage.publish(folder, lambda tmp: _build(project, key, base, plan, tmp))
    result = storage.read(safe_child(folder, "manifest.json"))
    if result["protocol"] != key or result["pilot"] or result["fit"] or result["formal_test"]:
        raise ValueError("Invalid relative panel receipt")
    for name in ("relative.jsonl.gz", "evidence.json"):
        path = safe_child(folder, name)
        record = result["files"][name]
        if storage.file_hash(path) != record["sha256"] or path.stat().st_size != record["size"]:
            raise ValueError("Changed relative panel")
    dest = project.path("results", "development", "t5", "preparation", key)
    storage.publish(dest, lambda tmp: storage.write(tmp / "coverage.json", result))
    if storage.read(dest / "coverage.json") != result:
        raise ValueError("Changed scope receipt")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    receipt = run(pipeline.LAYOUT, parser.parse_args().pilot)
    print(json.dumps({k: v for k, v in receipt.items() if k != "by_asset"}))
