"""Check historical minute price and timestamp against same-security unadjusted EOD."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import pipeline, storage, t5_oof
from .layout import safe_child
from .resources import JobMeter
from .t1_history_daily import _bounds
from .t5_execution_supply import settlement_clocks
from .t5_history_features import HistoricalFeatures, SLOTS
from .t5_history_minutes import _source

PLAN_IDS = (
    "20819d5782e5d85a656c2a5f4b86798f2c3d98bf380c0ec4d12f70fdb6b369f4",
    "b7546da0dc195ce7f33228453784fc638806cf775ad2fb706de53f438690f08c",
)
DAY_FIELDS = ("cusip", "traded_cusip", "date", "open", "close", "price_basis",
              "full_session_within_disclosure_window", "quarter")
TOLERANCE = 0.005
RULE = (
    "Same CUSIP and roster quarter as independent unadjusted native EOD. Contiguous complete positive-price "
    "regular-session grid. First open and final close within 0.5% of unadjusted EOD. Source trading volume "
    "remains an archive proxy. This coverage gate does not certify point-in-time dissemination or corporate actions."
)


def price_anchors(data, parts, limit, *, requested=None):
    anchors = defaultdict(dict)
    for item in parts:
        p = safe_child(data, *Path(item["path"]).parts)
        first, last = _bounds(p, "date")
        if (first, last) != (item["first"], item["last"]) or last >= limit or storage.file_hash(p) != item["sha256"]:
            raise ValueError("Historical price identity or bound changed")
        parquet = pq.ParquetFile(p)
        if requested is None:
            batches = parquet.iter_batches(columns=DAY_FIELDS, batch_size=16384, use_threads=False)
        else:
            import pyarrow.dataset as ds
            predicate = None
            for asset, days in requested.items():
                relevant = [date.fromisoformat(d) for d in days if item["first"] <= d <= item["last"]]
                if relevant:
                    term = (ds.field("cusip") == asset) & ds.field("date").isin(relevant)
                    predicate = term if predicate is None else predicate | term
            if predicate is None:
                continue
            batches = ds.dataset(p, format="parquet").to_batches(columns=list(DAY_FIELDS), filter=predicate,
                                                                  batch_size=16384, use_threads=False)
        for batch in batches:
            for row in batch.to_pylist():
                if (row["price_basis"] != "as_traded" or row["cusip"] != row["traded_cusip"]
                        or not row["full_session_within_disclosure_window"] or not row["open"] or not row["close"]):
                    continue
                day = str(row["date"])[:10]
                if not first <= day <= last:
                    raise ValueError("Historical EOD row outside file bounds")
                key = int(day[:4]), row["quarter"], row["cusip"]
                prices = float(row["open"]), float(row["close"])
                if day in anchors[key] and anchors[key][day] != prices:
                    raise ValueError("Conflicting same-security EOD anchors")
                anchors[key][day] = prices
    return anchors


def matching_grid(matrix, bad, opened, closed, prior_open, prior_close):
    span = closed - opened
    if np.any(bad[:span]) or not np.isfinite(matrix[:span]).all():
        return False
    first_open, last_close = matrix[0, 0], matrix[span-1, 3]
    return (min(first_open, last_close, prior_open, prior_close) > 0
            and abs(first_open / prior_open - 1) <= TOLERANCE
            and abs(last_close / prior_close - 1) <= TOLERANCE
            and matrix[0, 4] > 0 and matrix[span-1, 4] > 0)


def audit(project, cutoff):
    root = safe_child(project.data, "T5")
    features = HistoricalFeatures(project.data, cutoff=cutoff)
    cutoff = features.limit
    eod = storage.read(safe_child(root, "historical-daily", features.source_ids["daily"], "protocol.json"))
    if storage.digest(eod) != features.source_ids["daily"]:
        raise ValueError("Historical EOD plan changed")
    parts = [p for p in eod["parts"] if p["kind"] == "native"
             and p["first"] >= "2021-01-01" and p["last"] < cutoff]
    sources = []
    for identity in PLAN_IDS:
        path = safe_child(root, "historical-minutes", identity, "plan.json")
        plan = storage.read(path)
        if storage.digest(plan) != identity or plan["source"] != "syncster" or plan["exclusive_cutoff"] > cutoff:
            raise ValueError("Historical minute plan changed")
        sources.append(plan)
    oof_runs = t5_oof.registration_status(project, "development", cutoff=cutoff, historical_replay=True)
    run_ids = {k: v["run_id"] for k, v in oof_runs.items()}
    deliveries = {k: v["delivery_id"] for k, v in oof_runs.items()}
    plan = dict(target="T5", stage="historical_syncster_execution_anchor_coverage", rules=RULE, cutoff=cutoff,
                upstream=run_ids, upstream_deliveries=deliveries, daily=features.source_ids["daily"], minutes=list(PLAN_IDS),
                implementation=storage.file_hash(__file__))
    completion = safe_child(root, "reconstruction", storage.digest(plan), "execution-anchor-coverage")
    storage.publish(safe_child(completion, "recipe"), lambda p: storage.write(p / "plan.json", plan))
    output = safe_child(completion, "verified", "counts.json")
    if output.is_file():
        return {"receipt": str(output), **storage.read(output), "reused": True}
    met = JobMeter()
    anchors = price_anchors(project.data, parts, cutoff)
    yearly = {}
    for day, (opened, closed) in sorted(features.sessions.items()):
        yearly.setdefault(int(day[:4]), []).append((day, int(opened.timestamp()) // 60, int(closed.timestamp()) // 60))
    yearly = {year: (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
              for year, rows in yearly.items()}
    known = defaultdict(dict)
    counts = Counter()
    for s in sources:
        for item in s["files"]:
            year, quarter, asset = (item[k] for k in ("year", "quarter", "asset"))
            targets = anchors.get((year, quarter, asset))
            if not targets:
                continue
            calendar = yearly[year]
            days, opens, closes = calendar
            width = int(np.max(closes - opens))
            matrix = np.full((len(days) * width, 5), np.nan)
            bad = np.zeros(len(matrix), dtype=np.uint8)
            _source(project.data, s, item, calendar, matrix, bad)
            counts["minute_partitions"] += 1
            for day, (open_price, close_price) in targets.items():
                i = np.searchsorted(days, day)
                if i >= len(days) or days[i] != day:
                    raise ValueError("EOD anchor date outside exchange calendar")
                pos = i * width
                if matching_grid(matrix[pos:pos+width], bad[pos:pos+width], opens[i], closes[i], open_price, close_price):
                    indexes = pos + np.arange(0, closes[i] - opens[i], 30)
                    slots = frozenset(int(slot) for slot, index in enumerate(indexes) if matrix[index,4] > 0)
                    if day in known[asset] and known[asset][day] != slots:
                        raise ValueError("Conflicting approved execution windows")
                    known[asset][day] = slots
                    counts["anchored_complete_stock_days"] += 1
    settlements = settlement_clocks(features.sessions)
    annual = defaultdict(Counter)
    days = sorted(features.sessions)
    complete_days = set()
    complete_assets = set()
    with t5_oof.OOFJoin(project, "development", run_ids=run_ids, delivery_ids=deliveries, cutoff=cutoff,
                       historical_replay=True) as join:
        for day, next_day in zip(days, days[1:]):
            if next_day not in settlements:
                continue
            opened, _ = features.sessions[day]
            sample = annual[str(opened.year)]
            join.lookup(opened, market="SPY", sector="", asset="")
            for asset, group in join.live["T3"].items():
                stock = next((r for _, ready, _, r in reversed(group) if ready <= opened), None)
                if stock is None:
                    continue
                sample["oof_stock_opportunities"] += 1
                windows = known.get(asset, {})
                if 0 not in windows.get(day, ()):
                    continue
                sample["anchored_open_quotes"] += 1
                if next_day in windows:
                    sample["two_session_review_quotes"] += len(windows[day].intersection(windows[next_day]) - {0})
            if not join.live["T2"]:
                continue
            for slot in range(2, SLOTS):
                review = opened + timedelta(minutes=30 * slot)
                if review >= features.sessions[day][1]:
                    break
                join.lookup(review, market="SPY", sector="", asset="")
                for asset, tape in known.items():
                    if slot not in tape.get(day, ()) or slot not in tape.get(next_day, ()):
                        continue
                    group = join.live["T3"].get(asset, ())
                    sector = next((p["benchmark"] for _, ready, _, p in reversed(group) if ready <= review), None)
                    if not sector:
                        continue
                    forecasts = join.lookup(review, market="SPY", sector=sector, asset=asset)
                    if len(forecasts) < 3 or forecasts["T2"]["benchmark"] != "SPY":
                        continue
                    daily, minute, _ = features.lookup(asset, review, features.source_ids)
                    if daily and minute:
                        sample["dual_oof_next_ready_execution_quotes"] += 1
                        complete_days.add(day)
                        complete_assets.add(asset)
    count_data = {**plan, "native_anchors": sum(map(len, anchors.values())), "securities_anchored": len(known),
                  **counts, "days_with_dual_oof_execution_quotes": len(complete_days),
                  "assets_with_dual_oof_execution_quotes": len(complete_assets),
                  "annual": {year: dict(val) for year, val in annual.items() if val}}
    storage.publish(safe_child(completion, "verified"), lambda p: storage.write(p / "counts.json", count_data))
    if storage.read(output) != count_data:
        raise ValueError("Conflicting historical execution-anchor result")
    return {"receipt": str(output), **count_data, "resources": met.snapshot()}


if __name__ == "__main__":
    print(storage.encode(audit(pipeline.LAYOUT, pipeline.CUTOFF)).decode())
