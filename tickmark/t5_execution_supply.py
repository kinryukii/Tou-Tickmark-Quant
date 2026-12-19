"""Verify the historical execution tape available to T5 without duplicating minute bars."""
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import pipeline, storage, t4_data, t5_oof
from .layout import safe_child
from .resources import JobMeter

MINUTE_US = 60_000_000
SETTLEMENT_SWITCH = "2024-05-28"
SETTLEMENT_SOURCE = "https://www.sec.gov/rules-regulations/2023/02/34-96930"
QUOTE_COLUMNS = ("ts", "open", "high", "low", "close", "volume")
POLICY = {
    "portfolio": "T3 daily out-of-fold A/B equal blend. Reuse the common equal USD sleeves account policy.",
    "opening": "Archived one-minute start-labelled Finnhub OHLCV, opening minute open and reported shares. Confirmation at minute end plus the frozen T4 delay.",
    "review": "Opening price and reported volume of [review, review+1m). Both variants use the same liquidity and cost rules.",
    "settlement": "Regular-way T+2 before 2024-05-28 and T+1 thereafter. Model cash as usable after close of settlement date if no timing evidence exists.",
    "settlement_source": SETTLEMENT_SOURCE,
    "scope": "Read physically pre-2026 partitions only. Missing bars never become zero-volume observations.",
    "actions": "Before replay, link same holding and as-traded share scale to the daily tape and resolve corporate actions through the account path.",
}


def settlement_clocks(sessions):
    days = sorted(sessions)
    result = {}
    for i, day in enumerate(days):
        lag = 2 if day < SETTLEMENT_SWITCH else 1
        if i + lag < len(days):
            result[day] = sessions[days[i + lag]][1]
    return result


def quotes(item, path, sessions, publication_lag):
    """Yield one sparse execution snapshot per day; no unavailable row is manufactured."""
    t4_data._verify_minutes(path, item, timedelta(minutes=1) + publication_lag)
    parquet = pq.ParquetFile(path)
    days = sorted(d for d in sessions if item["first"] <= d <= item["last"])
    if not days:
        return
    opens = np.array([int(sessions[d][0].timestamp()) * 1_000_000 for d in days])
    closes = np.array([int(sessions[d][1].timestamp()) * 1_000_000 for d in days])
    transient = defaultdict(dict)
    for batch in parquet.iter_batches(batch_size=16384, columns=QUOTE_COLUMNS, use_threads=False):
        cols = dict(zip(batch.schema.names, batch.columns))
        ts = cols["ts"].cast(pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_numpy()
        where = np.searchsorted(opens, ts, side="right") - 1
        idx = np.maximum(where, 0)
        minute, remainder = np.divmod(ts - opens[idx], MINUTE_US)
        keep = ((where >= 0) & (ts < closes[idx]) & (remainder == 0)
                & ((minute % 30 == 0) | (ts + MINUTE_US == closes[idx])))
        ix = np.flatnonzero(keep)
        if not len(ix):
            continue
        prices = np.column_stack([cols[name].to_numpy()[ix] for name in QUOTE_COLUMNS[1:]])
        op, high, low, close, volume = prices.T
        good = (np.isfinite(prices).all(axis=1) & (low > 0) & (low <= np.minimum(op, close))
                & (high >= np.maximum(op, close)) & (volume > 0) & (np.floor(volume) == volume))
        for i in np.flatnonzero(good):
            k = int(ix[i])
            day, clock = days[idx[k]], int(minute[k])
            value = (float(op[i]), float(close[i]), int(volume[i]))
            if clock in transient[day] and transient[day][clock] != value:
                raise ValueError("Conflicting historical execution quote")
            transient[day][clock] = value
    yield from sorted(transient.items())


def audit(project, cutoff, *, publish):
    from .t5_reconstruct import clock_pairs
    from .t5_publish import calendar_receipt
    from .t5_data import shared_calendar_parts, _calendar

    root = safe_child(project.data, "T5")
    clock = calendar_receipt(root)
    parts = shared_calendar_parts(project.data, clock["shared_calendar"], cutoff)
    sessions, successors = _calendar(parts, clock["source_identity"])
    declaration, _, limit, spec, _, minute_index, _ = t4_data._delivery(
        project.data, cutoff, target="t4", historical_replay=True)
    lag = timedelta(seconds=spec["publication_delay_seconds"])
    if spec["source"] != "finnhub_archive" or spec["bar_label"] != "start":
        raise ValueError("Historical execution source changed")
    upstream = t5_oof.registration_status(project, "development", cutoff=cutoff, historical_replay=True)
    upstream_key = {key: upstream[key]["run_id"] for key in upstream}
    delivery_key = {key: upstream[key]["delivery_id"] for key in upstream}
    plan = dict(target="T5", stage="historical_execution_supply", cutoff=limit, calendar=clock["source_identity"],
                reference_delivery=storage.digest(declaration), upstream=upstream_key, upstream_deliveries=delivery_key,
                rules=POLICY, implementation=storage.file_hash(__file__))
    folder = safe_child(root, "reconstruction", storage.digest(plan), "execution-supply")
    receipt = safe_child(folder, "verified", "counts.json")
    if receipt.is_file():
        return {"receipt": str(receipt), **storage.read(receipt), "reused": True}
    if publish:
        storage.publish(safe_child(folder, "recipe"), lambda p: storage.write(p / "plan.json", plan))
    met = JobMeter()
    grid = {}
    for day, at, end, reason in clock_pairs(sessions, successors):
        if not reason:
            offset = (at - sessions[day][0]) // timedelta(minutes=1)
            grid[day, offset] = end.date().isoformat()
    eligible = defaultdict(set)
    settlements = settlement_clocks(sessions)
    books = Counter()
    for (year, _, asset), (item, path) in sorted(minute_index.items()):
        if year < 2021:
            continue  # Historical T3 daily starts with its 2021 development population.
        books["partitions"] += 1
        for day, rows in quotes(item, path, sessions, lag):
            if day not in settlements:
                continue
            for minute in rows:
                eligible[asset].add((day, minute))
    years = defaultdict(Counter)
    with t5_oof.OOFJoin(project, "development", run_ids=upstream_key, delivery_ids=delivery_key, cutoff=limit,
                       historical_replay=True) as oof:
        for day in sorted(sessions):
            at = sessions[day][0]
            oof.lookup(at, market="SPY", sector="", asset="")
            daily = years[at.year]
            symbols = oof.live["T3"]
            for asset, list_of_scores in symbols.items():
                if not any(known <= at for _, known, _, _ in list_of_scores):
                    continue
                daily["stock_open_opportunities"] += 1
                observed = eligible.get(asset, ())
                if (day, 0) in observed:
                    daily["stock_open_quotes"] += 1
                for m in range(30, 390, 30):
                    other = grid.get((day, m))
                    if not other:
                        continue
                    # All eligibility here comes from the same as-of opening state; the intraday
                    # forecast join is evaluated separately in the T5 feature coverage receipt.
                    if (day, m) in observed and (other, m) in observed:
                        daily["paired_review_quotes"] += 1
    coverage = {str(k): dict(v) for k, v in sorted(years.items()) if v}
    counts = {**plan, "partitions": books["partitions"], "annual": coverage,
              "totals": dict(sum((Counter(v) for v in coverage.values()), Counter())),
              "sources": "Quote/time availability prior to corporate-action, account and tax validation"}
    if publish:
        storage.publish(safe_child(folder, "verified"), lambda p: storage.write(p / "counts.json", counts))
        if storage.read(receipt) != counts:
            raise ValueError("Concurrent execution census changed")
    return {**counts, "receipt": str(receipt) if publish else None, "resources": met.snapshot()}


if __name__ == "__main__":
    print(storage.encode(audit(pipeline.LAYOUT, pipeline.CUTOFF, publish=True)).decode())
