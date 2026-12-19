"""T5-V4: bounded one-security-at-a-time input projections. Historical proxies only."""
import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import pstdev

import numpy as np
import pyarrow.parquet as pq

from . import storage, t3_backtest_delivery as delivery, t3_backtest_rules as routes
from . import t5_history_daily as daily, t5_history_minutes as minute
from .layout import safe_child
from .t1_history_daily import _bounds
from .t5_execution_anchors import DAY_FIELDS, TOLERANCE
from .t5_history_build import ACTION_FIELDS

MIN = timedelta(minutes=1)


def protocol(data, kind, key):
    if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
        raise ValueError("Invalid historical source")
    file = "plan.json" if kind == "historical-minutes" else "protocol.json"
    p = storage.read(safe_child(data, "T5", kind, key, file))
    if storage.digest(p) != key:
        raise ValueError("Changed historical source")
    return p


def nominations(project, plan, successor, counts):
    key = plan["t3_plan"]
    receipt = delivery.verify(project, key)
    if receipt["cutoff_exclusive"] != plan["cutoff"]:
        raise ValueError("Unaligned decision cutoff")
    rules = routes.routes()
    found = defaultdict(list)
    with safe_child(delivery.folder(project, key), "decisions.jsonl").open("rb") as src:
        for line in src:
            row = json.loads(line)
            at = row["as_of"]
            if at[:10] >= plan["cutoff"]:
                raise ValueError("Decision outside the admitted T3 release")
            scores = routes.targets(at, rules, row["groups"], "candidate")
            for asset, score in scores["scores"].items():
                if score is None or score <= 0:
                    continue
                counts["positive_nominations"] += 1
                if not successor.get(at[:10]):
                    counts["outside_t5_calendar"] += 1
                    continue
                found[asset].append((at, successor[at[:10]], scores["sectors"][asset], score))
    return found


def daily_item(rec):
    # The action proxy is effective at the opening. The separate close observation
    # is usable only from the following session, even when the close is missing.
    action, gap = daily._observation(rec, False, action_only=True)
    if action is not None and action[2] != 1:
        gap = "non_neutral_split"
    obs, _ = daily._observation(rec, False)
    opening = rec["open"] if rec["price_basis"] == "as_traded" else None
    return (rec["quarter"], opening, obs, gap, rec["full_session_within_disclosure_window"])


def daily_panel(data, plan, assets):
    """Price anchors and past-only feature observations remain separate."""
    spec = protocol(data, "historical-daily", plan["daily"])
    if spec["policy"]["cutoff_exclusive"] != plan["cutoff"]:
        raise ValueError("Daily freeze mismatch")
    columns = set(DAY_FIELDS) | set(ACTION_FIELDS)
    out = defaultdict(dict)
    for part in spec["parts"]:
        if part["kind"] != "native":
            continue
        path = safe_child(data, *Path(part["path"]).parts)
        edges = part["first"], part["last"]
        if not edges[0] <= edges[1] < plan["cutoff"] or _bounds(path, "date") != edges:
            raise ValueError("Daily bounds not proven")
        if storage.file_hash(path) != part["sha256"]:
            raise ValueError("Changed native prices")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=sorted(columns.intersection(pf.schema.names)),
                                     batch_size=4096, use_threads=False):
            for rec in batch.to_pylist():
                asset, day = rec["cusip"], str(rec["date"])[:10]
                if asset not in assets or rec["traded_cusip"] != asset:
                    continue
                if not edges[0] <= day <= edges[1]:
                    raise ValueError("Daily clock escaped bounds")
                item = daily_item(rec)
                old = out[asset].setdefault(day, item)
                if old[:2] != item[:2] or old[3:] != item[3:]:
                    out[asset][day] = (None, None, None, "conflicting_identity", False)
                elif old[2] != item[2]:
                    out[asset][day] = item[:2] + (None,) + item[3:]
    return out


def completed_features(dates, prices):
    # Same prior 21-close definition as t5_history_daily._calculate.
    result, window, prior = {}, [], None
    for day in dates:
        if len(window) >= 20:
            result[day] = (window[-1], pstdev(window[-20:]))
        item = prices.get(day)
        obs = item[2] if item and item[4] else None
        if prior and obs and prior[0] == obs[0]:
            window.append(obs[1] * obs[2] / prior[1] - 1)
        else:
            window.clear()
        prior = obs
    return result


def minute_sources(data, plan, assets):
    sources = defaultdict(list)
    for key in plan["minutes"]:
        spec = protocol(data, "historical-minutes", key)
        if spec["exclusive_cutoff"] != plan["cutoff"] or spec["source"] not in ("syncster", "finnhub_archive"):
            raise ValueError("Unknown T5 minute version")
        for item in spec["files"]:
            if item["asset"] in assets:
                if int(item["year"]) >= int(plan["cutoff"][:4]):
                    raise ValueError("Out-of-scope minute partition")
                sources[item["asset"]].append((key, spec, item))
    return sources


def open_matches(bar, bad, anchor):
    """Only the opening minute and opening anchor. Never gate on later bars."""
    return bool(anchor and anchor > 0 and not bad and np.isfinite(bar).all() and
                bar[4] > 0 and abs(bar[0] / anchor - 1) <= TOLERANCE)


def quote(tape, day, offset):
    if day not in tape:
        return None
    bars, bad, evidence, _ = tape[day]
    if offset < 0 or offset >= len(bars) or bad[offset]:
        return None
    o, _, _, c, v = map(float, bars[offset])
    if not np.isfinite([o, c, v]).all() or v <= 0:
        return None
    return (o, c, v, storage.digest([evidence, offset]))


def minute_tape(data, sessions, prices, sources, needed, used, gaps):
    # Priority is frozen in the protocol. No vendor switching inside a session.
    tape = {}
    for key, spec, item in sources:
        year, quarter = item["year"], item["quarter"]
        targets = [day for day in needed if day not in tape and int(day[:4]) == year and
                   day in prices and prices[day][0] == quarter and prices[day][1] and prices[day][4]]
        if not targets:
            continue
        days = sorted(day for day in sessions if int(day[:4]) == year)
        starts, ends = (np.array([int(sessions[day][i].timestamp()) // 60 for day in days]) for i in (0, 1))
        width = int(np.max(ends - starts))
        bars = np.full((len(days) * width, 5), np.nan)
        bad = np.zeros(len(bars), dtype=np.uint8)
        cal = np.array(days), starts, ends
        rec = minute._source(data, spec, item, cal, bars, bad)
        receipt = storage.digest([key, rec])
        used[receipt] = (key, rec["asset"], year, quarter, rec["sha256"])
        for day in sorted(targets):
            i = days.index(day)
            j = i * width
            n = int(ends[i] - starts[i])
            if not open_matches(bars[j], bad[j], prices[day][1]):
                gaps["open_anchor_rejected_sources"] += 1
                continue
            chunk = bars[j:j+n].copy()
            flags = bad[j:j+n].copy()
            # The shared T5 rolling extractor excludes the two not-yet-published bars.
            subcal = (np.array([day]), starts[i:i+1], ends[i:i+1])
            frame = minute._project(subcal, item["asset"], chunk, flags)
            features = {r["decision_at"]: (r["minute_return_30m"], r["minute_dollar_volume_30m"],
                                           r["missing_reason"]) for r in frame.to_pylist()}
            tape[day] = (chunk, flags, storage.digest([receipt, day]), features)
    return tape
