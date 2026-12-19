"""Count historical candidates with both feature frequencies and causal upstream OOF."""
from collections import Counter

import numpy as np

from . import pipeline, storage, t5_oof, t5_reconstruct
from .layout import safe_child
from .resources import JobMeter
from .t5_history_features import HistoricalFeatures, MINUTE, SLOTS


def measure(project, cutoff):
    features = HistoricalFeatures(project.data, cutoff=cutoff)
    registry = t5_oof.registration_status(project, "development", cutoff=cutoff, historical_replay=True)
    upstream = {t: registry[t]["run_id"] for t in t5_oof.LABELS}
    inputs = {t: registry[t]["delivery_id"] for t in upstream}
    plan = dict(target="T5", purpose="coverage before account construction", market="SPY",
                rules="As-of T1 SPY own return, T2 industry relative to SPY, and T3 stock equal blend. Industry from the latest currently available T3 forecast. Historical feature and next-session clock coverage required.",
                sources=features.source_ids, upstream=upstream, upstream_deliveries=inputs, cutoff=cutoff,
                implementation=storage.file_hash(__file__))
    root = safe_child(project.data, "T5", "reconstruction", storage.digest(plan), "upstream-coverage")
    storage.publish(safe_child(root, "recipe"), lambda p: storage.write(p / "plan.json", plan))
    existing = safe_child(root, "verified", "counts.json")
    if existing.is_file():
        return existing, storage.read(existing)
    meter = JobMeter()
    counts = Counter()
    assets, sessions = set(), set()
    first = last = None
    days = sorted(features.sessions)
    successors = dict(zip(days, days[1:]))
    with t5_oof.OOFJoin(project, "development", run_ids=upstream, delivery_ids=inputs, cutoff=cutoff,
                       historical_replay=True) as oof:
        for day, review, _, missing in t5_reconstruct.clock_pairs(features.sessions, successors):
            if missing:
                continue
            slot = (review - features.sessions[day][0]) // (30 * MINUTE)
            if slot == 1:
                continue
            if "T1" not in oof.lookup(review, market=plan["market"], sector="", asset="") or not oof.live["T2"]:
                continue
            if features.year != review.year:
                features._activate(review.year)
            day_index = review.timetuple().tm_yday - 1
            minute_index = day_index * SLOTS + slot
            for asset, stream in oof.live["T3"].items():
                daily = features.daily.get(asset)
                minute = features.minute.get(asset)
                if daily is None or minute is None or not np.isfinite(daily[day_index, 0]) or not np.isfinite(minute[minute_index, 0]):
                    continue
                stock = next((item[3] for item in reversed(stream) if item[1] <= review), None)
                if stock is None:
                    continue
                sector = oof.lookup(review, market=plan["market"], sector=stock["benchmark"], asset=asset).get("T2")
                if not sector or sector["benchmark"] != plan["market"]:
                    continue
                counts[review.year] += 1
                assets.add(asset)
                sessions.add(day)
                first = first or review.isoformat()
                last = review.isoformat()
    result = {**plan, "annual": dict(sorted((str(k), v) for k, v in counts.items())), "candidate_reviews": sum(counts.values()),
              "securities": len(assets), "sessions": len(sessions), "first": first, "last": last}
    storage.publish(safe_child(root, "verified"), lambda p: storage.write(p / "counts.json", result))
    if storage.read(existing) != result:
        raise ValueError("Concurrent T5 candidate coverage differs")
    return existing, {**result, "resources": meter.snapshot()}


if __name__ == "__main__":
    path, result = measure(pipeline.LAYOUT, pipeline.CUTOFF)
    print(storage.encode({"receipt": str(path), **result}).decode())
