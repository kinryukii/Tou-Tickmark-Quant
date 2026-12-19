"""Reconstruct T5 decision clocks from the shared, hash-pinned exchange calendar."""
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from . import registry, storage, t5_data
from .data import HARD_STOP, _day
from .layout import safe_child

CALENDAR_EVIDENCE = ("T4", "sources.json")
GRID = timedelta(minutes=30)


def clock_pairs(sessions, successor):
    """Keep every review. Endpoints are for label construction only."""
    for day in sorted(sessions):
        op, close = sessions[day]
        following = sessions.get(successor.get(day))
        decision = op + GRID
        while decision < close:
            end = t5_data.next_review_at(decision, following[0]) if following else None
            if following is None:
                reason = "no_next_session_in_delivery"
            elif not following[0] <= end < following[1]:
                reason = "next_review_outside_session"
            else:
                reason = ""
            yield day, decision, end, reason
            decision += GRID


def prepare_calendar(project, cutoff):
    """Publish a T5-specific reference and coverage, without copying session or price files."""
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T5 reconstruction cutoff exceeds development")
    shared, root = project.data, safe_child(project.data, "T5")
    evidence = storage.read(safe_child(shared, *CALENDAR_EVIDENCE))
    limit = min(cutoff, _day(evidence["development_end_exclusive"]))
    for name in (("tickmark-delivery-v1.json",), ("t1-minute-delivery-v1.json",),
                 ("T5", t5_data.MANIFEST), (t5_data.MANIFEST,)):
        path = safe_child(shared, *name)
        if path.is_file():
            limit = min(limit, _day(storage.read(path)["exclusive_cutoff"]))
    source_rows = evidence["shared_calendar"]["parts"]
    parts = t5_data.shared_calendar_parts(shared, source_rows, limit)
    admitted = [part for part, _ in parts]
    source_id = storage.digest(admitted)
    contract = {"stage": "build_T5_review_clock", "grid_minutes": 30,
                "timezone": "America/New_York", "cutoff_exclusive": limit, "calendar_id": source_id,
                "calendar_evidence": "/".join(CALENDAR_EVIDENCE), "algorithm": registry.describe("T5"),
                "decision": "from open plus 30 minutes, strictly before regular close",
                "label_end": "next trading session at the same local clock, regular session only",
                "implementation": storage.file_hash(Path(__file__)),
                "clock_reader": storage.file_hash(Path(t5_data.__file__))}
    key = storage.digest(contract)
    folder = safe_child(root, "reconstruction", key)
    recipe = safe_child(folder, "recipe")
    storage.publish(recipe, lambda tmp: storage.write(tmp / "registration.json", contract))
    if storage.read(safe_child(recipe, "registration.json")) != contract:
        raise ValueError("T5 reconstruction registration mismatch")
    sessions, successor = t5_data._calendar(parts, source_id)
    # The certified calendar has one file per trading year. A skipped year cannot
    # connect decisions to an endpoint in a distant period.
    years = sorted({date.fromisoformat(day).year for day in sessions})
    if not years or years != list(range(years[0], years[-1] + 1)):
        raise ValueError("Discontinuous annual calendar coverage")
    expected = {row["path"]: row["sessions"] for row in source_rows}
    if any(isinstance(expected[p["path"]], bool) or not isinstance(expected[p["path"]], int)
           for p in admitted):
        raise ValueError("Invalid source calendar session count")
    ordered = sorted(sessions)
    import bisect
    for part in admitted:
        low, high = part["first"], part["last"]
        if (low not in sessions or high not in sessions or
                bisect.bisect_right(ordered, high) - bisect.bisect_left(ordered, low) != expected[part["path"]]):
            raise ValueError("Shared calendar count or date range differs from its receipt")
    counts, per_year = Counter(), {}
    first_pair = last_pair = None
    for day, decision, end, reason in clock_pairs(sessions, successor):
        bucket = reason or "calendar_matched"
        counts[bucket] += 1
        annual = per_year.setdefault(day[:4], Counter())
        annual[bucket] += 1
        if not reason:
            pair = [decision.isoformat(), end.isoformat()]
            first_pair = first_pair or pair
            last_pair = pair
    report = {"schema": 1, "stage": "real_calendar_prepared", "target": "T5",
              "exclusive_cutoff": limit, "source_identity": source_id, "shared_calendar": admitted,
              "first_session": ordered[0], "last_session": ordered[-1], "sessions": len(sessions),
              "review_times": sum(counts.values()), "calendar_matched": counts["calendar_matched"],
              "first_matched_pair": first_pair, "last_matched_pair": last_pair,
              "by_year": {y: dict(v) for y, v in per_year.items()},
              "unpaired": {k: v for k,v in counts.items() if k != "calendar_matched"},
              "unit": "exchange review timestamps before position matching",
              "market_rows_read": 0, "shared_calendar_payload_copied_bytes": 0}
    out = safe_child(folder, "clock")
    storage.publish(out, lambda tmp: storage.write(tmp / "review-calendar.json", report))
    path = safe_child(out, "review-calendar.json")
    if storage.read(path) != report:
        raise ValueError("T5 calendar receipt mismatch")
    ref = {"path": path.relative_to(root).as_posix(), "sha256": storage.file_hash(path)}
    current = safe_child(root, "calendar-reference.json")
    if not current.exists() or storage.read(current) != ref:
        storage.atomic_write(current, ref)
    return {k: report[k] for k in ("stage","sessions","review_times","calendar_matched","first_session",
            "last_session","unpaired","market_rows_read","shared_calendar_payload_copied_bytes")} | {"receipt": str(path)}


if __name__ == "__main__":
    import json
    from . import pipeline
    print(json.dumps(prepare_calendar(pipeline.LAYOUT, pipeline.CUTOFF), indent=2))
