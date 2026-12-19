"""Read the historical 13F cohort from a complete, disclosed day in a bounded native partition."""
from collections import defaultdict
import csv
from datetime import date
from pathlib import Path
import re

from . import data, storage
from .layout import safe_child


EARLY_COHORT_PARTITION = "美股日线/2025/2024Q4.parquet"


def inventory(root, cutoff, *, earlier_roster=False):
    """Bind existing publisher evidence without reading prices, memberships, or minute records."""
    root = safe_child(root)
    cutoff = data._day(cutoff)
    if cutoff > data.HARD_STOP:
        raise ValueError("T6 development cutoff exceeds the project freeze")
    daily = storage.read(safe_child(root, "T6", "daily-sources.json"))
    shared = storage.read(safe_child(root, "T4", "sources.json"))
    eligible = min(cutoff, daily["development_end_exclusive"], shared["development_end_exclusive"])
    cal = [p for p in shared["shared_calendar"]["parts"] if p["first"].startswith("2025-")]
    quarters = [p for p in daily["partitions"] if p["kind"] == "native" and
                re.fullmatch(r"2025Q[123]", Path(p["path"]).stem) and p["first"].startswith("2025-")]
    if len(cal) != 1 or len(quarters) != 3:
        raise ValueError("Missing the 2025 shared calendar or a complete 13F cohort partition")
    if earlier_roster:
        early = [p for p in daily["partitions"] if p["kind"] == "native"
                 and p["path"] == EARLY_COHORT_PARTITION]
        if len(early) != 1 or not early[0]["first"].startswith("2025-"):
            raise ValueError("Missing the first fully disclosed 2024Q4 roster partition in 2025")
        quarters.extend(early)
    for part in cal + quarters:
        if (not data._day(part["first"]) <= data._day(part["last"]) < eligible
                or part.get("last_knowledge_date", part["last"]) >= eligible):
            raise ValueError("Physically split T6 calendar or roster evidence at the earlier cutoff")
        if not safe_child(root, *Path(part["path"]).parts).is_file():
            raise ValueError("Missing referenced calendar or cohort source")
    keys = ("path", "sha256", "first", "last")
    return {"calendar": {k: cal[0][k] for k in keys},
            "quarters": [{k: p[k] for k in keys} for p in sorted(quarters, key=lambda p:p["first"])],
            "cutoff": eligible, "rank_count": 300,
            "membership": "all 300 distinct ranked CUSIPs on first verified full-disclosure session; "
                          "retain all until cohort boundary including securities without later prices"}


def _source(root, item):
    path = safe_child(root, *Path(item["path"]).parts)
    if storage.file_hash(path) != item["sha256"]:
        raise ValueError("T6 cohort input changed: " + item["path"])
    return path


def read_calendar(root, spec):
    sessions = {}
    item = spec["calendar"]
    with _source(root, item).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            d = data._day(r["session"])
            clocks = tuple(data._stamp(r[k]) for k in ("open_at", "close_at", "decision_at"))
            if not item["first"] <= d <= item["last"] < spec["cutoff"] or d in sessions:
                raise ValueError("Unbounded or duplicate session")
            if not clocks[0] < clocks[1] < clocks[2] or any(t[:10] != d for t in clocks):
                raise ValueError("Invalid regular session clocks")
            sessions[d] = clocks
    return sessions


def read(root, spec, cutoff):
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    root = safe_child(root)
    if spec["cutoff"] > cutoff or cutoff > data.HARD_STOP:
        raise ValueError("Invalid cohort cutoff")
    sessions = read_calendar(root, spec)
    members = defaultdict(list)
    for part in spec["quarters"]:
        path = safe_child(root, *Path(part["path"]).parts)
        first, last = part["first"], part["last"]
        table = pq.ParquetFile(path)
        column = table.schema.names.index("date")
        for g in range(table.num_row_groups):
            stats = table.metadata.row_group(g).column(column).statistics
            if not stats or not stats.has_min_max or not first <= str(stats.min)[:10] <= str(stats.max)[:10] <= last:
                raise ValueError("Unproved physical cohort row-group bounds")
        _source(root, part)
        dtype = table.schema_arrow.field("date").type
        day = first if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) else date.fromisoformat(first)
        active = ds.dataset(path,format="parquet").to_table(
            columns=["quarter","rank","cusip"],
            filter=(ds.field("date")==day) & (ds.field("full_session_within_disclosure_window")==True),
            use_threads=False).to_pylist()
        ranks = {int(r["rank"]): r["cusip"] for r in active}
        if (len(active) != spec["rank_count"] or set(ranks) != set(range(1,spec["rank_count"]+1))
                or len(set(ranks.values())) != spec["rank_count"]
                or any(r["quarter"] != path.stem for r in active)):
            raise ValueError("Incomplete or inconsistent first-session 13F panel: " + path.stem)
        for rank, asset in ranks.items():
            if not asset:
                raise ValueError("Missing historical cohort identity")
            members[asset].append({"valid_from":first, "valid_to":last, "published_at":sessions[first][0],
                                   "membership_id":path.stem, "rank":rank,
                                   "sector":"unclassified","benchmark":"unclassified"})
    return sessions, dict(members)
