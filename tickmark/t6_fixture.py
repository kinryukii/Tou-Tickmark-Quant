"""Synthetic T6 delivery with coherent daily extrema and closing minute bars."""
import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from . import data, fixture, storage, t1_samples
from .layout import safe_child

VERSION = "t6-dual-frequency-synthetic-v1"


def _closing_bars(row, close_at):
    """Generate the last 30 bars on the same unadjusted scale as the daily bar."""
    start = datetime.fromisoformat(close_at) - timedelta(minutes=30)
    day = start.date()
    quarter = f"{day.year}Q{1 + (day.month - 1) // 3}"
    session_close = float(row["close"])
    first = session_close - (session_close - float(row["open"])) * 0.2
    previous = first
    for minute in range(1, 31):
        fraction = minute / 30
        close = first + (session_close - first) * fraction
        close += session_close * .00025 * math.sin(math.pi * 2 * fraction)
        if minute == 30:
            close = session_close
        yield {
            "ts": start + timedelta(minutes=minute - 1), "session": row["session"],
            "cusip": row["asset"], "quarter": quarter, "source": "synthetic closing tape",
            "open": previous, "close": close, "high": max(close, previous) * 1.0001,
            "low": min(close, previous) * .9999, "volume": int(row["volume"]) // 390,
        }
        previous = close


def _build(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    fixture.write_fixture(root)
    daily = storage.read(root / data.MANIFEST)
    by_role = {part["role"]: part for part in daily["partitions"]}
    with (root / by_role["calendar"]["path"]).open(encoding="utf-8", newline="") as stream:
        calendars = list(csv.DictReader(stream))
    decisions = [r for r in calendars if daily["first_decision"] <= r["session"] <= daily["last_decision"]][:80]
    closing_clocks = {r["session"]: r["close_at"] for r in decisions}
    daily["version"] = VERSION
    daily["last_decision"] = decisions[-1]["session"]

    price_part = by_role["prices"]
    price_file = root / price_part["path"]
    with price_file.open(encoding="utf-8", newline="") as stream:
        prices = list(csv.DictReader(stream))
    bars = defaultdict(list)
    for row in prices:
        op, close = float(row["open"]), float(row["close"])
        row.update(high=max(op, close) * 1.004, low=min(op, close) * .996,
                   price_source="synthetic daily feed")
        if row["asset"] in {"SYN00", "SYN04"} and row["session"] in closing_clocks:
            for bar in _closing_bars(row, closing_clocks[row["session"]]):
                bars[row["asset"], bar["quarter"]].append(bar)
    by_role["prices"].update(fixture._write_table(price_file.parent, "prices", prices, price_part["first"],
                                                  price_part["last"], price_part["last_knowledge_date"]))
    storage.write(root / data.MANIFEST, daily)

    partitions = []
    for (asset, quarter), records in bars.items():
        folder = root / "美股分钟线" / "syncster" / ("year=" + quarter[:4]) / quarter
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / (asset + ".parquet")
        pq.write_table(pa.Table.from_pylist(records), path, row_group_size=30)
        partitions.append({
            "asset": asset, "quarter": quarter, "source": "syncster", "first": records[0]["session"],
            "last": records[-1]["session"], "last_knowledge_date": records[-1]["session"],
            "sha256": storage.file_hash(path),
        })
    profile = {"bar_label": "start", "publication_delay_seconds": 1, "source_label": "synthetic closing tape",
               "price_basis": "as_traded", "clock_evidence": "synthetic start of minute UTC",
               "vintage_evidence": "synthetic immutable observations available after 1 second",
               "basis_evidence": "same synthetic unadjusted scale as the daily prices",
               "coverage_evidence": "every closing half-hour bar for two synthetic constituents"}
    storage.write(root / t1_samples.T1_MINUTES, {
        "schema": 1, "version": VERSION, "daily_delivery_id": data._delivery_id(daily),
        "cash_basis": t1_samples.CASH_BASIS, "exclusive_cutoff": daily["exclusive_cutoff"],
        "sources": {"syncster": profile}, "partitions": partitions,
    })


def write_fixture(root):
    """Publish or reuse one synthetic delivery within the configured engineering fixture directory."""
    from .pipeline import LAYOUT

    fixtures = LAYOUT.path("training", "engineering", "fixtures")
    requested = Path(root).absolute()
    if requested == fixtures or not requested.is_relative_to(fixtures):
        raise ValueError("T6 fixture requires a dedicated training/engineering/fixtures directory")
    target = safe_child(fixtures, *requested.relative_to(fixtures).parts)
    storage.publish(target, _build)
    daily = storage.read(safe_child(target, data.MANIFEST))
    minutes = storage.read(safe_child(target, t1_samples.T1_MINUTES))
    if (daily.get("kind") != "synthetic" or daily.get("version") != VERSION
            or minutes.get("version") != VERSION or minutes.get("daily_delivery_id") != data._delivery_id(daily)):
        raise ValueError("Existing T6 fixture identity differs")
    return target