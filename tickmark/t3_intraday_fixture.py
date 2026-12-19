"""Generate a frozen synthetic T3 delivery with matching daily and regular-session minute bars."""
import csv
import math
from itertools import groupby
from pathlib import Path

from . import data, fixture, labels, minutes, storage, t1_samples
from .layout import safe_child


VERSION = "synthetic-t3-intraday-v1"
STOCKS = ("SYN00", "SYN01", "SYN04", "SYN05")
BENCHMARKS = {"SYN_TECH": "SYNTECH", "SYN_OTHER": "SYNOTHER"}
FEED = "synthetic-original-broadcast"


def _session_bars(asset, quarter, session, price):
    import pyarrow as pa

    opening = labels.timestamp(session["open_at"])
    count = (labels.timestamp(session["close_at"]) - opening) // minutes.STEP
    first, last = float(price["open"]), float(price["close"])
    opening_volume = int(price["open_volume"])
    base, remainder = divmod(int(price["volume"]) - opening_volume, count - 1)
    phase = opening.day + sum(map(ord, asset))
    previous = first
    bars = []
    for n in range(count):
        progress = (n + 1) / count
        move = .001 * math.sin(math.pi * progress) * math.sin(phase + 9 * progress)
        close = last if n + 1 == count else first + (last - first) * progress + first * move
        volume = opening_volume if n == 0 else base + int(n <= remainder)
        bars.append(dict(ts=opening + n * minutes.STEP, session=session["session"], cusip=asset,
                         quarter=quarter, source=FEED, open=previous, high=max(previous, close),
                         low=min(previous, close), close=close, volume=volume))
        previous = close
    return pa.Table.from_pylist(bars)


def _minute_parts(root, sessions, prices):
    import pyarrow.parquet as pq

    def quarter(session):
        day = labels.timestamp(session["open_at"])
        return f"{day.year}Q{1 + (day.month - 1) // 3}"

    parts = []
    for name, group in groupby(sessions, key=quarter):
        period = tuple(group)
        folder = root / "美股分钟线" / "syncster" / ("year=" + name[:4]) / name
        folder.mkdir(parents=True)
        for asset in (*STOCKS, *BENCHMARKS.values()):
            path = folder / (asset + ".parquet")
            tables = (_session_bars(asset, name, day, prices[asset, day["session"]]) for day in period)
            first = next(tables)
            with pq.ParquetWriter(path, first.schema, compression="zstd") as writer:
                writer.write_table(first)
                for table in tables:
                    writer.write_table(table)
            last = period[-1]["session"]
            parts.append(dict(source="syncster", quarter=name, asset=asset, first=period[0]["session"],
                              last=last, last_knowledge_date=last, sha256=storage.file_hash(path)))
    return parts


def _build(root, decision_days):
    fixture.write_fixture(root)
    manifest = storage.read(root / data.MANIFEST)
    parts = {part["role"]: part for part in manifest["partitions"]}

    def rows(role):
        with (root / parts[role]["path"]).open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)

    calendar = list(rows("calendar"))
    start = next(i for i, day in enumerate(calendar) if day["session"] == manifest["first_decision"])
    last = start + decision_days - 1
    if last + 5 >= len(calendar):
        raise ValueError("Synthetic T3 span exceeds the five-session label runway")
    window = calendar[start - 1:last + 6]
    prices = {}
    for role in ("universe", "prices"):
        original = parts[role]
        selected = []
        for row in rows(role):
            asset = row["asset"]
            if role == "universe":
                if asset not in STOCKS:
                    continue
                row["benchmark"] = BENCHMARKS[row["benchmark"]]
            else:
                if asset not in (*STOCKS, *BENCHMARKS, "SPY", "QQQ"):
                    continue
                row["asset"] = BENCHMARKS.get(asset, asset)
                if window[0]["session"] <= row["session"] <= window[-1]["session"]:
                    prices[row["asset"], row["session"]] = row
            selected.append(row)
        folder = (root / original["path"]).parent
        original.update(fixture._write_table(folder, role, selected, original["first"],
                                             original["last"], original["last_knowledge_date"]))
    manifest.update(version=VERSION, last_decision=calendar[last]["session"])
    storage.write(root / data.MANIFEST, manifest)
    profile = dict(bar_label="start", publication_delay_seconds=0, source_label=FEED,
                   price_basis="as_traded", clock_evidence="known at synthetic bar close",
                   vintage_evidence="immutable synthetic broadcast", coverage_evidence="complete synthetic RTH",
                   basis_evidence="minute OHLC on the daily fixture's as-traded scale")
    receipt = dict(schema=1, version=VERSION, decision_days=decision_days,
                   daily_delivery_id=data._delivery_id(manifest), exclusive_cutoff=manifest["exclusive_cutoff"],
                   sources={"syncster": profile}, partitions=_minute_parts(root, window, prices))
    storage.write(root / t1_samples.T1_MINUTES, receipt)


def write_fixture(root, decision_days=32):
    """Publish once in a dedicated engineering fixture directory and check the linked manifests on reuse."""
    if type(decision_days) is not int or decision_days < 1:
        raise ValueError("Synthetic T3 decision_days must be a positive integer")
    root = safe_child(Path(root).absolute())
    storage.publish(root, lambda staging: _build(staging, decision_days))
    daily, _, _, _ = t1_samples._delivery(root, data.HARD_STOP, require_cash_basis=False)
    receipt = storage.read(root / t1_samples.T1_MINUTES)
    if (daily["kind"] != "synthetic" or daily["version"] != VERSION
            or receipt["version"] != VERSION or receipt.get("decision_days") != decision_days):
        raise ValueError("Existing directory is not the requested synthetic T3 fixture")
    return root
