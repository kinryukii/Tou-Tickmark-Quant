"""Generate the wholly synthetic dual-frequency T1 development acceptance input."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import data, fixture, storage, t1_samples
from .layout import safe_child


def _build(root, decision_days):
    """Write a dedicated synthetic delivery with two members' complete last-30-minute windows."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(root)
    if (root / data.MANIFEST).exists():
        raise ValueError("T1 fixture requires a new dedicated directory")
    if not 1 <= decision_days <= 175:
        raise ValueError("Invalid synthetic T1 decision span")
    fixture.write_fixture(root)
    daily_path = root / data.MANIFEST
    daily = storage.read(daily_path)
    days = fixture._sessions(240)[60:60+decision_days]
    daily["last_decision"] = days[-1].isoformat()
    storage.write(daily_path, daily)
    parts = []
    for asset in ("SYN00", "SYN04"):
        by_quarter = {}
        for day in days:
            quarter = f"{day.year}Q{1 + (day.month-1)//3}"
            records = by_quarter.setdefault(quarter, [])
            start = datetime(day.year, day.month, day.day, 20, 30, tzinfo=timezone.utc)
            # Midday records share physical row groups with the admitted end-of-day bars.
            records.append(dict(ts=start-timedelta(hours=3), session=day.isoformat(), cusip=asset,
                                quarter=quarter, source="outside-selection", open=10., close=10.,
                                high=10., low=10., volume=5))
            for n in range(30):
                op = 12 + n * .001 + (day.day % 7) * .07
                records.append(dict(ts=start+timedelta(minutes=n), session=day.isoformat(), cusip=asset,
                                    quarter=quarter, source="artificial-feed", open=op, close=op+.001,
                                    high=op+.002, low=op-.002, volume=5))
        for quarter, records in by_quarter.items():
            folder = root / "美股分钟线" / "syncster" / ("year=" + quarter[:4]) / quarter
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / (asset + ".parquet")
            pq.write_table(pa.Table.from_pylist(records), path, row_group_size=95)
            parts.append(dict(source="syncster", quarter=quarter, asset=asset, first=records[0]["session"],
                              last=records[-1]["session"], last_knowledge_date=records[-1]["session"],
                              sha256=storage.file_hash(path)))
    receipt = dict(schema=1, version="synthetic-t1-v1", daily_delivery_id=data._delivery_id(daily),
                   decision_days=decision_days, cash_basis=t1_samples.CASH_BASIS, exclusive_cutoff=daily["exclusive_cutoff"],
                   sources={"syncster": dict(bar_label="start", publication_delay_seconds=1,
                       source_label="artificial-feed", price_basis="as_traded",
                       clock_evidence="synthetic clock", vintage_evidence="synthetic original broadcast",
                       coverage_evidence="synthetic last thirty minutes", basis_evidence="synthetic raw OHLC")},
                   partitions=parts)
    storage.write(root / t1_samples.T1_MINUTES, receipt)
    return root


def write_t1_fixture(root, decision_days=55):
    root = safe_child(root)
    storage.publish(root, lambda staging: _build(staging, decision_days))
    metadata = t1_samples.preflight(root)
    if (not metadata["ready"] or metadata.get("kind") != "synthetic"
            or not (root / t1_samples.T1_MINUTES).is_file()):
        raise ValueError("Refusing to reuse an unrelated synthetic fixture directory")
    receipt = storage.read(root / t1_samples.T1_MINUTES)
    if receipt["version"] != "synthetic-t1-v1" or receipt.get("decision_days") != decision_days:
        raise ValueError("Existing T1 synthetic fixture has another design")
    return root
