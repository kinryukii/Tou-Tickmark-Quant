"""Small deterministic engineering-only delivery for the normal T4 reader."""
import csv
import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import MANIFEST
from .fixture import _at, _sessions
from .labels import timestamp
from .layout import safe_child
from .t4_data import EVIDENCE, _calendar_digest


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _table(root, role, rows, first, last, known):
    directory = root / "training-input" / role
    directory.mkdir(parents=True)
    path = directory / f"{first}_{last}_{known}.csv"
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return dict(role=role, first=first, last=last, last_knowledge_date=known,
                path=path.relative_to(root).as_posix(), sha256=_sha(path))


def _build(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    days = _sessions(56)
    first, last = days[0].isoformat(), days[-1].isoformat()
    assets = ("SYNA", "SYNB")
    calendar, roster, daily, minute_parts = [], [], [], []
    for day in days:
        calendar.append(dict(session=day.isoformat(), open_at=_at(day, 14, 30), close_at=_at(day, 15, 20)))
    for j, asset in enumerate(assets):
        roster.append(dict(asset=asset, native_quarter="2023Q4", valid_from=first,
                           valid_to=last, published_at=_at(days[0], 10), currency="USD",
                           trade_eligible="true", source="synthetic announced membership"))
        file = root / "minutes" / "syncster" / "year=2024" / "2023Q4" / (asset + ".parquet")
        file.parent.mkdir(exist_ok=True, parents=True)
        with_writer = None
        try:
            for i, day in enumerate(days):
                start = timestamp(_at(day, 14, 30))
                bars = []
                for t in range(50):
                    price = 60 + 9*j + 0.07*i + 0.23*math.sin(t/9 + i*.23 + j)
                    close = price + 0.013*math.cos(t/5 + i + j)
                    bars.append(dict(ts=start + timedelta(minutes=t), session=day.isoformat(),
                                     cusip=asset, quarter="2023Q4", source="synthetic_first_release",
                                     open=price, high=max(close, price)+0.01, low=min(close, price)-0.01,
                                     close=close, volume=1400+(i*17+t*13+j*31)%900))
                day_table = pa.Table.from_pylist(bars)
                if with_writer is None:
                    with_writer = pq.ParquetWriter(file, day_table.schema, compression="zstd")
                with_writer.write_table(day_table)
                daily.append(dict(asset=asset, session=day.isoformat(), published_at=_at(day, 15, 21),
                                  currency="USD", price_basis="as_traded", open=bars[0]["open"],
                                  close=bars[-1]["close"], volume=sum(bar["volume"] for bar in bars)))
        finally:
            if with_writer is not None:
                with_writer.close()
        minute_parts.append(dict(year=2024, quarter="2023Q4", asset=asset, first=first, last=last,
                                 last_knowledge_date=last, sha256=_sha(file)))
    tables = [_table(root, "calendar", calendar, first, last, last),
              _table(root, "universe", roster, first, last, last),
              _table(root, "prices", daily, first, last, last)]
    spec = dict(version="t4-synthetic-feed-v1", source="syncster", source_labels=["synthetic_first_release"],
                minute_root="minutes", bar_label="start", publication_delay_seconds=0,
                evidence={k: "t4-fixture-v1 artificial exchange and immutable first release" for k in EVIDENCE},
                session_dates_sha256=_calendar_digest(day.isoformat() for day in days),
                execution=dict(quantity=10, participation=.01, fee_bps=10, slippage_bps=1,
                               window_minutes=5, fixed_delay_minutes=10), minute_parts=minute_parts)
    manifest = dict(schema=1, kind="synthetic", version="t4-engineering-v1",
                    exclusive_cutoff="2025-01-01", first_decision=days[1].isoformat(),
                    last_decision=last, partitions=tables, t4=spec)
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf8")


def write_fixture(root):
    """Create-only publication. Production data and unrelated directories cannot be replaced."""
    root = safe_child(Path(root).absolute())
    if not any(p.name == "fixtures" and p.parent.name == "engineering" for p in root.parents):
        raise ValueError("T4 fixture needs a dedicated engineering/fixtures destination")
    def existing():
        manifest = safe_child(root, MANIFEST)
        if manifest.is_file():
            body = json.loads(manifest.read_text(encoding="utf8"))
            if body.get("kind") == "synthetic" and body.get("version") == "t4-engineering-v1":
                return True
        raise ValueError("refusing to replace unrelated or incomplete fixture destination")
    if root.exists():
        if existing():
            return root
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".t4-fixture-", dir=root.parent) as temp:
        staged = Path(temp) / "delivery"
        staged.mkdir()
        _build(staged)
        try:
            staged.rename(root)
        except OSError:
            if not root.exists():
                raise
            existing()
    return root
