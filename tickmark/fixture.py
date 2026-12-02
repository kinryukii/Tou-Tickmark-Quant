"""Deterministic wholly synthetic development data; uses the same delivery format as production."""
import csv
import hashlib
import json
import math
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import CERTIFICATES, MANIFEST


def _at(day, hour, minute=0):
    # An artificial fixed UTC exchange, with no claim to a historical US holiday calendar.
    return datetime.combine(day, time(hour, minute), tzinfo=timezone.utc).isoformat()


def _sessions(n):
    result = []
    d = date(2024, 1, 2)
    while len(result) < n:
        if d.weekday() < 5:
            result.append(d)
        d += timedelta(days=1)
    return result


def _write_table(folder, name, rows, first, last, knowledge):
    path = folder / (name + ".csv")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"role": name, "path": "synthetic-v1/" + path.name, "first": first,
            "last": last, "last_knowledge_date": knowledge, "sha256": digest}


def write_fixture(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / MANIFEST
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8-sig"))
        if existing.get("version") == "ticket001-synthetic-v1" and existing.get("kind") == "synthetic":
            return root
        raise ValueError("refusing to replace an existing delivery")
    if (root / "美股日线").exists() or (root / "13F名单").exists():
        raise ValueError("fixture needs a dedicated synthetic destination")
    dates = _sessions(240)
    first, last = dates[0].isoformat(), dates[-1].isoformat()
    calendar, roster, prices = [], [], []
    stocks = [f"SYN{i:02}" for i in range(8)]
    assets = stocks + ["SYN_TECH", "SYN_OTHER", "SPY", "QQQ"]
    for j, asset in enumerate(stocks):
        roster.append({"asset": asset, "valid_from": first, "valid_to": last,
                       "published_at": _at(dates[0], 8), "sector": "Technology" if j < 4 else "Industrials",
                       "benchmark": "SYN_TECH" if j < 4 else "SYN_OTHER", "rank": j + 1,
                       "trade_eligible": "true" if j < 7 else "false", "currency": "USD",
                       "source": "synthetic release"})
    levels = [40.0 + 13.0*j for j in range(len(assets))]
    for i, day in enumerate(dates):
        calendar.append({"session": day.isoformat(), "open_at": _at(day, 14, 30),
                         "close_at": _at(day, 21), "decision_at": _at(day, 21, 5)})
        for j, a in enumerate(assets):
            sector_phase = (0 if j < 4 or a in ("SYN_TECH", "QQQ") else 1.7)
            common = .002*math.sin(i*.09 + sector_phase) + .00025
            own = .006*math.sin(i*.13 + j) + .002*math.cos(i*.41 + j*1.7) if a in stocks else 0.0
            op = levels[j]*(1.0 + .0011*math.sin(i*.44 + j))
            cl = op*(1 + common + own)
            levels[j] = cl
            vol = int(135000 + 22000*math.sin(i*.07+j) + 3000*j)
            settle = dates[i+1] if i+1 < len(dates) else day + timedelta(days=3)
            prices.append({"asset": a, "session": day.isoformat(), "published_at": _at(day, 21, 1),
                           "open": f"{op:.8f}", "close": f"{cl:.8f}", "tri_open": f"{op:.8f}",
                           "tri_close": f"{cl:.8f}", "volume": vol, "open_volume": int(vol*.014),
                           "price_basis": "as_traded", "currency": "USD", "split_ratio": 1.0,
                           "dividend_per_share": 0.0, "ex_at": "", "pay_at": "",
                           "dividend_category": "", "withholding_rate": "", "settle_at": _at(settle, 14),
                           "action_source": "synthetic neutral action tape"})
    with TemporaryDirectory(dir=root, prefix=".fixture-") as temp:
        working = Path(temp)
        folder = working / "synthetic-v1"
        folder.mkdir()
        parts = [_write_table(folder, "calendar", calendar, first, last, last),
                 _write_table(folder, "universe", roster, first, first, first),
                 _write_table(folder, "prices", prices, first, last, last)]
        manifest = {"schema": 1, "version": "ticket001-synthetic-v1", "kind": "synthetic",
                    "exclusive_cutoff": "2025-01-01", "first_decision": dates[60].isoformat(),
                    "last_decision": dates[-6].isoformat(), "partitions": parts,
                    "evidence": {k: "artificial fixture; deterministic generator v1" for k in CERTIFICATES}}
        tmp_manifest = working / MANIFEST
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        destination = root / folder.name
        if destination.exists():
            # Repair an interrupted publish only when the orphan is byte-identical.
            for p in parts:
                with (root / p["path"]).open("rb") as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != p["sha256"]:
                        raise ValueError("unrelated synthetic destination already exists")
        else:
            folder.rename(destination)
        os.replace(tmp_manifest, path)
    return root
