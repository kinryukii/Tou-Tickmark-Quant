"""Generate a deterministic synthetic dual-frequency T5 delivery for engineering."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import storage, t5_data

ACCEPTANCE_DAYS = 75


def write_fixture(root, *, count=5, mutate=None, calendar_mutate=None, start_date=(2024, 1, 8)):
    root = Path(root)
    local = ZoneInfo("America/New_York")
    op = datetime(*start_date, 9, 30, tzinfo=local)
    sessions = []
    while len(sessions) <= count:
        if op.weekday() < 5:
            sessions.append(op.astimezone(timezone.utc))
        op += timedelta(days=1)
    sources = {k: "fixture-" + k for k in t5_data.SOURCES}
    upstream = {t: "run-" + t for t in t5_data.TARGETS}
    calendar = [dict(session=t.date().isoformat(), open_at=t.isoformat(),
                     close_at=(t + timedelta(hours=6, minutes=30)).isoformat(), source=sources["calendar"])
                for t in sessions]
    if calendar_mutate is not None:
        calendar_mutate(calendar)
    rows = []
    half = timedelta(minutes=30)
    for i, (op, next_op) in enumerate(zip(sessions, sessions[1:])):
        review, end = op + half, next_op + half
        prior = op - timedelta(days=3 if op.weekday() == 0 else 1) + timedelta(hours=6, minutes=30)
        for j, asset in enumerate(("AAA", "BBB")):
            sector, market = "IT", "SPY"
            pnl = (-1 if (i + j) % 3 == 0 else 1) * (1 + i + j)
            state = dict(account_id="fixture-account", asset=asset, source=sources["account"], currency="USD", quantity=10,
                         cost_basis_usd=1000, cash_usd=100, realized_ytd_usd=20, tax_year=op.year,
                         known_at=op.isoformat(), fixed_exit_at=end.isoformat() if i % 2 else review.isoformat(),
                         snapshot_receipt="fixture-holding-" + str(i) + asset)
            oof = {}
            for target, subject in zip(t5_data.TARGETS, (market, sector, asset)):
                oof[target] = dict(run_id=upstream[target], subject=subject, fold=1, prediction=(i - j) * 0.01,
                                   train_labels_through=(op - timedelta(days=1)).isoformat(),
                                   decision_at=op.isoformat(), available_at=review.isoformat())
            paths = {}
            for action, at in (("hold", end), ("sell", review)):
                paths[action] = dict(action=action, account_state=storage.digest(state), asset=asset,
                                     quantity=10, currency="USD", start_at=review.isoformat(), end_at=end.isoformat(),
                                     sell_review_at=at.isoformat(), policy=sources["policy"],
                                     cost_version=sources["cost"], tax_version=sources["tax"],
                                     nav_after_tax_usd=1100 + (pnl if action == "hold" else 0),
                                     available_at=(end + timedelta(minutes=1)).isoformat(),
                                     replay_receipt=f"{asset}-{i}-{action}")
            rows.append(dict(asset=asset, sector=sector, market=market, session=op.date().isoformat(),
                             decision_at=review.isoformat(), state=state, paths=paths, oof=oof,
                             daily=dict(asset=asset, source=sources["daily"], end_at=prior.isoformat(),
                                        known_at=(prior + timedelta(minutes=5)).isoformat(),
                                        daily_return_1d=0.01 * j, daily_volatility_20d=0.03),
                             minute=dict(asset=asset, source=sources["minute"], start_at=op.isoformat(),
                                         end_at=review.isoformat(), known_at=review.isoformat(),
                                         clock_evidence=sources["minute_clock"], vintage_evidence=sources["minute_vintage"],
                                         minute_return_30m=0.001 * i, minute_dollar_volume_30m=20000 + i)))
    if mutate is not None:
        mutate(rows)
    parts = []
    first, last = "2024-01-01", sessions[-1].date().isoformat()
    for role, records in zip(t5_data.ROLES, (calendar, rows)):
        path = root / "training-input" / role / f"{first}_{last}_{last}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        storage.write_lines(path, records)
        parts.append(dict(role=role, path=path.relative_to(root).as_posix(), first=first, last=last,
                          last_knowledge_date=last, sha256=storage.file_hash(path)))
    manifest = dict(schema=1, kind="synthetic", version="fixture-1", exclusive_cutoff="2025-01-01",
                    sources=sources, upstream=upstream, partitions=parts)
    storage.write(root / t5_data.MANIFEST, manifest)
    return manifest
