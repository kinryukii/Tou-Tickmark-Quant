"""Freeze the first 20 development source-planning sessions from a pinned 2025 seed."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import date
import hashlib
import json

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tickmark import methods, pipeline, storage, t3_history
from tickmark.layout import safe_child
from tools import t8_development_price_intake as intake
from tools.t8_formal_price_intake import TICKER


START = "2025-10-06"
COUNT = 20
CUTOFF = "2026-01-01"
STOCKS = "stock-source-candidates.jsonl"
ETFS = "etf-source-candidates.jsonl"
UNRESOLVED = "identity-unresolved.jsonl"


def _pinned(root, evidence):
    path = safe_child(root, evidence["path"])
    if storage.file_hash(path) != evidence["sha256"]:
        raise ValueError("Pinned development input changed: " + evidence["path"])
    return path


def _sessions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    days = [row["session"] for row in rows]
    if days != sorted(set(days)) or any(not "2025-01-01" <= d < CUTOFF for d in days):
        raise ValueError("Expected an ordered, development-only 2025 calendar")
    selected = [r for r in rows if START <= r["session"]][:COUNT]
    if not selected or selected[0]["session"] != START or len(selected) != COUNT:
        raise ValueError("Missing part of the frozen 2025 development interval")
    return selected


def _project(path, clock, columns, days):
    file = pq.ParquetFile(path)
    field = file.schema_arrow.get_field_index(clock)
    if field < 0:
        raise ValueError("Source has no session field")
    for group in range(file.num_row_groups):
        bounds = file.metadata.row_group(group).column(field).statistics
        if not bounds or not bounds.has_min_max or str(bounds.max)[:10] >= CUTOFF:
            raise ValueError("Source has unbounded or out-of-scope physical sessions")
    key_type = file.schema_arrow.field(clock).type
    keys = [date.fromisoformat(day) for day in days] if pa.types.is_date(key_type) else days
    return ds.dataset(path, format="parquet").to_table(columns=columns, filter=ds.field(clock).isin(keys)).to_pylist()


def _membership_path(root, source):
    path = safe_child(root, source["candidate_membership"]["path"])
    boundary = methods._utc(CUTOFF, cutoff=True).isoformat()
    return path, boundary


def _members(path, boundary, sessions):
    with closing(t3_history._db(path)) as db:
        memberships = [(row, methods._utc(row[3]), methods._utc(row[4])) for row in db.execute(t3_history.MEMBERS, (boundary,))]
    for clock in sessions:
        as_of = methods._utc(clock["decision_at"])
        yield [row for row, start, end in memberships if start <= as_of < end]


def _stock_rows(clock, members, roster, native, t4):
    day = clock["session"]
    stocks, unresolved = [], []
    status_counts = Counter(member[5] for member in members)
    seen = set()
    for quarter, asset, rank, _start, _end, status, benchmark in members:
        declared = roster.get((quarter, asset))
        if (asset in seen or declared is None or int(declared["rank"]) != rank
                or not declared["start"] <= day <= declared["end"]
                or declared["public_date"] > day):
            raise ValueError("2025 membership no longer matches the frozen 13F roster")
        seen.add(asset)
        if status != "single_sector":
            continue
        rows = native.get((day, asset), [])
        identities = {(r["traded_cusip"], r["traded_ticker"]) for r in rows}
        if len(identities) != 1:
            unresolved.append(dict(session=day, cusip=asset, reason="missing_or_duplicate_same_day_trade_identity"))
            continue
        traded, archived = next(iter(identities))
        ticker = str(archived or "").strip().upper().replace(".", "-")
        if traded != asset or not TICKER.fullmatch(ticker) or benchmark not in t3_history.ETFS:
            unresolved.append(dict(session=day, cusip=asset, reason="trade_identity_not_matched"))
            continue
        native_row = sorted(rows, key=lambda r: (r["price_basis"] != "as_traded", storage.encode(r)))[0]
        stocks.append(dict(session=day, cusip=asset, traded_cusip=traded, rank=rank, benchmark=benchmark,
                           archived_ticker=archived, ticker=ticker, source_registration_candidate=True,
                           native_identity_sha256=storage.digest(native_row), native_row_basis=native_row["price_basis"],
                           native_source=native_row["source"], t4_quote_metadata=t4.get((day, asset), []),
                           m4_quote_admitted=False))
    ticker_counts = Counter(r["ticker"] for r in stocks)
    admitted = []
    for row in stocks:
        if ticker_counts[row["ticker"]] > 1 or row["ticker"] in t3_history.ETFS:
            unresolved.append(dict(session=day, cusip=row["cusip"], reason="duplicate_provider_symbol"))
        else:
            admitted.append(row)
    return admitted, unresolved, dict(status_counts)


def _receipt(root, seed, seed_sha, base, clock, stocks, etfs, unresolved, status, dry_run):
    day = clock["session"]
    payloads = {STOCKS: stocks, ETFS: etfs, UNRESOLVED: unresolved}
    available = sum(r["native_row_basis"] == "as_traded" or bool(r["t4_quote_metadata"]) for r in stocks)
    requests = len(stocks) + len(etfs) - available
    meta = dict(
        schema=intake.PLAN_SCHEMA, scope="development_source_candidates_only", session=day,
        observation_cutoff_exclusive=CUTOFF, seed={"identity": seed, "receipt_sha256": seed_sha},
        calendar={**base["calendar"], "clock": clock}, quarter_roster=base["quarter_roster"],
        t3_delivery=base["t3_delivery"],
        membership={"path": base["candidate_membership"]["path"], "day_status_counts": status},
        native_archive=base["native_source"]["archive"], t4_archive=base["t4_source"]["archive"],
        counts=dict(stocks_source_candidates=len(stocks), etf_candidates=len(etfs),
                    stocks_identity_unresolved=len(unresolved), local_stock_sources=available),
        stocks_keys_sha256=storage.digest(stocks), etf_keys_sha256=storage.digest(etfs),
        unresolved_keys_sha256=storage.digest(unresolved), matched_account_positions=False,
        rule="PIT single-sector 13F and unique same-day raw archive identity. ETF IDs inherited from the development seed.",
        formal_admission=False, m4_execution_admission=False,
    )
    identity = storage.digest(meta)
    folder = intake._plan_dir(root, identity)
    hashes = {
        name: hashlib.sha256(b"".join(storage.encode(row) + b"\n" for row in rows)).hexdigest()
        for name, rows in payloads.items()
    }
    receipt = dict(identity=identity, metadata=meta, payload_sha256=hashes)
    sha = hashlib.sha256(storage.encode(receipt) + b"\n").hexdigest()

    def write(stage):
        for name, rows in payloads.items():
            storage.write_lines(stage / name, rows)
        storage.write(stage / "receipt.json", receipt)

    if not dry_run:
        storage.publish(folder, write)
        _, groups, _, _ = intake._plan(root, identity, sha)
        if len(groups) != requests:
            raise ValueError("Published request groups differ from the preflight count")
    return dict(session=day, plan=identity, sha256=sha, requests=requests, unresolved=len(unresolved))


def freeze(root, seed, seed_sha, *, dry_run):
    seed_folder = intake._plan_dir(root, seed)
    day, groups, _, unresolved = intake._plan(root, seed, seed_sha)
    if day != START or pipeline.CUTOFF != CUTOFF:
        raise ValueError("The seed and runtime must match the frozen 2025 development interval")
    base = storage.read(seed_folder / "receipt.json")["metadata"]
    calendar = _sessions(_pinned(root, base["calendar"]))
    days = [clock["session"] for clock in calendar]
    roster_file = _pinned(root, base["quarter_roster"])
    with roster_file.open(encoding="utf-8-sig", newline="") as stream:
        roster = {(r["quarter"], r["cusip"]): r for r in csv.DictReader(stream)}
    etf_keys = ("asset", "cusip", "ticker", "sec_series_id")
    seed_etfs = [{key: row[key] for key in etf_keys} for row in storage.read_lines(seed_folder / ETFS)]
    if {row["ticker"] for row in seed_etfs} != set(t3_history.ETFS):
        raise ValueError("Seed does not bind the fixed sector ETF benchmark set")
    native = defaultdict(list)
    for row in _project(_pinned(root, base["native_source"]["archive"]), "date",
                        base["native_source"]["projected_columns"], days):
        if row["full_session_within_disclosure_window"]:
            row["date"] = row["date"].isoformat()
            native[(row["date"], row["cusip"])].append(row)
    if set(days) - {day for day, _ in native}:
        raise ValueError("A frozen session has no matching stock archive")
    t4 = defaultdict(list)
    for row in _project(_pinned(root, base["t4_source"]["archive"]), "session",
                        base["t4_source"]["projected_columns"], days):
        if row["price_basis"] == "as_traded":
            t4[(row["session"], row["asset"])].append(row)
    t3, boundary = _membership_path(root, base)
    reports = [dict(session=day, plan=seed, sha256=seed_sha, requests=len(groups), unresolved=unresolved)]
    for clock, members in zip(calendar, _members(t3, boundary, calendar)):
        if clock["session"] == START:
            continue
        stocks, unresolved, status = _stock_rows(clock, members, roster, native, t4)
        if not stocks:
            raise ValueError("No eligible stock identities for " + clock["session"])
        etfs = [dict(row, session=clock["session"], as_traded_archive_verified=False, m4_quote_admitted=False)
                for row in seed_etfs]
        reports.append(_receipt(root, seed, seed_sha, base, clock, stocks, etfs, unresolved, status, dry_run))
    meta = dict(schema="t8-development-price-queue-v1", scope="development",
                seed={"plan": seed, "sha256": seed_sha}, first_session=days[0], last_session=days[-1],
                plans=[{key: row[key] for key in ("session", "plan", "sha256")} for row in reports])
    identity = storage.digest(meta)
    folder = safe_child(root, "T8", "development", "price-queues", identity)
    queue = dict(identity=identity, metadata=meta)
    sha = hashlib.sha256(storage.encode(queue) + b"\n").hexdigest()
    path = folder / "receipt.json"
    if not dry_run:
        storage.publish(folder, lambda stage: storage.write(stage / path.name, queue))
        if storage.file_hash(path) != sha:
            raise ValueError("Published queue differs from the frozen planning references")
    return dict(scope="development", first_session=days[0], last_session=days[-1], plans=reports,
                queue={"path": path.relative_to(root).as_posix(), "identity": identity, "sha256": sha})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--seed-receipt-sha256", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze(pipeline.LAYOUT.data, args.seed, args.seed_receipt_sha256, dry_run=args.dry_run)))


if __name__ == "__main__":
    main()
