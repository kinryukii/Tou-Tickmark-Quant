"""Roll up complete regular-session minute archives without reading quotes or promoting formal admission."""

import argparse
from collections import Counter
import csv
from datetime import date, datetime, timedelta
import hashlib
import re

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tickmark import pipeline, storage
from tickmark.layout import safe_child


STOCK_PLAN = "285e9f7eb10887e9ed393570695d393de2fe1eaedc4ab2d9fb56f5163c0d8f97"
BASELINE = "e55d9620ebcdc3b2e77442fbd67e709627340e007d1d707c100c3f557671524c"
SESSION = "2026-12-01"
SCHEMA = "t8-minute-archive-rollup-v1"
SESSION_SCHEMA = "t8-minute-archive-session-rollup-v2"
SEED_SCHEMA = "t8-minute-stock-session-gap-index-v1"
WORKING_INDEX_PIN = "43d8af1d5af081f8586532c7fd356cb0f199bb99e94f9cd3b8e79eebf3aaa264"
GAP_STATUSES = {"partial_1m", "only_2m", "missing_1m", "no_intraday_bars", "inactive_identity"}
SOURCE = "tiingo_consolidated"
ETF_PLAN = "cba92d96be2aedc8dbc880d3afe14604ff5fbb27b970ee8c3015e65bf8c89bb4"
ETF_SESSION_BASELINE = "b15d9159c23799666aa5d6044224b3b1e225816b545e325d971df9e895104489"
ETF_ROLLUP_SCHEMA = "t8-benchmark-minute-archive-rollup-v1"
ETF_SEED_SCHEMA = "t8-benchmark-minute-session-seed-v1"
MINUTE = timedelta(minutes=1)
COLUMNS = ("ts", "session", "cusip")
ETF_COLUMNS = ("ts", "session", "asset", "ticker", "cusip")
IDENTITY = re.compile(r"[0-9a-f]{64}")


def _identity(value):
    if not IDENTITY.fullmatch(value):
        raise ValueError("Expected a full immutable SHA-256 identity")
    return value


def _open_receipt(parent, identity):
    path = safe_child(parent, _identity(identity), "receipt.json")
    receipt = storage.read(path)
    if receipt["identity"] != storage.digest(receipt["metadata"]) or receipt["identity"] != identity:
        raise ValueError("Minute coverage receipt identity does not match its contents")
    return path, receipt


def _calendar_window(root, definition, session):
    calendar = safe_child(root, definition["path"])
    cal_hash = definition["sha256"]
    if storage.file_hash(calendar) != cal_hash:
        raise ValueError("Frozen calendar checksum mismatch")
    with calendar.open(encoding="utf-8-sig", newline="") as stream:
        [row] = [row for row in csv.DictReader(stream) if row["session"] == session]
    window = tuple(datetime.fromisoformat(row[key]) for key in ("open_at", "close_at"))
    opened, closed = window
    if (opened.utcoffset() is None or closed.utcoffset() is None or closed <= opened
            or (closed - opened) % MINUTE):
        raise ValueError("Invalid regular minute calendar window")
    return window, cal_hash


def _baseline(root, directory):
    receipt_path, receipt = _open_receipt(directory, BASELINE)
    meta = receipt["metadata"]
    if meta["stock_plan"] != STOCK_PLAN or meta["date_window_inclusive"][-1] != SESSION:
        raise ValueError("Minute baseline and fixed stock scope differ")
    gap_path = safe_child(receipt_path.parent, "dec01-stock-gap-index.jsonl")
    gap_hash = storage.file_hash(gap_path)
    if gap_hash != receipt["payload_sha256"][gap_path.name]:
        raise ValueError("Baseline stock gap index checksum mismatch")
    gaps = storage.read_lines(gap_path)
    index = {(row["cusip"], row["session"]): row for row in gaps}
    if len(gaps) != len(index) or any(day != SESSION for _, day in index):
        raise ValueError("Invalid baseline stock gap index")
    if storage.digest(gaps) != meta["dec01_stock_gap_index_sha256"]:
        raise ValueError("Baseline stock gap content is not bound to its receipt")
    window, cal_hash = _calendar_window(root, meta["calendar"], SESSION)
    source = {"identity": BASELINE, "receipt_path": receipt_path.relative_to(root).as_posix(),
              "receipt_sha256": storage.file_hash(receipt_path), "gap_index_sha256": gap_hash}
    return meta, index, window, cal_hash, source


def _minute_starts(window):
    opened, closed = window
    return {opened + step * MINUTE for step in range((closed - opened) // MINUTE)}


def _project(path, asset, session, window, *, sector_etf=False):
    opened, closed = window
    expected = _minute_starts(window)
    minutes, digest = set(), hashlib.sha256()
    parquet = pq.ParquetFile(path)
    clock_col = parquet.schema.names.index("ts")
    for idx in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(idx)
        stats = group.column(clock_col).statistics
        if not stats or not stats.has_min_max or not opened <= stats.min <= stats.max < closed:
            raise ValueError("Minute archive is not physically bounded to the declared regular window")
    columns = ETF_COLUMNS if sector_etf else COLUMNS
    for batch in parquet.iter_batches(columns=list(columns)):
        for row in batch.to_pylist():
            ts = row["ts"]
            identity_matches = (row["asset"] == row["ticker"] == asset and row["cusip"] is None
                                if sector_etf else row["cusip"] == asset)
            if row["session"] != session or not identity_matches or ts not in expected or ts in minutes:
                raise ValueError("Minute archive identity, timestamp or uniqueness check failed")
            minutes.add(ts)
            digest.update(storage.encode([asset, session, ts.isoformat()]) + b"\n")
    return len(minutes), len(expected), digest.hexdigest()


def _intake(root, identity, window, cal_hash, index, *, target=SESSION, request_hash=None):
    folder = safe_child(root, "美股分钟线", SOURCE, "year=2026", "T8-formal-minute-v1", _identity(identity))
    receipt_path = safe_child(folder, "receipt.json")
    receipt = storage.read(receipt_path)
    protocol = receipt["protocol"]
    asset, session = protocol["asset"], protocol["session"]
    key = asset, session
    if (storage.digest(protocol) != identity or receipt["formal_admission"] or session != target
            or protocol["calendar_sha256"] != cal_hash or key not in index
            or tuple(datetime.fromisoformat(x) for x in protocol["regular_window_utc"]) != window
            or protocol["ticker"] != index[key]["ticker"]):
        raise ValueError("Minute intake does not match its frozen session, calendar or stock identity")
    gap = index[key]
    if request_hash is not None and (
            not gap["request_eligible"] or protocol["bound_plan"] != STOCK_PLAN
            or protocol["request_sha256"] != request_hash or protocol["request_index"] != gap["frozen_request_offset"]):
        raise ValueError("Minute intake differs from the exact frozen stock request")
    status = receipt["status"]
    record = {"intake_identity": identity, "receipt_path": receipt_path.relative_to(root).as_posix(),
              "receipt_sha256": storage.file_hash(receipt_path), "ticker": protocol["ticker"], "cusip": asset,
              "session": session, "supplier_status": status, "source": SOURCE, "complete_archive": False}
    if status != "received":
        if receipt["hashes"]:
            raise ValueError("Unexpected dataset associated with unsuccessful minute intake")
        return record
    path = safe_child(folder, asset + ".parquet")
    dataset_hash = storage.file_hash(path)
    if receipt["hashes"] != {path.name: dataset_hash}:
        raise ValueError("Stored minute archive checksum mismatch")
    observed, expected, projection = _project(path, asset, session, window)
    if (observed != receipt["clock_start_grid_candidates"] or observed != receipt["raw_bars"]
            or expected != receipt["expected_minutes"] or expected != index[key]["expected_slots"]):
        raise ValueError("Minute timestamp projection differs from intake or baseline counts")
    record.update(dataset_path=path.relative_to(root).as_posix(), dataset_sha256=dataset_hash,
                  timestamp_identity_projection_sha256=projection, observed_start_grid_slots=observed,
                  expected_slots=expected, baseline_slots=index[key]["stored_1m_slots"],
                  baseline_source=index[key]["default_archive"], complete_archive=observed == expected)
    return record


def _selected(attempts, *, identity_field="cusip"):
    selected = {}
    for _, entry in sorted(attempts.items()):
        if entry["complete_archive"]:
            key = entry[identity_field], entry["session"]
            selected.setdefault(key, entry)
    return selected


def _etf_intake(root, identity, index, windows, calendar_hash, requests, request_hash):
    from tools import t8_formal_tiingo_minutes as supplier

    folder = safe_child(supplier._vendor(root, True), "T8-formal-minute-v1", _identity(identity))
    receipt_path = safe_child(folder, "receipt.json")
    receipt = storage.read(receipt_path)
    spec = receipt["protocol"]
    ticker, session = spec["ticker"], spec["session"]
    key = ticker, session
    offset = spec["request_index"]
    if (storage.digest(spec) != identity or spec["schema"] != supplier.SCHEMA
            or spec["scope"] != "date_bounded_supplier_archive" or receipt["formal_admission"] is not False
            or spec["asset"] != ticker or key not in index or spec["interval"] != "1min"
            or spec["bound_plan"] != ETF_PLAN or spec["request_sha256"] != request_hash
            or spec["calendar_sha256"] != calendar_hash or type(offset) is not int
            or not 0 <= offset < len(requests)):
        raise ValueError("Minute intake does not match the frozen ETF request and calendar")
    request = requests[offset]
    window = windows[session]
    params = spec["params"]
    if (request["asset"] != ticker or request["ticker"] != ticker or request["cusip"] is not None
            or session not in request["sessions"]
            or tuple(datetime.fromisoformat(x) for x in spec["regular_window_utc"]) != window
            or any(params[k] != v for k, v in {
                "startDate": session, "endDate": session, "resampleFreq": "1min",
                "afterHours": "false", "forceFill": "false",
            }.items())):
        raise ValueError("ETF minute intake differs from the exact requested identity or session")
    before = index[key]
    status = receipt["status"]
    record = {"intake_identity": identity, "receipt_path": receipt_path.relative_to(root).as_posix(),
              "receipt_sha256": storage.file_hash(receipt_path), "ticker": ticker, "session": session,
              "source": SOURCE, "supplier_status": status, "complete_archive": False,
              "baseline_slots": before["best_single_archive_minutes"], "expected_slots": before["expected_minutes"]}
    if status != "received":
        if receipt["hashes"]:
            raise ValueError("Unexpected dataset associated with unsuccessful ETF minute intake")
        return record
    path = safe_child(folder, ticker + ".parquet")
    dataset_hash = storage.file_hash(path)
    if receipt["hashes"] != {path.name: dataset_hash}:
        raise ValueError("Stored ETF minute archive checksum mismatch")
    observed, expected, projection = _project(path, ticker, session, window, sector_etf=True)
    if (observed != receipt["clock_start_grid_candidates"] or observed != receipt["raw_bars"]
            or expected != receipt["expected_minutes"] or expected != before["expected_minutes"]):
        raise ValueError("ETF timestamp grid disagrees with its receipt or baseline")
    record.update(dataset_path=path.relative_to(root).as_posix(), dataset_sha256=dataset_hash,
                  timestamp_identity_projection_sha256=projection, observed_start_grid_slots=observed,
                  complete_archive=observed == expected)
    return record


def _etf_baselines(root, directory):
    annual_path, annual_receipt = _open_receipt(directory, BASELINE)
    checks_path, checks_receipt = _open_receipt(directory, ETF_SESSION_BASELINE)
    annual, checks = annual_receipt["metadata"], checks_receipt["metadata"]
    annual_ref = {"path": annual_path.relative_to(root).as_posix(), "sha256": storage.file_hash(annual_path)}
    check_ref = {"path": checks_path.relative_to(root).as_posix(), "sha256": storage.file_hash(checks_path)}
    calendar = annual["calendar"]
    if (annual["stock_plan"] != STOCK_PLAN or annual["admission"] is not False
            or annual["date_window_inclusive"][-1] != SESSION or checks["baseline"] != annual_ref
            or checks["schema"] != "t8-benchmark-minute-session-evidence-v1" or checks["calendar"] != calendar
            or not checks["coverage_only"] or checks["formal_admission"] is not False):
        raise ValueError("ETF per-session baseline is not bound to the annual coverage and calendar")
    return annual, checks, annual_ref, check_ref


def _etf_plan(root, annual):
    calendar = annual["calendar"]
    plan = safe_child(root, "T8", "formal-supply", ETF_PLAN)
    plan_path = safe_child(plan, "receipt.json")
    frozen = storage.read(plan_path)
    specification = frozen["specification"]
    tickers = set(specification["benchmark_symbols"])
    cal_hash = calendar["sha256"]
    if (frozen["identity"] != ETF_PLAN or storage.digest(specification) != ETF_PLAN
            or specification["calendars"][calendar["path"]] != cal_hash
            or specification["stock_plan_identity"] != STOCK_PLAN
            or set(annual["etf_dec01"]) != tickers):
        raise ValueError("ETF benchmark plan does not match the baseline identities or calendar")
    return plan_path, frozen["coverage"]["2026"]["request_sha256"], tickers



def _etf_seed_metadata(root, annual, checks, annual_ref, check_ref, tickers, session):
    _check_earlier_session(session)
    if session in {row["session"] for row in checks["checks"]}:
        raise ValueError("The pinned ETF baseline already covers this session")
    if session[:7] not in annual["etf_monthly"]:
        raise ValueError("ETF session is outside the published monthly baseline")
    window, _ = _calendar_window(root, annual["calendar"], session)
    opened, closed = window
    expected = _minute_starts(window)
    quarter = f"2026Q{(date.fromisoformat(session).month - 1) // 3 + 1}"
    archives = {entry["path"]: entry for entry in checks["archive_source_evidence"]}
    if (len(archives) != len(checks["archive_source_evidence"])
            or set(archives) != set(annual["benchmark_timestamp_projections"])):
        raise ValueError("ETF source hashes do not cover the original annual archive set")
    checks_by_ticker = {ticker: {"ticker": ticker, "session": session, "expected_minutes": len(expected),
                                "best_single_archive_minutes": 0, "qualifying_archives": []}
                        for ticker in sorted(tickers)}
    evidence = []
    # The pinned Yahoo and Syncster ETF files use the ticker in both identity fields.
    columns = (*COLUMNS, "ticker")
    for name, archive in sorted(archives.items()):
        if name.split("/")[-2] != quarter:
            continue
        ticker = archive["ticker"]
        path = safe_child(root, name)
        if storage.file_hash(path) != archive["sha256"] or path.stem != ticker or ticker not in tickers:
            raise ValueError("ETF annual source file checksum or ticker mismatch")
        selector = ((ds.field("session") == session) & (ds.field("ts") >= opened) & (ds.field("ts") < closed))
        stamps = set()
        dataset = ds.dataset(path, format="parquet")
        for batch in dataset.to_batches(columns=list(columns), filter=selector):
            for row in batch.to_pylist():
                ts = row["ts"]
                if (row["session"] != session or row["cusip"] != ticker or row["ticker"] != ticker
                        or ts not in expected or ts in stamps):
                    raise ValueError("ETF source does not match the unique calendar slots or fixed ticker")
                stamps.add(ts)
        count = len(stamps)
        evidence.append({"path": name, "sha256": archive["sha256"], "source": archive["source"],
                         "ticker": ticker, "observed_start_grid_slots": count,
                         "timestamp_identity_projection_sha256": storage.digest(
                             [ticker, session, [ts.isoformat() for ts in sorted(stamps)]])})
        check = checks_by_ticker[ticker]
        check["best_single_archive_minutes"] = max(check["best_single_archive_minutes"], count)
        if count == len(expected):
            check["qualifying_archives"].append(name)
    rows = list(checks_by_ticker.values())
    for row in rows:
        row["single_archive_full_grid"] = row["best_single_archive_minutes"] == len(expected)
    return {"schema": ETF_SEED_SCHEMA, "coverage_only": True, "formal_admission": False,
            "timestamp_label_certified": False, "first_publication_certified": False, "vendors_spliced": False,
            "session": session, "baseline": annual_ref, "pinned_session_baseline": check_ref, "etf_plan": ETF_PLAN,
            "calendar": annual["calendar"], "regular_window_utc": [ts.isoformat() for ts in window],
            "projected_columns": list(columns), "archive_source_evidence": evidence, "checks": rows}


def prepare_etf_seed(project, session, *, dry_run=False):
    root = project.data
    directory = safe_child(root, "T8", "formal-supply", STOCK_PLAN, "minute-coverage")
    annual, checks, annual_ref, check_ref = _etf_baselines(root, directory)
    _, _, tickers = _etf_plan(root, annual)
    meta = _etf_seed_metadata(root, annual, checks, annual_ref, check_ref, tickers, session)
    identity = storage.digest(meta)
    out = safe_child(directory, identity)
    if not dry_run:
        storage.publish(out, lambda stage: storage.write(stage / "receipt.json", {"identity": identity, "metadata": meta}))
        _open_receipt(directory, identity)
    return {"identity": identity, "dry_run": dry_run, "receipt": str(out / "receipt.json"), "session": session,
            "checks": meta["checks"], "formal_admission": False}


def _etf_rollup(project, intakes, *, dry_run, seeds=()):
    from tools.t8_formal_price_intake import declared_requests

    root = project.data
    directory = safe_child(root, "T8", "formal-supply", STOCK_PLAN, "minute-coverage")
    annual, checks, annual_ref, check_ref = _etf_baselines(root, directory)
    calendar = annual["calendar"]
    cal_hash = calendar["sha256"]
    plan_path, request_hash, tickers = _etf_plan(root, annual)
    requests = declared_requests(safe_child(plan_path.parent, "2026", "requests.jsonl"), request_hash, "2026")
    rows = list(checks["checks"])
    seed_refs = []
    for identity in sorted(set(seeds)):
        path, receipt = _open_receipt(directory, identity)
        seed = receipt["metadata"]
        if (seed.get("schema") != ETF_SEED_SCHEMA
                or seed != _etf_seed_metadata(root, annual, checks, annual_ref, check_ref, tickers, seed["session"])):
            raise ValueError("ETF seed does not reproduce the bound source, date and ticker coverage")
        rows.extend(seed["checks"])
        seed_refs.append({"path": path.relative_to(root).as_posix(), "sha256": storage.file_hash(path)})
    index = {(row["ticker"], row["session"]): row for row in rows}
    sessions = sorted({day for _, day in index})
    if not sessions or len(index) != len(rows) or set(index) != {
            (ticker, day) for ticker in tickers for day in sessions}:
        raise ValueError("ETF session baseline does not contain a unique row per fixed fund and date")
    windows = {}
    for session in sessions:
        _check_earlier_session(session)
        windows[session], _ = _calendar_window(root, calendar, session)
    for (_, session), row in index.items():
        opened, closed = windows[session]
        expected, before = row["expected_minutes"], row["best_single_archive_minutes"]
        if (expected != (closed - opened) // MINUTE or not 0 <= before <= expected
                or row["single_archive_full_grid"] != (before == expected)):
            raise ValueError("ETF session baseline counts do not agree with the frozen calendar")
    attempts = {identity: _etf_intake(root, identity, index, windows, cal_hash, requests, request_hash)
                for identity in sorted(set(intakes))}
    selected = _selected(attempts, identity_field="ticker")
    monthly_before = annual["etf_monthly"]
    monthly = {month: dict(counts) for month, counts in monthly_before.items()}
    changes = {}
    for key, entry in selected.items():
        before, expected = entry["baseline_slots"], entry["expected_slots"]
        if before == expected:
            continue
        month = key[1][:7]
        counts = monthly[month]
        status = "partial_1m" if before else "missing_1m"
        counts[status] -= 1
        counts["complete_1m"] = counts.get("complete_1m", 0) + 1
        counts["observed_1m_slots"] += expected - before
        if counts[status] < 0 or counts["observed_1m_slots"] > counts["expected_1m_slots"]:
            raise ValueError("ETF replacement exceeds the original month bounds")
        changes.setdefault(month, Counter()).update(recovered_slots=expected - before, complete_replacements=1)

    meta = {"schema": ETF_ROLLUP_SCHEMA, "coverage_only": True, "formal_admission": False,
            "timestamp_label_certified": False, "first_publication_certified": False,
            "price_basis_certified": False, "full_market_venue_coverage_certified": False,
            "vendors_spliced": False, "projected_columns": list(ETF_COLUMNS),
            "annual_baseline": annual_ref, "session_baseline": check_ref, "calendar": calendar,
            "frozen_request": {"plan": ETF_PLAN, "plan_receipt_sha256": storage.file_hash(plan_path),
                               "request_sha256": request_hash},
            "archive_attempts": list(attempts.values()),
            "monthly_changes": {month: {"before": monthly_before[month], "after": monthly[month], **delta}
                                for month, delta in changes.items()},
            "etf_monthly_after": monthly, "etf_dec01": annual["etf_dec01"],
            "rule": "Replace each ETF session only with one independently complete timestamp grid."}
    if seed_refs:
        meta["supplemental_session_baselines"] = seed_refs
    identity = storage.digest(meta)
    out = safe_child(directory, identity)
    if not dry_run:
        storage.publish(out, lambda stage: storage.write(stage / "receipt.json", {"identity": identity, "metadata": meta}))
        _open_receipt(directory, identity)
    return {"identity": identity, "dry_run": dry_run, "receipt": str(out / "receipt.json"),
            "monthly_changes": meta["monthly_changes"], "etf_dec01": meta["etf_dec01"],
            "supplier_statuses": Counter(row["supplier_status"] for row in attempts.values()),
            "formal_admission": False}


def _with_missing(counts):
    return {**counts, "missing_1m_slots": counts["role_window_slots"] - counts["observed_1m_slots"]}


def _check_earlier_session(session):
    if not "2026-01-01" <= session < SESSION or date.fromisoformat(session).isoformat() != session:
        raise ValueError("An earlier registered 2026 session is required")


def _session_seed(root, directory, identity, session):
    path, receipt = _open_receipt(directory, identity)
    meta = receipt["metadata"]
    if (meta["schema"] != SEED_SCHEMA or meta["stock_plan"] != STOCK_PLAN
            or meta["session"] != session or meta["date_window_inclusive"] != [session, session]
            or meta["baseline"]["identity"] != BASELINE or not meta["planning_only"] or meta["formal_admission"]):
        raise ValueError("Minute seed does not match the designated stock session")
    for binding in (meta["baseline"], *(
            meta["frozen_request"][key] for key in ("plan_receipt", "requests", "unresolved"))):
        if storage.file_hash(safe_child(root, binding["path"])) != binding["sha256"]:
            raise ValueError("Minute seed source binding no longer matches")
    calendar = meta["calendar"]
    window, cal_hash = _calendar_window(root, calendar, session)
    if ([value.isoformat() for value in window] != calendar["regular_window_utc"]
            or (window[1] - window[0]) // MINUTE != calendar["expected_regular_slots"]):
        raise ValueError("Minute seed regular session differs from the frozen calendar")

    gap_path = safe_child(path.parent, "stock-session-gap-index.jsonl")
    gap_hash = storage.file_hash(gap_path)
    rows = storage.read_lines(gap_path)
    if (gap_hash != receipt["payload_sha256"][gap_path.name]
            or storage.digest(rows) != meta["gap_index_sha256"]):
        raise ValueError("Minute seed gap payload checksum mismatch")
    index = {(row["traded_cusip"], row["session"]): row for row in rows if row["request_eligible"]}
    counts = meta["stock_session"]
    expected = calendar["expected_regular_slots"]
    statuses = counts["indexed_statuses"]
    joined = sum(row["request_eligible"] for row in rows)
    gaps = Counter(row["status"] for row in rows)
    if (len(index) != joined or len({row["cusip"] for row in rows}) != len(rows) or any(
            row["session"] != session or row["expected_slots"] != expected
            or not 0 <= row["stored_1m_slots"] < expected
            or row["missing_1m_slots"] != expected - row["stored_1m_slots"]
            or row["status"] not in GAP_STATUSES
            or (row["request_eligible"] and (
                row["frozen_ticker"] != row["ticker"] or not isinstance(row["frozen_request_offset"], int)))
            for row in rows)
            or counts["gap_index_rows"] != len(rows)
            or counts["request_eligible_gap_rows"] != joined
            or counts["request_held_gap_rows"] != len(rows) - joined
            or counts["missing_1m_slots"] != sum(row["missing_1m_slots"] for row in rows)
            or counts["observed_1m_slots"] + counts["missing_1m_slots"] != counts["expected_slots"]
            or counts["expected_slots"] != expected * counts["nominal_stock_sessions"]
            or sum(statuses.values()) != counts["nominal_stock_sessions"]
            or Counter({key: value for key, value in statuses.items() if key != "complete_1m"}) != gaps):
        raise ValueError("Minute seed session totals cannot be reconciled with its gaps")
    source = {"identity": identity, "receipt_path": path.relative_to(root).as_posix(),
              "receipt_sha256": storage.file_hash(path), "gap_index_sha256": gap_hash}
    coverage = {"nominal_stock_sessions": counts["nominal_stock_sessions"],
                "role_window_slots": counts["expected_slots"], "observed_1m_slots": counts["observed_1m_slots"],
                **statuses}
    return index, window, cal_hash, source, coverage, meta["frozen_request"]["requests"]["sha256"]


def _advance_counts(before, selected, index):
    after = dict(before)
    after["complete_1m"] = after.get("complete_1m", 0) + len(selected)
    after["observed_1m_slots"] += sum(entry["observed_start_grid_slots"] - entry["baseline_slots"]
                                      for entry in selected.values())
    for key in selected:
        status = index[key]["status"]
        after[status] -= 1
        if after[status] < 0:
            raise ValueError("Minute replacements exceed the previous status count")
    if after["observed_1m_slots"] > after["role_window_slots"]:
        raise ValueError("Minute replacements exceed the frozen session slots")
    return after


def _session_rollup(root, directory, intakes, previous, session, seed, *, dry_run):
    _check_earlier_session(session)
    if not seed:
        raise ValueError("An earlier session rollup requires an explicit seed identity")
    if not previous and not dry_run:
        raise ValueError("Publishing a session rollup requires the preceding coverage receipt")

    baseline, _, _, original_calendar, original_source = _baseline(root, directory)
    index, window, cal_hash, seed_source, before, request_hash = _session_seed(root, directory, seed, session)
    if cal_hash != original_calendar:
        raise ValueError("Minute seed uses a different calendar from December 1")
    month = session[:7]
    dec01_before = _with_missing(baseline["stock_monthly"][SESSION[:7]])
    dec01_after = dec01_before
    monthly = baseline["stock_monthly"]
    preceding = None
    attempts = {}
    if previous:
        path, receipt = _open_receipt(directory, previous)
        parent = receipt["metadata"]
        if (parent["schema"] not in (SCHEMA, SESSION_SCHEMA)
                or parent["baseline"] != original_source or parent["stock_plan"] != STOCK_PLAN
                or parent["formal_admission"] or parent["session"] < session
                or (parent["schema"] == SCHEMA and parent["session"] != SESSION)):
            raise ValueError("Previous rollup is not a compatible same or later session")
        monthly = parent["stock_monthly_after"]
        dec01_after = parent["stock_dec01_after"]
        if parent["session"] == session:
            if parent["session_seed"] != seed_source:
                raise ValueError("Previous rollup uses another seed for this session")
            monthly = {**monthly, month: parent["stock_target_month_before"]}
            preceding = parent["preceding_rollup"]
            attempts.update((row["intake_identity"], row) for row in parent["archive_attempts"])
        else:
            preceding = {"identity": previous, "path": path.relative_to(root).as_posix(),
                         "sha256": storage.file_hash(path), "session": parent["session"]}

    for identity in sorted(set(intakes) - attempts.keys()):
        attempts[identity] = _intake(root, identity, window, cal_hash, index, target=session, request_hash=request_hash)
    selected = _selected(attempts)
    after = _advance_counts(before, selected, index)
    month_before = monthly[month]
    monthly = {**monthly, month: _advance_counts(month_before, selected, index)}
    meta = {"schema": SESSION_SCHEMA, "stock_plan": STOCK_PLAN, "session": session,
            "baseline": original_source, "session_seed": seed_source, "preceding_rollup": preceding,
            "coverage_only": True, "formal_admission": False, "timestamp_label_certified": False,
            "first_publication_certified": False, "price_basis_certified": False,
            "full_market_venue_coverage_certified": False, "vendors_spliced": False,
            "projected_columns": list(COLUMNS), "archive_attempts": [attempts[key] for key in sorted(attempts)],
            "replacement_intakes": [row["intake_identity"] for row in selected.values()],
            "stock_session_before": _with_missing(before), "stock_session_after": _with_missing(after),
            "stock_target_month_before": month_before, "stock_monthly_after": monthly,
            "stock_dec01_before": dec01_before, "stock_dec01_after": dec01_after, "benchmark_monthly_ref": BASELINE,
            "remaining_gap_windows": before["nominal_stock_sessions"] - after["complete_1m"],
            "rule": "Replace each indexed gap only with one independently complete provider timestamp grid."}
    identity = storage.digest(meta)
    out = safe_child(directory, identity)
    if not dry_run:
        storage.publish(out, lambda stage: storage.write(stage / "receipt.json", {"identity": identity, "metadata": meta}))
        _open_receipt(directory, identity)
    return {"identity": identity, "dry_run": dry_run, "receipt": str(out / "receipt.json"), "session": session,
            "coverage": meta["stock_session_after"], "stock_dec01_after": dec01_after,
            "recovered_slots": after["observed_1m_slots"] - before["observed_1m_slots"],
            "complete_replacements": len(selected), "supplier_statuses": Counter(r["supplier_status"] for r in attempts.values()),
            "formal_admission": False}


def rollup(project, intakes, previous=None, *, dry_run=False, session=SESSION, seed=None):
    root = project.data
    directory = safe_child(root, "T8", "formal-supply", STOCK_PLAN, "minute-coverage")
    if seed is not None or session != SESSION:
        return _session_rollup(root, directory, intakes, previous, session, seed, dry_run=dry_run)
    baseline, index, window, cal_hash, source = _baseline(root, directory)
    attempts = {}
    if previous:
        _, receipt = _open_receipt(directory, previous)
        parent = receipt["metadata"]
        if parent["schema"] != SCHEMA or parent["baseline"] != source or parent["formal_admission"]:
            raise ValueError("Previous rollup has an incompatible baseline or evidence scope")
        attempts.update((r["intake_identity"], r) for r in parent["archive_attempts"])
    for identity in sorted(set(intakes) - attempts.keys()):
        attempts[identity] = _intake(root, identity, window, cal_hash, index)

    selected = _selected(attempts)
    gained = sum(r["observed_start_grid_slots"] - r["baseline_slots"] for r in selected.values())
    monthly = {k: dict(v) for k, v in baseline["stock_monthly"].items()}
    day_month = SESSION[:7]
    old = dict(monthly[day_month])
    updated = monthly[day_month]
    updated["complete_1m"] += len(selected)
    updated["partial_1m"] -= len(selected)
    updated["observed_1m_slots"] += gained
    if updated["partial_1m"] != len(index) - len(selected) or updated["observed_1m_slots"] > updated["role_window_slots"]:
        raise ValueError("Incremental archive counts cannot be reconciled with the baseline")

    meta = {"schema": SCHEMA, "baseline": source, "stock_plan": STOCK_PLAN, "session": SESSION,
            "coverage_only": True, "formal_admission": False, "timestamp_label_certified": False,
            "first_publication_certified": False, "price_basis_certified": False,
            "full_market_venue_coverage_certified": False, "vendors_spliced": False,
            "projected_columns": list(COLUMNS), "archive_attempts": list(dict(sorted(attempts.items())).values()),
            "replacement_intakes": [r["intake_identity"] for r in selected.values()],
            "stock_dec01_before": _with_missing(old), "stock_dec01_after": _with_missing(updated),
            "stock_monthly_after": monthly, "benchmark_monthly_ref": BASELINE,
            "remaining_gap_windows": len(index) - len(selected),
            "rule": "Replace a baseline partial window only with one independently complete provider timestamp grid. Timestamp meaning, first release, price basis and execution evidence require separate verification."}
    identity = storage.digest(meta)
    out = safe_child(directory, identity)
    if not dry_run:
        storage.publish(out, lambda stage: storage.write(stage / "receipt.json", {"identity": identity, "metadata": meta}))
        _open_receipt(directory, identity)
    return {"identity": identity, "dry_run": dry_run, "receipt": str(out / "receipt.json"),
            "coverage": meta["stock_dec01_after"], "recovered_slots": gained,
            "complete_replacements": len(selected), "supplier_statuses": Counter(r["supplier_status"] for r in attempts.values()),
            "formal_admission": False}


def prepare_seed(project, session, *, dry_run=False):
    from tools.t8_formal_price_intake import declared_requests

    _check_earlier_session(session)
    root = project.data
    plan = safe_child(root, "T8", "formal-supply", STOCK_PLAN)
    directory = safe_child(plan, "minute-coverage")
    baseline_path, baseline_receipt = _open_receipt(directory, BASELINE)
    baseline = baseline_receipt["metadata"]
    anchor_path, anchor_receipt = _open_receipt(directory, WORKING_INDEX_PIN)
    anchor = anchor_receipt["metadata"]
    source = baseline["stock_working_index"]
    anchor_source = anchor["stock_working_index"]
    work_path = safe_child(root, source["path"])
    working_hash = storage.file_hash(work_path)
    if (baseline["stock_plan"] != STOCK_PLAN or baseline["admission"] or anchor["schema"] != SEED_SCHEMA
            or anchor["baseline"]["identity"] != BASELINE or anchor["stock_plan"] != STOCK_PLAN
            or not anchor["planning_only"] or anchor["formal_admission"]
            or anchor_source["path"] != source["path"] or anchor_source["columns"] != source["columns"]
            or anchor_source["earlier_baseline_projection_reference_sha256"] != source["projection_sha256"]
            or working_hash != anchor_source["metadata_file_sha256"]):
        raise ValueError("Stock minute coverage source is not bound to the existing planning seed")

    calendar = baseline["calendar"]
    window, calendar_hash = _calendar_window(root, calendar, session)
    slots = (window[1] - window[0]) // MINUTE
    plan_path = safe_child(plan, "receipt.json")
    plan_receipt = storage.read(plan_path)
    if (plan_receipt["identity"] != STOCK_PLAN or storage.digest(plan_receipt["specification"]) != STOCK_PLAN
            or plan_receipt["specification"]["files"]["calendars"][calendar["path"]] != calendar_hash):
        raise ValueError("Minute seed needs the frozen stock request and calendar")
    frozen = plan_receipt["coverage"]["2026"]
    requests_path = safe_child(plan, "2026", "requests.jsonl")
    unresolved_path = safe_child(plan, "2026", "unresolved.jsonl")
    if storage.file_hash(unresolved_path) != frozen["unresolved_sha256"]:
        raise ValueError("Frozen unresolved stock-key checksum mismatch")
    requests = {row["cusip"]: (offset, row["ticker"]) for offset, row in enumerate(
        declared_requests(requests_path, frozen["request_sha256"], "2026")) if session in row["sessions"]}
    unresolved = {}
    for row in storage.read_lines(unresolved_path):
        if row["session"] == session:
            unresolved.setdefault(row["cusip"], []).append(row["reason"])

    dataset = ds.dataset(work_path, format="parquet")
    projected = dataset.to_table(columns=source["columns"], filter=ds.field("session") == session)
    rows = sorted(projected.to_pylist(), key=lambda row: row["holding_cusip"])
    if storage.file_hash(work_path) != working_hash:
        raise ValueError("Stock minute coverage source changed while preparing the seed")
    nominal, extra = divmod(plan_receipt["primary_active_security_sessions"], plan_receipt["primary_exchange_sessions"])
    if (extra or len(rows) != nominal or len({row["holding_cusip"] for row in rows}) != nominal
            or any(row["session"] != session or row["expected_1m"] != slots
                   or not 0 <= row["observed_1m"] <= slots
                   or row["coverage_status"] not in GAP_STATUSES | {"complete_1m"}
                   or (row["observed_1m"] == slots) != (row["coverage_status"] == "complete_1m")
                   for row in rows)):
        raise ValueError("Working coverage index does not have the expected stock-session scope")

    traded_count = Counter(row["traded_cusip"] for row in rows)
    gaps = []
    for row in rows:
        if row["observed_1m"] == slots:
            continue
        asset, ticker = row["traded_cusip"], row["traded_ticker"]
        request_offset, frozen_ticker = requests.get(asset, (None, None))
        hold = None
        if row["coverage_status"] == "inactive_identity":
            hold = "inactive_identity"
        elif not asset or request_offset is None or not ticker:
            hold = "frozen_identity_unresolved"
        elif traded_count[asset] != 1:
            hold = "multiple_holding_identities_share_traded_cusip"
        elif ticker != frozen_ticker:
            hold = "working_index_ticker_differs_from_frozen_request"
        unresolved_reasons = sorted(unresolved.get(asset or row["holding_cusip"], ()))
        gaps.append({
            "cusip": row["holding_cusip"], "traded_cusip": asset, "ticker": ticker, "session": session,
            "expected_slots": slots, "stored_1m_slots": row["observed_1m"],
            "missing_1m_slots": slots - row["observed_1m"], "default_archive": row["source_1m"],
            "status": row["coverage_status"], "quarter": row["quarter"], "stored_2m_slots": row["observed_2m"],
            "request_eligible": hold is None, "request_hold_reason": hold,
            "frozen_request_offset": request_offset if hold is None else None, "frozen_ticker": frozen_ticker,
            "request_unresolved_reasons": unresolved_reasons,
        })

    def reference(path, checksum=None):
        return {"path": path.relative_to(root).as_posix(), "sha256": checksum or storage.file_hash(path)}

    observed = sum(row["observed_1m"] for row in rows)
    eligible = sum(row["request_eligible"] for row in gaps)
    summary = {"nominal_stock_sessions": nominal, "expected_slots": nominal * slots,
               "observed_1m_slots": observed, "missing_1m_slots": nominal * slots - observed,
               "indexed_statuses": dict(Counter(row["coverage_status"] for row in rows)),
               "gap_index_rows": len(gaps), "request_eligible_gap_rows": eligible,
               "request_held_gap_rows": len(gaps) - eligible}
    logical_hash = storage.digest(gaps)
    metadata = {
        "schema": SEED_SCHEMA, "stock_plan": STOCK_PLAN, "session": session, "date_window_inclusive": [session, session],
        "registered_cutoff_inclusive": SESSION, "planning_only": True, "coverage_only": True,
        "formal_admission": False, "provider_calls": 0, "raw_market_columns_read": [],
        "baseline": {"identity": BASELINE, **reference(baseline_path)},
        "stock_working_index": {"path": source["path"], "metadata_file_sha256": working_hash, "columns": source["columns"],
                                "filter": {"session": session}, "projection_sha256": storage.digest(rows),
                                "earlier_baseline_projection_reference_sha256": source["projection_sha256"],
                                "working_index_pin_identity": WORKING_INDEX_PIN},
        "frozen_request": {"plan_receipt": reference(plan_path), "requests": reference(requests_path, frozen["request_sha256"]),
                           "unresolved": reference(unresolved_path, frozen["unresolved_sha256"]),
                           "request_identity_rule": "A unique trading CUSIP/date request must match the working-index ticker exactly."},
        "calendar": {**calendar, "regular_window_utc": [value.isoformat() for value in window],
                     "expected_regular_slots": slots, "interval_minutes": 1},
        "stock_session": summary,
        "raw_timestamp_grid_check": {"status": "not_qualified", "projected_raw_rows": 0, "single_provider_rule": True,
                                     "evidence": "Existing working-index aggregates only. No raw stock timestamp rows were read."},
        "gap_index_sha256": logical_hash,
    }

    if session == anchor["session"]:
        if logical_hash != anchor["gap_index_sha256"] or summary != anchor["stock_session"]:
            raise ValueError("Prepared gaps differ from the existing seed for this session")
        identity = WORKING_INDEX_PIN
        _session_seed(root, directory, identity, session)
        receipt_path = anchor_path
    else:
        identity = storage.digest(metadata)
        destination = safe_child(directory, identity)
        receipt_path = destination / "receipt.json"
        if not dry_run:
            def build(stage):
                gap_path = stage / "stock-session-gap-index.jsonl"
                storage.write_lines(gap_path, gaps)
                storage.write(stage / "receipt.json", {"identity": identity, "metadata": metadata,
                              "payload_sha256": {gap_path.name: storage.file_hash(gap_path)}})

            storage.publish(destination, build)
            _session_seed(root, directory, identity, session)
    return {"identity": identity, "session": session, "receipt": str(receipt_path), "dry_run": dry_run,
            "expected_regular_slots": slots, "stock_session": summary,
            "planning_only": True, "formal_admission": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake", action="append", default=[], help="exact approved Tiingo minute intake SHA-256")
    parser.add_argument("--previous", help="previous rollup identity; its approved inputs need not be reread")
    parser.add_argument("--session", default=SESSION, help="stock trading session; defaults to December 1")
    parser.add_argument("--seed", help="date-specific stock-session gap index identity")
    parser.add_argument("--prepare-seed", action="store_true", help="prepare an earlier session's planning-only stock gaps")
    parser.add_argument("--dry-run", action="store_true", help="check only; write no receipt")
    parser.add_argument("--etf", action="store_true", help="roll up verified ETF archive receipts separately")
    parser.add_argument("--etf-seed", action="append", default=[], help="supplemental ETF session seed identity")
    args = parser.parse_args()
    if args.etf:
        if args.prepare_seed:
            if args.previous or args.seed or args.etf_seed or args.intake or args.session == SESSION:
                parser.error("--etf --prepare-seed requires an earlier --session and excludes rollup inputs")
            result = prepare_etf_seed(pipeline.LAYOUT, args.session, dry_run=args.dry_run)
        else:
            if args.previous or args.seed or args.session != SESSION or not (args.intake or args.dry_run):
                parser.error("--etf takes ETF --intake identities or --dry-run, without stock rollup options")
            result = _etf_rollup(pipeline.LAYOUT, args.intake, dry_run=args.dry_run, seeds=args.etf_seed)
        print(storage.encode(result).decode())
        return
    if args.etf_seed:
        parser.error("--etf-seed requires --etf")
    if args.prepare_seed:
        if args.intake or args.previous or args.seed or args.session == SESSION:
            parser.error("--prepare-seed requires an earlier --session and excludes rollup inputs")
        print(storage.encode(prepare_seed(pipeline.LAYOUT, args.session, dry_run=args.dry_run)).decode())
        return
    if not (args.intake or args.previous or (args.seed and args.dry_run)):
        parser.error("pass an --intake, --previous, or a --seed with --dry-run")
    print(storage.encode(rollup(pipeline.LAYOUT, args.intake, args.previous, dry_run=args.dry_run,
                                session=args.session, seed=args.seed)).decode())


if __name__ == "__main__":
    main()
