"""One registered T7 development raw-price witness, using the shared T5 supplier."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from . import pipeline, storage, t5_v4_expand as expand, t5_v4_price_source as source
from .layout import safe_child


class IdentityError(ValueError):
    """Only expose the native selection policy's fixed rejection reasons."""


def _plan(asset):
    if (not re.fullmatch("[A-Z0-9]{9}", asset) or source.END != pipeline.CUTOFF
            or not source.FIRST <= source.LAST < source.END or expand.BASE != source.BASE):
        raise ValueError("Invalid T7 source request")
    return dict(target="T7", stage="t7-theory-daily-witness-v1", asset=asset, parent=expand.BASE,
                price_source=expand.NEW, scope="development", cutoff=source.END, formal_test=False,
                fit=False, execution_admission=False, original_publication_verified=False,
                purpose="Historical USD as-traded price evidence for scheduled theoretical accounts only",
                supplier="Tiingo historical EOD", params=source.PARAMS, maximum_requests=1,
                quota=source.quota.SHARED_POLICY, implementation={
                    Path(f).name: storage.file_hash(f) for f in
                    (__file__, source.__file__, source.inputs.__file__, source.vendor.__file__,
                     source.eod.__file__, source.quota.__file__)})


def _paths(project, key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid T7 supplemental source identity")
    return (project.path("training", "development", "t7", "protocols", key),
            safe_child(project.data, "T7", "price-source", key))


def _symbol(project, asset):
    """Inspect identity columns only, after checking every native partition's physical bounds."""
    parent = source._protocol(project, expand.BASE)
    daily = source.inputs.protocol(project.data, "historical-daily", parent["daily"])
    if (daily["policy"]["cutoff_exclusive"] != source.END
            or parent["calendar"]["exclusive_cutoff"] != source.END):
        raise ValueError("Unmatched T7 daily cutoff")
    cols = ["cusip", "traded_cusip", "traded_ticker", "full_session_within_disclosure_window"]
    aliases, owners = defaultdict(set), defaultdict(set)
    for part in daily["parts"]:
        if part["kind"] != "native":
            continue
        path = safe_child(project.data, *Path(part["path"]).parts)
        if (not part["first"] <= part["last"] < source.END
                or source._bounds(path, "date") != (part["first"], part["last"])
                or storage.file_hash(path) != part["sha256"]):
            raise ValueError("Unbounded or altered native identity input")
        for batch in pq.ParquetFile(path).iter_batches(columns=cols, batch_size=8192, use_threads=False):
            for a, traded, symbol, visible in zip(*(col.to_pylist() for col in batch.columns)):
                if a == traded and visible is True:
                    aliases[a].add(symbol or "")
                    owners[symbol or ""].add(a)
    selection = source.ranked({asset: 1}, aliases, owners, {})
    if not selection["selected"]:
        raise IdentityError(selection["excluded"][asset])
    return selection["selected"][0]["symbol"]


def _verified_table(path, first, last, count, sha):
    if (not source.FIRST <= first <= last <= source.LAST or source._bounds(path, "session") != (first, last)
            or storage.file_hash(path) != sha):
        raise ValueError("T7 price file outside the registered range or changed")
    table = pq.ParquetFile(path)
    if table.metadata.num_rows != count or not count:
        raise ValueError("Wrong T7 stock row count")
    return table


def _existing(project, asset, symbol):
    """A complete T3/T5 delivery is already consumed by the primary projection."""
    prior = source._protocol(project, expand.NEW)
    if (prior["stage"] != "T5-V4-independent-price-witness" or prior["parent"] != expand.BASE
            or prior["params"] != source.PARAMS):
        raise ValueError("Unexpected T5 archive")
    archive = safe_child(project.data, "T3", "stock-daily", "tiingo-eod-as-traded")
    for f in archive.glob("*-2020-10-07-to-2025-12-31-v1/*.source.json"):
        info = storage.read(safe_child(archive, f.parent.name, f.name))
        if info["cusip"] != asset:
            continue
        if (info["symbol"] != symbol or info["scope"] != "development_only_source_archive"
                or info["kind"] != "t3-historical-stock-raw-eod-source" or info["formal_test_admission"]
                or info["training_admission"] or not info["complete_exchange_calendar"]
                or info["first_session"] != "2020-10-07" or info["last_session"] != source.LAST):
            raise ValueError("Inconsistent T3 historical archive")
        path = safe_child(project.data, *Path(info["path"]).parts)
        _verified_table(path, info["first_session"], info["last_session"], info["rows"], info["sha256"])
        return "T3"
    if asset in prior["excluded_t3_archives"]:
        raise ValueError("Previously bound T3 archive unavailable")
    root = source._folder(project, expand.NEW)
    manifest = storage.read(safe_child(root, "manifest.json"))
    if (manifest["protocol"] != expand.NEW or manifest["formal_test"] is not False
            or manifest["execution_admission"] is not False):
        raise ValueError("Misbound T5 archive")
    receipt = safe_child(root, "assets", asset, "receipt.json")
    for row in manifest["assets"]:
        if row["cusip"] == asset and row["status"] == "ok":
            if row["symbol"] != symbol or row["protocol"] != expand.NEW or storage.read(receipt) != row:
                raise ValueError("Inconsistent T5 price witness")
            _verified_table(safe_child(receipt.parent, "daily.parquet"), row["first"], row["last"],
                            row["rows"], row["sha256"])
            return "T5"
    if receipt.exists():
        raise ValueError("Unpublished T5 price evidence")
    return None


def _release(project, key):
    registration, folder = _paths(project, key)
    plan = storage.read(safe_child(registration, "protocol.json"))
    if storage.digest(plan) != key or plan != _plan(plan["asset"]):
        raise ValueError("Unexpected T7 witness registration")
    dst = safe_child(folder, "assets", plan["asset"])
    receipt = storage.read(safe_child(dst, "receipt.json"))
    binding = storage.read(safe_child(registration, "release.json"))
    if (binding != dict(protocol=key, receipt=storage.digest(receipt)) or receipt["status"] != "ok"
            or receipt["protocol"] != key or receipt["cusip"] != plan["asset"]
            or not source.SYMBOL.fullmatch(receipt["symbol"])):
        raise ValueError("T7 price witness does not match its frozen receipt")
    table = _verified_table(safe_child(dst, "daily.parquet"), receipt["first"], receipt["last"],
                            receipt["rows"], receipt["sha256"])
    return binding, receipt, table


def describe(project, key):
    binding, row, _ = _release(project, key)
    return dict(binding, scope="development", cutoff=source.END, evidence=row["sha256"],
                first=row["first"], last=row["last"], rows=row["rows"], execution_admission=False)


def records(project, key):
    _, r, table = _release(project, key)
    previous = ""
    for batch in table.iter_batches(columns=source.eod.FIELDS, batch_size=1024, use_threads=False):
        for row in batch.to_pylist():
            if not (previous < row["session"] and r["first"] <= row["session"] <= r["last"]):
                raise ValueError("Unexpected T7 historical price clock")
            previous = row["session"]
            yield dict(row, cusip=r["cusip"], symbol=r["symbol"], evidence=r["sha256"])


def run(project, asset):
    plan = _plan(asset)
    key = storage.digest(plan)
    registration, folder = _paths(project, key)
    storage.publish(registration, lambda temp: storage.write(temp / "protocol.json", plan))
    if storage.read(safe_child(registration, "protocol.json")) != plan:
        raise ValueError("T7 supplement registration changed")

    def stop(status):
        result = dict(status=status, protocol=key, key=None)
        name = datetime.now(timezone.utc).strftime("attempt-%Y%m%d%H%M%S%f.json")
        storage.atomic_write(safe_child(registration, name), result)
        return result

    try:
        frozen = safe_child(registration, "release.json")
        if not frozen.exists():
            symbol = _symbol(project, asset)
            archive = _existing(project, asset, symbol)
            if archive:
                result = dict(status="already_covered", source=archive, protocol=key, key=None)
                storage.atomic_write(safe_child(registration, "reuse.json"), result)
                return result
            if not safe_child(folder, "assets", asset).exists():
                used, limited = source.quota.shared_snapshot(project.data, datetime.now(timezone.utc))
                if limited or used >= source.quota.MAX_REQUESTS:
                    return stop("rate_cooldown" if limited else "hourly_budget_used")
            safe_child(folder, "assets", asset, "receipt.json")
            row = source._supply(project, folder, key, dict(cusip=asset, symbol=symbol))
            if row["status"] != "ok":
                return stop(row["status"])
            storage.atomic_write(frozen, dict(protocol=key, receipt=storage.digest(row)))
        release = describe(project, key)
        return dict(status="ok", key=key, rows=release["rows"])
    except IdentityError as exc:
        return stop(str(exc))
    except Exception as exc:
        return stop(type(exc).__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True)
    result = run(pipeline.LAYOUT, parser.parse_args().asset)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] in ("ok", "already_covered") else 1)
