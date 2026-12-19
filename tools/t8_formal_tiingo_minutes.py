
"""Fetch registered Tiingo consolidated minutes under the shared supply quota."""
import argparse
import csv
from datetime import date, datetime, timezone
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tickmark import pipeline, storage
from tickmark.layout import safe_child
from tools import t8_formal_replenish as daily
from tools import t8_tiingo_quota as quota
from tools.t8_formal_price_intake import NoRedirect

FIELDS = ("open", "high", "low", "close", "volume")
SCHEMA = quota.MINUTE_SCHEMA
RATE = quota.THROTTLED
SUPPORTED_END = date(2026, 12, 1)


_vendor = quota.minute_vendor
_minute_quota = quota.minute_snapshot


def _known_window(project, scope, asset, ticker, day):
    groups, hashes = daily._catalog(scope)
    [address] = [address for address, group in groups.items()
                 if address[0] == "2026" and (asset, ticker, day) in daily._window_keys(group)]
    period, plan, offset = address
    calendar = safe_child(project.data, "交易日历", "2026", "nyse-v1", "2026-01-02_2026-12-31.csv")
    with calendar.open(encoding="utf-8-sig", newline="") as source:
        [session] = [row for row in csv.DictReader(source) if row["session"] == day]
    start, end = [datetime.fromisoformat(session[k]).astimezone(timezone.utc) for k in ("open_at", "close_at")]
    spec = dict(schema=SCHEMA, scope="date_bounded_supplier_archive", session=day, asset=asset, ticker=ticker,
                interval="1min", regular_window_utc=[start.isoformat(), end.isoformat()],
                params=dict(startDate=day, endDate=day, resampleFreq="1min", afterHours="false", forceFill="false",
                            columns=",".join(("date", *FIELDS)), format="json"),
                endpoint="https://api.tiingo.com/tiingo/equity/intraday/" + quote(ticker, safe="") + "/prices",
                document="https://www.tiingo.com/documentation/equity-realtime-stock-data", bound_plan=plan,
                request_index=offset, request_sha256=hashes[plan, period], calendar_sha256=storage.file_hash(calendar))
    return spec, start, end, groups, hashes


def _fetch(spec, start, end, token, sector_etf):
    rec = Request(spec["endpoint"] + "?" + urlencode(spec["params"]),
                  headers={"Authorization": "Token " + token, "Accept": "application/json"})
    try:
        with build_opener(NoRedirect).open(rec, timeout=18) as response:
            body = json.loads(response.read(2 * 1024 * 1024))
        if not isinstance(body, list):
            info = " ".join(str(body.get(k, "")) for k in ("detail", "message", "error")).lower() if isinstance(body, dict) else ""
            limited = any(term in info for term in ("rate limit", "too many", "request limit", "throttl"))
            return [], "provider_rate_limit" if limited else "unsupported_payload"
        raw, stamps = [], set()
        for row in body:
            ts = datetime.fromisoformat(str(row["date"]).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                raise ValueError("Provider UTC clock not declared")
            ts = ts.astimezone(timezone.utc)
            if not start <= ts <= end or ts.second or ts.microsecond or ts in stamps:
                raise ValueError("Provider observation is outside the declared minute grid")
            stamps.add(ts)
            v = {k: row[k] for k in FIELDS}
            if any(value is None for value in v.values()):
                continue
            if (not all(type(value) in (int, float) and math.isfinite(value) for value in v.values())
                    or min(v[k] for k in FIELDS[:-1]) <= 0 or v["volume"] < 0
                    or v["low"] > min(v["open"], v["close"]) or v["high"] < max(v["open"], v["close"])):
                raise ValueError("Invalid provider minute row")
            raw.append(dict(ts=ts, session=spec["session"], asset=spec["asset"], ticker=spec["ticker"],
                            cusip=None if sector_etf else spec["asset"], interval="1m",
                            source="Tiingo 24x5 consolidated intraday", price_basis="uncertified", **v))
        return sorted(raw, key=lambda row: row["ts"]), "received" if raw else "empty"
    except HTTPError as exc:
        return [], f"http_{exc.code}"
    except (URLError, OSError, TimeoutError, ValueError, TypeError, KeyError) as exc:
        return [], type(exc).__name__


def _summary(receipt_path, destination, spec, used):
    saved = storage.read(receipt_path)
    if saved["protocol"] != spec or any(storage.file_hash(safe_child(destination, k)) != v
                                       for k, v in saved["hashes"].items()):
        raise ValueError("Minute supply receipt or payload has changed")
    return dict(receipt=str(receipt_path), status=saved["status"], raw_bars=saved["raw_bars"],
                provider_requests=used, formal_admission=False,
                clock_start=saved["clock_start_grid_candidates"], clock_end=saved["clock_end_grid_candidates"])


def _supply(project, asset, ticker, session, budget):
    if not 1 <= budget <= quota.MAX_REQUESTS:
        raise ValueError("The shared hourly request budget must be between 1 and 35")
    root = project.data
    scope = safe_child(root, "T8", "formal-supply")
    spec, start, end, _, _ = _known_window(project, scope, asset, ticker, session)
    identity = storage.digest(spec)
    sector_etf = asset == ticker
    vendor = _vendor(root, sector_etf)
    out = safe_child(vendor, "T8-formal-minute-v1", identity)
    path = safe_child(out, "receipt.json")
    if path.is_file():
        return _summary(path, out, spec, 0)

    with quota.session_lock(root) as locked:
        if not locked:
            return dict(status="existing_worker_active", provider_requests=0)
        now = datetime.now(timezone.utc)
        recent, throttled = quota.snapshot(root, now)
        if throttled:
            return dict(status="rate_cooldown", provider_requests=0)
        if recent >= budget:
            return dict(status="hourly_budget_used", provider_requests=0)
        if path.is_file():
            return _summary(path, out, spec, 0)
        for candidate in vendor.rglob(asset + ".parquet"):
            p = safe_child(vendor, candidate.relative_to(vendor))
            dataset = ds.dataset(p, format="parquet")
            if {"ts", "session"} <= set(dataset.schema.names):
                if dataset.count_rows(filter=(ds.field("ts") >= start) & (ds.field("ts") <= end)
                                      & (ds.field("session") == session)):
                    return dict(status="existing_provider_window_requires_review", provider_requests=0)
        token = os.environ.get("TIINGO_API_TOKEN")
        if not token:
            return dict(status="credential_unavailable", provider_requests=0)
        reg = safe_child(scope, "minute-intake-registrations", identity)
        storage.publish(reg, lambda staging: storage.write(staging / "request.json", spec))
        if storage.read(reg / "request.json") != spec:
            raise ValueError("Minute source query no longer matches its registration")
        raw, status = _fetch(spec, start, end, token, sector_etf)

        def build(tmp):
            hashes = {}
            if raw:
                bars = safe_child(tmp, asset + ".parquet")
                pq.write_table(pa.Table.from_pylist(raw), bars, compression="zstd")
                hashes[bars.name] = storage.file_hash(bars)
            storage.write(safe_child(tmp, "receipt.json"), dict(protocol=spec, status=status,
                retrieved_at_utc=now.isoformat(), completed_at_utc=datetime.now(timezone.utc).isoformat(),
                attempted_provider_requests=1, raw_bars=len(raw),
                clock_start_grid_candidates=sum(start <= row["ts"] < end for row in raw),
                clock_end_grid_candidates=sum(start < row["ts"] <= end for row in raw),
                expected_minutes=int((end - start).total_seconds() / 60), timestamp_label_certified=False,
                first_publication_certified=False, consolidated_venue_covers_entire_market=False,
                price_basis_certified=False, formal_admission=False, hashes=hashes))

        storage.publish(out, build)
        return _summary(path, out, spec, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--budget", type=int, default=quota.MAX_REQUESTS)
    parser.add_argument("--then-daily", action="store_true")
    args = parser.parse_args()
    if not date(2026, 1, 1) <= date.fromisoformat(args.session) <= SUPPORTED_END or not 1 <= args.budget <= quota.MAX_REQUESTS:
        parser.error("session or shared request budget is outside this supply scope")
    project = pipeline.LAYOUT
    result = _supply(project, args.asset, args.ticker, args.session, args.budget)
    print(storage.encode({"minute": result}).decode(), flush=True)
    if args.then_daily and result["status"] not in RATE | {"rate_cooldown", "http_401", "credential_unavailable"}:
        result = daily.replenish(project, args.budget)
        print(storage.encode({"daily": result}).decode(), flush=True)


if __name__ == "__main__":
    main()
