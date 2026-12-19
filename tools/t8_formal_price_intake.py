
"""Fetch only registered T8 raw-price supply windows. No research evaluation."""
import argparse
import json
import math
import os
import re
from collections import Counter
from datetime import date, datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from tickmark import pipeline, storage, t3_history
from tickmark.layout import safe_child
from tools import t8_tiingo_quota as quota

FIELDS = ("date", "open", "close", "volume", "divCash", "splitFactor")
FORMAL_END = date(2026, 12, 1)
WARMUP_END = date(2025, 12, 31)
HEX = re.compile(r"[0-9a-f]{64}")
CUSIP = re.compile(r"[0-9A-Z*@#]{9}")
TICKER = re.compile(r"[A-Z][A-Z0-9.-]{0,11}")
ARCHIVE = "Tiingo historical EOD archive"
URL = "https://api.tiingo.com/tiingo/daily"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def asset_key(row):
    ticker, cusip = row["ticker"], row["cusip"]
    if isinstance(cusip, str) and CUSIP.fullmatch(cusip):
        return cusip
    if (cusip is None and ticker in t3_history.ETFS and row.get("asset") == ticker
            and re.fullmatch(r"S[0-9]{9}", row.get("sec_series_id", ""))):
        return ticker
    raise ValueError("Request needs a registered CUSIP or a frozen T3 ETF identity")


def declared_requests(path, expected, partition):
    if not HEX.fullmatch(expected) or storage.file_hash(path) != expected:
        raise ValueError("Request plan identifies different content than the registered hash")
    lower, upper = ((date(2026, 1, 1), FORMAL_END) if partition == "2026"
                    else (date(2025, 1, 1), WARMUP_END))
    result = storage.read_lines(path)
    seen = set()
    for row in result:
        ticker, asset = row["ticker"], asset_key(row)
        dates = [date.fromisoformat(day) for day in row["sessions"]]
        if (not TICKER.fullmatch(ticker) or not dates
                or tuple(row["fields"]) != FIELDS or dates != sorted(set(dates))
                or dates[0].isoformat() != row["start"] or dates[-1].isoformat() != row["end"]
                or not lower <= dates[0] <= dates[-1] <= upper):
            raise ValueError("A request has invalid identity, fields or date boundaries")
        keys = {(asset, day) for day in dates}
        if keys & seen:
            raise ValueError("The approved plan requests a duplicated asset/session")
        seen |= keys
    return result


def fetch(client, token, group):
    params = urlencode(dict(startDate=group["start"], endDate=group["end"], resampleFreq="daily",
                            columns=",".join(FIELDS), format="json"))
    url = f"{URL}/{quote(group['ticker'], safe='')}/prices?{params}"
    req = Request(url, headers={"Authorization": "Token " + token, "Accept": "application/json"})
    with client.open(req, timeout=20) as response:
        payload = json.loads(response.read(2 * 1024 * 1024))
    if not isinstance(payload, list):
        message = " ".join(str(payload.get(key, "")) for key in ("detail", "message", "error")) if isinstance(payload, dict) else ""
        rate = any(term in message.lower() for term in ("rate limit", "too many", "request limit", "throttl"))
        return (), "provider_rate_limit" if rate else "unsupported_payload"
    valid = set(group["sessions"])
    seen = set()
    rows = []
    for record in payload:
        day = str(record["date"])[:10]
        if day not in valid or day in seen:
            return (), "response_scope_invalid"
        seen.add(day)
        numbers = {key: float(record[key]) for key in FIELDS[1:]}
        if (not all(map(math.isfinite, numbers.values())) or numbers["open"] <= 0 or numbers["close"] <= 0
                or numbers["volume"] < 0 or numbers["divCash"] < 0 or numbers["splitFactor"] <= 0):
            return (), "invalid_quote_fields"
        row = dict(date=day, cusip=group["cusip"], ticker=group["ticker"], price_basis="as_traded",
                   source=ARCHIVE, currency="USD", **numbers)
        if group["cusip"] is None:
            row.update(asset=asset_key(group), sec_series_id=group["sec_series_id"])
        rows.append(row)
    return rows, "received" if rows else "empty"


def publish(project, partition, plan, expected, offset, count):
    if not 1 <= count <= quota.MAX_REQUESTS:
        raise ValueError("The shared hourly request budget must be between 1 and 35")
    with quota.session_lock(project.data) as locked:
        if not locked:
            return {"status": "existing_worker_active", "attempted_requests": 0}
        return _publish(project, partition, plan, expected, offset, count)


def _publish(project, partition, plan, expected, offset, count):
    root = project.data
    def stage_dir(tag):
        return safe_child(root, "T8", "formal-supply", plan, tag)

    requests_path = safe_child(stage_dir(partition), "requests.jsonl")
    requests = declared_requests(requests_path, expected, partition)
    selected = requests[offset:offset + count]
    if not selected:
        return dict(status="no_requested_groups", plan=plan, request_count=len(requests))
    protocol = dict(plan=plan, partition=partition, request_sha256=expected, offset=offset,
                    request_count=len(selected), provider=ARCHIVE, fields=list(FIELDS),
                    supply_only=True, evaluation_authorized=False,
                    vintage="Historical supplier archive. First historical publication not attested.")
    identity = storage.digest(protocol)
    market_root = quota.formal_daily_root(root, partition)
    destination = safe_child(market_root, identity)
    receipt_path = safe_child(destination, "receipt.json")
    if receipt_path.is_file():
        receipt = storage.read(receipt_path)
        _verify(receipt, protocol, destination)
        return dict(receipt=str(receipt_path), reused=True, **receipt["counts"])

    recent, throttled = quota.snapshot(root, datetime.now(timezone.utc))
    if throttled:
        return {"status": "rate_cooldown", "attempted_requests": 0}
    available = max(0, quota.MAX_REQUESTS - recent)
    if len(selected) > available:
        return {"status": "shared_budget_insufficient" if available else "hourly_budget_used",
                "available_requests": available, "attempted_requests": 0}

    token = os.environ.get("TIINGO_API_TOKEN")
    if not token:
        raise ValueError("TIINGO_API_TOKEN is not configured")
    registration = safe_child(stage_dir(partition), "intake-registrations", identity)
    storage.publish(registration, lambda temp: storage.write(temp / "request.json", protocol))
    if storage.read(safe_child(registration, "request.json")) != protocol:
        raise ValueError("Stored source intake registration does not match")
    responses, rows = [], []
    counts = Counter()
    client = build_opener(NoRedirect)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    for group in selected:
        try:
            incoming, status = fetch(client, token, group)
        except HTTPError as exc:
            incoming, status = (), f"http_{exc.code}"
        except (URLError, OSError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            incoming, status = (), type(exc).__name__
        rows.extend(incoming)
        counts["attempted_requests"] += 1
        counts["returned_rows"] += len(incoming)
        counts["requested_sessions"] += len(group["sessions"])
        counts["cash_action_rows"] += sum(row["divCash"] != 0 for row in incoming)
        counts["split_action_rows"] += sum(row["splitFactor"] != 1 for row in incoming)
        responses.append(dict(ticker=group["ticker"], cusip=group["cusip"], start=group["start"],
                              end=group["end"], status=status, received=len(incoming)))
        if status in {"http_401", "http_402", "http_403", "http_429", "provider_rate_limit", "response_scope_invalid",
                      "URLError", "OSError", "TimeoutError"} or (status.startswith("http_5")):
            break

    def build(temp):
        import pyarrow as pa
        import pyarrow.parquet as pq

        hashes = {}
        if rows:
            ordered = sorted(rows, key=lambda row: (row["date"], asset_key(row)))
            quotes = safe_child(temp, "prices.parquet")
            pq.write_table(pa.Table.from_pylist(ordered), quotes, compression="zstd", row_group_size=8192)
            hashes[quotes.name] = storage.file_hash(quotes)
        storage.write(safe_child(temp, "receipt.json"), dict(
            protocol=protocol, retrieved_at_utc=retrieved_at, completed_at_utc=datetime.now(timezone.utc).isoformat(),
            hashes=hashes, counts=dict(counts),
            responses=responses, blocked_by=responses[-1]["status"] if len(responses) < len(selected) else None,
            source_partition_coverage=None if not rows else [min(r["date"] for r in rows), max(r["date"] for r in rows)],
            formal_admission=False, settlement_and_distribution_pay_dates_bound=False))

    storage.publish(destination, build)
    receipt = storage.read(receipt_path)
    _verify(receipt, protocol, destination)
    return dict(receipt=str(receipt_path), reused=False, blocked_by=receipt["blocked_by"],
                source_partition_coverage=receipt["source_partition_coverage"], **receipt["counts"])


def _verify(receipt, protocol, destination):
    if receipt["protocol"] != protocol or any(storage.file_hash(safe_child(destination, key)) != value
                                              for key, value in receipt["hashes"].items()):
        raise ValueError("Stored raw source intake identity failed revalidation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--partition", choices=("2026", "warmup-pre2026"), default="2026")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if not HEX.fullmatch(args.plan) or args.offset < 0 or args.count < 1:
        parser.error("pass a valid plan hash, starting offset and positive request count")
    print(storage.encode(publish(pipeline.LAYOUT, args.partition, args.plan, args.request_sha256,
                                 args.offset, args.count)).decode())


if __name__ == "__main__":
    main()
