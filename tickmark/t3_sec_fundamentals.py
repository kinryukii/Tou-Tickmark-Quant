"""Acquire versioned SEC statement evidence for the frozen T3 technology cohort."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import re
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from xml.etree.ElementTree import ParseError

from . import methods, pipeline, storage, t3_rank_fusion
from .layout import safe_child

DESIGN = "risk-fundamentals-coverage"
YEARS = range(2019, 2026)
FORMS = frozenset(("10-K", "10-Q", "20-F", "40-F"))
SEC = "https://www.sec.gov/Archives/edgar/data/"
MIRROR = "https://edgar-mirror.sec-api.io/"
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}\Z", re.ASCII)
CUSIP = re.compile(r"[A-Z0-9*@#]{9}\Z", re.ASCII)
DOCUMENT = re.compile(r"[A-Za-z0-9_.-]+\.(?:htm|html)\Z", re.ASCII)
MAX_BYTES = 16 * 1024 * 1024
LOCK = Lock()
LAST_REQUEST = 0.0
EVENT_SOURCE = ("个股财报与重大事项", "SEC公开事项")


def _timing(row, upper):
    accepted = methods._utc(row["sec_accepted_et"])
    source_known = datetime.fromisoformat(row["known_from_et"])
    if source_known.utcoffset() not in (timedelta(hours=-4), timedelta(hours=-5)):
        raise ValueError("SEC source must retain its Eastern time offset")
    public = date.fromisoformat(row["sec_public_filing_day"])
    if public >= upper.date() or accepted >= upper or source_known >= upper:
        return None
    if accepted > source_known.astimezone(timezone.utc):
        raise ValueError("Filing source clock precedes acceptance")
    # The next Eastern calendar day gives the entire stated disclosure day
    # to disseminate. Wall-clock midnight 04:00/05:00 UTC is after the last
    # decision on that disclosure date and before the next U.S. session.
    day = max(public, source_known.date()) + timedelta(days=1)
    known = datetime.combine(day, time(5), timezone.utc)
    if known >= upper:
        return None
    return {"accepted_at": accepted.isoformat(), "source_known_at": source_known.isoformat(),
            "public_filing_day": public.isoformat(), "known_at": known.isoformat()}


def _partition_paths(layout, cutoff):
    upper = methods._utc(cutoff, cutoff=True)
    if upper.month != 1 or upper.day != 1:
        raise ValueError("A partial year needs source-side repartitioning")
    return {year: safe_child(layout.data, *EVENT_SOURCE, str(year), "事件.csv")
            for year in YEARS if year < upper.year}


def _registration(layout, cutoff, proof, partitions):
    protocol = {
        "target": "T3", "purpose": "acquire as-filed values and measure decision-time coverage",
        "model_fits": 0, "cutoff_exclusive": cutoff, "historical_cohort": proof,
        "population": "all frozen XLK candidates, including missing forecasts and labels",
        "event": "mature five-session own gross return <= -0.05",
        "finance_fields": ["short_term_debt_pressure", "operating_cash_flow_over_liabilities",
                           "earnings_deterioration"],
        "source": "SEC XBRL by accession plus bounded project SEC event partitions",
        "clock": "05:00 UTC after the later of Eastern public filing day and source-known date",
        "versions": "original and amended documents retained separately; 8-K Item 4.02 barriers",
        "evaluation": "previously exposed development; no training or model selection",
        "partitions": {str(y): str(p) for y, p in partitions.items() if p.is_file()},
        "source_hashes": pipeline._implementation("t3_sec_fundamentals", "t3_sec_financial_facts",
                                                  "t3_fundamentals_coverage"),
    }
    path = layout.path("training", "development", "t3", DESIGN, "registrations",
                       storage.digest(protocol), "registration.json")
    if not path.is_file():
        storage.atomic_write(path, protocol)
    elif storage.read(path) != protocol:
        raise ValueError("Coverage registration does not match its identity")
    return path


def _filings(partitions, assets, cutoff):
    upper = methods._utc(cutoff, cutoff=True)
    allowed = set(assets)
    issuers, events, partitions_used = defaultdict(set), {}, {}
    stats = Counter()
    for year, path in partitions.items():
        if not path.is_file():
            continue
        partitions_used[str(year)] = {"path": str(path), "sha256": storage.file_hash(path)}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                asset = row["traded_cusip"].strip().upper()
                if not CUSIP.fullmatch(asset) or asset not in allowed:
                    continue
                form = row["form"]
                stop = form in ("8-K", "8-K/A") and row["sec_item_or_form"] == "4.02"
                if not stop and form.removesuffix("/A") not in FORMS:
                    continue
                issuer = row["issuer_cik"].strip()
                if not issuer.isascii() or not issuer.isdecimal() or not 0 < int(issuer) < 10**10:
                    stats["invalid_cik_rows"] += 1
                    continue
                issuer = str(int(issuer))
                accession = row["accession"]
                clock = _timing(row, upper)
                if clock is None:
                    stats["unavailable_by_cutoff_rows"] += 1
                    continue
                if date.fromisoformat(clock["public_filing_day"]).year != year:
                    raise ValueError("Unexpected SEC public-year partition")
                if not ACCESSION.fullmatch(accession):
                    raise ValueError("Invalid SEC accession")
                period = date.fromisoformat(row["sec_report_or_event_date"])
                if period >= upper.date() or period > date.fromisoformat(clock["public_filing_day"]):
                    stats["inadmissible_report_period_rows"] += 1
                    continue
                url = row["source_url"].strip()
                folder = f"{SEC}{issuer}/{accession.replace('-', '')}/"
                name = url[len(folder):] if url.startswith(folder) else ""
                issuers[asset].add(issuer)
                item = {"issuer_cik": issuer, "accession": accession, "form": form,
                        "period": period.isoformat(), "source_url": url,
                        "xbrl_document": name.rsplit(".", 1)[0] + "_htm.xml"
                        if DOCUMENT.fullmatch(name) else None,
                        "nonreliance": stop, **clock}
                key = issuer, accession
                if key in events and item != events[key]:
                    raise ValueError(f"Conflicting historical source metadata for {accession}")
                events[key] = item
    # Spread issuer-level evidence only to a security whose own historical
    # traded CUSIP maps unambiguously to that same SEC corporate registrant.
    mapping = {asset: next(iter(choices)) for asset, choices in issuers.items() if len(choices) == 1}
    stats["mapped_assets"] = len(mapping)
    stats["issuer_conflict_assets"] = sum(len(choices) != 1 for choices in issuers.values())
    stats["unmapped_assets"] = len(allowed) - len(issuers)
    events = {key: row for key, row in events.items() if key[0] in set(mapping.values())}
    return mapping, events, partitions_used, dict(stats)


def _read_url(url):
    global LAST_REQUEST
    with LOCK:
        sleep(max(0.0, LAST_REQUEST + 0.26 - monotonic()))
        LAST_REQUEST = monotonic()
    headers = {"User-Agent": "Tou Tickmark Quant historical filing research",
               "Accept": "application/xml,text/xml,application/octet-stream,*/*"}
    with urlopen(Request(url, headers=headers), timeout=15) as response:
        if urlsplit(response.geturl()).netloc != urlsplit(MIRROR).netloc:
            raise ValueError("Unexpected SEC mirror redirect")
        content = response.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise ValueError("XBRL exceeds per-filing resource bound")
        return content


def _instance_from_index(item, folder):
    index = _read_url(folder + item["accession"] + "-index.htm").decode("utf-8", errors="replace")
    matches = set()
    archive_dir = urlsplit(SEC).path + item["issuer_cik"] + "/" + item["accession"].replace("-", "") + "/"
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr\s*>", index, re.IGNORECASE | re.DOTALL):
        if "EX-101.INS" not in row.upper():
            continue
        for link in re.findall(r"""href\s*=\s*["']([^"']+)["']""", row, re.IGNORECASE):
            parsed = urlsplit(link)
            if parsed.netloc and parsed.netloc not in ("www.sec.gov", urlsplit(MIRROR).netloc):
                continue
            path = parsed.path
            if path.startswith(archive_dir):
                path = path[len(archive_dir):]
            if re.fullmatch(r"[A-Za-z0-9_.-]+\.xml", path, re.IGNORECASE | re.ASCII):
                matches.add(path)
    return folder + next(iter(matches)) if len(matches) == 1 else None


def _fetch(item, extract, cut):
    if not item["xbrl_document"]:
        return {"status": "invalid_archive_path", "facts": []}
    accession = item["accession"].replace("-", "")
    folder = f"{MIRROR}{item['issuer_cik']}/{accession}/"
    url = folder + item["xbrl_document"]
    for attempt in range(2):
        try:
            try:
                payload = _read_url(url)
            except HTTPError as error:
                if error.code != 404:
                    raise
                alternative = _instance_from_index(item, folder)
                if alternative is None or alternative == url:
                    raise
                url = alternative
                payload = _read_url(url)
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt:
                return {"status": f"http_{error.code}", "facts": [], "retrieval_url": url}
        except (TimeoutError, URLError):
            if attempt:
                return {"status": "network_error", "facts": [], "retrieval_url": url}
        except ValueError:
            return {"status": "invalid_response", "facts": [], "retrieval_url": url}
        sleep(1.0 if attempt == 0 else 2.0)
    try:
        facts = extract(payload, item["issuer_cik"])
        if any(fact["end"] >= cut or fact["end"] > item["public_filing_day"] for fact in facts):
            raise ValueError("Financial observation exceeds the admission boundary")
    except (ValueError, ParseError):
        return {"status": "invalid_xbrl", "facts": [], "retrieval_url": url,
                "origin_sha256": hashlib.sha256(payload).hexdigest()}
    return {"status": "ok" if facts else "no_admissible_facts", "facts": facts,
            "retrieval_url": url, "origin_sha256": hashlib.sha256(payload).hexdigest()}


def _collect(layout, events, extract, parser_version, fetch_limit, cutoff, retry_errors):
    paths, rows, pending = {}, {}, []
    terminal = {"ok", "no_admissible_facts", "invalid_archive_path"}
    cache_parts = ("T3", "sec-financial-facts", "records", parser_version)
    for key, item in events.items():
        if item["nonreliance"]:
            rows[key] = {**item, "status": "invalidated", "facts": []}
            continue
        folder = safe_child(layout.data, *cache_parts, *key)
        attempts = sorted(folder.glob("*.json")) if folder.is_dir() else []
        for candidate in attempts:
            path = safe_child(folder, candidate.name)
            saved = storage.read(path)
            if path.stem != storage.digest(saved):
                raise ValueError("Retained XBRL record disagrees with its evidence identity")
            if saved["filing"] != item:
                continue
            if saved["extract"]["status"] in terminal:
                paths[key] = path
                rows[key] = {**item, **saved["extract"]}
                break
            if not retry_errors and key not in rows:
                paths[key] = path
                rows[key] = {**item, **saved["extract"]}
        if key not in rows:
            pending.append(key)
    pending.sort(key=lambda key: (key[0], events[key]["known_at"], key[1]))
    selected = pending[:fetch_limit]
    print(storage.encode({"filings": len(events), "retained": len(rows),
                          "to_fetch": len(selected), "pending": len(pending)}).decode(), flush=True)
    with ThreadPoolExecutor(max_workers=5) as executor:
        def acquire(key):
            return _fetch(events[key], extract, cutoff)

        for index, (key, result) in enumerate(zip(selected, executor.map(acquire, selected), strict=True), 1):
            saved = {"filing": events[key], "extract": result}
            saved_id = storage.digest(saved)
            path = safe_child(layout.data, *cache_parts, *key, saved_id + ".json")
            if not path.is_file():
                storage.atomic_write(path, saved)
            paths[key] = path
            rows[key] = {**events[key], **result}
            if index == len(selected) or index % 50 == 0:
                print(storage.encode({"fetched": index, "total": len(selected),
                                      "statuses": dict(Counter(r["status"] for r in rows.values()))}).decode(),
                      flush=True)
    for key in pending[len(selected):]:
        rows[key] = {**events[key], "status": "not_fetched", "facts": []}
    return rows, paths


def run(*, inventory=False, fetch_limit=None, retry_errors=False, collect_only=False):
    from . import t3_fundamentals_coverage, t3_sec_financial_facts

    layout, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    source, binding, proof = t3_rank_fusion._admission(layout, cutoff)
    partitions = _partition_paths(layout, cutoff)
    plan = _registration(layout, cutoff, proof, partitions)
    cohort = t3_rank_fusion._cohort(layout, source, binding)
    mapping, events, inputs, map_stats = _filings(partitions, {r["asset"] for r in cohort.values()}, cutoff)
    print(storage.encode({"cohort_stock_days": len(cohort), "mapping": map_stats,
                          "filings": len(events), "source_years": sorted(inputs),
                          "registration": plan}).decode(), flush=True)
    if inventory:
        return
    parser_id = storage.file_hash(t3_sec_financial_facts.__file__)
    rows, paths = _collect(layout, events, t3_sec_financial_facts.extract, parser_id, fetch_limit,
                           cutoff, retry_errors)
    counts = dict(Counter(r["status"] for r in rows.values()))
    if collect_only:
        return
    manifest = {"cutoff_exclusive": cutoff, "protocol": str(plan), "parser_sha256": parser_id,
                "source_partitions": inputs, "historical_identity": proof,
                "mapping": mapping, "source_status_counts": counts,
                "source_forms": dict(Counter(r["form"] for r in rows.values())),
                "filings": [{**{field: r[field] for field in (
                                 "accession", "issuer_cik", "form", "period", "accepted_at",
                                 "known_at", "source_url", "status")},
                             "path": str(paths[key]) if key in paths else None,
                             "sha256": storage.file_hash(paths[key]) if key in paths else None}
                            for key, r in sorted(rows.items())]}
    snapshot = safe_child(layout.data, "T3", "sec-financial-facts", "deliveries", storage.digest(manifest),
                          "manifest.json")
    by_issuer, vintages = defaultdict(list), {}
    for row in rows.values():
        by_issuer[row["issuer_cik"]].append(row)
    for asset, issuer in mapping.items():
        vintages[asset] = by_issuer[issuer]
    identity = storage.digest({"registration": str(plan), "delivery": str(snapshot)})
    destination = layout.path("analysis", "development", "t3", DESIGN, identity, "report.json")
    if destination.is_file():
        if storage.read(destination)["delivery"] != str(snapshot) or storage.read(snapshot) != manifest:
            raise ValueError("Existing coverage receipt disagrees with its delivery")
    else:
        report = t3_fundamentals_coverage.summarize(layout, source, binding, cohort, vintages)
        if not snapshot.is_file():
            storage.atomic_write(snapshot, manifest)
        storage.atomic_write(destination, {"target": "T3", "scope": "development",
                                           "risk_training_started": False, "delivery": str(snapshot),
                                           "registration": str(plan), "acquisition": counts,
                                           "source_years": sorted(inputs), "mapping": map_stats,
                                           **report})
    print(storage.encode({"report": str(destination), "delivery": str(snapshot)}).decode(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--fetch-limit", type=int)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if args.fetch_limit is not None and args.fetch_limit < 0:
        parser.error("--fetch-limit must be nonnegative")
    run(inventory=args.inventory, fetch_limit=args.fetch_limit, retry_errors=args.retry_errors,
        collect_only=args.collect_only)


if __name__ == "__main__":
    main()
