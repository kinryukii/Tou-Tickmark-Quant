"""Verify development-only corporate actions for the scheduled T7 account.

Amounts and pay dates are economic ledger inputs. This adapter never makes
an announcement or a future ex-date available to the nomination process.
"""
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
import io
from pathlib import Path
import re
import shutil
import subprocess

from . import account, data, storage, t5_simple_events as events, t5_simple_ledger
from .layout import safe_child

ISSUER = "bef4b2dedc2a5be26b4d937b4b324e1fd2d77654cbbc2b9f8cfe2136715cfe7b"
STOP = data.HARD_STOP
NEUTRAL = "t7_checked_neutral:"
CASH = "distribution_share_basis_or_event_unverified"
UNPROVEN = "split_check_unavailable"
SPLIT = "split_scale_or_event_unverified"
CHECKED_SPLIT = "t7_checked_split:"


def _file(project):
    return safe_child(project.data, "T7", "action-source", ISSUER, "issuer.json")


def provenance(project, cutoff):
    if cutoff != STOP or cutoff != events.STOP:
        raise ValueError("Corporate action evidence requires the exact development cutoff")
    return dict(schema="t7-theory-action-v1", cutoff=cutoff, scope="development",
                issuer=ISSUER, receipt_sha256=storage.file_hash(_file(project)),
                evidence="T5 native identities and anchored event IDs, issuer common cash and T8 terms",
                taxes="Ordinary dividend treaty simulation. Unclassified cash tax remains a proxy.",
                timing="Rights at ex-open for prior shares. Payments credited at confirmed session close.",
                sources={m.__name__: storage.file_hash(m.__file__) for m in
                         (events, events.cs, events.history, t5_simple_ledger, account)},
                implementation=storage.file_hash(__file__))


def _evidence(project):
    doc = storage.read(_file(project))
    if (storage.digest(doc) != ISSUER or doc["scope"] != "development" or doc["cutoff"] != STOP
            or doc["formal_test"] or doc["execution_admission"]):
        raise ValueError("Invalid T7 issuer action release")
    issuer, legacy, exceptions = {}, {}, {}
    for row in doc["events"]:
        key = row["asset"], row["ex_date"]
        if (not row["announced"] < key[1] <= row["record_date"] <= row["pay_date"] < STOP
                or row["currency"] != "USD" or row["distribution"] != "common_cash"
                or not row["source"].startswith("https://") or key in issuer):
            raise ValueError("Invalid or duplicate issuer evidence")
        issuer[key] = row
    for name in doc["legacy_terms"]:
        if not re.fullmatch("[0-9a-f]{64}/[0-9a-f]{64}", name):
            raise ValueError("Invalid legacy evidence identity")
        path = safe_child(project.data, "T8", "development", "t2-early-vintage-price-only",
                          *Path(name).parts, "evidence.json")
        batch = storage.read(path)
        if (batch["scope"] != "development" or batch.get("cutoff", batch.get("development_end_exclusive")) != STOP
                or path.parent.name not in (storage.digest(batch), storage.file_hash(path))):
            raise ValueError("Invalid T8 historical distribution evidence")
        for row in batch["events"]:
            day = row.get("ex_date", row.get("session"))
            key = row["asset"], day
            if (not day <= row["pay_date"] < STOP or row.get("currency", "USD") != "USD"
                    or D(str(row["split_ratio"])) != 1 or not row["evidence_urls"]):
                raise ValueError("Unverified T8 distribution terms")
            if row["dividend_category"] != "us_ordinary_treaty":
                exceptions.setdefault(key[0], [])
                if row.get("terms_status") == "verified_declared_year_issuer_exemption":
                    date = data._stamp(row["archive_source_clock"])[:10]
                    fraction = D(str(row["tax_exempt_fraction"]))
                    if (date > day or not D(0) <= fraction <= D(1)
                            or D(str(row["withholding_rate"])) != (1 - fraction) * D("0.10")):
                        raise ValueError("Contradictory archived issuer exemption")
                    exceptions[key[0]].append((date, row))
            if key in legacy and any(str(row[f]) != str(legacy[key][f])
                                     for f in ("ticker", "pay_date", "dividend_category", "withholding_rate")):
                raise ValueError("Conflicting T8 terms")
            legacy[key] = row
    return issuer, legacy, exceptions


def _rejections(root, rows):
    """Only request the exact disputed CUSIP, symbol and session from the mixed register."""
    prefixes = set()
    for items in rows.values():
        for r in items:
            if r.get("split_day_status") == "vendor_split_rejected" and r["date"] < STOP:
                identity = (r["cusip"], r["traded_ticker"], r["date"])
                if all(re.fullmatch(r"[A-Za-z0-9.-]+", s) for s in identity):
                    prefixes.add(",".join(identity) + ",")
    if not prefixes:
        return {}
    path = safe_child(root, "13F名单", "拆股合股", "已核供应商误标.csv")
    with path.open(encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream))
    if header[:3] != ["traded_cusip", "symbol", "vendor_event_day"]:
        raise ValueError("Unsupported vendor split review register")
    out = subprocess.run([shutil.which("rg"), "--no-config", "--no-filename", "--no-line-number",
                          "--color", "never", "-f", "-", "--", str(path)], timeout=90,
                         input="".join("^" + re.escape(k) + "\n" for k in sorted(prefixes)).encode("ascii"),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode not in (0, 1):
        raise ValueError("Unable to query vendor split review register")
    found = {}
    for row in csv.DictReader(io.StringIO(out.stdout.decode("utf-8")), fieldnames=header):
        prefix = ",".join(row[k] for k in header[:3]) + ","
        if (prefix in prefixes and row["status"] == "rejected_as_US_stock_split"
                and row["source_url"].startswith("https://") and row["reason"]):
            found[row["traded_cusip"], row["vendor_event_day"]] = row
    return found


def _verified_split(key, rows, raw):
    """The share ratio is independent of the vendor's adjusted OHLC fields."""
    if len(rows) != 1:
        return None
    row = rows[0]
    ratio = row.get("official_new_per_old")
    if (not ratio or not 0 < ratio < float("inf") or ratio == 1 or row["splitFactor"] != ratio
            or key != (row["cusip"], row["date"]) or row["cusip"] != row["traded_cusip"]
            or row.get("source_kind") != "native" or not row.get("full_session_within_disclosure_window")
            or row["split_day_status"] != "verified_split" or not row["split_event_id"]
            or row["dividend_event_ids"] or row["divCash"] != 0
            or (raw is not None and (not raw[0] or raw[2] != 0 or raw[3] != ratio))):
        return None
    return ratio, CHECKED_SPLIT + storage.digest([key, row["partition"], row["split_event_id"], ratio,
                                                  raw and raw[5]])


def _neutral(rows, raw, rejected):
    if len(rows) != 1 or not raw or not rejected:
        return False
    r = rows[0]
    return (r["cusip"] == r["traded_cusip"] == rejected["traded_cusip"]
            and r["date"] == rejected["vendor_event_day"] and r["traded_ticker"] == rejected["symbol"]
            and r["split_day_status"] == "vendor_split_rejected"
            and not r["dividend_event_ids"] and not r["split_event_id"]
            and r["splitFactor"] == 1 and r["official_new_per_old"] in (None, 1)
            and r["divCash"] == 0 and raw[0] and raw[2] == 0 and raw[3] == 1)


def _matching(row, event, source, amount):
    if source is None:
        return False
    return (source["asset"] == row["cusip"] and source.get("symbol", source.get("ticker")) == row["traded_ticker"]
            and source.get("ex_date", source.get("session")) == row["date"]
            and D(str(source.get("amount", source.get("dividend_per_share")))) == amount
            and source.get("event_id", event["event_id"]) == event["event_id"]
            and (not event["pay_date"] or source["pay_date"] == event["pay_date"])
            and (not event["record_date"] or not source.get("record_date")
                 or source["record_date"] == event["record_date"]
                 # The issuer's dated declaration supplied in the verified T8
                 # terms supersedes a native record field copied from the ex-date.
                 or (source.get("terms_status") == "verified_declared_year_issuer_exemption"
                     and event["record_date"] == row["date"]
                     and row["date"] < source["record_date"] < source["pay_date"]
                     and source["pay_date"] == event["pay_date"])))


def _cash(key, rows, raw, div, sessions, issuer, legacy, exceptions):
    asset, day = key
    if not div or len(rows) != 1 or day not in sessions:
        return None, "missing_unique_event_or_session"
    row = rows[0]
    if (row["date"] != day or div["ex_date"] != day or row["cusip"] != row["traded_cusip"]
            or row["cusip"] != asset or div["holding_cusip"] != asset or div["traded_cusip"] != asset
            or row["traded_ticker"] != div["symbol"] or row["dividend_event_ids"] != div["event_id"]
            or div["verification_status"] != row["dividend_verification_statuses"]
            or div["currency"] not in ("", "USD") or row["splitFactor"] != 1 or row["split_event_id"]
            or row["split_day_status"] != "no_split_observed_in_checked_sources"
            or row["official_new_per_old"] not in (1, None)):
        return None, "unverified_share_or_cash_basis"
    if div["distribution_type"] not in ("regular_cash", "cash_unspecified"):
        return None, "special_or_nonordinary_distribution"
    result = events.classify(asset, day, rows, raw, div, {}, sessions[day])
    amount = D(result["amount"] if result["status"] == "cash" else div["cash_per_share"])
    if (not amount.is_finite() or amount <= 0 or (raw and
            (not raw[0] or raw[3] != 1 or raw[2] is None or D(str(raw[2])) != amount))):
        return None, "raw_amount_conflict"
    official, prior = issuer.get(key), legacy.get(key)
    if any(x and not _matching(row, div, x, amount) for x in (official, prior)):
        return None, "issuer_or_legacy_conflict"
    if result["status"] != "cash":
        # The T5 proxy has no independent raw witness for some exchange records.
        # Accept the original share amount only with independently bound issuer terms.
        if (not (official or prior) or row["divCash"] is None or D(str(row["divCash"])) != amount
                or div["amounts_disagree"] != "0"):
            return None, "no_independent_cash_confirmation"
    pay = (official or prior or div)["pay_date"]
    if not day <= pay < STOP or pay not in sessions:
        return None, "payment_not_confirmed"
    # An annual rule follows its declaration year. Never apply a later archive
    # snapshot to an earlier decision or a different issuer.
    stamp = official["announced"] if official else None
    annual = [row for date, row in exceptions.get(asset, ())
              if stamp and date < stamp and stamp[:4] == date[:4] and row["ticker"] == div["symbol"]]
    if prior or annual:
        tax = prior or annual[0]
        category, rate = tax["dividend_category"], str(tax["withholding_rate"])
    elif asset in exceptions or (not official and div["distribution_type"] != "regular_cash"):
        category, rate = "proxy_cash", "0.10"
    else:
        category, rate = "us_ordinary_treaty", "0.10"
    if not 0 <= D(rate) <= 1 or (category == "us_ordinary_treaty" and D(rate) != D("0.10")):
        raise ValueError("Invalid withholding terms")
    proof = storage.digest([row["partition"], div, raw and raw[5], official, prior, annual, category, rate])
    return dict(amount=str(amount), pay_at=sessions[pay][1].isoformat(), evidence=proof,
                category=category, withholding_rate=rate), category


def resolve(project, base, sessions, panel, raw, actions, distributions):
    """Apply the same test to all panel gaps before any account branch is replayed."""
    if base["cutoff"] != STOP or not sessions or max(sessions) >= STOP:
        raise ValueError("Unbounded corporate action calendar")
    issuer, legacy, exceptions = _evidence(project)
    design = events.sources.protocol(project.data, "historical-daily", base["daily"])
    if design["policy"]["cutoff_exclusive"] != STOP:
        raise ValueError("Unexpected daily action freeze")
    keys = {(a, d) for a, days in panel.items() for d, item in days.items()
            if item and item[3] in (CASH, UNPROVEN, SPLIT) and d in sessions and (a, d) not in distributions}
    records = events._native(project.data, design, keys)
    ids = {r["dividend_event_ids"] for rows in records.values() for r in rows
           if events.cs.EVENT.fullmatch(r.get("dividend_event_ids") or "")}
    terms = events._cash(project.data, ids) if ids else {}
    rejected = _rejections(project.data, records)
    updated, payments = dict(actions), dict(distributions)
    counts, residual, proofs = Counter(), defaultdict(list), []
    for key in sorted(keys):
        asset, day = key
        items = records.get(key, [])
        quote = raw.get(asset, {}).get(day)
        if panel[asset][day][3] == SPLIT:
            checked = _verified_split(key, items, quote)
            if checked:
                updated[key] = checked
                proofs.append((key, checked))
            counts["verified_split" if checked else "unverified_split"] += 1
            continue
        if _neutral(items, quote, rejected.get(key)):
            checked = NEUTRAL + storage.digest([items[0]["partition"], rejected[key], quote[5]])
            updated[key] = 1, checked
            counts["vendor_split_rejected"] += 1
            proofs.append((key, checked))
            continue
        event = terms.get(items[0].get("dividend_event_ids")) if len(items) == 1 else None
        cash, reason = _cash(key, items, quote, event, sessions, issuer, legacy, exceptions)
        counts[reason] += 1
        if cash:
            payments[key] = cash
            updated[key] = 1, cash["evidence"]
            proofs.append((key, cash["evidence"]))
            if cash["category"] == "proxy_cash":
                residual[day].append(asset)
    return updated, payments, dict(coverage=dict(counts), reviewed=len(keys),
            residual_gaps=dict(residual), source=ISSUER, admitted=storage.digest(proofs),
            selected_ledger=storage.digest(terms), selected_split_evidence=storage.digest(sorted(rejected.items())))
