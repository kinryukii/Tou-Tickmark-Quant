"""Independently audit T7 OOF scores and re-query selected securities on two historical dates."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import zlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import zipfile
from zoneinfo import ZoneInfo

from tickmark import pipeline, storage
from tickmark.layout import safe_child


NY = ZoneInfo("America/New_York")
STEP = timedelta(minutes=1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clock(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, "Missing UTC offset")
    return result.astimezone(timezone.utc)


def shares(value):
    if value in (None, ""):
        return None
    require(value.isascii() and value.isdigit(), "Expected a nonnegative integer share count")
    return int(value)


def forecast(value):
    if not value:
        return None
    number = float(value)
    require(math.isfinite(number) and number >= 0, "Expected finite nonnegative forecast")
    return number


class Paired:
    def __init__(self):
        self.n = 0
        self.loss = [0., 0.]
        self.over = [0, 0]

    def add(self, y, model, baseline):
        if y is None or model is None or baseline is None:
            return
        self.n += 1
        for i, p in enumerate((model, baseline)):
            self.loss[i] += (y-p) * .20 if p <= y else (p-y) * .80
            self.over[i] += p > y

    def metrics(self):
        if not self.n:
            return {}
        return {name: dict(rows=self.n, pinball_loss_shares=self.loss[i]/self.n,
                           volume_overestimate_rate=self.over[i]/self.n)
                for i, name in enumerate(("model", "baseline"))}

    def compare(self, saved):
        metrics = self.metrics()
        for name in ("model", "baseline"):
            rec = saved.get("paired/" + name, {})
            require(rec.get("rows", 0) == self.n, "Paired count differs for " + name)
            if self.n:
                for field in ("pinball_loss_shares", "volume_overestimate_rate"):
                    require(math.isclose(metrics[name][field], rec[field], rel_tol=1e-11, abs_tol=1e-12),
                            "Paired score differs for " + name)
        return metrics


def _raw_minutes(payload, day, committed):
    grids = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        require(len(members) == len(committed), "Unexpected audit member count")
        for item in members:
            path = PurePosixPath(item.filename)
            ticker = path.stem
            require(ticker in committed and ticker not in grids and path.parts[-3:] ==
                    (day.replace("-", ""), ticker[0], ticker + ".csv") and item.file_size <= 8 << 20,
                    "Unexpected audit member identity or size")
            data = archive.read(item)
            meta = committed[ticker]
            require(hashlib.sha256(data).hexdigest() == meta["sha256"] and
                    f"{zlib.crc32(data):08x}" == meta["crc32"], "Independent source checksum mismatch")
            grid = grids[ticker] = {}
            with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    require(row["Date"] == day.replace("-", "") and row["Ticker"] == ticker,
                            "Wrong source day or ticker")
                    tm = datetime.strptime(row["TimeBarStart"], "%H:%M").time()
                    require(tm not in grid, "Duplicate raw minute")
                    vol = shares(row.get("TotalVolume"))
                    if vol is None:
                        ex, trf = shares(row.get("Volume")), shares(row.get("FinraVolume"))
                        vol = ex + trf if ex is not None and trf is not None else None
                    grid[tm] = vol, shares(row.get("CancelSize"))
    return grids


def _raw_windows(rows, grid):
    stats = Counter()
    for row in rows:
        local = clock(row["decision_at"]).astimezone(NY)
        bars = [grid.get((local + i * STEP).time(), (None, None)) for i in range(10)]
        values = [v for v, _ in bars if v is not None]
        reported = [c for _, c in bars if c is not None]
        observed = sum(values) if len(values) == 10 else None
        status = "missing" if observed is None else "zero" if observed == 0 else "observed"
        require((shares(row["observed_market_shares"]), row["volume_status"]) == (observed, status),
                "Independent ten-minute SIP label disagrees at " + row["decision_at"])
        require(shares(row["cancel_reported_minutes"]) == len(reported)
                and shares(row["cancel_shares"]) == (sum(reported) if reported else None),
                "Independent cancel evidence disagrees at " + row["decision_at"])
        stats[status + "_windows"] += 1
        stats["cancel_null_windows"] += not reported
        stats["cancel_explicit_zero_windows"] += bool(reported) and sum(reported) == 0
        stats["source_windows_verified"] += 1
    return dict(stats)


def audit(report_file, query, *, members_at=None):
    """Recompute scores from retained OOF and independently reconstruct selected source labels."""
    report_file = safe_child(report_file)
    report = storage.read(report_file)
    run = safe_child(report_file.parent.parent)
    require(str(run) == report["fold_directory"] and run.name == report["identity"], "Wrong T7 run directory")
    model = safe_child(report["final_model"])
    model_receipt = storage.read(safe_child(model, "receipt.json"))
    require(model.name == report["identity"] and model_receipt["identity"] == model.name
            and storage.file_hash(safe_child(model, "model.joblib")) == model_receipt["sha256"],
            "T7 final model checksum or identity failed")
    protocol = model_receipt["protocol"]
    rate, limit = float(protocol["participation_rate"]), clock(protocol["cutoff"])
    require(0 < rate <= 1 and protocol["methods"]["quantile_20"]["alpha"] == .20
            and limit <= clock("2026-01-01T00:00:00Z"), "Invalid registered T7 protocol")
    coverage = report["panel"]["source_coverage"]
    sources = coverage["queries"]
    multi = any("asset_by_ticker" in src for src in sources.values())
    exposed = set(coverage.get("previously_exposed_oof_dates", ()))
    if multi:
        require(all("asset_by_ticker" in src for src in sources.values()) and members_at is not None,
                "Multi-symbol audit requires a dated source-to-13F identity map")
    all_pairs, fresh_pairs, counts, chosen = Paired(), Paired(), Counter(), {}
    date_pairs = {}
    previous_key = previous_end = current_day = inverse = candidates = None
    first_oof = last_oof = None
    for index in range(report["folds"]):
        folder = safe_child(run, f"fold-{index:05d}")
        receipt = storage.read(safe_child(folder, "receipt.json"))
        start, end = clock(receipt["validation_start"]), clock(receipt["validation_end_exclusive"])
        require(receipt["fold"] == index and (previous_end is None or previous_end == start)
                and clock(receipt["training_labels_mature_through"]) < start < end <= limit, "Invalid forward fold")
        previous_end = end
        pred = safe_child(folder, "predictions.csv.gz")
        require(storage.file_hash(pred) == receipt["sha256"], "OOF payload digest mismatch")
        fold_pairs, fold_rows = Paired(), 0
        with gzip.open(pred, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                dec = clock(row["decision_at"])
                day = dec.astimezone(NY).date().isoformat()
                require("2020-01-02" <= day <= "2021-12-31" and start <= dec < end
                        and (previous_key is None or (dec,row["asset"]) > previous_key),
                        "Unordered, duplicate or out-of-range security/decision")
                previous_key = (dec,row["asset"])
                parts = row["sample_id"].split("|")
                require(len(parts)==3 and parts[:2]==["T7",row["asset"]] and clock(parts[2]) == dec,
                        "Mismatched sample, security or decision")
                rec = sources.get(day)
                require(rec is not None, "Missing dated query identity")
                if day != current_day:
                    current_day = day
                    mapping = rec["asset_by_ticker"] if multi else {"AAPL":row["asset"]}
                    inverse = {asset:ticker for ticker,asset in mapping.items()}
                    require(len(mapping) == len(inverse), "Ambiguous daily ticker/CUSIP mapping")
                    candidates = sorted(set(mapping) & set(rec["members"]))[:2]
                ticker = inverse.get(row["asset"])
                require(ticker is not None, "Unknown OOF asset")
                if members_at is not None:
                    member = members_at(day,dec.isoformat()).get(ticker)
                    require(member is not None and member["asset"]==row["asset"] and
                            clock(member["published_at"])<=dec, "PIT source/security identity mismatch")
                first_oof = first_oof or day
                last_oof = day
                target = shares(row["observed_market_shares"])
                status = "missing" if target is None else "zero" if target == 0 else "observed"
                require(row["volume_status"] == status, "Label status disagrees with observed shares")
                if target is not None:
                    m = clock(row["label_available_at"])
                    require(dec + 11 * STEP == m < limit, "Label maturity disagrees with the registered one-minute lag")
                else:
                    require(not row["label_available_at"], "Missing target has a maturity timestamp")
                p, b = forecast(row["predicted_market_shares_q20"]), forecast(row["historical_q20"])
                cap = forecast(row["capacity_shares_at_participation_rate"])
                require((p is None and cap is None) or (p is not None and cap is not None and
                        math.isclose(cap, p * rate, rel_tol=1e-12, abs_tol=1e-9)), "Capacity differs from forecast × rate")
                cancelled, minutes = shares(row["cancel_shares"]), shares(row["cancel_reported_minutes"])
                require(minutes is not None and minutes <= 10 and (cancelled is None or minutes > 0),
                        "Invalid cancel share or minute count")
                for stat in (fold_pairs, all_pairs, date_pairs.setdefault(day, Paired())):
                    stat.add(target, p, b)
                if day not in exposed:
                    fresh_pairs.add(target, p, b)
                counts[status + "_windows"] += 1
                counts["oof_rows"] += 1
                fold_rows += 1
                if ticker in candidates and len(candidates) == (2 if multi else 1):
                    # Keep the endpoints of each exposure stratum, without keeping every OOF row in RAM.
                    subset = chosen.setdefault(day in exposed, {})
                    if day not in subset and len(subset) == 2:
                        del subset[max(subset)]
                    subset.setdefault(day, {}).setdefault(ticker, []).append(row)
        require(fold_rows == receipt["coverage"]["windows"], "Fold window count mismatch")
        fold_pairs.compare(receipt["scores"])
    require(all_pairs.n > 0 and chosen, "No paired scores or raw-source audit candidates")
    metrics = all_pairs.compare(report["scores"])
    crosschecks = []
    chosen_days = chosen.get(False) or chosen.get(True, {})
    fresh_dates = set(date_pairs) - exposed
    require(not (multi and fresh_dates and not chosen.get(False)),
            "No previously unexposed OOF date has two verifiable source members")
    for day, by_ticker in sorted(chosen_days.items()):
        src = sources[day]
        committed = {ticker:src["members"][ticker] for ticker in by_ticker}
        require(len(committed) == (2 if multi else 1), "Too few source identities on selected day")
        expected = {ticker:meta["sha256"] for ticker,meta in committed.items()}
        payload, evidence = query(src["url"], day, expected if multi else expected["AAPL"])
        require(evidence["source_size"] == src["source_size"], "Re-queried source size differs")
        grids = _raw_minutes(payload, day, committed)
        for ticker, rows in sorted(by_ticker.items()):
            src_member, checked = committed[ticker], evidence["members"][ticker]
            require(checked["sha256"] == src_member["sha256"] and checked["crc32"] == src_member["crc32"],
                    "Re-queried object identity differs")
            crosschecks.append(dict(day=day, ticker=ticker, asset=rows[0]["asset"], source_url=src["url"],
                                    sha256=src_member["sha256"], crc32=src_member["crc32"],
                                    previously_exposed_oof=day in exposed, **_raw_windows(rows, grids[ticker])))
        crosschecks[-1]["network_bytes"] = evidence["network_bytes"]
    return dict(status="passed", identity=report["identity"], report_sha256=storage.file_hash(report_file),
                first_oof=first_oof, last_oof=last_oof, folds=report["folds"], counts=dict(counts),
                oof_dates=len(date_pairs), previously_exposed_oof_dates=sorted(exposed & set(date_pairs)),
                remaining_oof_dates=len(fresh_dates), remaining_oof_paired=fresh_pairs.metrics(),
                paired=metrics, by_date={d:v.metrics() for d,v in date_pairs.items()},
                participation_rate=rate, official_source_checks=crosschecks)


def main():
    from tickmark.t7_lookup import query_day, QueryBudget

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    root = pipeline.LAYOUT.path("results", "development", "t7")
    path = safe_child(args.report)
    require(path.parent.parent.parent == root and path.parent.name == "summary" and path.name == "report.json",
            "Expected a registered T7 development report")
    from tickmark import t7_roster
    calendar = t7_roster.load(pipeline.LAYOUT.data)
    budget = QueryBudget(max_bytes=20 << 20, max_requests=64, max_retries=2)
    def query(url, day, expected):
        digests = {"AAPL": expected} if isinstance(expected, str) else expected
        return query_day(url, day, sorted(digests), budget=budget, expected_sha256=digests)
    verified = audit(path, query, members_at=calendar.members_at)
    dest = safe_child(path.parent.parent, "query-audit.json")
    storage.atomic_write(dest, verified)
    print(json.dumps({"receipt": str(dest), "status": verified["status"], "counts": verified["counts"],
                      "paired": verified["paired"], "source_member_checks": len(verified["official_source_checks"])},
                     ensure_ascii=True))


if __name__ == "__main__":
    main()

