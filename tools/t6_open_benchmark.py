"""Compare the three T6 opening diagnostic optimizations on a synthetic candidate panel."""
import argparse
from bisect import bisect_left
import hashlib
import json
from random import Random
from statistics import median
import subprocess
import sys
from time import perf_counter

from tickmark import pipeline, storage, t6_open_history as opening
from tickmark.resources import JobMeter


NAMES = ("baseline", "reuse_adjacent_pairs", "rolling_ordered_window", "stream_security_blocks")
DAYS = 250
SECURITIES = 300
START = 35


def _input(asset):
    rng = Random(asset)
    versions, opens = [], list(range(0, DAYS * 16, 16))
    for i, clock in enumerate(opens):
        base = 90 + i / 100
        if rng.random() < .08:
            versions.append([])
            continue
        ratio = 2 if i == 128 and asset % 7 == 0 else 1
        row = {"published_at": clock + 9, "open": base * (1 + rng.uniform(-.06, .10)) / ratio,
               "close": base * (1 + rng.uniform(-.04, .05)) / ratio, "split_ratio": ratio}
        revisions = [row]
        if rng.random() < .10:
            revisions.append({**row, "published_at": clock + 36, "close": row["close"] * 1.015})
        versions.append(revisions)
    return versions, opens


def _brute(versions, opens):
    stamps = [[v["published_at"] for v in sequence] for sequence in versions]

    def prior(j, clock):
        k = bisect_left(stamps[j], clock)
        return versions[j][k - 1] if j >= 0 and k else None

    for i, clock in enumerate(opens):
        pairs = [opening.signed_gap(prior(j - 1, clock), prior(j, clock))
                 for j in range(max(1, i - opening.LOOKBACK), i)]
        yield opening.summarize(sorted(p for p in pairs if p is not None), pairs[-opening.STALE_SESSIONS:]), prior(i - 1, clock)


def _cached_pairs(versions, opens):
    pairs = [None] * len(versions)
    for i, visible, changed in opening._revision_sweep(versions, opens):
        lower = max(1, i - opening.LOOKBACK)
        changed.add(i - 1)
        for j in changed:
            if lower <= j < i:
                pairs[j] = opening.signed_gap(visible[j - 1], visible[j])
        recent = pairs[lower:i]
        yield (opening.summarize(sorted(p for p in recent if p is not None), recent[-opening.STALE_SESSIONS:]),
               visible[i - 1] if i else None)


def _rows(mode):
    strategy = (_brute, _cached_pairs, opening.thresholds, opening.thresholds)[mode]
    for asset in range(SECURITIES):
        versions, opens = _input(asset)
        for i, (threshold, previous) in enumerate(strategy(versions, opens)):
            if i >= START:
                yield opening.diagnose(asset, i, opens[i], opens[i] + 8, threshold, previous, versions[i])


def _worker(mode):
    meter = JobMeter()
    rows = _rows(mode)
    if mode < 3:
        rows = list(rows)
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        digest.update(storage.encode(row))
        count += 1
    return {"rows": count, "output_sha256": digest.hexdigest(), **meter.snapshot()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=int, choices=range(len(NAMES)))
    cli.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3))
    args = cli.parse_args()
    if args.worker is not None:
        print(json.dumps(_worker(args.worker)))
        return
    measurements = {name: [] for name in NAMES}
    start = perf_counter()
    for _ in range(args.repeats):
        for i, name in enumerate(NAMES):
            out = subprocess.check_output([sys.executable, "-B", "-m", "tools.t6_open_benchmark", "--worker", str(i)],
                                          cwd=pipeline.LAYOUT.source, text=True)
            measurements[name].append(json.loads(out))
    samples = [row for group in measurements.values() for row in group]
    if len({(r["rows"], r["output_sha256"]) for r in samples}) != 1:
        raise ValueError("At least one optimization changed the synthetic diagnostic output")
    peak = "job_peak_commit_bytes" if all("job_peak_commit_bytes" in row for row in samples) else "process_peak_working_set_bytes"
    report = {"scope": "synthetic_opening_diagnostic_kernel_including_result_consumption",
              "assets": SECURITIES, "sessions": DAYS, "rows": samples[0]["rows"],
              "output_sha256": samples[0]["output_sha256"], "peak_metric": peak,
              "benchmark_elapsed_s": round(perf_counter() - start, 2),
              "rounds": {name: {"median_s": median(r["elapsed_s"] for r in group),
                                "median_peak_bytes": median(r[peak] for r in group), "samples": group}
                         for name, group in measurements.items()}}
    path = pipeline.LAYOUT.path("results", "engineering", "t6", "daily-risk", "opening-benchmark",
                                storage.digest(report) + ".json")
    storage.atomic_write(path, report)
    print(json.dumps({"report": str(path), "rows": report["rows"], "peak_metric": peak,
                      "rounds": {name: {k: v for k, v in values.items() if k != "samples"}
                                 for name, values in report["rounds"].items()}}, indent=2))


if __name__ == "__main__":
    main()
