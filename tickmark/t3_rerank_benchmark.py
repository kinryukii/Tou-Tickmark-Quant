"""Measure the frozen T3 rerank kernel on deterministic synthetic inputs."""

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .resources import JobMeter
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tickmark.resources import JobMeter


PEER_GROUPS = 10
ROWS_PER_GROUP = 50
MODES = {"frozen": False, "blend": True}


def _fixture(days):
    generator = random.Random(3895)
    size = PEER_GROUPS * ROWS_PER_GROUP
    dates = []
    for day in range(days):
        ranks = list(range(1, size + 1))
        generator.shuffle(ranks)
        groups = []
        for industry in range(PEER_GROUPS):
            first = industry * ROWS_PER_GROUP
            candidates = []
            for index in range(first, first + ROWS_PER_GROUP):
                equal = generator.randint(-30, 30)
                learned = equal + generator.randint(-6, 6)
                # Include both common preferences and markedly different rankings.
                rff = (equal + generator.randint(-8, 8) if (day + industry) % 3
                       else generator.randint(-30, 30))
                scores = tuple(
                    None if generator.randrange(29) == 0 else score / 100
                    for score in (equal, learned, rff)
                )
                candidates.append((f"asset-{index:04d}", ranks[index], *scores))
            groups.append(tuple(candidates))
        dates.append(tuple(groups))
    return tuple(dates)


def _digest(selections, *, days):
    digest = hashlib.sha256()
    count = 0
    for count, day in enumerate(selections, 1):
        if len(day) != PEER_GROUPS:
            raise ValueError(f"Unexpected peer-group count on synthetic day {count}")
        digest.update(json.dumps(day, separators=(",", ":")).encode("ascii"))
        digest.update(b"\n")
    if count != days:
        raise ValueError(f"Expected {days} synthetic decision days, received {count}")
    return digest.hexdigest()


def _worker(stage, days, repeats):
    meter = JobMeter()
    from tickmark import t3_rerank_kernel as kernel

    dates = _fixture(days)
    timings = {name: [] for name in MODES}
    combined = []
    for _ in range(repeats):
        total = 0.0
        for name, blend in MODES.items():
            before = time.perf_counter()
            for _selection in kernel.solve(iter(dates), stage, blend=blend):
                pass
            duration = time.perf_counter() - before
            timings[name].append(duration)
            total += duration
        combined.append(total)
    resources = meter.snapshot()
    digests = {
        name: _digest(kernel.solve(iter(dates), stage, blend=blend), days=days)
        for name, blend in MODES.items()
    }
    return dict(
        stage=stage, optimization=kernel.STAGES[stage], median_seconds=statistics.median(combined),
        timed_seconds=combined, median_seconds_by_mode={
            name: statistics.median(durations) for name, durations in timings.items()
        }, resources=resources, digests=digests,
    )


def benchmark(*, days=20, repeats=5):
    """Verify frozen choices and compare cumulative stages in fresh processes."""
    if days < 1 or repeats < 1:
        raise ValueError("Expected positive decision-day and repetition counts")
    from tickmark import t3_rerank_kernel as kernel

    script = str(Path(__file__).resolve())
    rounds = []
    for stage in range(len(kernel.STAGES)):
        run = subprocess.run(
            [sys.executable, "-B", script, "--worker", str(stage), "--days", str(days),
             "--repeats", str(repeats)], capture_output=True, text=True,
        )
        if run.returncode:
            raise RuntimeError(f"Rerank benchmark stage {stage} failed: {run.stderr.strip()}")
        report = json.loads(run.stdout)
        if rounds and report["digests"] != rounds[0]["digests"]:
            raise ValueError(f"Synthetic frozen selections differ from the reference at stage {stage}")
        if not report["resources"].get("job_peak_commit_bytes"):
            reason = report["resources"].get("measurement_error", "missing peak commit")
            raise RuntimeError(f"Job memory measurement failed for stage {stage}: {reason}")
        rounds.append(report)

    baseline = rounds[0]
    for report in rounds:
        report["elapsed_ratio"] = report["median_seconds"] / baseline["median_seconds"]
        report["peak_commit_ratio"] = (
            report["resources"]["job_peak_commit_bytes"] / baseline["resources"]["job_peak_commit_bytes"]
        )
        report["elapsed_commit_product"] = report["elapsed_ratio"] * report["peak_commit_ratio"]
    selected = min(rounds, key=lambda report: report["elapsed_commit_product"])
    return dict(
        kind="synthetic_t3_frozen_rerank_benchmark", decision_days=days, peer_groups=PEER_GROUPS,
        candidate_rows_per_day=PEER_GROUPS * ROWS_PER_GROUP, repetitions=repeats,
        selected_stage=selected["stage"], rounds=rounds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.worker is None:
        report = benchmark(days=arguments.days, repeats=arguments.repeats)
    else:
        report = _worker(arguments.worker, arguments.days, arguments.repeats)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
