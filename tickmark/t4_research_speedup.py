"""Register, verify, and apply ten measured T4 execution experiments."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from pathlib import Path
from math import isfinite
import json

from . import pipeline, storage, t4_data, t4_research_resume as resume

_BASE_REVISION = resume._revision


def _report_path(identity):
    if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("T4 execution experiments must be referenced by SHA-256")
    return pipeline.LAYOUT.path("analysis", "engineering", "t4", "ten-experiments", identity)


def _records(raw):
    if not isinstance(raw, list) or [row["round"] for row in raw] != list(range(1, 11)):
        raise ValueError("T4 requires ten ordered, distinct acceleration experiments")
    if len({row["name"] for row in raw}) != 10:
        raise ValueError("T4 acceleration experiments must cover distinct hypotheses")
    for row in raw:
        times = (row["baseline_s"], row["candidate_s"])
        if (any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in times)
                or type(row["parity"]) is not bool or not str(row["reason"]).strip()
                or row["decision"] not in ("accept", "reject")):
            raise ValueError(f"Invalid benchmark record for experiment {row['round']}")
        if row["decision"] == "accept" and (not row["parity"] or times[1] >= times[0]):
            raise ValueError(f"Experiment {row['round']} cannot be enabled without an equivalent speedup")
    return raw


def _register(path):
    measurements = _records(storage.read(path))
    identity = storage.digest(measurements)
    target = _report_path(identity)
    storage.publish(target, lambda stage: storage.write(stage / "experiments.json", measurements))
    if _read(identity) != measurements:
        raise ValueError("T4 experimental measurements changed after registration")
    return identity


def _read(identity):
    rows = _records(storage.read(_report_path(identity) / "experiments.json"))
    if storage.digest(rows) != identity:
        raise ValueError("T4 experimental measurement hash mismatch")
    return rows


def _revision(identity, accepted, packages):
    old = _BASE_REVISION()
    return {**old, "ten_experiments": identity, "enabled_experiments": list(accepted),
            "second_execution_implementation": pipeline._implementation("t4_research_speedup", *packages)}


@contextmanager
def _enabled(identity, rows):
    accepted = tuple(row["round"] for row in rows if row["decision"] == "accept")
    sources = []
    changes = []
    with ExitStack() as stack:
        if 10 in accepted:
            from . import t4_speed_batch_window
            cache = stack.enter_context(t4_speed_batch_window.AdjacentCache())
            sources.append("t4_speed_batch_window")
            changes.append((resume, "_working_cache", cache.context))
        if set(accepted) & {1, 2, 3}:
            from . import t4_research_fast_fit
            configured = t4_research_fast_fit.install(extra_jobs=2 if 1 in accepted else 1,
                                                       duplicate_heads=2 in accepted,
                                                       histogram_bins=3 in accepted)
            if not configured:
                raise ValueError("T4 tree optimizations require the reviewed sklearn version")
            sources.append("t4_research_fast_fit")
            stack.callback(t4_research_fast_fit.install)
        if set(accepted) & {4, 5, 6, 8, 9}:
            from . import t4_research_ten_hooks as hooks
            sources.append("t4_research_ten_hooks")
            if set(accepted) & {4, 5, 6}:
                from . import t4_sequence_accel
                sources.append("t4_sequence_accel")
                if 4 in accepted:
                    bank = hooks.SequenceScoring()
                    changes.extend(((resume, "_load_prior_models", bank.load), (resume, "_scores", bank.scoring)))
                if 5 in accepted:
                    changes.append((resume.research.sequence.SequenceModel, "predict", hooks.sequence_prediction))
                if 6 in accepted:
                    changes.append((resume.research, "_teacher_wait", t4_sequence_accel.remaining_teacher_wait))
            if 8 in accepted:
                from . import t4_research_fast_score
                sources.append("t4_research_fast_score")
                original_report = resume.research._report

                def report(ledgers, calendar):
                    with hooks.temporary(resume.research, "_report", original_report):
                        return t4_research_fast_score.report(ledgers, calendar)

                changes.append((resume.research, "_report", report))
            if 9 in accepted:
                sources.append("t4_research_fast_settle")
                writer = hooks.batch_record_day(resume.research._record_day)
                changes.append((resume.research, "_record_day", writer))
        changes.append((resume, "_revision", lambda: _revision(identity, accepted, sources)))
        restore = []
        try:
            for module, name, replacement in changes:
                restore.append((module, name, getattr(module, name)))
                setattr(module, name, replacement)
            yield accepted
        finally:
            for module, name, original in reversed(restore):
                setattr(module, name, original)


def _integration_path(identity, revision):
    return _report_path(identity) / "integrated" / storage.digest(revision)


def _verify_integration(identity, accepted):
    revision = resume._revision()
    path = _integration_path(identity, revision) / "receipt.json"
    receipt = storage.read(path)
    expected = {"revision": revision, "accepted": list(accepted), "status": "verified"}
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError("T4 needs a matching, accepted integration receipt")
    if (8 in accepted and not receipt.get("report_same") or
            (4 in accepted or 9 in accepted) and not receipt.get("ledger_same")):
        raise ValueError("T4 integrated replay and scoring equivalence failed")
    return receipt


def _check(data, gate):
    identity, design = resume._frozen(gate)
    resume._read_acceptance(resume._revision())
    training = pipeline.LAYOUT.path("training", "development", "t4", "research", identity)
    results = pipeline.LAYOUT.path("results", "development", "t4", "research", identity)
    calendar = resume._admitted_dates(data, gate, design["protocol"])
    prior, ledgers, _, _ = resume._restore(training, results, calendar)
    return {"safe_prefix": len(prior), "complete_ledgers": len(ledgers),
            "first_unfinished": calendar[len(prior)] if len(prior) < len(calendar) else None}


def run(action, *, input_file=None, benchmark=None):
    identity = _register(input_file) if action == "acceptance" else benchmark
    records = _read(identity)
    with _enabled(identity, records) as accepted:
        if action == "acceptance":
            from . import t4_research_ten_hooks as hooks

            result = resume._verify_engineering()
            revision = resume._revision()
            integrated = hooks.verify_published(accepted, resume.research._report)
            state = {"revision": revision, "accepted": list(accepted), "status": "verified", **integrated}
            path = _integration_path(identity, revision)
            storage.publish(path, lambda stage: storage.write(stage / "receipt.json", state))
            _verify_integration(identity, accepted)
            result.update(benchmark=identity, enabled=list(accepted), experiments=len(records),
                          integration=str(path / "receipt.json"), **integrated)
        else:
            data = pipeline.LAYOUT.data
            gate = t4_data.preflight(data, pipeline.CUTOFF, historical_replay=True)
            if not gate["ready"]:
                raise ValueError("Admitted T4 data is not ready")
            _verify_integration(identity, accepted)
            result = _check(data, gate) if action == "check" else resume._continue(data, gate)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acceptance", "check", "resume"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--benchmark")
    args = parser.parse_args()
    if args.action == "acceptance" and (args.input is None or args.benchmark is not None):
        parser.error("acceptance requires --input pointing to the ten engineering measurements")
    if args.action != "acceptance" and (args.benchmark is None or args.input is not None):
        parser.error("check and resume require the accepted --benchmark identity")
    result = run(args.action, input_file=args.input, benchmark=args.benchmark)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
