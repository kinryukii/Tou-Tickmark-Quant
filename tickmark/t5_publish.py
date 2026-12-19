"""Publish validated T5-specific review rows in DATA/T5. Shared inputs stay in place."""
import hashlib
import os
from contextlib import ExitStack
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import storage, t5_data
from .t5_oof import OOFJoin
from .data import HARD_STOP, _day
from .layout import safe_child


def _commit_file(source, destination, sha):
    try:
        if os.name == "nt":
            os.rename(source, destination)  # Windows fails atomically if the target already exists.
        else:
            os.link(source, destination)
    except FileExistsError:
        if storage.file_hash(destination) != sha:
            raise ValueError("Conflicting frozen T5 file: " + str(destination))


def calendar_receipt(directory):
    ref = storage.read(safe_child(directory, "calendar-reference.json"))
    rel = Path(ref["path"])
    if (len(rel.parts) != 4 or rel.parts[0] != "reconstruction"
            or rel.parts[2:] != ("clock", "review-calendar.json")):
        raise ValueError("Unexpected T5 clock receipt reference")
    path = safe_child(directory, *rel.parts)
    if storage.file_hash(path) != ref["sha256"]:
        raise ValueError("T5 clock receipt changed")
    return storage.read(path)


def _promote_historical(root, final, stage, new, previous):
    lock = safe_child(root, ".historical-review-publish.lock")
    with lock.open("x"):
        pass
    try:
        current = storage.read(final)
        if current == new:
            return
        if current != previous:
            raise ValueError("T5 active delivery changed while the replacement was being built")
        version = previous["version"]
        if not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError("Invalid T5 predecessor version")
        archive = safe_child(root, "reconstruction", version, "review-release")
        storage.publish(archive, lambda folder: storage.write(folder / final.name, previous))
        if storage.read(safe_child(archive, final.name)) != previous:
            raise ValueError("Archived T5 predecessor failed verification")
        os.replace(stage, final)
    finally:
        lock.unlink()


def publish_reviews(project, rows_factory, *, version, sources, upstream, upstream_deliveries, domain_bounds, population_id,
                    expected_rows, historical_rules=None, scope="development", supersedes_delivery=None):
    """Freeze all scheduled holding reviews in order. domain_bounds are UTC date bounds
    for every source timestamp, label endpoint and receipt knowledge in the delivery.
    expected_rows also includes last-session reviews for which no next date is available.
    """
    first, last, known, cutoff = map(_day, domain_bounds)
    if not first <= last <= known < cutoff <= HARD_STOP or not version or not population_id or expected_rows < 1:
        raise ValueError("Invalid T5 release population, bounds or cutoff")
    if set(upstream) != set(t5_data.TARGETS) or any(not upstream[k] for k in upstream):
        raise ValueError("All three frozen upstream runs are required")
    if any(not isinstance(sources.get(k), str) or not sources[k].strip() for k in t5_data.SOURCES):
        raise ValueError("Missing T5 source identity")
    if scope not in ("development", "engineering"):
        raise ValueError("Unknown T5 publish scope")
    shared = project.data if scope == "development" else project.path("training", scope, "fixtures", "t5-source")
    root = safe_child(shared, "T5")
    clock = calendar_receipt(root)
    if clock["source_identity"] != sources["calendar"] or cutoff > clock["exclusive_cutoff"]:
        raise ValueError("T5 calendar identity or cutoff mismatch")
    parts = t5_data.shared_calendar_parts(shared, clock["shared_calendar"], cutoff)
    if storage.digest([x for x, _ in parts]) != sources["calendar"]:
        raise ValueError("Effective T5 calendar changed")
    historical = historical_rules is not None
    manifest = dict(schema=1, kind="real" if scope == "development" else "synthetic", version=version, exclusive_cutoff=cutoff, sources=sources,
                    upstream=upstream, upstream_deliveries=upstream_deliveries, shared_calendar=clock["shared_calendar"], population_id=population_id,
                    expected_reviews=expected_rows, bounds=[first, last, known],
                    evidence_mode="historical_rules" if historical else "certified",
                    label_version=t5_data.HISTORICAL_LABEL_VERSION if historical else t5_data.LABEL_VERSION)
    if historical:
        if not isinstance(historical_rules, dict) or not historical_rules:
            raise ValueError("Historical reviews require frozen replay rules")
        manifest["historical_rules"] = historical_rules
    directory = safe_child(root, "training-input", "t5_reviews")
    final = safe_child(root, t5_data.HISTORICAL_MANIFEST if historical else t5_data.MANIFEST)
    spec_id = storage.digest(manifest)
    predecessor_manifest = None
    if final.exists():
        saved = storage.read(final)
        if all(saved.get(k) == v for k, v in manifest.items()):
            for part in saved["partitions"]:
                if storage.file_hash(safe_child(root, part["path"])) != part["sha256"]:
                    raise ValueError("Published review partition failed integrity")
            return saved
        if not historical or scope != "development" or storage.digest(saved) != supersedes_delivery:
            raise ValueError("A different frozen T5 delivery already occupies this mode")
        predecessor_manifest = saved
    elif supersedes_delivery is not None:
        raise ValueError("The T5 delivery to supersede is missing")
    recipe = safe_child(root, "reconstruction", spec_id, "review-recipe")
    storage.publish(recipe, lambda tmp: storage.write(tmp / "registration.json", manifest))
    if storage.read(safe_child(recipe, "registration.json")) != manifest:
        raise ValueError("T5 review registration mismatch")
    sessions, successor = t5_data._calendar(parts, sources["calendar"])
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    kept = omitted = 0
    previous = None
    seen = set()
    header = dict(role="t5_reviews", first=first, last=last, last_knowledge_date=known)
    with ExitStack() as stack:
        oof = stack.enter_context(OOFJoin(project, scope, run_ids=upstream,
                                          delivery_ids=upstream_deliveries, cutoff=cutoff,
                                          historical_replay=historical))
        scratch = Path(stack.enter_context(TemporaryDirectory(dir=directory, prefix=".pending-")))
        partfile = scratch / "current.jsonl"
        digest = hashlib.sha256()
        def finish(stream):
            value = digest.hexdigest()
            name = f"{first}_{last}_{known}__{value}.jsonl"
            stream.close()
            os.rename(partfile, scratch / name)
            outputs.append(dict(header, path=(Path("training-input") / "t5_reviews" / name).as_posix(), sha256=value))
        stream = partfile.open("wb")
        try:
            for row in rows_factory(oof):
                decision = t5_data._review_timestamp(row["decision_at"])
                if previous is not None and decision < previous:
                    raise ValueError("T5 review population is unordered")
                if decision != previous:
                    seen.clear()
                    if stream.tell() >= t5_data.SMALL_PARTITION_BYTES:
                        finish(stream)
                        stream = partfile.open("wb")
                        digest = hashlib.sha256()
                previous = decision
                key = (row["state"]["account_id"], row["asset"])
                if key in seen:
                    raise ValueError("Duplicate T5 holding in a decision cross-section")
                seen.add(key)
                if row["session"] not in successor:
                    if (row["session"] not in sessions or row["session"] != decision.date().isoformat()
                            or row.get("paths") is not None or row["label_missing_reason"] != "no_next_session_in_delivery"):
                        raise ValueError("Invalid terminal-boundary review")
                    omitted += 1
                    continue
                expected_oof = oof.lookup(decision, market=row["market"], sector=row["sector"], asset=row["asset"])
                if row["oof"] != expected_oof:
                    raise ValueError("T5 projection differs from its registered upstream OOF")
                t5_data._project(row, header, manifest, sessions, successor, spec_id)
                line = storage.encode(row) + b"\n"
                stream.write(line)
                digest.update(line)
                kept += 1
            if kept + omitted != expected_rows or not kept:
                raise ValueError("T5 holding population disagrees with the frozen review census")
            if stream.tell():
                finish(stream)
        finally:
            stream.close()
        manifest.update(partitions=outputs, reviews_with_endpoint=kept, reviews_without_next_session=omitted)
        for part in outputs:
            name = Path(part["path"]).name
            _commit_file(scratch / name, safe_child(directory, name), part["sha256"])
        stage = scratch / "release.json"
        storage.write(stage, manifest)
        if predecessor_manifest is None:
            _commit_file(stage, final, storage.file_hash(stage))
        else:
            _promote_historical(root, final, stage, manifest, predecessor_manifest)
    return manifest
