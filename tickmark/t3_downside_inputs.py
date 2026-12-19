"""Admit and align frozen T3 forecasts, stock outcomes, and ex-ante volatility."""

from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from pathlib import Path
from statistics import pstdev

from . import data, methods, storage, t3_direction, t3_expanded_input
from . import t3_own_calibration as prior
from . import t3_own_two_stage as base
from .layout import safe_child
from .t3_direction_evaluation import _probabilities


SOURCE_RUN = "b8ea1b0ea9a13f84e5c7374aca7bef43156fcc7ff126cc43a66aee06416393c9"
DIRECTION_RUN = "0490edd77e9ff8e7b4cc4c0f55a2bf85f8d9284a2e42fabb23bad4aa63b8f1e3"
DIRECTION_METHODS = ("base_logistic", "enhanced_logistic")
SAMPLE_KEY = base.KEY
VOL_NAMES = ("sd20", "ewma20", "sd60")
EWMA_DECAY = 0.94
EWMA_WEIGHTS = tuple(EWMA_DECAY ** age for age in reversed(range(20)))


@dataclass(frozen=True)
class Admission:
    source_report: Path
    source_path: Path
    source: dict
    cutoff: str
    limit: str
    upstream: tuple
    inventory: dict
    direction_report: Path
    direction_folds: tuple
    spec: dict


def admit(layout, cutoff, source_run=SOURCE_RUN, direction_run=DIRECTION_RUN):
    """Check receipt identities and bounds before any prediction or price payload is read."""
    report_path, source_path, source, limit, upstream = prior._admit(layout, cutoff, source_run)
    source_cutoff = source["cutoff_exclusive"]
    inventory = t3_expanded_input.inventory(layout.data, source_cutoff)
    if inventory != source["delivery"]["input_inventory"]:
        raise ValueError("The historical price inventory differs from the frozen two-stage delivery")
    if not source_path.is_file() or str(source_path) not in source["artifact_sha256"]:
        raise ValueError("The frozen two-stage receipt lacks a development OOF artifact")
    if len(direction_run) != 64 or any(c not in "0123456789abcdef" for c in direction_run):
        raise ValueError("Expected the 64-character frozen direction identity")
    direction_path = layout.path("analysis", "development", "t3", "direction", direction_run, "report.json")
    direction = storage.read(direction_path)
    if (direction["status"] != "complete" or direction["design"] != t3_direction.DESIGN
            or direction["data_id"] != source["delivery"]["delivery_id"]
            or methods._utc(direction["cutoff"], cutoff=True) > limit):
        raise ValueError("The direction run does not share the stated frozen development delivery")
    training = layout.path("training", "development", "t3", "direction", direction_run)
    if direction["training_model_store"] != str(training):
        raise ValueError("The direction receipt has a different model store")
    folds = []
    fold_ids = {}
    for number in range(1, direction["fold_count"] + 1):
        name = f"fold-{number:04}"
        receipt = safe_child(training, name, "receipt.json")
        predictions = safe_child(training, name, "predictions.jsonl")
        if not predictions.is_file():
            raise ValueError(f"Missing frozen direction predictions for {name}")
        fold_ids[name] = storage.file_hash(receipt)
        folds.append((name, receipt, predictions))
    spec = {
        "cutoff_exclusive": limit.isoformat(), "two_stage_run": source_run,
        "two_stage_report_sha256": storage.file_hash(report_path),
        "two_stage_oof_sha256": source["artifact_sha256"][str(source_path)],
        "frozen_ab_oof": base.BASE_RUN, "frozen_ab_refit": base.BASE_FINAL,
        "price_inventory": inventory, "price_delivery": source["delivery"]["delivery_id"],
        "direction_run": direction_run, "direction_report_sha256": storage.file_hash(direction_path),
        "direction_fold_receipts_sha256": fold_ids, "direction_methods": DIRECTION_METHODS,
        "source_modules_sha256": {module.__name__: storage.file_hash(module.__file__) for module in
                                  (data, t3_expanded_input, prior, base, t3_direction)},
    }
    return Admission(report_path, source_path, source, source_cutoff, limit.isoformat(), upstream,
                     inventory, direction_path, tuple(folds), spec)


def _adjacent_returns(prices, asset, days, i, lookback, decision):
    if i < lookback:
        raise LookupError("insufficient history")
    bars = [data._asof(prices, asset, day, decision) for day in days[i - lookback:i + 1]]
    if not all(b["tri_segment"] == bars[-1]["tri_segment"] for b in bars):
        raise LookupError("noncomparable contiguous return segments")
    return [data.total_return(before["tri_close"], after["tri_close"])
            for before, after in zip(bars, bars[1:])]


def estimate_volatility(prices, asset, days, i, decision):
    """Population SD20, EWMA20 RMS, and SD60 using adjacent completed total returns."""
    try:
        sixty = _adjacent_returns(prices, asset, days, i, 60, decision)
        recent = sixty[-20:]
        long = pstdev(sixty)
    except LookupError:
        recent = _adjacent_returns(prices, asset, days, i, 20, decision)
        long = None
    short = pstdev(recent)
    ewma = sqrt(fsum(weight * value ** 2 for weight, value in zip(EWMA_WEIGHTS, recent, strict=True))
                / fsum(EWMA_WEIGHTS))
    return (short, ewma, short if long is None else long), long is None


def _attach_direction(admission, indexed, coverage):
    previous = ""
    seen = set()
    for name, receipt_path, predictions in admission.direction_folds:
        if storage.file_hash(receipt_path) != admission.spec["direction_fold_receipts_sha256"][name]:
            raise ValueError("Frozen direction fold receipt changed after registration")
        receipt = storage.read(receipt_path)
        start = base._clock(receipt["start"])
        if not previous < start < admission.limit:
            raise ValueError("Direction fold origins are not strictly ordered within development")
        previous = start
        if storage.file_hash(predictions) != receipt["predictions_sha256"]:
            raise ValueError("Frozen direction fold predictions failed checksum verification")
        n_rows = 0
        for prediction in storage.read_lines(predictions):
            n_rows += 1
            sample = prediction["sample_id"]
            row = indexed.get(sample)
            if row is None:
                continue
            if sample in seen or not start <= row["sample"][2] < admission.limit:
                raise ValueError("Direction forecasts have duplicate or ineligible decision clocks")
            seen.add(sample)
            for method in DIRECTION_METHODS:
                fields = prediction["direction_predictions"].get(method, {})
                p = _probabilities(fields.get("probabilities"))
                if p is not None:
                    row["three_class"][method] = p[0]
                    coverage[f"common_with_{method}"] += 1
        if n_rows != receipt["n_validation"]:
            raise ValueError("Direction predictions failed fold coverage verification")
    coverage["common_in_direction_roster"] = len(seen)


def load(layout, admission):
    """Build the frozen paired residual panel once, including admissible supplemental labels."""
    for path, field in ((admission.source_report, "two_stage_report_sha256"),
                        (admission.direction_report, "direction_report_sha256")):
        if storage.file_hash(path) != admission.spec[field]:
            raise ValueError("Frozen development provenance changed after registration")
    limit = methods._utc(admission.limit)
    rows, missing, peers, coverage = prior._load(admission.source_path, admission.source, limit,
                                                 admission.upstream)
    coverage["original_frozen_own_oof"] = len(rows)
    loaded, delivery = t3_expanded_input.load(layout.data, admission.cutoff,
                                               expected_inventory=admission.inventory,
                                               include_unclassified=True)
    if delivery["delivery_id"] != admission.spec["price_delivery"]:
        raise ValueError("Rebuilt price input differs from the source of both frozen models")
    rows.extend(prior._supplement(layout, admission.source, admission.inventory, missing, peers,
                                  coverage, limit, loaded_delivery=(loaded, delivery)))
    _, cutoff, sessions, _, prices = loaded
    if cutoff != admission.cutoff:
        raise ValueError("Expanded price clock differs from the frozen source cutoff")
    days = tuple(sorted(sessions))
    indexes = {day: i for i, day in enumerate(days)}
    output = {}
    rejected = Counter()
    for source in sorted(rows, key=lambda row: (row["sample"][2], row["sample"][0])):
        sample = tuple(source["sample"])
        sample_id, asset, decision, entry, end, industry = sample
        day = source["day"]
        i = indexes[day]
        if (i + 5 >= len(days) or not source["origin"] <= decision < entry <= end <= source["maturity"] < admission.limit
                or (decision, entry, end) != tuple(map(base._clock, (sessions[day][2],
                                                                    sessions[days[i + 1]][0],
                                                                    sessions[days[i + 5]][1])))
                or sample_id != f"T3|{asset}|{sessions[day][2]}|{industry}"):
            raise ValueError("Paired own-return row violates frozen sample interval or identity")
        if sample_id in output:
            raise ValueError("Duplicate frozen own-return forecast")
        try:
            volatility, fallback = estimate_volatility(prices, asset, days, i, sessions[day][2])
        except LookupError as exc:
            rejected[str(exc).partition(":")[0]] += 1
            continue
        two_stage, _, peer = source["forecasts"]
        if not all(map(isfinite, (source["own"], peer, two_stage, *volatility))):
            raise ValueError("Admitted own-return prediction, outcome or volatility is non-finite")
        coverage["sd60_fallback_to_sd20"] += fallback
        output[sample_id] = dict(sample=sample, day=day, maturity=source["maturity"], origin=source["origin"],
                                 fold=source["fold"], own=source["own"],
                                 centers=(peer, two_stage), volatility=volatility, three_class={})
    if not output:
        raise ValueError("No frozen T3 residuals have an admissible volatility estimate")
    _attach_direction(admission, output, coverage)
    return list(output.values()), {**coverage, "calendar": days, "eligible_residuals": len(output),
                                    "unavailable_volatility": dict(rejected),
                                    "first_maturity": min(row["maturity"] for row in output.values()),
                                    "last_maturity": max(row["maturity"] for row in output.values())}
