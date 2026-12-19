"""Process-local hooks for the accepted T4 execution kernels."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip

import numpy as np

from . import pipeline, storage
from . import t4_research as research
from . import t4_research_resume as resume
from . import t4_sequence_accel as sequence_fast
from . import t4_research_fast_settle as settle_fast


@contextmanager
def temporary(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield original
    finally:
        setattr(module, name, original)


def sequence_prediction(model, x, _assets, sequence):
    import torch

    engine = research.sequence
    x, sequence, ready = engine._inputs(x, sequence)
    output = np.full((len(x), len(engine.TARGET_SCALE)), np.nan, dtype=np.float32)
    if not ready.any():
        return output
    core = model._cpu_model
    with torch.inference_mode():
        for part in sequence_fast.sequence_slices(ready, engine.MINIBATCH):
            values = core(torch.from_numpy(x[part] * engine.STATIC_SCALE), torch.from_numpy(sequence[part]))
            output[part] = values.numpy() * engine.TARGET_SCALE
    output[:, 1::2] = np.clip(output[:, 1::2], 0, 1)
    return output


class SequenceScoring:
    """Reuse one candidate sequence chunk across both active forecasting rounds."""

    def __init__(self):
        self._load = resume._load_prior_models
        self._scores = resume._scores
        self._score_arm = research._score_arm
        self._active = None
        self._bank_block = None
        self._bank = {}

    def load(self, *args, **kwargs):
        fits = self._load(*args, **kwargs)
        self._active = fits
        self._bank_block = None
        self._bank.clear()
        return fits

    def scoring(self, block, fits):
        known = self._active and any(fits is value for value in self._active.values())
        parents = list(self._active.values()) if known else [fits]
        reuse = known and self._bank_block is block
        if not reuse:
            models = {id(pair): pair for parent in parents for arm, (pair, _) in parent.items()
                      if arm in research.SEQUENCE_ARMS}
            self._bank = sequence_fast.score_sequence_bank(block, models, research._sequences,
                                                            chunk_size=research.CHUNK)
            self._bank_block = block if known else None

        def lookup(arm, paired_models, observations):
            if arm in research.SEQUENCE_ARMS and observations is block and id(paired_models) in self._bank:
                return self._bank[id(paired_models)]
            return self._score_arm(arm, paired_models, observations)

        with temporary(research, "_score_arm", lookup):
            return self._scores(block, fits)


def batch_record_day(original):
    def record(path, day, plans, forecasts, mode, calibration):
        traces, scalar = research.replay.trace, research.replay.settle
        current = None
        starts = set()
        settled = {}

        def remember(plan, *args, **kwargs):
            nonlocal current
            if plan is not current:
                current = plan
                starts.clear()
                settled.clear()
            result = traces(plan, *args, **kwargs)
            starts.add(result["start"])
            return result

        def settlement(plan, start, stress=False):
            if plan is not current or start not in starts or len(starts) < 2:
                return scalar(plan, start, stress=stress)
            if stress not in settled:
                # The benchmarked batch planner retains its own frozen scalar
                # fallback for extreme volumes, halts, and fallback cases.
                with temporary(research.replay, "settle", scalar):
                    settled[stress] = settle_fast.settle_many(plan, starts, stress=stress)
            return settled[stress][start]

        with temporary(research.replay, "trace", remember), temporary(research.replay, "settle", settlement):
            return original(path, day, plans, forecasts, mode, calibration)

    return record


def verify_published(accepted, original_report):
    """Check the integrated replay and report against fixed synthetic output."""
    fixture = pipeline.LAYOUT.path("training", "engineering", "fixtures",
                                  "t4-" + storage.file_hash(research.t4_fixture.__file__)[:16])
    admitted = research.t4_data.preflight(fixture, pipeline.CUTOFF)
    identity, design = resume._frozen(admitted, mode="engineering")
    protocol = design["protocol"]
    training = pipeline.LAYOUT.path("training", "engineering", "t4", "research", identity)
    results = pipeline.LAYOUT.path("results", "engineering", "t4", "research", identity)
    history = pipeline.LAYOUT.path("analysis", "engineering", "t4", "research", identity)
    days = resume._admitted_dates(fixture, admitted, protocol)
    _, ledgers, _, _ = resume._restore(training, results, days)
    verified = {}
    if 8 in accepted:
        calendar = [day for day in days if day >= ledgers[0].name]
        baseline = storage.read(history / "report.json")["assessment"]
        same = storage.encode(baseline) == storage.encode(original_report(ledgers, calendar))
        if not same:
            raise ValueError("The second T4 execution revision changed the frozen synthetic report")
        verified["report_same"] = True
        verified["report_dates"] = len(ledgers)
    if 9 in accepted or 4 in accepted:
        # Resume exactly after prior models are active in both rounds.
        index = 51
        day = days[index]
        fits = resume._load_prior_models(training, days, index + 1)
        old = results / "ledger" / day
        block_path = training / "dates" / day / "block.npz"
        with np.load(block_path, allow_pickle=False) as contents:
            block = {name: contents[name] for name in contents.files}
        forecasts = {f"r{rnd}_{arm}": value[0] for rnd in (1, 2)
                     for arm, value in resume._scores(block, fits[rnd]).items()}
        _, plans = next(research.inputs.iter_days(fixture, admitted, day, day, (10, 1000),
                                                 first_minute=protocol["orders"]["earliest_minute"],
                                                 include_training_only=True))
        cache = pipeline.LAYOUT.path("training", "engineering", "t4", "research-execution", "ten-benchmarks")
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ledger-parity-", dir=cache) as work:
            target = Path(work) / "ledger"
            state = research._record_day(target, day, plans, forecasts, "engineering",
                                         storage.read(old / "tail.json"))
            with gzip.open(target / "paths.jsonl.gz", "rb") as computed, gzip.open(old / "paths.jsonl.gz", "rb") as saved:
                if computed.read() != saved.read():
                    raise ValueError("The second T4 execution revision changed a frozen synthetic ledger")
            verified["ledger_same"] = True
            verified["ledger_plans"] = state["trade_plans"]
    return verified
