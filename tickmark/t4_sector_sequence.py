"""Fit the matched T4 sequence arms on paired, order-weighted advantages."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import t4_research_sequence as sequence_engine
from .t4_sector_models import advantages
from .t4_sequence_accel import sequence_slices


METHODS = ("sequence_linear", "tcn")
STATIC_SCALE = np.concatenate((
    np.insert(sequence_engine.STATIC_SCALE, 5, np.float32(1)),
    np.ones(11, dtype=np.float32),
))
TARGET_SCALE = np.array([100.0, 1.0], dtype=np.float32)


def _inputs(x, sequence):
    x, sequence = np.asarray(x, dtype=np.float32), np.asarray(sequence, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(STATIC_SCALE):
        raise ValueError("T4 sector sequence static feature width does not match the registered inputs")
    if not np.isfinite(x).all():
        raise ValueError("T4 sector sequence inputs must include encoded missing static features")
    if sequence.shape != (len(x), sequence_engine.WINDOW, len(sequence_engine.CHANNELS)):
        raise ValueError("T4 sector sequence inputs do not match the registered causal window")
    ready = np.isfinite(sequence).all(axis=(1, 2))
    return x, sequence, ready


def _network(name):
    import torch

    if name not in METHODS:
        raise ValueError(f"Unknown T4 sector sequence model: {name}")
    net = sequence_engine._network(name, len(STATIC_SCALE))
    net.output = torch.nn.Linear(net.output.in_features, len(TARGET_SCALE))
    return net


@dataclass
class SequenceAdvantageModel:
    method: str
    weights: dict
    training_rows: int
    head_counts: tuple

    @cached_property
    def _cpu_model(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            net = _network(self.method)
        net.load_state_dict({name: torch.from_numpy(value) for name, value in self.weights.items()})
        return net.eval()

    def __getstate__(self):
        # The local network classes are reconstructed from their saved parameters.
        return {key: value for key, value in self.__dict__.items() if key != "_cpu_model"}

    def predict(self, x, seq):
        import torch

        x, seq, ready = _inputs(x, seq)
        result = np.full((len(x), len(TARGET_SCALE)), np.nan, dtype=np.float32)
        if not ready.any():
            return result

        net = self._cpu_model
        with torch.inference_mode():
            for part in sequence_slices(ready, sequence_engine.MINIBATCH):
                values = net(torch.from_numpy(x[part] * STATIC_SCALE), torch.from_numpy(seq[part]))
                result[part] = values.numpy() * TARGET_SCALE
        result[:, 1] = np.clip(result[:, 1], -1, 1)
        result[:, np.asarray(self.head_counts) == 0] = np.nan
        return result


def fit(name, batches):
    """Fit a sequence arm on the admitted orders."""
    return _fit((name,), batches)[name]


def fit_pair(batches):
    """Fit both matched arms with a single stream of causal sequence chunks."""
    return _fit(METHODS, batches)


def _fit(names, batches):
    import torch

    networks = {}
    with torch.random.fork_rng(devices=[]):
        for name in names:
            torch.manual_seed(sequence_engine.SEED)
            networks[name] = _network(name)
    optimizers = {
        name: torch.optim.AdamW(
            net.parameters(), lr=sequence_engine.LEARNING_RATE, weight_decay=sequence_engine.WEIGHT_DECAY,
        )
        for name, net in networks.items()
    }
    head_counts = np.zeros(len(TARGET_SCALE), dtype=np.int64)
    training_rows = 0
    threads = torch.get_num_threads()
    torch.set_num_threads(sequence_engine.THREADS)
    try:
        for _ in range(sequence_engine.EPOCHS):
            for x, y, w, _sectors, _assets, seq in batches():
                x, seq, ready = _inputs(x, seq)
                y, w = np.asarray(y, dtype=np.float32), np.asarray(w, dtype=np.float32)
                if y.shape != (len(x), 4) or w.shape != (len(x), len(TARGET_SCALE)):
                    raise ValueError("T4 sector sequence training rows, labels, and weights must align")
                if not np.isfinite(w).all() or np.any(w < 0):
                    raise ValueError("T4 sector sequence order weights must be finite and nonnegative")
                labels = np.asarray(advantages(y), dtype=np.float32)
                known = w > 0
                if np.any(known & ~np.isfinite(labels)):
                    raise ValueError("T4 sector sequence positive weight requires a paired label")
                ready &= known.any(axis=1)
                for part in sequence_slices(ready, sequence_engine.MINIBATCH):
                    observed = np.where(known[part], labels[part] / TARGET_SCALE, np.float32(0))
                    static = torch.from_numpy(x[part] * STATIC_SCALE)
                    candles = torch.from_numpy(seq[part])
                    targets = torch.from_numpy(observed)
                    weights = torch.from_numpy(w[part])
                    for name, net in networks.items():
                        optimizer = optimizers[name]
                        optimizer.zero_grad(set_to_none=True)
                        estimate = net(static, candles)
                        losses = torch.nn.functional.huber_loss(estimate, targets, reduction="none")
                        # A fixed divisor preserves the supplied weight across minibatches.
                        loss = (losses * weights).sum() / sequence_engine.MINIBATCH
                        if not torch.isfinite(loss):
                            raise ValueError("T4 sector sequence optimizer produced a non-finite loss")
                        loss.backward()
                        optimizer.step()

                head_counts += known[ready].sum(axis=0)
                training_rows += int(ready.sum())
    finally:
        torch.set_num_threads(threads)

    if not training_rows:
        return dict.fromkeys(names)
    counts = tuple(map(int, head_counts))
    return {
        name: SequenceAdvantageModel(
            name, {key: value.detach().cpu().numpy().copy() for key, value in net.state_dict().items()},
            training_rows, counts,
        )
        for name, net in networks.items()
    }
