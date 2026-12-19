"""Matched linear and causal temporal models for admitted T4 minute sequences."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .minutes import STEP


WINDOW = 30
CHANNELS = ("open_relative", "high_relative", "low_relative", "close_relative", "log_volume")
STATIC_SCALE = np.array(
    [0.1, 1 / 390, 1 / 390, 1.0, 1 / 20, *([100.0, 100.0, 0.1] * 3)],
    dtype=np.float32,
)
TARGET_SCALE = np.array([100.0, 1.0, 100.0, 1.0], dtype=np.float32)
MINIBATCH = 1024
WIDTH = 8
SEED = 47
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.001
EPOCHS = 1
THREADS = 2
SEQUENCE_SPEC = {
    "features": CHANNELS,
    "bars": WINDOW,
    "price_units": "percent relative to opening price of oldest bar in that window",
    "volume_units": "log1p shares divided by ten",
    "conv_channels": WIDTH,
    "kernels": (5, 6),
    "dilations": (1, 5),
    "activation": "relu",
    "linear_control": "affine regression on the same flattened sequence and static features",
    "static_scales": tuple(float(scale) for scale in STATIC_SCALE),
    "target_scales": tuple(float(scale) for scale in TARGET_SCALE),
    "loss": "masked Huber, delta 1 normalized target unit",
    "optimizer": "AdamW",
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "epochs": EPOCHS,
    "batch_size": MINIBATCH,
    "seed": SEED,
    "cpu_threads": THREADS,
}


def _eligible_windows(plan, indices):
    n = len(plan.schedule)
    indices = np.arange(n, dtype=np.intp) if indices is None else np.asarray(indices, dtype=np.intp)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= n):
        raise IndexError("T4 sequence candidate index out of bounds")
    profile = plan._profile_data
    if profile is None or len(profile.price_known) < WINDOW or not len(indices):
        empty = np.empty(0, dtype=np.intp)
        return len(indices), empty, empty
    minutes = plan._minutes
    clocks = (plan.first_at - minutes.opened) // STEP + indices
    ends = np.asarray(minutes.latest_known, dtype=np.intp)[clocks] + 1
    eligible = np.flatnonzero(ends >= WINDOW)
    starts = ends[eligible] - WINDOW
    quote_ready = np.lib.stride_tricks.sliding_window_view(profile.price_known, WINDOW)
    on_time = quote_ready[starts].max(axis=1) <= clocks[eligible]
    return len(indices), eligible[on_time], starts[on_time]


def sequence_valid(plan, indices=None):
    """Find windows of 30 complete consecutive bars admitted as of each candidate."""
    n, eligible, _ = _eligible_windows(plan, indices)
    have = np.zeros(n, dtype=bool)
    have[eligible] = True
    return have


def sequence_projection(plan, indices=None):
    """Return one compact asset-day tape and first-bar offsets, with -1 missing."""
    n, eligible, starts = _eligible_windows(plan, indices)
    anchors = np.full(n, -1, dtype=np.int32)
    anchors[eligible] = starts
    profile = plan._profile_data
    raw = (np.column_stack((profile.ohlc, profile.volume)) if profile is not None
           else np.empty((0, len(CHANNELS)), dtype=np.float64))
    return raw, anchors


def expand_sequence(raw, anchors):
    """Expand a bounded batch of causal anchors against its shared asset-day tape."""
    raw, anchors = np.asarray(raw), np.asarray(anchors, dtype=np.intp)
    if raw.ndim != 2 or raw.shape[1] != len(CHANNELS) or anchors.ndim != 1:
        raise ValueError("T4 compact sequence projection shape mismatch")
    if np.any(anchors < -1) or np.any((anchors >= 0) & (anchors + WINDOW > len(raw))):
        raise IndexError("T4 compact sequence anchor outside the admitted bar tape")
    result = np.full((len(anchors), WINDOW, len(CHANNELS)), np.nan, dtype=np.float32)
    eligible = np.flatnonzero(anchors >= 0)
    if not len(eligible):
        return result
    starts = anchors[eligible]
    slots = starts[:, None] + np.arange(WINDOW, dtype=np.intp)
    window = raw[slots]
    opening = raw[starts, 0]
    result[eligible, :, :4] = 100 * (window[:, :, :4] / opening[:, None, None] - 1)
    result[eligible, :, 4] = np.log1p(window[:, :, 4]) / 10
    return result


def sequence_features(plan, indices=None):
    """Transform the same ordered past-minute bars for both model families."""
    return expand_sequence(*sequence_projection(plan, indices))


def _network(name, static_width):
    import torch

    nn = torch.nn
    if name == "sequence_linear":
        class LinearControl(nn.Module):
            def __init__(self):
                super().__init__()
                self.output = nn.Linear(static_width + WINDOW * len(CHANNELS), 4)

            def forward(self, static, candles):
                return self.output(torch.cat((static, candles.flatten(1)), dim=1))

        return LinearControl()

    if name != "tcn":
        raise ValueError(f"Unknown T4 sequence model: {name}")

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            # Valid convolutions end at the currently known bar. The composed
            # receptive field is 1 + (5 - 1) + 5 * (6 - 1) = 30 bars.
            self.local = nn.Conv1d(len(CHANNELS), WIDTH, 5)
            self.temporal = nn.Conv1d(WIDTH, WIDTH, 6, dilation=5)
            self.output = nn.Linear(static_width + WIDTH, 4)

        def forward(self, static, candles):
            hidden = torch.relu(self.local(candles.transpose(1, 2)))
            hidden = torch.relu(self.temporal(hidden)).squeeze(-1)
            return self.output(torch.cat((static, hidden), dim=1))

    return Network()


def _inputs(x, sequence):
    x, sequence = np.asarray(x, dtype=np.float32), np.asarray(sequence, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(STATIC_SCALE):
        raise ValueError("T4 sequence models require the registered 14 static features")
    if sequence.shape != (len(x), WINDOW, len(CHANNELS)):
        raise ValueError("T4 sequence shape does not match the registered causal window")
    ready = np.isfinite(x).all(axis=1) & np.isfinite(sequence).all(axis=(1, 2))
    return x, sequence, ready


@dataclass
class SequenceModel:
    method: str
    static_width: int
    weights: dict
    training_rows: int
    head_counts: tuple

    @cached_property
    def _cpu_model(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            net = _network(self.method, self.static_width)
        net.load_state_dict({name: torch.from_numpy(data) for name, data in self.weights.items()})
        return net.eval()

    def __getstate__(self):
        # Network classes are intentionally private to the lazy Torch factory.
        return {key: value for key, value in self.__dict__.items() if key != "_cpu_model"}

    def predict(self, x, _assets, sequence):
        import torch

        x, sequence, ready = _inputs(x, sequence)
        output = np.full((len(x), len(TARGET_SCALE)), np.nan, dtype=np.float32)
        eligible = np.flatnonzero(ready)
        if not len(eligible):
            return output
        net = self._cpu_model
        with torch.inference_mode():
            for position in range(0, len(eligible), MINIBATCH):
                part = eligible[position:position + MINIBATCH]
                values = net(torch.from_numpy(x[part] * STATIC_SCALE), torch.from_numpy(sequence[part]))
                output[part] = values.numpy() * TARGET_SCALE
        output[:, 1::2] = np.clip(output[:, 1::2], 0, 1)
        return output


def fit_sequence(name, batches):
    """Fit one pass over every admissible row, independently masking unknown heads."""
    import torch

    aliases = {"causal_tcn": "tcn", "tcn_linear": "sequence_linear"}
    name = aliases.get(name, name)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        net = _network(name, len(STATIC_SCALE))
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    counts = np.zeros(len(TARGET_SCALE), dtype=np.int64)
    n = 0
    original_threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        for _ in range(EPOCHS):
            for x, labels, _assets, sequence in batches():
                x, sequence, ready = _inputs(x, sequence)
                labels = np.asarray(labels, dtype=np.float32)
                if labels.shape != (len(x), len(TARGET_SCALE)):
                    raise ValueError("T4 labels must be cost and fill for both actions")
                known = np.isfinite(labels)
                eligible = np.flatnonzero(ready & known.any(axis=1))
                for position in range(0, len(eligible), MINIBATCH):
                    part = eligible[position:position + MINIBATCH]
                    known_part = known[part]
                    observed = np.where(known_part, labels[part] / TARGET_SCALE, 0.0)
                    opt.zero_grad(set_to_none=True)
                    estimate = net(torch.from_numpy(x[part] * STATIC_SCALE), torch.from_numpy(sequence[part]))
                    losses = torch.nn.functional.huber_loss(estimate, torch.from_numpy(observed), reduction="none")
                    loss = losses[torch.from_numpy(known_part)].mean()
                    if not torch.isfinite(loss):
                        raise ValueError("T4 sequence optimizer produced a non-finite loss")
                    loss.backward()
                    opt.step()
                    counts += known_part.sum(axis=0)
                    n += len(part)
    finally:
        torch.set_num_threads(original_threads)
    if not (counts > 0).all():
        raise ValueError(f"T4 {name} fit has no labels for one or more heads: {counts.tolist()}")
    weights = {key: value.detach().cpu().numpy().copy() for key, value in net.state_dict().items()}
    return SequenceModel(name, len(STATIC_SCALE), weights, n, tuple(map(int, counts)))