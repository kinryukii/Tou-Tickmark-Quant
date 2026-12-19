"""Small CPU causal TCN and its same-input distributed-lag Ridge control for T4."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SEQUENCE_PARAMETERS = {
    "length": 30, "channel_scaling": "pooled over training rows and lags",
    "state_and_target_scaling": "training-fold population mean and standard deviation",
    "lag_ridge": {"alpha": 10.0, "unpenalized_intercept": True},
    "tcn": {"channels": 4, "kernel": 3, "dilations": [1, 2, 4, 8], "activation": "relu",
            "readout": "last time step concatenated with the decision-time state, linear head",
            "epochs": 4, "batch_size": 256, "optimizer": "Adam", "learning_rate": 0.003,
            "betas": [0.9, 0.999], "epsilon": 1e-8, "loss": "mean squared error",
            "seed": 47, "shuffle": "permuted batch order and within-batch order per epoch",
            "cpu_threads": 2},
}
_TCN = SEQUENCE_PARAMETERS["tcn"]
_BATCH = _TCN["batch_size"]


def _inputs(sequence, state):
    sequence = np.asarray(sequence)
    if sequence.ndim != 3 or sequence.shape[1] != SEQUENCE_PARAMETERS["length"] or not sequence.shape[2]:
        raise ValueError("Expected (rows, 30 ordered minutes, nonempty channels)")
    rows = len(sequence)
    state = np.empty((rows, 0), dtype=np.float32) if state is None else np.asarray(state)
    if state.ndim != 2 or len(state) != rows:
        raise ValueError("Sequence and decision-time state rows must match")
    return sequence, state


def _blocks(size):
    for start in range(0, size, _BATCH):
        yield slice(start, min(start + _BATCH, size))


def _finite(*parts):
    if not all(np.isfinite(part).all() for part in parts):
        raise ValueError("T4 sequence model received a non-finite input or produced a non-finite score")


@dataclass
class _Scaling:
    seq_shape: tuple
    seq_mean: np.ndarray
    seq_scale: np.ndarray
    state_mean: np.ndarray
    state_scale: np.ndarray
    target_mean: float
    target_scale: float

    @classmethod
    def fit(cls, sequence, state, target):
        seq_stats, state_stats, target_stats = StandardScaler(), StandardScaler(), StandardScaler()
        for part in _blocks(len(target)):
            s, x, y = sequence[part], state[part], target[part]
            _finite(s, x, y)
            seq_stats.partial_fit(s.reshape(-1, s.shape[-1]))
            if x.shape[1]:
                state_stats.partial_fit(x)
            target_stats.partial_fit(y[:, None])
        empty = np.empty(0, dtype=np.float64)
        return cls(sequence.shape[1:], seq_stats.mean_, seq_stats.scale_,
                   getattr(state_stats, "mean_", empty), getattr(state_stats, "scale_", empty),
                   float(target_stats.mean_[0]), float(target_stats.scale_[0]))

    def inputs(self, sequence, state):
        s = ((sequence - self.seq_mean) / self.seq_scale).astype(np.float32)
        x = ((state - self.state_mean) / self.state_scale).astype(np.float32)
        _finite(s, x)
        return s, x


def _ridge_design(sequence, state):
    rows = len(sequence)
    return np.column_stack((sequence.reshape(rows, -1), state, np.ones(rows)))


@contextmanager
def _torch_cpu():
    import torch
    previous = torch.get_num_threads()
    try:
        if previous != _TCN["cpu_threads"]:
            torch.set_num_threads(_TCN["cpu_threads"])
        yield torch
    finally:
        if previous != _TCN["cpu_threads"]:
            torch.set_num_threads(previous)


def _network(torch, channels, state_width):
    layers = []
    for dilation in _TCN["dilations"]:
        layers.extend((
            torch.nn.ConstantPad1d(((_TCN["kernel"] - 1) * dilation, 0), 0.0),
            torch.nn.Conv1d(channels, _TCN["channels"], _TCN["kernel"], dilation=dilation, device="cpu"),
            torch.nn.ReLU(),
        ))
        channels = _TCN["channels"]
    return torch.nn.ModuleList([torch.nn.Sequential(*layers),
                                torch.nn.Linear(channels + state_width, 1, device="cpu")])


def _forward(torch, network, sequence, state):
    encoded = network[0](torch.from_numpy(sequence).transpose(1, 2))[:, :, -1]
    features = torch.cat((encoded, torch.from_numpy(state)), dim=1)
    return network[1](features).squeeze(1)


@dataclass
class _SequenceRegressor:
    scaling: _Scaling
    coefficients: np.ndarray | None = None
    network: object | None = None

    def predict(self, S, X=None):
        sequence, state = _inputs(S, X)
        if sequence.shape[1:] != self.scaling.seq_shape or state.shape[1] != len(self.scaling.state_mean):
            raise ValueError("T4 sequence predict columns differ from the training fold")
        result = np.empty(len(sequence), dtype=np.float64)
        if self.network is None:
            with threadpool_limits(limits=_TCN["cpu_threads"], user_api="blas"):
                for part in _blocks(len(result)):
                    s, x = self.scaling.inputs(sequence[part], state[part])
                    result[part] = _ridge_design(s, x) @ self.coefficients
        else:
            with _torch_cpu() as torch, torch.inference_mode():
                for part in _blocks(len(result)):
                    s, x = self.scaling.inputs(sequence[part], state[part])
                    result[part] = _forward(torch, self.network, s, x).numpy()
        result *= self.scaling.target_scale
        result += self.scaling.target_mean
        _finite(result)
        return result


def fit_sequence(S, y, X=None):
    """Fit both regressors to one side and one mature training fold in bounded batches.

    S is (rows, 30, channels), oldest first. X is the same optional observation-time
    feature matrix for both candidates. No validation rows enter scaling or training.
    """
    sequence, state = _inputs(S, X)
    target = np.asarray(y)
    if target.shape != (len(sequence),) or not len(target):
        raise ValueError("Expected one nonempty scalar target per sequence")
    scaling = _Scaling.fit(sequence, state, target)
    width = sequence.shape[1] * sequence.shape[2] + state.shape[1] + 1
    gram = np.eye(width) * SEQUENCE_PARAMETERS["lag_ridge"]["alpha"]
    gram[-1, -1] = 0
    cross = np.zeros(width)
    with threadpool_limits(limits=_TCN["cpu_threads"], user_api="blas"):
        for part in _blocks(len(target)):
            s, x = scaling.inputs(sequence[part], state[part])
            design = _ridge_design(s, x)
            gram += design.T @ design
            cross += design.T @ ((target[part] - scaling.target_mean) / scaling.target_scale)
        ridge = _SequenceRegressor(scaling, coefficients=np.linalg.solve(gram, cross))

    with _torch_cpu() as torch, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_TCN["seed"])
        network = _network(torch, sequence.shape[-1], state.shape[-1])
        opt = torch.optim.Adam(network.parameters(), lr=_TCN["learning_rate"],
                               betas=tuple(_TCN["betas"]), eps=_TCN["epsilon"])
        rng = np.random.default_rng(_TCN["seed"])
        starts = np.arange(0, len(target), _BATCH)
        for _ in range(_TCN["epochs"]):
            for start in rng.permutation(starts):
                ids = rng.permutation(min(_BATCH, len(target) - start)) + start
                s, x = scaling.inputs(sequence[ids], state[ids])
                values = (target[ids] - scaling.target_mean) / scaling.target_scale
                prediction = _forward(torch, network, s, x)
                loss = torch.nn.functional.mse_loss(prediction, torch.from_numpy(values.astype(np.float32)))
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite T4 causal TCN training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        network.eval()
        if not all(torch.isfinite(p).all().item() for p in network.parameters()):
            raise FloatingPointError("Non-finite T4 causal TCN parameter")
    return {"tcn": _SequenceRegressor(scaling, network=network), "lag_ridge": ridge}
