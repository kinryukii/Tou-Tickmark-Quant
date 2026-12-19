"""Causal continuation targets and expanding fits for T4 local-window policies."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from . import t4_sector_data as data
from . import t4_sector_models as models
from . import t4_timing_models as timing


ROUND_SPECS = (
    {"round": 1, "name": "v_mars_round_1", "max_pairs": 4, "windows": (5, 15, 30), "threshold_bps": 0},
    {"round": 2, "name": "v_mars_round_2", "max_pairs": 6, "windows": (5, 15, 30), "threshold_bps": 0},
    {"round": 3, "name": "v_mars_round_3", "max_pairs": 8, "windows": (5,), "threshold_bps": 0},
    {"round": 4, "name": "v_mars_round_4", "max_pairs": 8, "windows": (5, 15, 30), "threshold_bps": 1},
    {"round": 5, "name": "v_mars_round_5", "max_pairs": 8, "windows": (5, 15, 30), "threshold_bps": 2},
)
_BLOCK_ROWS = 8192
_FILES = ("x", "schedule", "side", "outcomes", "maturity_ns", "continuation")
_CAPACITY = -1
_DEADLINE = -2


def _columns(names):
    return tuple(data.FEATURES.index(name) for name in names)


def _intraday(names, windows):
    values = tuple(f"{name}_{width}m" for width in windows for name in names)
    missing = tuple(name + "_missing" for name in values if not name.endswith("_5m"))
    return values + missing


_A = data.inputs.HISTORICAL_FEATURES
_PRICE_NAMES = ("side_signed_return", "price_range")
_VOLUME_NAMES = ("relative_log_volume",)
_WINDOWS = data.inputs.WINDOWS
_PRICE5 = _columns(name + "_5m_missing" for name in _PRICE_NAMES)
_VOLUME5 = _columns(("relative_log_volume_5m_missing",))
_GROUPS = (
    _columns(_A),
    _columns(_A + _intraday(_PRICE_NAMES, _WINDOWS)),
    _columns(_A + _intraday(_PRICE_NAMES, _WINDOWS) + _intraday(_VOLUME_NAMES, _WINDOWS)),
)


@dataclass(frozen=True)
class _Arm:
    name: str
    family: int
    columns: tuple[int, ...]
    max_pairs: int
    threshold_bps: float = 0
    ridge: bool = False


def _round(spec):
    windows = spec["windows"]
    features = _A + _intraday(_PRICE_NAMES, windows) + _intraday(_VOLUME_NAMES, windows)
    return _Arm(spec["name"], 2, _columns(features), spec["max_pairs"], spec["threshold_bps"])


_ARMS = (
    _Arm("a_mars", 0, _GROUPS[0], models.MAX_PAIRS),
    _Arm("p_mars", 1, _GROUPS[1], models.MAX_PAIRS),
    _Arm("v_mars", 2, _GROUPS[2], models.MAX_PAIRS),
    _Arm("v_ridge", 2, _GROUPS[2], 0, ridge=True),
    *(_round(spec) for spec in ROUND_SPECS),
)
ARMS = tuple(arm.name for arm in _ARMS)
_FAMILY_ARMS = tuple(tuple(i for i, arm in enumerate(_ARMS) if arm.family == family)
                     for family in range(len(_GROUPS)))
MODEL_SPEC = {
    "arms": ARMS,
    "rounds": ROUND_SPECS,
    "model": {"mars": models.MODEL_SPEC["mars"], "ridge": models.MODEL_SPEC["ridge"]},
    "cost_target": "settled net cost after waiting minus settled net cost from starting now",
    "weights": "one unit per mature order-minute pair within each side and policy",
    "state": "one function per side and arm with minutes remaining as an explicit input",
    "scaling": "one scaler per side and information layer, fit in the first training fold and then frozen",
    "maturity": "both costs strictly available before refit; late pairs added at their first eligible fold",
    "labels": "wait until the first trigger after this minute under the policy frozen before this session",
    "linear_control_labels": "the baseline V MARS continuation labels, with the same supported inputs",
    "initial_wait_policy": "historical capacity schedule, evaluated from the following minute",
    "fallback": "V to P to A to historical capacity, reevaluated every decision minute",
    "terminal": "try at the deadline for every policy",
}


def _readiness(x):
    price = (x[:, _PRICE5] == 0).all(axis=1)
    volume = price & (x[:, _VOLUME5] == 0).all(axis=1)
    return np.ones(len(x), dtype=bool), price, volume


def _signals(block, bundle):
    grid = timing._grid(block)
    schedule, side = block["schedule"], block["side"]
    count, width = schedule.shape
    if side.shape != (count,) or np.any((side < 0) | (side > 1)):
        raise ValueError("T4 policy side and session orders disagree")
    minute = np.arange(width)
    if np.any((schedule < minute) | (schedule >= width)):
        raise ValueError("T4 capacity action crosses the session boundary")
    selected = np.broadcast_to((schedule == minute)[:, :, None], (count, width, len(ARMS))).copy()
    layer = np.full(selected.shape, _CAPACITY, dtype=np.int8)
    if not width:
        return selected, layer
    selected[:, -1] = True
    layer[:, -1] = _DEADLINE
    if bundle is None:
        return selected, layer
    if block.get("first_at") is not None and data._ns(block["first_at"]) < bundle["cutoff"]:
        raise ValueError("T4 cannot use a policy before its fit boundary")
    # Only information available in each candidate minute reaches its decision.
    # Group all minutes for BLAS prediction without making one minute depend on another.
    x = grid[:-1].transpose(1, 0, 2).reshape(-1, grid.shape[2])
    direction_rows = tuple(np.flatnonzero(np.repeat(side == direction, width - 1))
                           for direction in (0, 1))
    usable = _readiness(x)
    decisions = selected[:, :-1].reshape(-1, len(ARMS)).copy()
    active = layer[:, :-1].reshape(-1, len(ARMS)).copy()
    for index, arm in enumerate(_ARMS):
        if arm.family:
            fallback = arm.family - 1
            decisions[:, index] = decisions[:, fallback]
            active[:, index] = active[:, fallback]
        for direction, rows in enumerate(direction_rows):
            head = bundle["heads"][direction][index]
            if head is None:
                continue
            eligible = rows[usable[arm.family][rows]]
            forecasts = np.empty(len(eligible))
            for begin in range(0, len(eligible), _BLOCK_ROWS):
                slab = slice(begin, begin + _BLOCK_ROWS)
                forecasts[slab] = head.predict(x[eligible[slab]])
            known = np.isfinite(forecasts)
            rows = eligible[known]
            decisions[rows, index] = forecasts[known] >= arm.threshold_bps
            active[rows, index] = index
    selected[:, :-1] = decisions.reshape(count, width - 1, len(ARMS))
    layer[:, :-1] = active.reshape(count, width - 1, len(ARMS))
    return selected, layer


def _next_attempt(selected):
    """Derive labels, with the V path shared by its nonlinear and linear fits."""
    count, width, arms = selected.shape
    if not width:
        return np.empty((count, 0, arms), dtype=np.uint16)
    if width > np.iinfo(np.uint16).max:
        raise ValueError("T4 decision width exceeds the continuation format")
    positions = np.arange(width, dtype=np.uint16)[None, :, None]
    triggers = np.where(selected, positions, np.uint16(width - 1))
    stops = np.minimum.accumulate(triggers[:, ::-1], axis=1)[:, ::-1]
    later = stops[:, np.minimum(np.arange(width) + 1, width - 1), :]
    later[:, :, ARMS.index("v_ridge")] = later[:, :, ARMS.index("v_mars")]
    return later


def continuation(block, bundle):
    """Return the first chosen start strictly after each nonterminal minute."""
    if bundle is not None:
        return _next_attempt(_signals(block, bundle)[0])
    schedule = block["schedule"]
    width = schedule.shape[1]
    if width > np.iinfo(np.uint16).max:
        raise ValueError("T4 decision width exceeds the continuation format")
    later = schedule[:, np.minimum(np.arange(width) + 1, width - 1), None]
    return np.broadcast_to(later, (*schedule.shape, len(ARMS))).astype(np.uint16, copy=True)


def _actions(selected, layer):
    count, width, _ = selected.shape
    if not width:
        return {arm: [] for arm in ARMS}
    launch = selected.argmax(axis=1)
    fallback = (layer != np.arange(len(ARMS))) & (layer != _DEADLINE)
    fallback &= np.arange(width)[None, :, None] <= launch[:, None, :]
    first_fallback = np.where(fallback.any(axis=1), fallback.argmax(axis=1), -1)
    counts = fallback.sum(axis=1)
    result = {}
    for index, arm in enumerate(ARMS):
        rows = []
        for row in range(count):
            start = int(launch[row, index])
            origin = int(layer[row, start, index])
            if origin == _DEADLINE:
                reason, active_layer = "deadline_attempt", "deadline"
            elif origin == _CAPACITY:
                reason, active_layer = "capacity_fallback", "capacity"
            else:
                reason = {0: "clock_fallback", 1: "price_fallback"}.get(origin)
                if origin == index:
                    reason = "model_trigger"
                active_layer = ("A", "P", "V")[_ARMS[origin].family]
            minute = int(first_fallback[row, index])
            rows.append({"start": start, "reason": reason, "active_layer": active_layer,
                         "fallback_at": None if minute < 0 else minute,
                         "fallback_minutes": int(counts[row, index])})
        result[arm] = rows
    return result


def actions(block, bundle):
    return _actions(*_signals(block, bundle))


def replay(block, bundle):
    """Derive scored actions and later-start labels from a single inference pass."""
    if bundle is None:
        return actions(block, bundle), continuation(block, bundle)
    selected, layer = _signals(block, bundle)
    return _actions(selected, layer), _next_attempt(selected)


def _identity(source):
    if isinstance(source, (Path, str)):
        return Path(source).as_posix()
    if source.get("first_at") is not None:
        return str(source["first_at"])
    return str(id(source))


def _load(source, cutoff):
    if isinstance(source, (Path, str)):
        source = Path(source)
        if data._ns(source.name + "T00:00:00+00:00") >= cutoff:
            raise ValueError("T4 training session falls outside its forward fold")
        block = {name: np.load(source / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                 for name in _FILES}
    else:
        block = source
        if block.get("first_at") is not None and data._ns(block["first_at"]) >= cutoff:
            raise ValueError("T4 training session falls outside its forward fold")
    count, width = block["schedule"].shape
    if (block["side"].shape != (count,)
            or np.any((block["side"] < 0) | (block["side"] > 1))
            or block["outcomes"].shape != (count, width, 4)
            or block["maturity_ns"].shape != (count, width, 2)
            or block["continuation"].shape != (count, width, len(ARMS))
            or block["continuation"].dtype.kind not in "iu"):
        raise ValueError("T4 windowed projection has an invalid schema")
    return block


def _batches(block, lower, cutoff):
    grid = timing._grid(block)
    count, width = block["schedule"].shape
    if not count or width < 2:
        return
    costs = block["outcomes"][..., 0]
    maturity = block["maturity_ns"][..., 0]
    orders = np.arange(count)
    span = max(1, _BLOCK_ROWS // count)
    for start in range(0, width - 1, span):
        stop = min(width - 1, start + span)
        waits = block["continuation"][:, start:stop].transpose(1, 0, 2)
        steps = np.arange(start, stop)
        if np.any((waits <= steps[:, None, None]) | (waits >= width)):
            raise ValueError("T4 continuation did not wait or crossed the session deadline")
        before = costs[:, start:stop].T
        after = costs[orders[None, :, None], waits]
        later = np.maximum(maturity[:, start:stop].T[..., None], maturity[orders[None, :, None], waits])
        x = grid[start:stop].reshape(-1, grid.shape[2])
        shape = (-1, len(ARMS))
        valid = (np.isfinite(before[..., None]) & np.isfinite(after) & (later < data.UNKNOWN_NS)).reshape(shape)
        known = (later < cutoff).reshape(shape)
        ready = _readiness(x)
        for i, arm in enumerate(_ARMS):
            valid[:, i] &= ready[arm.family]
        newly_mature = valid & known
        if lower is not None:
            newly_mature &= (later >= lower).reshape(shape)
        pending = bool(np.any(valid & ~known))
        safe_before = np.where(np.isfinite(before), before, 0)
        safe_after = np.where(np.isfinite(after), after, 0)
        target = (safe_after - safe_before[..., None]).reshape(shape)
        yield x, np.tile(block["side"], stop - start), target, newly_mature, pending


@dataclass
class _Scaling:
    total: np.ndarray
    squares: np.ndarray
    count: int = 0

    def add(self, x):
        self.count += len(x)
        self.total += x.sum(axis=0)
        self.squares += np.einsum("ij,ij->j", x, x)

    def finish(self):
        if not self.count:
            return models._Basis(self.total, np.ones(len(self.total)))
        mean = self.total / self.count
        second = self.squares / self.count
        variance = second - mean * mean
        error = 8 * np.finfo(float).eps * (second + mean * mean)
        return models._Basis(mean, np.sqrt(np.where(variance > error, variance, 1.0)))


def _scalers(history, cutoff, guard):
    accum = [[_Scaling(np.zeros(len(cols)), np.zeros(len(cols))) for cols in _GROUPS] for _ in range(2)]
    for i, source in enumerate(history):
        if guard is not None and i % 8 == 0:
            guard()
        for x, side, _, added, _ in _batches(_load(source, cutoff), None, cutoff):
            for direction in (0, 1):
                for family, columns in enumerate(_GROUPS):
                    mask = (side == direction) & added[:, _FAMILY_ARMS[family]].any(axis=1)
                    if mask.any():
                        accum[direction][family].add(x[np.ix_(mask, columns)].astype(np.float64))
    return tuple(tuple(state.finish() for state in direction) for direction in accum)


def _term_columns(arm):
    columns = np.asarray([_GROUPS[arm.family].index(col) for col in arm.columns])
    linear = np.r_[0, columns + 1]
    if arm.ridge:
        return columns, linear
    terms = len(models.KNOTS) * 2
    first_hinge = 1 + len(_GROUPS[arm.family])
    hinge = first_hinge + columns[:, None] * terms + np.arange(terms)
    return columns, np.r_[linear, hinge.ravel()]


_LAYOUTS = tuple(map(_term_columns, _ARMS))


def _accumulate(states, scalers, x, side, target, added):
    for direction in (0, 1):
        for family, arms in enumerate(_FAMILY_ARMS):
            present = (side == direction) & added[:, arms].any(axis=1)
            if not present.any():
                continue
            basis = scalers[direction][family]
            x_group = x[np.ix_(present, _GROUPS[family])]
            design = timing._spline_design(basis, basis.standardized(x_group))
            masks = added[np.ix_(present, arms)]
            targets = target[present]
            shared = {}
            for index, arm in enumerate(arms):
                mask = masks[:, index]
                if mask.any():
                    key = np.packbits(mask).tobytes()
                    shared.setdefault(key, (mask, []))[1].append(arm)
            for mask, group in shared.values():
                features = design if mask.all() else design[mask]
                # One Gram for V variants whenever their actually mature rows match.
                gram = features.T @ features
                label = targets[np.ix_(mask, group)]
                products = features.T @ label
                squares = np.einsum("ij,ij->j", label, label)
                for column, index in enumerate(group):
                    _, terms = _LAYOUTS[index]
                    state = states[direction][index]
                    state.gram += gram[np.ix_(terms, terms)]
                    state.cross[:, 2] += products[terms, column]
                    state.square += float(squares[column])


def _new_states(previous):
    states = []
    for direction in (0, 1):
        arms = []
        for index, (_, terms) in enumerate(_LAYOUTS):
            size = len(terms)
            if previous is None:
                arms.append(models._Stats(np.zeros((size, size)), np.zeros((size, 3))))
            else:
                old = previous["states"][direction][index]
                arms.append(models._Stats(old.gram.copy(), old.cross.copy(), old.square))
        states.append(tuple(arms))
    return tuple(states)


def _heads(states, scalers):
    by_side = []
    for direction in (0, 1):
        fitted = []
        geometries = {}
        for i, arm in enumerate(_ARMS):
            state = states[direction][i]
            if not state.gram[0, 0]:
                fitted.append(None)
                continue
            source = scalers[direction][arm.family]
            columns, _ = _LAYOUTS[i]
            basis = models._Basis(source.location[columns], source.scale[columns])
            if arm.ridge:
                terms = models._ridge(state, basis.linear_width, False)
            else:
                sharing = geometries.setdefault(arm.columns, [])
                match = next((entry for entry in sharing if np.array_equal(state.gram, entry[0].gram)), None)
                if match is None:
                    geometry = models._MarsGeometry(state.gram)
                    screens = {}
                    sharing.append((geometry, screens))
                else:
                    geometry, screens = match
                    state = models._Stats(geometry.gram, state.cross, state.square)
                prune = partial(timing._prune_mars, geometry=geometry, screens=screens)
                terms = models._mars(state, basis.linear_width, geometry=geometry,
                                     prune=prune, max_pairs=arm.max_pairs)
            fitted.append(timing._Head(basis, terms, arm.columns))
        by_side.append(tuple(fitted))
    return tuple(by_side)


def fit(history, predict_from, *, previous=None, guard=None):
    """Accumulate all mature paired rows from archived pre-session policy decisions."""
    cutoff = data._ns(predict_from)
    if cutoff == data.UNKNOWN_NS:
        raise ValueError("T4 requires a forward maturity boundary")
    history = tuple(history)
    ids = tuple(map(_identity, history))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("T4 expanding fit requires unique earlier sessions")
    if previous is not None:
        prefix = len(previous["history"])
        if cutoff <= previous["cutoff"] or ids[:prefix] != previous["history"]:
            raise ValueError("T4 cannot reuse statistics outside the expanding history")
        pending_before = set(previous["pending"])
        added_sources = [(source, key, previous["cutoff"] if i < prefix else None)
                         for i, (source, key) in enumerate(zip(history, ids, strict=True))
                         if i >= prefix or key in pending_before]
        scalers = previous["scalers"]
    else:
        added_sources = [(source, key, None) for source, key in zip(history, ids, strict=True)]
        scalers = _scalers(history, cutoff, guard)
    states = _new_states(previous)
    pending = []
    plans = previous["training_plans"] if previous is not None else 0
    for i, (source, key, lower) in enumerate(added_sources):
        if guard is not None and i % 8 == 0:
            guard()
        block = _load(source, cutoff)
        if lower is None:
            plans += len(block["side"])
        late = False
        for x, side, target, added, future_pairs in _batches(block, lower, cutoff):
            _accumulate(states, scalers, x, side, target, added)
            late |= future_pairs
        if late:
            pending.append(key)
    if guard is not None:
        guard()
    return {
        "heads": _heads(states, scalers), "scalers": scalers, "states": states,
        "cutoff": cutoff, "history": ids, "pending": tuple(pending), "training_plans": plans,
    }


def fit_receipt(bundle):
    return {
        "training_plans": bundle["training_plans"], "training_sessions": len(bundle["history"]),
        "pending_maturity_sessions": len(bundle["pending"]), "cutoff_ns": bundle["cutoff"],
        "arms": {
            name: {side: {
                "paired_labels": int(bundle["states"][direction][index].gram[0, 0]),
                "fitted_terms": len(head.term.columns) if head is not None else 0,
            } for direction, side in enumerate(("buy", "sell"))
              for head in (bundle["heads"][direction][index],)}
            for index, name in enumerate(ARMS)
        },
    }

