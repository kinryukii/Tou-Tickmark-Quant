"""Mature, deadline-aligned backward induction for T4 timing policies."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
import mmap
from pathlib import Path

import numpy as np

from . import t4_sector_data as data
from . import t4_sector_models as models


@dataclass(frozen=True)
class _Arm:
    name: str
    features: tuple[int, ...]
    needs: tuple[int, ...]
    method: str
    wait: str
    gate: str
    fallback: int | None


_FEATURES = data.FEATURES
_CLOCK = tuple(_FEATURES.index(name) for name in (
    *data.inputs.HISTORICAL_FEATURES, "log_order_to_expected_capacity",
    "log_order_to_expected_capacity_missing", "zero_historical_capacity",
))
_PRICE = tuple(i for i, name in enumerate(_FEATURES)
               if name.startswith(("side_signed_return_", "price_range_")) and name.endswith("m"))
_VOLUME = tuple(i for i, name in enumerate(_FEATURES)
                if name.startswith("relative_log_volume_") and name.endswith("m"))
_HISTORY = _FEATURES.index("capacity_history_count")


def _arms():
    arms = []
    for wait, gate, suffix in (("own", "cost", ""), ("capacity", "cost", "_capacity"),
                               ("own", "dual", "_dual")):
        for method in ("mars", "ridge"):
            if gate == "dual" and method == "ridge":
                continue
            reference = len(arms)
            arms.append(_Arm(f"a_{method}{suffix}", _CLOCK, (), method, wait, gate, None))
            if method == "mars" and gate == "cost":
                for name, features in (("price", _PRICE), ("volume", _VOLUME)):
                    arms.append(_Arm(f"b_{name}_{method}{suffix}", _CLOCK + features, features,
                                     method, wait, gate, reference))
            full = tuple(sorted(_PRICE + _VOLUME))
            arms.append(_Arm(f"b_{method}{suffix}", _CLOCK + full, full, method, wait,
                             gate, reference))
    return tuple(arms)


_ARMS = _arms()
ARMS = tuple(arm.name for arm in _ARMS)
_PRIMARY = (_ARMS[ARMS.index("a_mars")], _ARMS[ARMS.index("b_mars")])
_MISSING = {i: _FEATURES.index(_FEATURES[i] + "_missing") for i in (*_PRICE, *_VOLUME)}
_READINESS = {arm.needs: (tuple(_MISSING[i] for i in arm.needs),
                           any(i in _VOLUME for i in arm.needs)) for arm in _ARMS}
MODEL_SPEC = {
    "states": "each integer minute remaining, aligned to the actual session deadline",
    "weights": "one row of weight one per order and supported head within each independent state fit",
    "paired_labels": "all actually selected paired outcomes, separately by head and learned wait path",
    "preselection": "an order with fewer than two mature outcome cells for both heads cannot form a pair",
    "spline_pruning": "reuse the shared MARS fit with principal-submatrix screening and exact ambiguous ties",
    "maturity": "both path outcomes must be available strictly before the first forward decision",
    "selection": "same arms and hinge complexity for every fold, fixed before forward evaluation",
    "fallback": "at any minute use the matching A action for unavailable B; A uses current capacity action",
    "arms": {arm.name: {"features": [_FEATURES[i] for i in arm.features], "method": arm.method,
                       "wait": arm.wait, "gate": arm.gate} for arm in _ARMS},
}


def _grid(block):
    n, width = block["schedule"].shape
    values = block["x"]
    if values.ndim == 2:
        values = values.reshape(n, width, len(_FEATURES)).transpose(1, 0, 2)
    if values.shape != (width, n, len(_FEATURES)):
        raise ValueError("T4 timing features and the session schedule disagree")
    return values


@dataclass(frozen=True)
class _MappedArray:
    path: Path
    shape: tuple[int, ...]
    dtype: np.dtype
    offset: int
    order: str

    @classmethod
    def from_memmap(cls, array):
        order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
        return cls(Path(array.filename), array.shape, array.dtype, array.offset, order)

    @contextmanager
    def view(self):
        with self.path.open("rb") as stream:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                yield np.ndarray(self.shape, dtype=self.dtype, buffer=mapped,
                                 offset=self.offset, order=self.order)


def _view(array):
    return array.view() if isinstance(array, _MappedArray) else nullcontext(array)


@dataclass
class _CapacityState:
    immediate: np.ndarray
    following: np.ndarray
    next_minute: int

    @classmethod
    def from_schedule(cls, schedule, orders):
        width = schedule.shape[1]
        if width < 2 or not len(orders) or not np.issubdtype(schedule.dtype, np.integer):
            return None
        selected = schedule[orders]
        immediate = selected == np.arange(width)
        if not np.all(immediate[:, :-1] | (selected[:, :-1] == selected[:, 1:])):
            return None
        return cls(np.packbits(immediate, axis=1, bitorder="little"),
                   np.full(len(orders), width - 1, dtype=schedule.dtype), width - 2)

    def take(self, minute):
        if minute != self.next_minute:
            return None
        immediate = self.immediate[:, minute // 8] & (1 << (minute % 8))
        next_choice = self.following
        self.following = np.where(immediate, minute, next_choice).astype(next_choice.dtype, copy=False)
        self.next_minute -= 1
        return self.following, next_choice[:, None]


@dataclass
class _OutcomeState:
    own_arms: np.ndarray
    capacity_arms: np.ndarray
    strip_minutes: int
    start: int = 0
    strip: np.ndarray | None = None
    own_values: np.ndarray | None = None
    capacity_values: np.ndarray | None = None
    now: np.ndarray | None = None

    def take(self, day, minute, scheduled):
        initializing = self.own_values is None
        if self.strip is None:
            self.start = max(0, minute - self.strip_minutes + 1)
            stop = day.width if initializing else minute + 1
            minutes = np.arange(self.start, stop)
            with _view(day.outcomes) as outcomes:
                self.strip = outcomes[day.orders, self.start:stop, :2]
            mask = np.left_shift(1, minutes % 8)[:, None]
            known = (day.mature[:, minutes // 8] & mask) != 0
            self.strip[~known] = np.nan

        if initializing:
            terminal = self.strip[:, -1]
            keep = (len(terminal), len(self.own_arms), terminal.shape[1])
            self.own_values = np.broadcast_to(terminal[:, None, :], keep).copy()
            if len(self.capacity_arms):
                self.capacity_values = terminal.copy()

        self.now = self.strip[:, minute - self.start]
        later = np.empty((len(self.now), len(self.own_arms) + len(self.capacity_arms), 2),
                         dtype=self.now.dtype)
        later[:, self.own_arms] = self.own_values
        if self.capacity_values is not None:
            later[:, self.capacity_arms] = self.capacity_values[:, None, :]
            immediate = scheduled == minute
            self.capacity_values[immediate] = self.now[immediate]
        if minute == self.start:
            self.strip = None
        return self.now, later

    def advance(self, active):
        order, arm = np.nonzero(active[:, self.own_arms])
        self.own_values[order, arm] = self.now[order]
        self.now = None


@dataclass
class _FoldDay:
    x: np.ndarray | _MappedArray
    side: np.ndarray
    schedule: np.ndarray | _MappedArray
    outcomes: np.ndarray | _MappedArray
    width: int
    mature: np.ndarray
    orders: np.ndarray
    continuations: np.ndarray
    seen: np.ndarray
    eligible_heads: np.ndarray
    capacity: _CapacityState | None
    feature_lookback: int = 0
    feature_start: int = 0
    earlier_features: np.ndarray | None = None
    outcome_state: _OutcomeState | None = None


def _open_fold_day(source, cutoff, arm_count):
    names = ("x", "side", "schedule", "outcomes", "maturity_ns")
    file_source = isinstance(source, (str, Path))
    if file_source:
        source = Path(source)
        if data._ns(source.name + "T00:00:00+00:00") >= cutoff:
            raise ValueError("T4 timing training date is outside its forward boundary")
        block = {name: np.load(source / (name + ".npy"), mmap_mode=None if name == "side" else "r",
                               allow_pickle=False) for name in names}
    else:
        block = source
        if "first_at" in block and data._ns(str(block["first_at"])) >= cutoff:
            raise ValueError("T4 timing training session is outside its forward boundary")
    x = _grid(block)
    schedule, side = block["schedule"], block["side"]
    outcomes, maturity = block["outcomes"], block["maturity_ns"]
    if (side.shape != schedule.shape[:1] or np.any((side < 0) | (side > 1))
            or outcomes.shape != (*schedule.shape, 4) or maturity.shape != (*schedule.shape, 2)):
        raise ValueError("T4 timing fold projection has an invalid schema")
    if np.any((schedule < np.arange(schedule.shape[1])) | (schedule >= schedule.shape[1])):
        raise ValueError("T4 timing historic capacity choice crosses the session boundary")
    mature = np.isfinite(outcomes[..., :2]) & (maturity < cutoff)
    mature[..., 1] &= outcomes[..., 2] == 1
    by_head = mature.sum(axis=1) >= 2
    orders = np.flatnonzero(by_head.any(axis=1))
    width = schedule.shape[1]
    # Retain one bit per minute and head for the orders that can still train.
    packed = np.packbits(mature[orders], axis=1, bitorder="little")
    continuations = np.full((len(orders), arm_count), width - 1, dtype=np.int16)
    seen = np.zeros((len(orders), arm_count, 2), dtype=bool)
    capacity = _CapacityState.from_schedule(schedule, orders) if file_source else None
    if file_source:
        x, schedule, outcomes = (_MappedArray.from_memmap(block[name])
                                 for name in ("x", "schedule", "outcomes"))
    return _FoldDay(x, side, schedule, outcomes, width, packed, orders, continuations, seen,
                    by_head.sum(axis=0), capacity)


def _mature_values(day, outcomes, rows, starts):
    values = outcomes[day.orders[rows], starts, :2].copy()
    starts = np.asarray(starts)
    mask = np.left_shift(1, starts % 8)[..., None]
    known = (day.mature[rows, starts // 8] & mask) != 0
    values[~known] = np.nan
    return values


def _capacity_choices(day, minute):
    cached = day.capacity.take(minute) if day.capacity is not None else None
    if cached is not None:
        return cached
    with _view(day.schedule) as schedule:
        return schedule[day.orders, minute], schedule[day.orders, minute + 1, None]


_FEATURE_CACHE_BYTES = 128 * 1024**2
_MAX_EARLIER_FEATURE_MINUTES = 7


def _configure_feature_reads(dates):
    """Budget the earlier-minute copies across all dates in this fit."""
    eligible = [(day, len(day.orders) * day.x.shape[2] * day.x.dtype.itemsize)
                for day in dates if isinstance(day.x, _MappedArray) and len(day.x.shape) == 3
                and day.x.order == "C" and day.width > 2 and len(day.orders)]
    bytes_per_minute = sum(size for _, size in eligible)
    if not bytes_per_minute:
        return
    lookback = min(_MAX_EARLIER_FEATURE_MINUTES, _FEATURE_CACHE_BYTES // bytes_per_minute)
    if lookback:
        for day, _ in eligible:
            day.feature_lookback = lookback
        return
    # Keep one earlier minute for as many dates as fit in the same limit.
    remaining = _FEATURE_CACHE_BYTES
    for day, size in eligible:
        if size <= remaining:
            day.feature_lookback = 1
            remaining -= size


def _features_at(day, minute):
    earlier = day.earlier_features
    if earlier is not None and day.feature_start <= minute < day.feature_start + len(earlier):
        current = earlier[minute - day.feature_start]
        if minute == day.feature_start:
            day.earlier_features = None
        return current
    day.earlier_features = None
    with _view(day.x) as x:
        if x.ndim == 2:
            return x[day.orders * day.width + minute]
        if day.feature_lookback and minute:
            day.feature_start = max(0, minute - day.feature_lookback)
            day.earlier_features = x[day.feature_start:minute, day.orders]
        return x[minute, day.orders]


_OUTCOME_CACHE_BYTES = 96 * 1024**2
_MAX_OUTCOME_STRIP_MINUTES = 8


def _configure_outcome_reads(dates, own_wait):
    """Budget outcome strips and the actually chosen future values across dates."""
    own_arms, capacity_arms = np.flatnonzero(own_wait), np.flatnonzero(~own_wait)
    eligible = [(day, len(day.orders) * 2 * day.outcomes.dtype.itemsize)
                for day in dates if day.capacity is not None and day.width > 2
                and isinstance(day.outcomes, _MappedArray) and day.outcomes.dtype.kind == "f"]
    bytes_per_minute = sum(size for _, size in eligible)
    if not bytes_per_minute:
        return
    # One copy per own arm, one shared capacity copy when used, and room for
    # the terminal minute in the first strip.
    fixed = len(own_arms) + bool(len(capacity_arms)) + 1
    strip = min(_MAX_OUTCOME_STRIP_MINUTES, _OUTCOME_CACHE_BYTES // bytes_per_minute - fixed)
    if strip >= 2:
        for day, _ in eligible:
            day.outcome_state = _OutcomeState(own_arms, capacity_arms, strip)
        return
    remaining = _OUTCOME_CACHE_BYTES
    for day, size in eligible:
        needed = (fixed + 2) * size
        if needed <= remaining:
            day.outcome_state = _OutcomeState(own_arms, capacity_arms, 2)
            remaining -= needed


def _advance_continuations(day, minute, active):
    if day.outcome_state is not None:
        day.outcome_state.advance(active)
    else:
        day.continuations[active] = minute


def _minute_inputs(day, minute, own_wait, dtype):
    rows = day.orders
    current = _features_at(day, minute)
    scheduled, capacity = _capacity_choices(day, minute)
    if day.outcome_state is not None:
        now, later = day.outcome_state.take(day, minute, scheduled)
    else:
        waits = np.where(own_wait, day.continuations, capacity)
        local_rows = np.arange(len(rows))
        with _view(day.outcomes) as outcomes:
            now = _mature_values(day, outcomes, local_rows, minute)
            later = _mature_values(day, outcomes, local_rows[:, None], waits)
    targets = ((later.astype(dtype, copy=False) - now.astype(dtype, copy=False)[:, None, :])
               * np.array([1, -1]))
    return current, day.side[rows], scheduled, np.isfinite(now), targets


@dataclass(frozen=True)
class _Head:
    basis: models._Basis
    term: models._Terms
    columns: tuple[int, ...]

    def predict(self, x):
        return self.term.evaluate(self.basis, self.basis.standardized(x[:, self.columns]))


def _ready(x, arm):
    if not arm.needs:
        return np.ones(len(x), dtype=bool)
    missing, requires_history = _READINESS[arm.needs]
    ready = (x[:, missing] == 0).all(axis=1)
    if requires_history:
        ready &= x[:, _HISTORY] > 0
    return ready


def _readiness_masks(x, arms):
    masks = {}
    for arm in arms:
        if arm.needs not in masks:
            masks[arm.needs] = _ready(x, arm)
    return masks


def _ready_matrix(x, arms):
    masks = _readiness_masks(x, arms)
    return np.column_stack([masks[arm.needs] for arm in arms])


def _fit_masks(x, arms, now_known, targets):
    masks = _readiness_masks(x, arms)
    ready = np.column_stack([masks[arm.needs] for arm in arms])
    available = {}
    for needs, mask in masks.items():
        present = now_known & mask[:, None] if needs else now_known
        available[needs] = np.count_nonzero(present, axis=0)
    candidates = np.asarray([available[arm.needs] for arm in arms], dtype=np.int64)
    # A finite paired difference already proves its current outcome was finite.
    paired = np.isfinite(targets)
    paired &= ready[..., None]
    return ready, paired, candidates


def _standardize(values):
    x = values.astype(np.float64, copy=False)
    mean = x.mean(axis=0)
    scale = x.std(axis=0, mean=mean[None, :])
    scale[scale <= np.finfo(float).eps * np.maximum(1.0, np.abs(mean))] = 1.0
    return models._Basis(mean, scale)


def _pruning_screen(gram, active):
    columns = np.asarray(active)
    eigen, vectors = np.linalg.eigh(gram[np.ix_(columns, columns)])
    if eigen[0] <= 1e-7 * eigen[-1]:
        return None
    inverse_diagonal = np.square(vectors) @ (1 / eigen)
    error_scale = 128 * np.finfo(float).eps * eigen[-1] / eigen[0]
    return columns, eigen, vectors, inverse_diagonal, error_scale


def _prune_mars(state, active, *, geometry=None, screens=None):
    """Screen removals and batch the exact inverses needed to resolve ambiguity."""
    if len(active) == 2:
        return [active[0]]
    if screens is None:
        screening = _pruning_screen(state.gram, active)
    else:
        key = tuple(active)
        if key not in screens:
            screens[key] = _pruning_screen(state.gram, active)
        screening = screens[key]
    candidates = np.arange(1, len(active))
    if screening is not None:
        columns, eigen, vectors, inverse_diagonal, error_scale = screening
        cross = state.cross[columns, 2]
        coef = vectors @ ((vectors.T @ cross) / eigen)
        increases = np.square(coef) / inverse_diagonal
        error = error_scale * (abs(state.square) + np.abs(cross * coef).sum())
        candidates = candidates[increases[1:] <= increases[1:].min() + error]
    subsets = [active[:j] + active[j + 1:] for j in candidates]
    if len(subsets) == 1:
        return subsets[0]
    if geometry is not None:
        geometry.prime_subsets(subsets)
    return min(subsets, key=lambda subset: models._fit_subset(state, subset, geometry=geometry)[0])


def _spline_design(basis, z):
    # Keep the same contiguous BLAS design. Write hinges directly into its columns.
    if len(z) <= 16_384:
        return basis.full(z)
    chunk = 16_384
    knots = np.asarray(models.KNOTS)
    linear = basis.linear_width
    width = linear + z.shape[1] * 2 * len(knots)
    design = np.empty((len(z), width))
    design[:, 0] = 1
    design[:, 1:linear] = z
    shifts = np.empty((min(chunk, len(z)), z.shape[1], len(knots)))
    for begin in range(0, len(z), chunk):
        rows = slice(begin, begin + chunk)
        values = z[rows]
        offsets = shifts[:len(values)]
        hinges = design[rows, linear:].reshape(len(values), z.shape[1], len(knots), 2)
        np.subtract(values[:, :, None], knots, out=offsets)
        np.maximum(offsets, 0, out=hinges[..., 0])
        negative = hinges[..., 1]
        np.minimum(offsets, 0, out=negative)
        np.multiply(negative, -1, out=negative)
    return design


def _fit_group(x, targets, group, rows, arms):
    """Share the basis and weighted moments only for exactly equal order masks."""
    columns = sorted({col for i, _ in group for col in arms[i].features})
    z = x[np.ix_(rows, columns)].astype(np.float64, copy=False)
    union = _standardize(z)
    np.subtract(z, union.location, out=z)
    np.divide(z, union.scale, out=z)
    splines = any(arms[i].method == "mars" for i, _ in group)
    design = _spline_design(union, z) if splines else np.column_stack((np.ones(len(z)), z))
    response = np.column_stack([targets[rows, i, head] for i, head in group])
    gram = design.T @ design
    cross = design.T @ response
    squares = np.einsum("ij,ij->j", response, response)
    positions = {col: p for p, col in enumerate(columns)}
    term_width = 2 * len(models.KNOTS)
    fit = {}
    duplicates = {}
    layouts = {}
    for j, (i, head) in enumerate(group):
        arm = arms[i]
        key = (arm.features, arm.method, response[:, j].tobytes())
        if key in duplicates:
            fit[i, head] = duplicates[key]
            continue
        layout_key = arm.features, arm.method
        layout = layouts.get(layout_key)
        if layout is None:
            subset = np.asarray([positions[col] for col in arm.features], dtype=np.intp)
            basis = models._Basis(union.location[subset], union.scale[subset])
            indices = np.r_[0, subset + 1]
            if arm.method == "mars":
                hinge = union.linear_width + term_width * subset[:, None] + np.arange(term_width)
                indices = np.r_[indices, hinge.ravel()]
            subset_gram = gram[np.ix_(indices, indices)]
            geometry = models._MarsGeometry(subset_gram) if arm.method == "mars" else None
            prune = partial(_prune_mars, geometry=geometry, screens={}) if geometry is not None else None
            layout = layouts[layout_key] = (basis, indices, subset_gram, geometry, prune)
        basis, indices, subset_gram, geometry, prune = layout
        rhs = np.zeros((len(indices), 3))
        rhs[:, 2] = cross[indices, j]
        state = models._Stats(subset_gram, rhs, float(squares[j]))
        if geometry is None:
            term = models._ridge(state, basis.linear_width, False)
        else:
            term = models._mars(state, basis.linear_width, geometry=geometry, prune=prune)
        fit[i, head] = duplicates[key] = _Head(basis, term, arm.features)
    return fit


def _fit_level(x, targets, paired, side, arms):
    by_side = []
    for direction in (0, 1):
        rows = np.flatnonzero(side == direction)
        groups = {}
        for i in range(len(arms)):
            for head in range(2):
                mask = paired[rows, i, head]
                if mask.any():
                    key = np.packbits(mask).tobytes()
                    groups.setdefault(key, (mask, []))[1].append((i, head))
        fit = {}
        for mask, entries in groups.values():
            fit.update(_fit_group(x, targets, entries, rows[mask], arms))
        by_side.append(tuple(tuple(fit.get((i, h)) for h in range(2)) for i in range(len(arms))))
    return tuple(by_side)


def _decisions(x, side, schedule_now, minute, level, arms, ready, *, own_wait_only=False):
    immediate = schedule_now == minute
    starts = np.empty((len(x), len(arms)), dtype=bool)
    fallback = np.empty_like(starts)
    direction_rows = [np.flatnonzero(side == direction) for direction in range(2)]
    row_groups = {}
    predictions = {}
    for i, arm in enumerate(arms):
        # Capacity-wait heads still train and replay. Their training labels do not
        # depend on the starts from this pass, and no own-wait arm falls back to them.
        if own_wait_only and arm.wait != "own":
            starts[:, i] = False
            fallback[:, i] = False
            continue
        bet = np.zeros(len(x), dtype=bool)
        proved = np.zeros(len(x), dtype=bool)
        required = 1 if arm.gate == "cost" else 2
        for direction in range(2):
            heads = level[direction][i][:required] if level is not None else (None,)
            if any(head is None for head in heads):
                continue
            # The readiness matrix uses the same mask for arms with the same inputs.
            group = direction, arm.needs
            rows = row_groups.get(group)
            if rows is None:
                matching_side = direction_rows[direction]
                rows = row_groups[group] = matching_side[ready[matching_side, i]]
            if not len(rows):
                continue
            features = None
            checks = []
            for head in heads:
                key = group, id(head)
                check = predictions.get(key)
                if check is None:
                    if features is None:
                        features = x[rows]
                    forecast = head.predict(features)
                    check = predictions[key] = (np.isfinite(forecast), forecast >= 0)
                checks.append(check)
            finite, nonnegative = checks[0]
            if required == 2:
                finite = finite & checks[1][0]
                nonnegative = nonnegative & checks[1][1]
            proved[rows] = finite
            bet[rows] = nonnegative
        backup = immediate if arm.fallback is None else starts[:, arm.fallback]
        starts[:, i] = np.where(proved, bet, backup)
        fallback[:, i] = ~proved
    return starts, fallback


def fit(history, predict_from, *, guard=None, primary_only=False):
    """Fit every reachable policy state, using the same actions in labels and replay."""
    if predict_from is None:
        raise ValueError("T4 backward induction requires a frozen forward maturity boundary")
    cutoff = data._ns(predict_from)
    arms = _PRIMARY if primary_only else _ARMS
    own_wait = np.asarray([arm.wait == "own" for arm in arms])
    dates = [_open_fold_day(source, cutoff, len(arms)) for source in history]
    _configure_feature_reads(dates)
    _configure_outcome_reads(dates, own_wait)
    max_width = max((day.width for day in dates), default=0)
    levels = []
    candidate = np.zeros((len(arms), 2), dtype=np.int64)
    used = np.zeros_like(candidate)
    for remaining in range(1, max_width):
        if guard is not None and (remaining == 1 or remaining % 15 == 0):
            guard()
        active_days = [day for day in dates if day.width > remaining and len(day.orders)]
        if not active_days:
            levels.append(None)
            continue
        count = sum(len(day.orders) for day in active_days)
        outcome_type = np.result_type(*(day.outcomes.dtype for day in active_days))
        current = np.empty((count, len(_FEATURES)),
                           dtype=np.result_type(*(day.x.dtype for day in active_days)))
        side = np.empty(count, dtype=np.result_type(*(day.side.dtype for day in active_days)))
        scheduled = np.empty(count, dtype=np.result_type(*(day.schedule.dtype for day in active_days)))
        minute = np.empty(count, dtype=np.int16)
        now_known = np.empty((count, 2), dtype=bool)
        targets = np.empty((count, len(arms), 2), dtype=np.result_type(outcome_type, np.int64))
        slices = []
        begin = 0
        for day in active_days:
            m = day.width - 1 - remaining
            part = slice(begin, begin + len(day.orders))
            current[part], side[part], scheduled[part], now_known[part], targets[part] = (
                _minute_inputs(day, m, own_wait, outcome_type))
            minute[part] = m
            slices.append((day, m, part))
            begin = part.stop
        ready, paired, available = _fit_masks(current, arms, now_known, targets)
        candidate += available
        used += paired.sum(axis=0)
        fit_level = _fit_level(current, targets, paired, side, arms)
        levels.append(fit_level)
        activate, _ = _decisions(current, side, scheduled, minute, fit_level, arms, ready,
                                 own_wait_only=True)
        for day, m, part in slices:
            _advance_continuations(day, m, activate[part])
            day.seen |= paired[part]
    orders = sum((day.seen.sum(axis=0) for day in dates), np.zeros_like(candidate))
    return {
        "levels": tuple(levels),
        "primary_only": primary_only,
        "eligible": {
            "training_plan_count": sum(len(day.side) for day in dates),
            "possibly_pairable_any_head": sum(len(day.orders) for day in dates),
            "possibly_pairable_by_head": sum((day.eligible_heads for day in dates),
                                             np.zeros(2, dtype=int)).tolist(),
        },
        "coverage": {arm.name: {"available_now": candidate[i].tolist(), "paired_used": used[i].tolist(),
                                "distinct_fit_orders": orders[i].tolist()}
                     for i, arm in enumerate(arms)},
    }


def assert_same_fit(reference, candidate):
    """Check selected terms and fitted parameters before reusing an archived fold."""
    if fit_receipt(reference) != fit_receipt(candidate):
        raise ValueError("T4 bounded fit changed the supported sample")
    for old_level, new_level in zip(reference["levels"], candidate["levels"], strict=True):
        if old_level is None or new_level is None:
            if old_level is not new_level:
                raise ValueError("T4 bounded fit changed supported decision minutes")
            continue
        for old_side, new_side in zip(old_level, new_level, strict=True):
            for old_arm, new_arm in zip(old_side, new_side, strict=True):
                for old, new in zip(old_arm, new_arm, strict=True):
                    if old is None or new is None:
                        if old is not new:
                            raise ValueError("T4 bounded fit changed supported prediction heads")
                        continue
                    if old.columns != new.columns:
                        raise ValueError("T4 bounded fit changed the head inputs")
                    for before, after in ((old.basis.location, new.basis.location),
                                          (old.basis.scale, new.basis.scale),
                                          (old.term.columns, new.term.columns),
                                          (old.term.coefficients, new.term.coefficients)):
                        np.testing.assert_array_equal(before, after)


def fit_receipt(bundle):
    return {"primary_only": bundle["primary_only"], "decision_states": len(bundle["levels"]),
            "head_order": list(models.HEADS), "eligible": bundle["eligible"], "coverage": bundle["coverage"]}


def actions(block, bundle):
    """Choose at most one start per order; unavailable realtime can recover next minute."""
    x = _grid(block)
    schedule, side = block["schedule"], block["side"]
    n, width = schedule.shape
    arms = _PRIMARY if bundle and bundle.get("primary_only", False) else _ARMS
    if width == 0:
        return {arm.name: [] for arm in arms}
    shape = n, len(arms)
    chosen = np.full(shape, width - 1, dtype=np.int16)
    reason = np.full(shape, "deadline_attempt", dtype=object)
    first_fallback = np.full(shape, -1, dtype=np.int16)
    fallback_count = np.zeros(shape, dtype=np.int16)
    pending = np.ones(shape, dtype=bool)
    levels = bundle["levels"] if bundle else ()
    for m in range(width - 1):
        active = np.flatnonzero(pending.any(axis=1))
        if not len(active):
            break
        remaining = width - 1 - m
        level = levels[remaining - 1] if remaining <= len(levels) else None
        current = x[m, active]
        start, fell_back = _decisions(current, side[active], schedule[active, m], m, level,
                                      arms, _ready_matrix(current, arms))
        fell_back &= pending[active]
        rows, policy = np.where(fell_back)
        rows = active[rows]
        fallback_count[rows, policy] += 1
        fresh = first_fallback[rows, policy] < 0
        first_fallback[rows[fresh], policy[fresh]] = m
        start &= pending[active]
        rows, policy = np.where(start)
        fallback = fell_back[rows, policy]
        rows = active[rows]
        chosen[rows, policy] = m
        reason[rows, policy] = ["model_trigger" if not missing else
                               ("clock_fallback" if arms[i].fallback is not None else "capacity_fallback")
                               for i, missing in zip(policy, fallback, strict=True)]
        pending[rows, policy] = False
    return {
        arm.name: [dict(start=int(start), reason=why, fallback_at=None if first < 0 else int(first),
                    fallback_minutes=int(count))
               for start, why, first, count in zip(chosen[:, i], reason[:, i], first_fallback[:, i],
                                                  fallback_count[:, i], strict=True)]
        for i, arm in enumerate(arms)
    }
