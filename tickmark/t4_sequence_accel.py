"""Exact streaming utilities for the T4 ten-experiment engineering pass."""
import numpy as np


def score_sequence_bank(block, model_pairs, sequence_batches, *, chunk_size=8192, predict=None):
    """Score all available round/arm pairs with one materialized chunk per side."""
    n = len(block["x"])
    output = {name: np.full((n, 4), np.nan) for name in model_pairs}
    if not output:
        return output
    selected_side = block["side"][block["plan"]]
    has_sequence = block["anchor"] >= 0
    for side in (0, 1):
        rows = np.flatnonzero((selected_side == side) & has_sequence)
        for start in range(0, len(rows), chunk_size):
            part = rows[start:start + chunk_size]
            current = block["x"][part]
            assets = block["plan_assets"][block["plan"][part]]
            sequence = sequence_batches(block, part)
            for name, pair in model_pairs.items():
                model = pair[side]
                values = (model.predict(current, assets, sequence) if predict is None
                          else predict(model, current, assets, sequence))
                output[name][part] = values
    return output


def sequence_slices(ready, batch_size):
    """Use exact minibatch slices only when all rows are ready."""
    if ready.all():
        for start in range(0, len(ready), batch_size):
            yield slice(start, start + batch_size)
    else:
        eligible = np.flatnonzero(ready)
        for start in range(0, len(eligible), batch_size):
            yield eligible[start:start + batch_size]


def remaining_teacher_wait(block, grid):
    """Locate each strictly later teacher event without altering missing-data fallback."""
    owners = block["plan"]
    if not len(owners):
        return np.empty(0, dtype=np.int16)
    schedule = block["schedule"]
    minute = block["minute"]
    deadline = grid.shape[1] - 1
    known = np.isfinite(grid)
    clocks = np.arange(deadline + 1, dtype=np.int16)
    events = np.where((grid >= 0) | ~known, clocks, deadline + 1)
    reverse = events[:, ::-1]
    np.minimum.accumulate(reverse, axis=1, out=reverse)
    event = events[owners, np.minimum(minute + 1, deadline)]
    chosen = (minute < deadline) & (event <= deadline)
    owner, slot = owners[chosen], event[chosen]
    waits = np.full(len(owners), deadline, dtype=np.int16)
    waits[chosen] = np.where(known[owner, slot], slot, schedule[owner, slot])
    return waits