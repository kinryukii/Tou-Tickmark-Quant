"""Synthetic checks for the five changes made before T4 development replay."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import t4_sector_data as inputs
from . import t4_timing as runner
from . import t4_timing_models as models
from . import t4_timing_report as report

CUTOFF = datetime(2024, 4, 2, 14, 30, tzinfo=timezone.utc)


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _example():
    """Completely invented costs, with different conditions on both sides."""
    per_side, width = 48, 5
    orders = 2 * per_side
    x = np.zeros((orders, width, len(inputs.FEATURES)), np.float32)
    x[..., inputs.FEATURES.index("capacity_history_count")] = 20
    p = inputs.FEATURES.index("side_signed_return_5m")
    x[:per_side:2, :, p] = .01
    x[per_side::2, :, p] = .01
    schedule = np.full((orders, width), width - 1, dtype=np.int16)
    side = np.repeat([0, 1], per_side).astype(np.int8)
    outcomes = np.broadcast_to([0., 1., 1., 0.], (orders, width, 4)).copy()
    outcomes[..., 0] = [2., 4., 1., 6., 3.]
    outcomes[::2, 1, 0] = 0.
    maturity = np.full((orders, width, 2), inputs._ns(CUTOFF) - 60_000_000_000, dtype=np.int64)
    return {"x": x.reshape(-1, x.shape[-1]), "schedule": schedule, "side": side, "outcomes": outcomes,
            "maturity_ns": maturity, "first_at": np.asarray("2024-04-01T14:30:00+00:00")}


def verify(root, gate):
    rounds = []
    started = perf_counter()
    day, plans = next(inputs.iter_days(root, gate, gate["first_decision"], gate["last_decision"], runner.SHARES,
                                      first_minute=30, include_training_only=True))
    project = runner.project(day, plans, gate["cutoff"])
    previous = inputs.pack(day, plans, lambda *_: 0, cutoff=gate["cutoff"])
    for key in runner.FIELDS:
        np.testing.assert_array_equal(project[key], previous[key])
    projected = sum(project[key].nbytes for key in runner.FIELDS)
    previous_bytes = sum(values.nbytes for values in previous.values())
    _check(projected < previous_bytes and bool(plans), "T4 optimized tabular projection did not remove unused state")
    rounds.append({"round": 1, "change": "project only tabular fitting data", "checked_orders": len(plans),
                   "previous_bytes": previous_bytes, "projected_bytes": projected,
                   "seconds": round(perf_counter() - started, 3)})

    first = _example()
    _check(int(np.max(first["schedule"])) == 4, "T4 synthetic example must exercise a five-state policy")
    with threadpool_limits(limits=2):
        fit = models.fit([first], CUTOFF)
        actions = models.actions(first, fit)
        started = perf_counter()
        future = {key: value.copy() for key, value in first.items()}
        future["maturity_ns"][0, 0, :] = inputs._ns(CUTOFF)
        qualified = models.fit([future], CUTOFF)
        future["outcomes"][0, 0] = [-5000., 0., 1., 8000.]
        changed = models.fit([future], CUTOFF)
        _check(models.actions(first, qualified) == models.actions(first, changed)
               and models.fit_receipt(qualified) == models.fit_receipt(changed),
               "T4 prediction depends on evidence matured at or after the forward boundary")
        late = {**first, "first_at": np.asarray(CUTOFF.isoformat())}
        try:
            models.fit([late], CUTOFF)
        except ValueError:
            pass
        else:
            raise ValueError("T4 accepted a training session at the forward boundary")
        rounds.append({"round": 2, "change": "enforce maturity separately for each path and head",
                       "cutoff_mutation_and_rejected_session": True, "seconds": round(perf_counter() - started, 3)})

        started = perf_counter()
        own = [row["start"] for row in actions["a_mars"]]
        capacity = [row["start"] for row in actions["a_mars_capacity"]]
        _check(set(own) == {2} and set(capacity) == {0},
               "T4 same-policy continuation did not learn the invented cheaper later action independently")
        rounds.append({"round": 3, "change": "fit backwards using each policy's own later decisions",
                       "own_start": own[0], "capacity_label_start": capacity[0], "checked_orders": len(own),
                       "seconds": round(perf_counter() - started, 3)})

        started = perf_counter()
        gap = {**first, "x": first["x"].copy()}
        # At the first minute B has no usable price feature. A waits, and B can act on
        # newly usable price information at the next minute.
        first_price_validity = inputs.FEATURES.index("side_signed_return_5m_missing")
        gap["x"][::5, first_price_validity] = 1.
        replayed = models.actions(gap, fit)
        resumed = [order for order in replayed["b_mars"]
                   if order["fallback_at"] == 0 and order["reason"] == "model_trigger" and order["start"] > 0]
        _check(bool(resumed), "T4 intraday policy did not re-enter after a missing-price minute")
        wait = report.WaitMatch()
        wait.observe("2024-04-01", "buy", 1., 4, 1)
        _check(wait.choose("2024-04-01", "SYN", "buy", 1., 4, 4)["start"] == 4
               and wait.choose("2024-04-02", "SYN", "buy", 1., 4, 4)["start"] == 1,
               "Matched wait used same-day starts or discarded an earlier OOF start")
        rounds.append({"round": 4, "change": "minute-by-minute recovery and earlier-only matched wait",
                       "recovered_orders": len(resumed), "seconds": round(perf_counter() - started, 3)})

        started = perf_counter()
        earlier = {**first, "first_at": np.asarray("2024-03-28T14:30:00+00:00")}
        larger = models.fit([earlier, first], CUTOFF, primary_only=True)
        control = models.fit([first], CUTOFF, primary_only=True)
        coverage = lambda bundle: models.fit_receipt(bundle)["coverage"]["b_mars"]["distinct_fit_orders"][0]
        directory = runner.LAYOUT.path("training", "engineering", "t4", runner.DESIGN)
        with TemporaryDirectory(prefix=".timing-check-", dir=directory) as check:
            path = Path(check) / "2024-04-01"
            runner.checkpoint(path, first)
            mapped = models.fit([path], CUTOFF)
            models.assert_same_fit(fit, mapped)
            _check(actions == models.actions(first, mapped), "T4 bounded fit changed replay actions")
        expanded, original = coverage(larger), coverage(control)
        _check(expanded == 2 * original and expanded > 0,
               "T4 expanding fit failed to retain all eligible orders in the additional session")
        rounds.append({"round": 5, "change": "expand the eligible fit history under the same fold boundary",
                       "control_supported_orders": original, "expanding_supported_orders": expanded,
                       "bounded_file_fit_equal": True,
                       "seconds": round(perf_counter() - started, 3)})

    for row in rounds:
        runner.notify("optimization_verified", **row)
    return rounds

