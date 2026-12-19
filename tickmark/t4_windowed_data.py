"""T4 decision features from locally complete and already published minute windows."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from . import t4_intraday_data as inputs

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_STEP_US = inputs.STEP // _MICROSECOND
_UNKNOWN = np.iinfo(np.int64).max


def _micros(clock):
    return (clock - _EPOCH) // _MICROSECOND


def _published_windows(profile, widths):
    release = np.asarray([
        _UNKNOWN if known is None or not np.isfinite(volume) else _micros(known)
        for known, volume in zip(profile.publication, profile.volume, strict=True)
    ], dtype=np.int64)
    prefix = np.concatenate(([0.0], np.cumsum(np.where(release < _UNKNOWN, profile.volume, 0.0))))
    windows = {
        width: (
            prefix[width:] - prefix[:-width],
            np.lib.stride_tricks.sliding_window_view(release, width).max(axis=1),
        )
        for width in widths if width <= len(release)
    }
    return windows, int(release.max(initial=0))


@dataclass(frozen=True, slots=True)
class _HistoryDay:
    windows: dict
    whole_session_known_at: int


def _past_windows(history, width, starts):
    if not history:
        shape = (0, len(starts))
        return np.empty(shape), np.empty(shape, dtype=np.int64)
    totals, release_times = zip(*(day.windows[width] for day in history), strict=True)
    return np.stack(totals)[:, starts], np.stack(release_times)[:, starts]


def _available_mean(values, available, *, missing):
    count = np.count_nonzero(available, axis=0)
    mean = np.full(len(count), missing, dtype=np.float64)
    np.divide(np.sum(values, where=available, axis=0), count, out=mean, where=count > 0)
    return mean, count


class _Features:
    """Prepare and share one security-day's decision inputs across all plan sizes."""

    @staticmethod
    def capture(profile, execution_window):
        windows, last_known = _published_windows(profile, {*inputs.WINDOWS, execution_window})
        return _HistoryDay(windows, last_known)

    def __init__(self, index, profile, clocks, history, execution_window):
        self.clock_us = _micros(index.opened) + clocks * _STEP_US
        starts = clocks + inputs.NORMAL_DELAY
        self.execution_volumes, self.execution_releases = _past_windows(history, execution_window, starts)
        self.execution_available = self.execution_releases <= self.clock_us
        self.realtime = np.full((len(clocks), 3 * len(inputs.WINDOWS)), np.nan)
        self.relative_history_count = np.zeros((len(clocks), len(inputs.WINDOWS)), dtype=np.int16)
        observed, _ = _published_windows(profile, inputs.WINDOWS)
        ends = np.asarray(index.latest_known)[clocks] + 1
        for column, width in enumerate(inputs.WINDOWS):
            rows, _, _, returns, ranges = inputs._window_prices(profile, width, ends, clocks)
            self.realtime[rows, 3 * column] = returns
            self.realtime[rows, 3 * column + 1] = ranges
            available = np.flatnonzero(ends >= width)
            if not len(available):
                continue
            offsets = ends[available] - width
            volumes, releases = _past_windows(history, width, offsets)
            mean, count = _available_mean(volumes, releases <= self.clock_us[available], missing=np.nan)
            self.relative_history_count[available, column] = count
            current, current_releases = observed[width]
            ready = (current_releases[offsets] <= self.clock_us[available]) & (count > 0)
            self.realtime[available[ready], 3 * column + 2] = (
                np.log1p(current[offsets[ready]]) - np.log1p(mean[ready])
            )
        usable_full_day = any(day.whole_session_known_at <= self.clock_us[0] for day in history)
        self.legacy_realtime_ready = usable_full_day & np.isfinite(self.realtime).all(axis=1)

    def capacity(self, quantity, rate):
        raw_capacity = float(rate) * self.execution_volumes
        daily_fill = np.minimum(raw_capacity, float(quantity)) / float(quantity)
        expected_fill, history_count = _available_mean(daily_fill, self.execution_available, missing=0.0)
        expected_capacity, _ = _available_mean(raw_capacity, self.execution_available, missing=np.nan)

        # A schedule at t may compare later start times using historic evidence already
        # known at t. Historic publications arriving later today can only affect later t.
        releases = self.execution_releases
        intraday = releases[(releases > self.clock_us[0]) & (releases <= self.clock_us[-1])]
        if not len(intraday):
            schedule = inputs._schedule(expected_fill)
        else:
            schedule = np.empty(len(expected_fill), dtype=np.int32)
            updates = np.unique(np.searchsorted(self.clock_us, intraday))
            boundaries = np.concatenate(([0], updates, [len(expected_fill)]))
            for first, last in zip(boundaries[:-1], boundaries[1:], strict=True):
                visible_fill, _ = _available_mean(daily_fill, releases <= self.clock_us[first], missing=0.0)
                schedule[first:last] = inputs._schedule(visible_fill)[first:last]
        return expected_fill, history_count, schedule, expected_capacity


def iter_days(root, gate, first, last, share_sizes, *, first_minute=inputs.FIRST_MINUTE,
              include_training_only=True):
    """Use the shared admitted roster and attach local, causally available features."""
    yield from inputs.iter_days(
        root, gate, first, last, share_sizes, first_minute=first_minute,
        include_training_only=include_training_only, window_features=_Features,
    )
