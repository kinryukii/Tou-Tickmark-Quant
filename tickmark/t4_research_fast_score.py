"""Execution-only faster accumulation for a frozen T4 final report."""
from collections import defaultdict
from threading import Lock

from . import t4_research as frozen, t4_research_score as score


_REPORT_LOCK = Lock()


class _FastMeans:
    __slots__ = ("sums", "counts")

    def __init__(self):
        self.sums = defaultdict(int)
        self.counts = defaultdict(int)

    def add(self, name, value):
        if value is not None:
            self.sums[name] += value
            self.counts[name] += 1

    def mean(self, name):
        count = self.counts[name]
        return self.sums[name] / count if count else None


def _fast_pair_add(pair, day, left, right):
    pair.plans += 1
    stats = pair.days.get(day)
    if stats is None:
        pair.days[day] = stats = _FastMeans()
    left_cost, _, left_fill, left_unfilled = left
    right_cost, _, right_fill, right_unfilled = right
    if left_cost is None or right_cost is None:
        cost = None
        pair.missing_cost[score._missing(left_cost, right_cost)] += 1
    else:
        cost = right_cost - left_cost
        stats.add("cost_saving_bps", cost)
    if left_fill is None or right_fill is None:
        fill = None
        pair.missing_fill[score._missing(left_fill, right_fill)] += 1
    else:
        fill = left_fill - right_fill
        stats.add("fill_fraction_change", fill)
    if cost is not None and fill is not None:
        stats.add("joint_cost_saving_bps", cost)
        stats.add("joint_fill_fraction_change", fill)
    if left_unfilled is not None and right_unfilled is not None:
        stats.add("unfilled_opportunity_saving_bps", right_unfilled - left_unfilled)


def report(ledgers, calendar):
    """Run scoring with identical float update order and result serialization.

    The coordinator calls this only after its fitting workers have joined.
    Restore the original helpers even if report validation fails.
    """
    with _REPORT_LOCK:
        means, paired_add = score._Means, score._Pair.add
        try:
            score._Means = _FastMeans
            score._Pair.add = _fast_pair_add
            return frozen._report(ledgers, calendar)
        finally:
            score._Means = means
            score._Pair.add = paired_add
