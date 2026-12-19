"""Execution-only batch formation of the frozen T4 settlement receipt."""
import numpy as np

from . import t4_research_replay as replay
from .t4_intraday_data import STRESS_RATE_MULTIPLIER


def settle_many(plan, starts, *, stress=False):
    """Settle several starts in one call, with scalar output identity."""
    indices = replay._indices(plan, list(starts))
    if len(indices) <= 1 or _volume_can_change_fallback(plan, stress):
        return {int(start): replay.settle(plan, start, stress=stress) for start in indices}
    outcomes, lengths = replay._measure(plan, indices, stress)
    result = {}
    for start, values, length in zip(indices, outcomes, lengths, strict=True):
        start = int(start)
        cost, fill, proof, opportunity = values
        proved = bool(proof)
        fill_reason, cost_reason = replay._reason(plan, start, stress, int(length), fill, proved, cost)
        result[start] = dict(
            cost_bps=replay._number(cost),
            known_fill_fraction=replay._number(fill),
            fill_complete_evidence=proved,
            unfilled_opportunity_bps=replay._number(opportunity),
            reason=fill_reason if cost_reason == "scored" else cost_reason,
            fill_reason=fill_reason,
            cost_reason=cost_reason,
        )
    return result


def _volume_can_change_fallback(plan, stress):
    # One extreme volume can select Decimal fallback for a whole NumPy batch.
    # Scalar receipts fall back only where that volume is encountered, so keep
    # the scalar path for all starts of these rare plans.
    if plan._profile_data is None:
        return False
    nonmissing = plan._profile_data.volume[plan._valid]
    if not len(nonmissing):
        return False
    maximum = int(nonmissing.max())
    rate = plan._rate * STRESS_RATE_MULTIPLIER if stress else plan._rate
    numerator, _ = (rate * 1_000_000).as_integer_ratio()
    return maximum >= 2**53 or maximum * numerator > np.iinfo(np.int64).max

