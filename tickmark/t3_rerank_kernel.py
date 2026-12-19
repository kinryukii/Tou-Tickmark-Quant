"""Select frozen T3 scores and the registered percentile blends within peer groups."""

from math import isfinite

from .evaluation import _ranks
from .t3_nomination import TRADE_RANK


STAGES = (
    "separate scope projection and full score sorts",
    "linear top-pick selection instead of full score sorts",
    "share score projection between the two candidate scopes",
    "accumulate score coverage and winners without per-method lists",
    "evaluate all three integer percentile blends in one pass",
    "skip percentile sorting when equal and RFF share a winner",
)
BLEND_WEIGHTS = ((3, 1), (2, 2), (1, 3))
EMPTY = (None, 0)


def _score(value):
    return value if value is not None and isfinite(value) else None


def _project(group, *, inside):
    projected = []
    for index, (asset, rank, equal, learned, rff) in enumerate(group):
        in_pool = 1 <= rank <= TRADE_RANK
        if inside and not in_pool:
            continue
        equal, learned, rff = _score(equal), _score(learned), _score(rff)
        legacy = _score((2 * equal + rff) / 3) if equal is not None and rff is not None else None
        projected.append((index, asset, in_pool, (equal, learned, rff, legacy)))
    return projected


def _pick(choices, stage):
    if not choices:
        return EMPTY
    if stage == 0:
        picked = sorted(choices)[0]
    else:
        picked = min(choices)
    return picked[2], sum(1 << index for _, _, index in choices)


def _select(projected, stage):
    return tuple(
        _pick([(-scores[method], asset, index)
               for index, asset, _, scores in projected if scores[method] is not None], stage)
        for method in range(4)
    )


def _select_accumulated(projected):
    best = [None] * 4
    masks = [0] * 4
    for index, asset, _, scores in projected:
        bit = 1 << index
        for method, score in enumerate(scores):
            if score is None:
                continue
            masks[method] |= bit
            choice = (-score, asset, index)
            if best[method] is None or choice < best[method]:
                best[method] = choice
    return tuple((choice[2] if choice is not None else None, mask)
                 for choice, mask in zip(best, masks, strict=True))


def _twice_ranks(shared, method):
    # Both frozen models use the same securities, so multiplying average
    # ranks by two preserves exact ties at every registered blend weight.
    return [int(2 * rank) for rank in _ranks([row[method] for row in shared])]


def _blend_reference(shared, equal_ranks, rff_ranks, stage):
    return tuple(
        _pick([(-(equal_weight * equal + rff_weight * rff), asset, index)
               for (index, asset, _, _), equal, rff in zip(shared, equal_ranks, rff_ranks, strict=True)], stage)
        for equal_weight, rff_weight in BLEND_WEIGHTS
    )


def _blend_one_pass(shared, equal_ranks, rff_ranks):
    low = middle = high = None
    mask = 0
    for (index, asset, _, _), equal, rff in zip(shared, equal_ranks, rff_ranks, strict=True):
        mask |= 1 << index
        choice_low = (-(3 * equal + rff), asset, index)
        choice_middle = (-(equal + rff), asset, index)
        choice_high = (-(equal + 3 * rff), asset, index)
        if low is None or choice_low < low:
            low = choice_low
        if middle is None or choice_middle < middle:
            middle = choice_middle
        if high is None or choice_high < high:
            high = choice_high
    return (low[2], mask), (middle[2], mask), (high[2], mask)


def _common(inside):
    return [(index, asset, scores[0], scores[2])
            for index, asset, _, scores in inside if scores[0] is not None and scores[2] is not None]


def _blend(inside, scoped, stage):
    if stage >= 5:
        equal, rff = scoped[0], scoped[2]
        if equal[0] == rff[0]:
            return ((equal[0], equal[1] & rff[1]),) * len(BLEND_WEIGHTS)
    shared = _common(inside)
    if not shared:
        return (EMPTY,) * len(BLEND_WEIGHTS)
    equal_ranks, rff_ranks = _twice_ranks(shared, 2), _twice_ranks(shared, 3)
    if stage >= 4:
        return _blend_one_pass(shared, equal_ranks, rff_ranks)
    return _blend_reference(shared, equal_ranks, rff_ranks, stage)


def _group(group, stage, blend):
    full = _project(group, inside=False)
    inside = [row for row in full if row[2]] if stage >= 2 else _project(group, inside=True)
    if stage >= 3:
        original, scoped = _select_accumulated(full), _select_accumulated(inside)
    else:
        original, scoped = _select(full, stage), _select(inside, stage)
    if blend:
        scoped += _blend(inside, scoped, stage)
    return original, scoped


def interior_scores(group, weight_tick):
    """Yield scoped common-support scores on the original zero-to-one scale."""
    if weight_tick not in (1, 2, 3):
        raise ValueError("The interior blend weight must be one, two or three quarter ticks.")
    shared = _common(_project(group, inside=True))
    if len(shared) == 1:
        yield shared[0][0], 0.5
    elif shared:
        equal_weight, rff_weight = BLEND_WEIGHTS[weight_tick - 1]
        count = 8 * (len(shared) - 1)
        ranks = zip(shared, _twice_ranks(shared, 2), _twice_ranks(shared, 3), strict=True)
        for (index, _, _, _), equal, rff in ranks:
            yield index, (equal_weight * equal + rff_weight * rff) / count


def solve(days, stage, *, blend):
    """Yield winners and score-support bitmasks in the supplied date/group order."""
    if not isinstance(stage, int) or stage not in range(len(STAGES)):
        raise ValueError("Invalid T3 reranking stage.")
    for day in days:
        yield tuple(_group(group, stage, blend) for group in day)
