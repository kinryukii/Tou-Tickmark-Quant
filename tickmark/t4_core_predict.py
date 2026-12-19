"""Single-minute, ten-share T4 inference from caller-owned, already available inputs.

There is no lookup of past actions, weights or performance. The caller binds the
correct model vintage, group, side, quantity and clock and enforces the deadline.
Only the current action is returned. Unavailable is distinct from a learned wait.
"""
import numpy as np

from . import t4_tech_clock as clock


def _vector(features, name, shape, *, missing=False, dtype=np.float32):
    value = features.get(name)
    if value is None:
        return None
    x = np.asarray(value, dtype=dtype)
    if x.shape != shape or np.isinf(x).any() or (not missing and np.isnan(x).any()):
        return None
    return x


def _start(values, width=1, threshold=0.0):
    a = np.asarray(values)
    if a.size != width or not np.isfinite(a).all():
        return None
    return bool((a >= threshold).all())


def _conditional(model, features, history, live, direction, minute, remaining):
    # F5 has two target columns, no side-sign flip. Its daily inputs are the
    # as-of adapted values followed by their own availability indicators.
    from . import t4_v3_features as f

    adapted = _vector(features, "adapted", (32,), missing=True, dtype=float)
    if adapted is None:
        return None
    coef = np.asarray(model)
    if coef.shape != (1 + f.M + f.D, 2):
        return None
    columns = f.design("F5_adapted")
    row = np.r_[f.LOGSIZE[f.MAIN], history, minute, remaining,
                np.nan_to_num(live), np.isnan(live),
                np.nan_to_num(adapted), np.isfinite(adapted)]
    return _start(coef[0, direction] + row @ coef[1 + columns, direction])


def _backward(model, arm, x, direction, remaining):
    from . import t4_timing_models as timing

    levels = model["levels"]
    if not 1 <= remaining <= len(levels):
        return None
    level = levels[remaining - 1]
    arms = timing._PRIMARY if model.get("primary_only") else timing._ARMS
    name = arm.removesuffix("_rolling")
    index = next((i for i, a in enumerate(arms) if a.name == name), None)
    if level is None or index is None or not timing._ready(x, arms[index])[0]:
        return None
    count = 2 if arms[index].gate == "dual" else 1
    heads = level[direction][index][:count]
    if len(heads) != count or any(head is None for head in heads):
        return None
    return _start([head.predict(x) for head in heads], count)


def _window(model, arm, x, direction):
    from . import t4_windowed_models as window

    index = window.ARMS.index(arm)
    spec = window._ARMS[index]
    head = model["heads"][direction][index]
    if head is None or not window._readiness(x)[spec.family][0]:
        return None
    return _start(head.predict(x), threshold=spec.threshold_bps)


def _context(model, arm, x, features):
    from . import t4_wide_context as context

    daily = _vector(features, "daily", (34,), dtype=float)
    if daily is None:
        return None
    view = arm.split("_", 1)[1]
    if view == "local16":
        model, columns = model
        columns = np.asarray(columns)
        if (columns.shape != (context.WIDTH + 16,) or columns.dtype.kind not in "iu"
                or not np.array_equal(columns[:context.WIDTH], np.arange(context.WIDTH))
                or np.any(columns >= context.WIDTH + 34) or np.any(columns < 0)
                or len(np.unique(columns)) != len(columns)):
            return None
    else:
        columns = context.COLS[view]
    if model is None:
        return None
    return _start(context.apply(model, np.column_stack((x, daily[None, :])), columns))


def warming_up(method, minute):
    return minute < clock.FIRST_FULL and method.partition(".")[0] in (
        "candidates", "pairedseq", "densepairedseq", "smooth", "denseforest")


def infer(method, model, features, *, asset, side, minute, remaining):
    """Return True for launch, False for wait, None for unavailable.

    history is the five capacity inputs for ten shares. live holds the nine
    unsigned-by-side live columns. sequence is the already transformed causal
    30 x 5 window. daily is the registered 34-column context. adapted is the
    32-column as-of F5 vector with NaN for missing observations.

    Supply a single fitted arm except for the following original containers.
    Historical and fusion models take a (ridge, tree) tuple. Local histograms
    take (predictor, fitted column indices). Backward takes the levels bundle
    (control for rolling, primary for dual). Window takes the heads bundle.
    F5 takes the original two-column coefficient matrix. This function never
    selects a replacement model if the requested arm is unsupported.
    """
    if model is None or features is None or not asset or side not in ("buy", "sell"):
        return None
    if minute < clock.FIRST or remaining <= 0:
        return None
    arm = method.partition(".")[2]
    temporal = method in ("pairedseq.sequence_linear", "densepairedseq.sequence_linear",
                          "pairedseq.tcn", "densepairedseq.tcn")
    four_head = method in ("smooth.r2_str", "denseforest.r2_fusion", "denseforest.r1_extra_trees")
    candidate = method == "candidates.extra_trees"
    if warming_up(method, minute):
        # A complete 30-bar input cannot be published yet.
        return False

    history = _vector(features, "history", (5,))
    if history is None:
        return None
    if method in ("pilot15.r1_historical", "pilot15.r2_historical"):
        from . import t4_wide_two as two
        x = np.asarray([np.log1p(10), minute, remaining, *history[:2]], dtype=np.float32)
        return _start(two.score(model, x[None, None, :]))

    direction = int(side == "sell")
    backward = method in ("backward.a_mars_rolling", "backward.a_mars_dual")
    # Clock-only A models have no price or volume inputs.
    live = np.full(9, np.nan, np.float32) if backward else _vector(features, "live", (9,), missing=True)
    if live is None:
        return None
    if method == "conditional.F5_adapted":
        return _conditional(model, features, history, live, direction, minute, remaining)

    from . import t4_tech_fast as fast, t4_wide_bank as bank
    block = dict(day=[0], width=np.array([remaining + 1]), warm_offset=minute - clock.FIRST,
                 history=history[None, None, None, :], live=live[None, None, :])
    x = fast.fixed(block, 1, direction)[0]  # first size is 10, second is unused
    if backward:
        return _backward(model, arm, x, direction, remaining)
    if method == "window.v_mars_round_5":
        return _window(model, arm, x, direction)
    if method in ("context.ridge_peer16", "context.ridge_base8", "context.ridge_all34",
                  "context.hist_all34", "context.hist_local16"):
        return _context(model, arm, x, features)
    if method in ("paired.mars", "paired.mars_sector"):
        # These two routes were each fitted in a single local pool (code 1).
        return _start(model.predict(x, np.ones(1, dtype=np.int8)), 2)

    if temporal:
        sequence = _vector(features, "sequence", (30, 5))
        if sequence is None:
            return None
        return _start(model.predict(x, sequence[None]), 2)
    if candidate or four_head:
        realtime = bank.realtime(x)
        if not np.isfinite(realtime).all():
            return None
        if candidate:
            return _start(model.predict(realtime, np.asarray([asset])))
        from . import t4_research as research, t4_wide_four as four
        ids = np.asarray([research._asset_id(asset)], dtype=np.int64)
        return _start(four.signal(model, realtime, ids, None, False))
    return None
