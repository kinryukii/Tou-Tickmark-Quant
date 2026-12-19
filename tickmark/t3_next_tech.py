"""T3 tech mechanism comparisons on the frozen five-session labels and date-weighted folds."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from . import data, t3_challenger, t3_direction_models, t3_joint_models as joint
from . import t3_mixed_probability_repair as repair, t3_residual_momentum as residual
from . import t3_tech_refit as technology, t3_vote_change as votes
from .methods import _utc


SECTORS = ("XLK", "XLC", "XLF")
SPECS = tuple(f"T{number:02}" for number in range(1, 14))
FRAME = {"T01": (), "T02": (), "T03": ("residual",), "T04": ("vote",),
         "T05": ("residual", "vote"), "T06": ("path",), "T07": ("path", "spline"),
         "T08": ("exposure",), "T09": ("exposure", "peers"), "T10": (), "T11": (),
         "T12": ("trend",), "T13": ("residual", "path", "spline")}
OPTION = "double_empirical"
ANCHOR = joint.PARAMS["mixed"]["empirical_multiplier"][OPTION]
ALPHA = joint.PARAMS["mixed"]["fixed_alpha"]
SLOPE_PENALTY = 40.0
BETA_LOOKBACK = 60
BETA_RIDGE = 0.25
PEERS = 5
MIN_PEERS = 2
TREE = {"n_estimators": 40, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 10,
        "random_state": 271828}
RANK = {"ndcg_at": 3, "relevance_grades": 5, "leaf_l2": 0.25, "max_abs_leaf": 3.}
CONTRAST = repair._CONTRAST
PARAMS = {
    "specs": FRAME, "controls": "frozen round-two mixed model and ten- and twenty-session strength",
    "shared_model": joint.PARAMS["mixed"], "mixed_option": OPTION,
    "target": "own class and U/D use own labels, rank uses industry-relative labels",
    "weights": "equal total per decision date on each target's mature input support",
    "random_slope": {"specs": ["T02", "T13"], "column": "standardized ten-session relative strength",
                     "absent_slope": 0., "fixed_penalty": SLOPE_PENALTY,
                     "probability": "contrast-coded joint L-BFGS with diagonal preconditioning, repaired intercept initialization",
                     "optimizer_max_iterations": 1000, "optimizer_gtol": 1e-8},
    "residual": residual.RULES, "vote_protocol": votes.PROTOCOL,
    "exposure": {"lookback_sessions": BETA_LOOKBACK, "last_fit_session": "t-2",
                 "ridge_on_standardized_daily_factors": BETA_RIDGE, "etfs": technology.ETFS,
                 "conditioning": "beta times previously available relative ETF 20-session move; unrestricted beta also included",
                 "peer_count": PEERS, "peer_minimum": MIN_PEERS, "peer_return": "t-1 own excess over XLK"},
    "spline": {"degree": 1, "internal_knots": 1, "knot_quantile": 0.5,
               "early_training_prefix": 0.8, "hinges": ["ten_times_twenty", "age_times_realized_relative"]},
    "tree": TREE, "lambdamart": RANK,
    "trend": "five strict same-sign observed close changes follow active change; otherwise reverse; rank by date",
    "feature_values": "use available unchanged frozen anchor features; optional additions encode known/unknown explicitly",
}


def sources(layout, cutoff):
    return {"residual": residual.inventory(layout.data, cutoff), "votes": votes.inventory(layout.data, cutoff),
            "technology": technology.sources(layout, cutoff)}


@dataclass
class Context:
    prices: object
    members: object
    market: dict
    vote: object
    t2_daily: dict
    audit: dict
    day: str | None = None
    peer: dict = field(default_factory=dict)
    residual_designs: dict = field(default_factory=dict)


def project(loaded, layout, cutoff, *, admitted=None, base_context=None):
    del base_context  # Shared T2 context stores 10/20-day totals, not the daily beta input.
    binding = sources(layout, cutoff)
    if admitted is not None and admitted != binding:
        raise ValueError("T3 mechanism input changed after trial registration")
    market, market_receipt = residual.load_market(layout.data, cutoff, expected_inventory=binding["residual"])
    vote, vote_receipt = votes.load(layout.data, cutoff, expected_inventory=binding["votes"])
    states = {}
    t2 = binding["technology"]
    if "state_sha256" in t2:
        sessions = loaded[2]
        for row in technology._rows(layout, technology.T2_VARIANT, technology.OBSERVATION,
                                    "state.jsonl.gz", t2["state_sha256"], cutoff):
            day = row["session"]
            if day not in sessions or _clock(row["decision_at"]) > _clock(sessions[day][2]):
                continue
            state = row["state"]
            states[day] = (
                tuple(state.get(etf, {}).get("return_1") for etf in technology.SYMBOLS),
                tuple(state.get(etf, {}).get("vs_xlk_20") for etf in technology.ETFS),
            )
    return Context(loaded[-1], t3_challenger._member_items(loaded), market, vote, states,
                   {"residual_input": market_receipt["delivery_id"], "vote_input": vote_receipt["id"],
                    "t2_state_sha256": t2.get("state_sha256"), "eligible_t2_dates": len(states),
                    "feature_rows": Counter(), "residual_missing": Counter()})


@lru_cache(maxsize=4096)
def _clock(value):
    return _utc(value, cutoff=True)


def _residual(context, asset, industry, stamp, index):
    day = context.day
    if industry not in context.residual_designs:
        design, reason = None, "insufficient 140-session return history"
        if index + 1 >= residual.REQUIRED_CLOSES:
            dates = context.prices.days[index + 1 - residual.REQUIRED_CLOSES:index + 1]
            try:
                market = residual._log_returns([context.market.get(d) for d in dates])
            except LookupError:
                reason = "missing or invalid SPY history"
            else:
                market_design = np.column_stack((np.ones(len(market)), market))
                design, reason = residual._industry_design(context.prices, industry, dates, stamp, market_design)
        context.residual_designs[industry] = (design, reason)
    design, reason = context.residual_designs[industry]
    if design is not None:
        dates = context.prices.days[index + 1 - residual.REQUIRED_CLOSES:index + 1]
        try:
            stock = residual._stock_returns(context.prices, asset, dates, stamp)
        except LookupError:
            reason = "missing or discontinuous as-of stock history"
        else:
            pinv, evaluation = design
            value = float(np.sum(stock[residual.ESTIMATION:] - evaluation @ (pinv @ stock[:residual.ESTIMATION])))
            if np.isfinite(value):
                return value
            reason = "non-finite residual momentum"
    context.audit["residual_missing"][industry + ":" + (reason or day)] += 1
    return None


def _peer_context(context, stamp, index):
    prices, day = context.prices, context.day
    if index < 6:
        return {}
    universe = [
        asset for asset, records in context.members(day)
        if (row := data._membership(records, day, stamp))
        and row["benchmark"] == "XLK" and row["rank"] <= 200
    ]
    trading_days = prices.days
    state = context.t2_daily.get(day)
    beta_days = trading_days[index-BETA_LOOKBACK:index] if index >= BETA_LOOKBACK+2 else ()
    X = None
    if state and beta_days and all(d in context.t2_daily for d in beta_days):
        daily = np.array([context.t2_daily[d][0] for d in beta_days], dtype=float)
        if np.isfinite(daily).all() and (daily > -1).all() and state[0][0] is not None and state[0][0] > -1:
            market = np.log1p(daily[:, 0])
            factors = np.log1p(daily[:, 1:]) - market[:, None]
            scale = factors.std(axis=0)
            if (scale > 1e-10).all():
                X = (factors - factors.mean(axis=0)) / scale
                B = np.linalg.solve(X.T @ X + len(X) * BETA_RIDGE * np.eye(X.shape[1]), X.T)
    exposure, lagged, trend = {}, {}, {}
    for asset in universe:
        try:
            last_moves = residual._stock_returns(prices, asset, trading_days[index-5:index+1], stamp)
        except LookupError:
            pass
        else:
            recent = float(np.expm1(last_moves[-1]))
            same_direction = (last_moves > 0).all() or (last_moves < 0).all()
            trend[asset] = recent if same_direction else -recent
        if X is None:
            continue
        try:
            stock = residual._stock_returns(prices, asset, trading_days[index-BETA_LOOKBACK-2:index], stamp)
        except LookupError:
            continue
        # T2 state recorded on session d supplies the return ending one regular session before d.
        exposure[asset] = (B @ (stock[:-1] - market)) / scale
        lagged[asset] = float(stock[-1] - np.log1p(state[0][0]))

    ordered = sorted(trend, key=lambda asset: (trend[asset], asset))
    if len(ordered) > 1:
        percentile = (rankdata([trend[asset] for asset in ordered], method="average") - 1.) / (len(ordered)-1)
        trends = dict(zip(ordered, map(float, percentile), strict=True))
    else:
        trends = {}
    out = {asset: {"next_trend": value} for asset, value in trends.items()}
    assets = sorted(exposure)
    if not assets:
        return out
    beta = np.asarray([exposure[asset] for asset in assets])
    distances = np.sum((beta[:, None, :] - beta[None, :, :])**2, axis=2)
    np.fill_diagonal(distances, np.inf)
    for i, asset in enumerate(assets):
        nearby = np.argsort(distances[i], kind="stable")[:min(PEERS, len(assets) - 1)]
        prev = [lagged[assets[j]] for j in nearby]
        beta_fields = tuple(map(float, exposure[asset]))
        point = out.setdefault(asset, {})
        point.update(next_exposure=(*beta_fields, *(b * move if move is not None else None
                                                     for b, move in zip(beta_fields, state[1], strict=True))),
                     next_peers=float(np.mean(prev)) if len(prev) >= MIN_PEERS else None,
                     next_peer_count=len(prev))
    return out


def enrich(raw, context):
    """Use only the feature clocks of the frozen decision panel; preserve optional gaps."""
    industry, stamp = raw["benchmark"], raw["decision_at"]
    if industry not in SECTORS or not 1 <= raw["rank"] <= 200 or raw.get("base_features") is None:
        return {}
    day, asset = stamp[:10], raw["asset"]
    index = context.prices.index[day]
    if context.day != day:
        context.day = day
        context.residual_designs.clear()
        context.peer = None
    stock_residual = _residual(context, asset, industry, stamp, index)
    point = {"next_residual20": stock_residual}
    if industry == "XLK":
        if context.peer is None:
            context.peer = _peer_context(context, stamp, index)
        quarter, public_from, delta = context.vote.details(day, asset)
        point.update(next_vote_delta=delta, next_vote_quarter=quarter,
                     next_vote_days=(date.fromisoformat(day) - date.fromisoformat(public_from)).days if public_from else None)
        point.update(context.peer.get(asset, {}))
    for key, value in point.items():
        if value is not None:
            context.audit["feature_rows"][industry + ":" + key] += 1
    return point


def _masked(values):
    return tuple(item for value in values for item in (float(value) if value is not None else 0., float(value is not None)))


def _path(row):
    ranks = row["rank_predictions"]
    ten, twenty = ranks.get("relative_10"), ranks.get("relative_20")
    signal = row.get("signal_event") or {}
    age, done = signal.get("signal_age_sessions"), signal.get("signal_realized_relative_change")
    return (ten * twenty if None not in (ten, twenty) else None, age, done,
            age * done if None not in (age, done) else None)


def _knots(rows):
    days = sorted({row["decision_at"][:10] for row in rows})
    if not days:
        return (None, None)
    endpoint = days[max(0, int(len(days) * PARAMS["spline"]["early_training_prefix"]) - 1)]
    paths = [_path(row) for row in rows if row["decision_at"][:10] <= endpoint]
    values = ([path[index] for path in paths if path[index] is not None] for index in (0, 3))
    return tuple(float(np.median(valid)) if len(set(valid)) > 1 else None for valid in values)


def _features(row, spec, cuts):
    view = row["_tech"]
    profile = FRAME[spec]
    if not profile:
        return view
    values = []
    for feature in profile:
        if feature == "path":
            values.extend(_path(row))
        elif feature == "spline":
            path = _path(row)
            values.extend(None if cut is None or path[i] is None else max(path[i] - cut, 0.)
                          for i, cut in zip((0, 3), cuts, strict=True))
        elif feature == "exposure":
            values.extend(row.get("next_exposure", (None,) * 6))
        else:
            fields = {"residual": "next_residual20", "vote": "next_vote_delta", "peers": "next_peers",
                      "trend": "next_trend"}
            values.append(row.get(fields[feature]))
    return (*view, *_masked(values))


def _slope(rows):
    return np.asarray([np.nan if (value := row["rank_predictions"].get("relative_10")) is None else value
                       for row in rows], dtype=float)


def _slope_scale(values, weight):
    ok = np.isfinite(values)
    if ok.any():
        center, scale = joint._scale(values[ok, None], weight[ok])
        return float(center[0]), float(scale[0])
    return 0., 1.


def _standardized_slope(slope, center, scale):
    return np.where(np.isfinite(slope), (slope-center) / scale, 0.)


@dataclass
class _Slope:
    population: np.ndarray
    assets: np.ndarray
    intercept: np.ndarray
    slope: np.ndarray

    def score(self, x, assets, strength):
        prediction = x @ self.population
        if not len(self.assets):
            return prediction
        ids = np.minimum(np.searchsorted(self.assets, assets), len(self.assets) - 1)
        known = self.assets[ids] == assets
        index = ids[known]
        prediction[known] += self.intercept[index] + strength[known, None] * self.slope[index]
        return prediction


def _continuous(x, target, assets, dates, slope, random):
    if random == "intercept":
        return joint._mixed_continuous(x, target, assets, dates, ANCHOR)
    w = joint._weights(dates)
    gram, rhs, fixed = joint._population(x, target, w)
    if random == "fixed":
        return _Slope(fixed, assets[:0], np.empty((0, target.shape[1])), np.empty((0, target.shape[1]))), None
    ids, group = np.unique(assets, return_inverse=True)
    g = len(ids)
    penalty = ANCHOR * joint._variance_ratio(target - x @ fixed, group, g, w)
    # One random intercept and one random slope per stock. Eliminate the 2x2 stock blocks.
    wx = w[:, None] * x
    wy = w[:, None] * target
    cross = np.stack((joint._group_sum(group, wx, g), joint._group_sum(group, wx * slope[:, None], g)), axis=1)
    local_target = np.stack((joint._group_sum(group, wy, g),
                             joint._group_sum(group, wy * slope[:, None], g)), axis=1)
    mass, first, second = (joint._group_sum(group, w * slope**power, g) for power in (0, 1, 2))
    population, offsets = [], []
    for column, shrinkage in enumerate(penalty):
        block = np.empty((g, 2, 2))
        block[:, 0, 0] = mass + (shrinkage if np.isfinite(shrinkage) else 1e20)
        block[:, 0, 1] = block[:, 1, 0] = first
        block[:, 1, 1] = second + SLOPE_PENALTY
        pre = np.linalg.solve(block, cross)
        target_local = local_target[:, :, column]
        reduction = np.einsum("gaf,gah->fh", cross, pre)
        beta = np.linalg.solve(gram - reduction, rhs[:, column] - np.einsum("gaf,ga->f", pre, target_local))
        effect = np.linalg.solve(block, (target_local - cross @ beta)[..., None])[..., 0]
        population.append(beta)
        offsets.append(effect)
    effects = np.stack(offsets, axis=2)
    return _Slope(np.column_stack(population), ids, effects[:, 0], effects[:, 1]), penalty


def _logistic_slope(x, label, ids, dates, spread, anchor, intercept_penalty):
    names, group = np.unique(ids, return_inverse=True)
    w = joint._weights(dates)
    size, total, f = len(names), float(w.sum()), x.shape[1]
    group_sum = lambda values: joint._group_sum(group, values, size)
    incl_stock = intercept_penalty is not None and np.isfinite(intercept_penalty)
    intercept_penalty = float(intercept_penalty) if incl_stock else 1.
    ridge_beta = np.full(f, ALPHA)
    ridge_beta[0] = 0.
    rescale_x = np.sqrt(total / np.maximum((w[:, None] * x**2).sum(axis=0) + ridge_beta, 1.))
    rescale_a = np.sqrt(total / (group_sum(w) + intercept_penalty)) if incl_stock else np.zeros(size)
    rescale_b = np.sqrt(total / (group_sum(w * spread**2) + SLOPE_PENALTY))
    local = np.zeros((size, 2))
    if incl_stock:
        local[np.searchsorted(names, anchor.assets)] = anchor.offsets @ CONTRAST
    fixed = anchor.population @ CONTRAST
    a0 = local / rescale_a[:, None] if incl_stock else local
    start = np.vstack((fixed / rescale_x[:, None], a0, np.zeros_like(local))).ravel()

    def objective(flat):
        parameters = flat.reshape(-1, 2)
        beta = parameters[:f] * rescale_x[:, None]
        a = parameters[f:f+size] * rescale_a[:, None]
        b = parameters[f+size:] * rescale_b[:, None]
        logits = (x @ beta + a[group] + spread[:, None] * b[group]) @ CONTRAST.T
        norm = logsumexp(logits, axis=1)
        loss = np.dot(w, norm - np.einsum("ij,ij->i", label, logits))
        loss += (np.sum(ridge_beta[:, None] * beta**2) + intercept_penalty * np.sum(a*a)
                 + SLOPE_PENALTY * np.sum(b*b)) / 2.
        delta = ((np.exp(logits - norm[:, None]) - label) @ CONTRAST) * w[:, None]
        grad = np.vstack(((x.T @ delta + ridge_beta[:, None] * beta) * rescale_x[:, None],
                          (group_sum(delta) + intercept_penalty * a) * rescale_a[:, None],
                          (group_sum(delta * spread[:, None]) + SLOPE_PENALTY * b) * rescale_b[:, None]))
        return loss / total, grad.ravel() / total

    opt = minimize(objective, start, method="L-BFGS-B", jac=True,
                   options={"maxiter": PARAMS["random_slope"]["optimizer_max_iterations"],
                            "gtol": PARAMS["random_slope"]["optimizer_gtol"], "ftol": 1e-13})
    gradient = float(np.max(np.abs(opt.jac)))
    history = {"iterations": int(opt.nit), "max_gradient_per_weight": gradient if np.isfinite(gradient) else None}
    if not np.isfinite(opt.x).all() or not np.isfinite(gradient) or gradient > 2e-7:
        return anchor, {**history, "status": "intercept_only_slope_not_converged"}
    value = opt.x.reshape(-1, 2)
    return _Slope((value[:f] * rescale_x[:, None]) @ CONTRAST.T, names,
                  (value[f:f+size] * rescale_a[:, None]) @ CONTRAST.T,
                  (value[f+size:] * rescale_b[:, None]) @ CONTRAST.T), {**history, "status": "converged"}


def _direction(x_raw, y, assets, dates, x, slope, random):
    own = np.isfinite(y[:, 0])
    counts = y[own, :3].sum(axis=0).astype(int)
    if np.min(counts) < t3_direction_models.PARAMS["minimum_rows_per_direction_class"]:
        return None, {"status": "insufficient_historical_classes", "class_rows": counts.tolist()}
    if random == "fixed":
        names, groups = np.unique(assets[own], return_inverse=True)
        target = y[own, :3]
        w = joint._weights(dates[own])
        start = np.zeros((x.shape[1], 2))
        start[0] = np.log(np.average(target, weights=w, axis=0)) @ CONTRAST
        fixed, _, audit = repair._solve(x[own], target, w, groups, start, 0, np.inf)
        head = joint._RandomIntercept(fixed @ CONTRAST.T, names[:0], np.empty((0, 3)))
        return head if audit["status"] == "converged" else None, audit
    fitted = repair.fit(x_raw, y, assets, dates, OPTION)
    anchor = fitted.direction
    if random == "intercept" or anchor is None:
        return anchor, fitted.audit
    enhanced, extra = _logistic_slope(x[own], y[own, :3], assets[own], dates[own], slope[own], anchor,
                                       fitted.audit.get("stock_penalty"))
    return enhanced, {**fitted.audit, "random_slope": extra}


def _point_score(model, x, names, slope):
    return model.score(x, names, slope) if isinstance(model, _Slope) else model.score(x, names)


@dataclass
class Mixed:
    center: np.ndarray
    scale: np.ndarray
    slope_scale: tuple
    direction: object
    heads: dict
    knots: tuple

    def score(self, x, assets, slope):
        z = np.column_stack((np.ones(len(x)), (x-self.center) / self.scale))
        spread = _standardized_slope(slope, *self.slope_scale)
        result = {}
        if self.direction is not None:
            result["probability"] = softmax(_point_score(self.direction, z, assets, spread), axis=1)
        for keys, model in self.heads.items():
            values = _point_score(model, z, assets, spread)
            for i, key in enumerate(keys):
                result[key] = np.maximum(values[:, i], 0.) if key in ("up", "down") else values[:, i]
        return result


def _fit_mixed(spec, train, labels, names, days, knots):
    x_raw = np.asarray([_features(row, spec, knots) for row in train])
    random = "fixed" if spec == "T01" else ("slope" if spec in ("T02", "T13") else "intercept")
    z, y, assets, dates, center, scale = joint._prepare(x_raw, labels, names, days)
    x = np.column_stack((np.ones(len(z)), z))
    strength = _slope(train)
    slope_scale = _slope_scale(strength, joint._weights(dates))
    span = _standardized_slope(strength, *slope_scale)
    probability, audit = _direction(x_raw, y, assets, dates, x, span, random)
    heads, trace = {}, []
    for known, columns in joint._mask_groups(y[:, 3:]):
        keys = tuple(("up", "down", "relative")[i] for i in columns)
        fitted, penalty = _continuous(x[known], y[np.ix_(known, [i+3 for i in columns])],
                                      assets[known], dates[known], span[known], random)
        heads[keys] = fitted
        trace.append({"heads": keys, "rows": int(known.sum()), "dates": len(set(dates[known])),
                      "intercept_penalties": None if penalty is None else
                      [float(x) if np.isfinite(x) else None for x in penalty]})
    return Mixed(center, scale, slope_scale, probability, heads, knots), {"direction": audit, "fitted": trace,
                                                                          "knots": knots, "random": random}


@dataclass
class LambdaMART:
    steps: tuple

    def predict(self, x):
        score = np.zeros(len(x))
        for tree, step in self.steps:
            score += TREE["learning_rate"] * step[tree.apply(x)]
        return score


def _paired_dates(labels, days):
    order = np.argsort(days, kind="stable")
    ordered_days = days[order]
    bins = np.flatnonzero(ordered_days[1:] != ordered_days[:-1]) + 1
    valid = []
    for ids in np.split(order, bins):
        if len(ids) < 2 or np.ptp(labels[ids]) <= 0:
            continue
        relevance = np.rint((RANK["relevance_grades"]-1) * (rankdata(labels[ids], method="average")-1) / (len(ids)-1))
        if len(np.unique(relevance)) >= 2:
            valid.append((ids, relevance.astype(int)))
    return valid


def _fit_lambda(x, grades, groups):
    discount = np.zeros(max(map(len, groups)))
    k = min(RANK["ndcg_at"], len(discount))
    discount[:k] = 1. / np.log2(np.arange(k)+2)
    moves = np.zeros(len(x))
    gains = (2. ** grades) - 1.
    winners, losers, scale, dates = [], [], [], []
    for i, ids in enumerate(groups):
        gain = gains[ids]
        j, h = np.where(gain[:, None] > gain[None, :])
        normalization = np.sort(gain)[::-1] @ discount[:len(ids)]
        winners.extend(ids[j])
        losers.extend(ids[h])
        scale.extend((gain[j]-gain[h]) / normalization)
        dates.extend(np.full(len(j), i, dtype=int))
    winners, losers, scale, dates = map(np.asarray, (winners, losers, scale, dates))
    score = np.zeros(len(x))
    stages = []
    for stage in range(TREE["n_estimators"]):
        for ids in groups:
            moves[ids[np.argsort(-score[ids], kind="stable")]] = discount[:len(ids)]
        delta = scale * np.abs(moves[winners] - moves[losers])
        mass = np.bincount(dates, weights=delta, minlength=len(groups))
        delta = delta / mass[dates]
        q = expit(np.clip(score[losers] - score[winners], -50., 50.))
        pair_gradient = delta * q
        pair_hessian = pair_gradient * (1. - q)
        grad = np.bincount(winners, weights=pair_gradient, minlength=len(x)) - np.bincount(
            losers, weights=pair_gradient, minlength=len(x))
        hess = np.bincount(winners, weights=pair_hessian, minlength=len(x)) + np.bincount(
            losers, weights=pair_hessian, minlength=len(x))
        positive = hess > 1e-14
        if not positive.any():
            break
        proxy = np.divide(grad, hess, out=np.zeros_like(grad), where=positive)
        tree = DecisionTreeRegressor(max_depth=TREE["max_depth"], min_samples_leaf=TREE["min_samples_leaf"],
                                     random_state=TREE["random_state"] + stage)
        tree.fit(x[positive], proxy[positive], sample_weight=hess[positive])
        leaf = tree.apply(x)
        step = np.bincount(leaf, weights=grad, minlength=tree.tree_.node_count) / (
            np.bincount(leaf, weights=hess, minlength=tree.tree_.node_count) + RANK["leaf_l2"])
        step = np.clip(step, -RANK["max_abs_leaf"], RANK["max_abs_leaf"])
        score += TREE["learning_rate"] * step[leaf]
        stages.append((tree, step))
    return LambdaMART(tuple(stages)), int(len(scale))


def _trees(train, values, dates, minimum):
    known = np.isfinite(values)
    ready = [row for row, ok in zip(train, known, strict=True) if ok]
    y, sessions = values[known], dates[known]
    pairs = _paired_dates(y, sessions)
    audit = {"shared_relative_dates": len(pairs), "singleton_or_tied_dates": len(set(sessions)) - len(pairs),
             "fitted": False}
    if len(pairs) < minimum:
        return {}, audit
    indices = np.concatenate([rows for rows, _ in pairs])
    grades = np.concatenate([grades for _, grades in pairs])
    groups = np.split(np.arange(len(indices)), np.cumsum([len(rows) for rows, _ in pairs])[:-1])
    x = np.asarray([ready[i]["_tech"] for i in indices])
    gbr = GradientBoostingRegressor(**TREE).fit(x, y[indices], sample_weight=joint._weights(sessions[indices]))
    lambdamart, count = _fit_lambda(x, grades, groups)
    return {"T10": gbr, "T11": lambdamart}, {**audit, "shared_relative_rows": len(indices), "fitted": True,
                                           "pairs": count, "lambdamart_stages": len(lambdamart.steps)}


def _target(row, maturity, outcome, start):
    value, clock = row.get(outcome), row.get(maturity)
    if value is None or clock is None or _clock(clock) >= start:
        return None
    if not _clock(row["decision_at"]) < _clock(row["end_at"]) <= _clock(clock):
        raise ValueError("T3 tech mechanism target maturity violates the frozen five-day clock")
    return float(value)


def _training(rows, start, minimum):
    qualified, own, rel = [], [], []
    for row in rows:
        if row.get("_tech") is None or _clock(row["decision_at"]) >= start:
            continue
        a = _target(row, "_own_maturity", "own_return", start)
        b = _target(row, "_relative_maturity", "y", start)
        if a is not None or b is not None:
            qualified.append(row)
            own.append(a if a is not None else np.nan)
            rel.append(b if b is not None else np.nan)
    own, relative = np.asarray(own, dtype=float), np.asarray(rel, dtype=float)
    dates = np.asarray([row["decision_at"][:10] for row in qualified])
    ow, re = np.isfinite(own), np.isfinite(relative)
    if len(set(dates[ow])) < minimum:
        ow[:] = False
    if len(set(dates[re])) < minimum:
        re[:] = False
    target = np.full((len(qualified), 6), np.nan)
    target[ow, :3] = np.eye(3)[t3_direction_models.classify(own[ow])]
    target[ow, 3], target[ow, 4], target[re, 5] = np.maximum(own[ow], 0.), np.maximum(-own[ow], 0.), relative[re]
    keep = ow | re
    selected = [row for row, ok in zip(qualified, keep, strict=True) if ok]
    return selected, target[keep], np.asarray([row["asset"] for row in selected]), dates[keep]


def _predict(models, rows, trained_counts):
    output = {row["sample_id"]: {} for row in rows}
    if not rows:
        return output
    assets = np.asarray([row["asset"] for row in rows])
    slope = _slope(rows)
    for spec, model in models.items():
        if isinstance(model, Mixed):
            x = np.asarray([_features(row, spec, model.knots) for row in rows])
            raw = model.score(x, assets, slope)
        elif model is None:
            raw = {}
        else:
            x = np.asarray([row["_tech"] for row in rows])
            raw = {"relative": model.predict(x)}
        for i, row in enumerate(rows):
            point = {key: (value[i].tolist() if value.ndim == 2 else float(value[i])) for key, value in raw.items()}
            if spec in ("T10", "T11"):
                anchor = output[row["sample_id"]].get("T01", {})
                point = {**{k: v for k, v in anchor.items() if k != "relative"}, **point}
            point["relative_asset_history_rows"] = trained_counts.get(row["asset"], 0)
            output[row["sample_id"]][spec] = point
    return output


def fit_predict(sectors, validation, start, min_dates, cutoff):
    """Fit thirteen fixed technology comparisons using only labels mature before the origin."""
    origin, end = _clock(start), _clock(cutoff)
    if origin > end or end > _clock(data.HARD_STOP) or min_dates < 1:
        raise ValueError("T3 technology mechanism fold exceeds its registered development boundary")
    train, labels, names, days = _training(sectors.get("XLK", ()), origin, min_dates)
    audit = {"own_rows": int(np.isfinite(labels[:, 0]).sum()), "relative_rows": int(np.isfinite(labels[:, 5]).sum()),
             "own_dates": len(set(days[np.isfinite(labels[:, 0])])), "relative_dates": len(set(days[np.isfinite(labels[:, 5])])),
             "specs": {}}
    models = {}
    if not train:
        return models, audit, {}
    cuts = _knots(train)
    with threadpool_limits(limits=1):
        for spec in SPECS:
            if spec in ("T10", "T11"):
                continue
            models[spec], audit["specs"][spec] = _fit_mixed(spec, train, labels, names, days, cuts)
        trees, tree_audit = _trees(train, labels[:, 5], days, min_dates)
        models.update({spec: trees.get(spec) for spec in ("T10", "T11")})
        audit["specs"].update({spec: dict(tree_audit, own_heads="reuse T01") for spec in ("T10", "T11")})
        tests = [row for row in validation if row["industry"] == "XLK" and row.get("_tech") is not None]
        if any(not origin <= _clock(row["decision_at"]) < end for row in tests):
            raise ValueError("T3 technology validation rows exceed their outer-fold decision boundary")
        counts = Counter(names[np.isfinite(labels[:, 5])])
        return models, audit, _predict(models, tests, counts)
