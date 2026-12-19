"""Predeclared industry-specific T3 development study. No live or formal entry."""
from . import data, methods, t3_direction as direction, t3_direction_features as paths
from .t3_rff_evaluation import ROUND_TRIP_BPS, REPLICATES

NAME = "sector-retrain-v1"
PRIMARY = ("XLY", "XLC", "XLI", "XLK", "XLF", "XLV")
SHORT = "XLP"
ACTIVE = (*PRIMARY, SHORT)
BASE = tuple(data.FEATURES)
ENHANCED = tuple(paths.ENHANCED_FEATURES)
ADAPTED = (
    *(f"total_ret_{n}" for n in (1, 3, 5, 10, 20, 40, 60, 120)),
    *(f"vs_ma{n}" for n in (10, 20, 50, 120)),
    "ma10_20", "ma20_50", "ma50_120",
    *(f"vol{n}" for n in (5, 10, 20, 60)),
    "down20", "up20", "high20", "low20", "drawdown20", "high60", "low60", "drawdown60",
    "volume_change20", "volume_change60", "volume5_20", "volume20_60", "turnover_change20",
)
EXTRA = {
    "XLY": ENHANCED[len(BASE):],
    "XLC": ("relative_strength_10", "relative_strength_20", "prior_peer_excess_mean",
            "prior_peer_excess_positive_share", "prior_peer_excess_mean_present",
            "prior_peer_excess_positive_share_present"),
    "XLI": ("vs_ma20", "ma20_50", "high60", "volume5_20"),
    "XLK": ("relative_strength_10", "relative_strength_20", "down20", "up20", "drawdown20",
            "high60", "volume5_20", "ma20_50"),
    "XLF": ("relative_strength_10", "relative_strength_20", "down20", "drawdown20",
            "relative_overnight_gap"),
    "XLV": ("relative_strength_20", "high20", "down20", "volume5_20"),
    SHORT: ("relative_strength_20", "relative_5", "down20", "high20"),
}
REFERENCE = dict(zip(PRIMARY, ("tree", "ridge", "tree", "tree", "en", "ridge"), strict=True))
CHALLENGE = dict(zip(ACTIVE, ("parts", "en", "huber", "hist", "ridge", "hinge", "ridge"), strict=True))
TREE = {**methods.PARAMS["shallow_gbr"], "min_samples_leaf": 10}
PARAMS = {
    "tree": TREE, "parts": TREE, "en": methods.PARAMS["elastic_net"],
    "ridge": methods.PARAMS["ridge"], "hinge": methods.PARAMS["ridge"],
    "huber": {**TREE, "loss": "huber", "alpha": 0.9},
    "hist": dict(max_iter=48, max_depth=2, max_leaf_nodes=4, learning_rate=.05,
                 min_samples_leaf=20, l2_regularization=1., early_stopping=False, random_state=47),
}
HINGES = ("relative_5", "volatility_20", "overnight_total_return_gap", "relative_strength_20",
          "high20", "down20")
MINIMUM = dict(dates=120, rows=240, multi=40)
OUTER = "2023-01-01"
BLOCK = 20
GATE = dict(paired=120, changes=30, year_pairs=40, years=2, coverage=.90, alpha=.05)
RULES = dict(
    target="T3", design=NAME, scope="exploratory_exposed_historical_proxy",
    first_outer=OUTER, cutoff_exclusive=data.HARD_STOP, step_sessions=BLOCK,
    target_label="next open through fifth close: stock total return minus decision-day sector ETF",
    clock="decision after close; training labels strictly mature before fold origin; last fit at cutoff",
    train_rank=direction.TRAIN_RANK, trade_rank=direction.TRADE_RANK,
    minimum=MINIMUM, primary=PRIMARY, short_only=SHORT, local_reference=REFERENCE,
    industry_estimators=CHALLENGE, estimator_parameters=PARAMS, knots=HINGES,
    base=BASE, enhanced=ENHANCED, custom_additions=EXTRA, short_excludes_base=True,
    adapted=ADAPTED, provenance="TRI within contiguous segment; raw levels excluded. Means of V20, V60 and DV20 replaced by changes vs previous non-overlapping windows",
    comparisons={"P": "other active primary sectors plus this sector; base reference algorithm",
                 "L": "sector reference on common base", "F": "reference on custom",
                 "M": "challenger on common base", "J": "challenger on custom",
                 "8/34": "local elastic and tree on matched support",
                 "bridge": "same-sector HGB: 8/34/adapted32 on common train and score support",
                 "ab": "verified prior fixed equal AB predictions; paired from first common date",
                 "RS20": "sector-relative trailing total return", "short": "ridge vs RS20 diagnostics only"},
    weights="equal dates; equal sectors within date in P; equal names per sector; mean sample weight one",
    parts="separate positive and negative relative magnitudes, clipped at zero then differenced",
    hinge="weighted median knots estimated only from training rows",
    validation="no tuning; same folds and support for factorial. Pooled control never used for local inference",
    costs=ROUND_TRIP_BPS, slots="one pick per industry and day, compared to own t-5, original full calendar",
    missing="no future-based eligibility; no single-name ranking; entire sector-day reverts to fixed AB if missing incumbent names",
    gate=GATE, family="six sectors x two references; one-sided high cost 95% max standardized bootstrap bounds",
    bootstrap={"blocks": [5, 20, 40], "main": 20, "draws": REPLICATES, "seed": 47},
    tails="train date-weighted q10/q90; leave largest contributing security out; predecision volatility match",
    status="prerequisite checks only, no promotion or account/order changes",
)


def feature_names(sector, view):
    if sector not in ACTIVE:
        raise ValueError("Sector not admitted for fitting")
    if sector == SHORT:
        if view != "custom":
            raise ValueError("Short-window study has no full-history features")
        return EXTRA[SHORT]
    return {"base": BASE, "enhanced": ENHANCED, "bridge": ADAPTED,
            "custom": BASE + EXTRA[sector]}[view]


def arms(sector):
    """Each entry names a fit family and its input; aliases share the trained object."""
    if sector == SHORT:
        return {"J": ("ridge", "custom")}
    ref, main = REFERENCE[sector], CHALLENGE[sector]
    return {"P": (ref, "base"), "L": (ref, "base"), "F": (ref, "custom"),
            "M": (main, "base"), "J": (main, "custom"),
            "EN8": ("en", "base"), "EN34": ("en", "enhanced"),
            "Tree8": ("tree", "base"), "Tree34": ("tree", "enhanced"),
            "H8": ("hist", "base"), "H34": ("hist", "enhanced"), "H32": ("hist", "bridge")}
