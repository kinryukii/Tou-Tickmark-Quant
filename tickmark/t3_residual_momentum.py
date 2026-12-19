"""T3 residual momentum on bounded historical daily-replay inputs."""
from itertools import groupby

import numpy as np

from . import data, storage, t2_etf_data, t3_history
from .layout import safe_child


FEATURE_VERSION = "t3-residual-momentum-log-120-20-v1"
FEATURES = ("residual_momentum_20",)
ESTIMATION = 120
MOMENTUM = 20
REQUIRED_CLOSES = ESTIMATION + MOMENTUM + 1
MARKET = "SPY"
RULES = {
    "evaluation_returns": MOMENTUM,
    "preceding_estimation_returns": ESTIMATION,
    "returns": "adjacent session log total returns",
    "fit": "OLS with intercept: industry on SPY, then stock on SPY and residualized industry",
    "score": "sum of daily log residuals using only coefficients from the estimation window",
    "evidence": "Frozen historical-bar replay. ETF observations are retrospective and historical first publication is unverified.",
}


def inventory(root, cutoff=data.HARD_STOP):
    """Bind the SPY metadata and existing T3 sector quote projections before reading prices."""
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Residual momentum cutoff exceeds the development boundary")
    root = safe_child(root)
    version, delivery = t3_history._manifest(root, cutoff)
    limit = delivery["cutoff"]
    daily = t2_etf_data.DAILY
    base = safe_child(daily._base(root), daily.ADJUSTED)
    receipt = safe_child(base, "source.json")
    receipt_hash = storage.file_hash(receipt)
    document = storage.read(receipt)
    matches = [entry for entry in document["files"] if entry["symbol"] == MARKET]
    if len(matches) != 1:
        raise ValueError("Expected one archived SPY adjusted-history declaration")
    source, = matches
    end = t2_etf_data._exclusive(source["end"])
    if end > limit:
        raise ValueError("SPY adjusted source must be physically separated at the T3 cutoff")
    part = t2_etf_data._file(
        root, safe_child(base, MARKET + ".parquet"), source["start"], end, source.get("parquet_sha256"),
        field="session", symbol=MARKET, rows=source["rows"],
    )
    return {
        "version": FEATURE_VERSION, "cutoff": limit, "t3_delivery_id": version, "rules": RULES,
        "sector_quotes": {symbol: sources[0] for symbol, sources in delivery["etf"].items()},
        "spy": part, "spy_receipt": {
            "path": receipt.relative_to(root).as_posix(), "sha256": receipt_hash,
            "raw_response_sha256": source["raw_response_sha256"], "retrieved_utc": source["retrieved_utc"],
            "basis": document["basis"], "training_admission": document["training_admission"],
        },
    }


def load_market(root, cutoff=data.HARD_STOP, *, expected_inventory):
    """Load only registered SPY closes; the archive has no historical release timestamps."""
    root = safe_child(root)
    registered = inventory(root, cutoff)
    if registered != expected_inventory:
        raise ValueError("Residual momentum source changed after registration")
    source = registered["spy"]
    closes, hashes = {}, {}
    for bar in t2_etf_data._parquet(root, source, ("session", "adj_close"), hashes):
        day = bar["session"].isoformat()
        if day in closes:
            raise ValueError("Duplicate session in frozen SPY adjusted history")
        closes[day] = bar["adj_close"]
    if len(closes) != source["rows"] or inventory(root, cutoff) != registered:
        raise ValueError("Residual momentum source changed during load")
    receipt = {"inventory": registered, "input_sha256": hashes}
    return closes, dict(receipt, delivery_id=storage.digest(receipt))


def _log_returns(closes):
    levels = np.asarray(closes, dtype=np.float64)
    if not np.isfinite(levels).all() or (levels <= 0).any():
        raise LookupError("missing or invalid close")
    return np.diff(np.log(levels))


def _industry_returns(prices, sector, days, clock):
    closes = []
    for day in days:
        bar = data._asof(prices, sector, day, clock)
        if bar["price_basis"] != t3_history.SOURCE[3]:
            raise LookupError("industry close is outside the frozen adjusted quote source")
        # These are adjacent ratios of one declared total-return-adjusted quote
        # series. The label panel's action breaks still govern its TRI values.
        closes.append(bar["close"])
    return _log_returns(closes)


def _stock_returns(prices, asset, days, clock):
    last = data._asof(prices, asset, days[-1], clock)
    if last["tri_segment_start"] > days[0]:
        raise LookupError("discontinuous stock return history")
    closes = []
    for day in days[:-1]:
        bar = data._asof(prices, asset, day, clock)
        if bar["tri_segment"] != last["tri_segment"]:
            raise LookupError("discontinuous stock return history")
        closes.append(bar["tri_close"])
    return _log_returns([*closes, last["tri_close"]])


def _industry_design(prices, sector, days, clock, market_design):
    try:
        industry = _industry_returns(prices, sector, days, clock)
    except LookupError:
        return None, "missing or invalid as-of industry ETF history"
    loadings, _, rank, _ = np.linalg.lstsq(market_design[:ESTIMATION], industry[:ESTIMATION], rcond=None)
    if rank != market_design.shape[1]:
        return None, "rank-deficient SPY estimation window"
    design = np.column_stack((market_design, industry - market_design @ loadings))
    estimation = design[:ESTIMATION]
    if np.linalg.matrix_rank(estimation) != design.shape[1]:
        return None, "rank-deficient market and industry estimation window"
    return (np.linalg.pinv(estimation), design[ESTIMATION:]), None


def iter_context(rows, prices, market, *, cutoff=data.HARD_STOP):
    """Attach one decision-time feature to each original T3 candidate, preserving missing rows."""
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Residual momentum cutoff exceeds the development boundary")
    previous = ""
    for clock, section in groupby(rows, key=lambda row: row["decision_at"]):
        day = clock[:10]
        if clock <= previous or day >= cutoff or day not in prices.index or prices.sessions[day][2] != clock:
            raise ValueError("Out-of-order or invalid historical T3 decision clock")
        previous = clock
        index = prices.index[day]
        market_design = None
        if index + 1 < REQUIRED_CLOSES:
            market_error = "insufficient 140-session return history"
        else:
            days = prices.days[index + 1 - REQUIRED_CLOSES:index + 1]
            try:
                market_returns = _log_returns([market.get(d) for d in days])
            except LookupError:
                market_error = "missing or invalid SPY history"
            else:
                market_design = np.column_stack((np.ones(len(market_returns)), market_returns))
                market_error = None
        designs, assets = {}, set()
        for row in section:
            asset, sector = row["asset"], row["benchmark"]
            if asset in assets:
                raise ValueError("Duplicate candidate in the T3 decision")
            assets.add(asset)
            reason = market_error
            score = None
            if not sector:
                reason = "no historical industry ETF"
            elif market_design is not None:
                if sector not in designs:
                    designs[sector] = _industry_design(prices, sector, days, clock, market_design)
                design, reason = designs[sector]
                if design is not None:
                    try:
                        stock = _stock_returns(prices, asset, days, clock)
                    except LookupError:
                        reason = "missing or discontinuous as-of stock history"
                    else:
                        fit, evaluation = design
                        loadings = fit @ stock[:ESTIMATION]
                        value = float(np.sum(stock[ESTIMATION:] - evaluation @ loadings))
                        if np.isfinite(value):
                            score = value
                        else:
                            reason = "non-finite residual momentum"
            yield row, {"features": (score,) if score is not None else None,
                        "features_available_at": clock if score is not None else None,
                        "missing_reason": reason}
