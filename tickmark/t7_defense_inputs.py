"""Frozen historical inputs for the T7 defensive allocation study."""
from math import isfinite, sqrt
from statistics import covariance, fmean, variance

from . import data, labels, storage, t2_etf_data, t3_history, t7_hierarchy_inputs
from .layout import safe_child


MARKET = t7_hierarchy_inputs.MARKET
RELEASE = t2_etf_data.DAILY.ADJUSTED
PATH_DAYS = 5
BETA_DAYS = 60
BETA_MIN_PAIRED = 40
BETA_MIN_NEGATIVE_MARKET = 10


def _etf_binding(root, cutoff, symbols):
    daily = t2_etf_data.DAILY
    base = safe_child(daily._base(root), RELEASE)
    receipt = safe_child(base, "source.json")
    release = storage.read(receipt)
    entries = {entry["symbol"]: entry for entry in release["files"]}
    if len(entries) != len(release["files"]) or not set(symbols) <= entries.keys():
        raise ValueError("T7 defense needs a unique adjusted-close declaration for each bound ETF")
    files = {}
    for symbol in symbols:
        entry = entries[symbol]
        end = t2_etf_data._exclusive(entry["end"])
        if end > cutoff:
            raise ValueError(f"T7 defense ETF {symbol} must be separated at the development cutoff")
        files[symbol] = t2_etf_data._file(
            root, safe_child(base, symbol + ".parquet"), entry["start"], end, entry.get("parquet_sha256"),
            field="session", symbol=symbol, rows=entry["rows"],
        )
    return {"source_receipt_sha256": storage.file_hash(receipt), "files": files}


def freeze(project, cutoff):
    """Preflight metadata only. Market and stock observations wait for registration."""
    upstream = t7_hierarchy_inputs.freeze(project, cutoff)
    return {
        "schema": "t7-defensive-historical-sources-v1",
        "cutoff": upstream["cutoff"],
        "upstream": upstream,
        "adjusted_etfs": _etf_binding(project.data, cutoff, (MARKET, *upstream["sectors"])),
        "feature_clock": "same 10:30 America/New_York decision; market and breadth through preceding close",
        "return_path": "same stock entry at next open to each of the next five closes, continuous total-return basis",
        "cash_return": 0.0,
        "downside_volatility": "daily root mean square of the nonpositive part of trailing 20 returns",
        "sector_beta": {
            "sessions": BETA_DAYS, "minimum_paired": BETA_MIN_PAIRED,
            "minimum_negative_spy": BETA_MIN_NEGATIVE_MARKET, "metric": "conditional beta on negative SPY days",
        },
    }


def _etf_closes(root, binding, calendar):
    levels = {}
    hashes = {}
    first_day = min(calendar)
    end_exclusive = t2_etf_data._exclusive(max(calendar))
    for symbol, source in binding["files"].items():
        source = {**source, "start": max(source["start"], first_day),
                  "end_exclusive": min(source["end_exclusive"], end_exclusive)}
        history = {}
        previous = ""
        for row in t2_etf_data._parquet(root, source, ("session", "adj_close"), hashes):
            day = row["session"].isoformat()
            if not previous < day or not source["start"] <= day < source["end_exclusive"]:
                raise ValueError(f"Invalid adjusted-close sequence for {symbol}")
            previous = day
            value = row["adj_close"]
            if day in calendar and value is not None and value > 0 and isfinite(value):
                history[day] = float(value)
        levels[symbol] = history
    return levels


def _return(levels, days, index, period):
    if index < period:
        return None
    closes = [levels.get(day) for day in days[index - period:index + 1]]
    if None in closes:
        return None
    return labels.total_return(closes[0], closes[-1])


def _returns(levels, days, index, periods):
    return tuple(
        _return(levels, days, previous, 1)
        for previous in range(max(1, index + 1 - periods), index + 1)
    )


def _drawdown(levels, days, index):
    if index < 19:
        return None
    closes = [levels.get(day) for day in days[index - 19:index + 1]]
    return None if None in closes else labels.total_return(max(closes), closes[-1])


def _downside_volatility(returns):
    tail = returns[-20:]
    if len(tail) != 20 or None in tail:
        return None
    return sqrt(fmean(min(result, 0.0) ** 2 for result in tail))


def _downside_beta(market_returns, sector_returns):
    available = [
        (market, sector) for market, sector in zip(market_returns, sector_returns, strict=True)
        if market is not None and sector is not None
    ]
    negatives = [(market, sector) for market, sector in available if market < 0.0]
    if len(available) < BETA_MIN_PAIRED or len(negatives) < BETA_MIN_NEGATIVE_MARKET:
        return None
    market, sector = zip(*negatives)
    spread = variance(market)
    return covariance(market, sector) / spread if spread > 1e-14 else None


def _stock_return(prices, asset, first, last, clock):
    try:
        start = data._asof(prices, asset, first, clock)
        end = data._asof(prices, asset, last, clock)
    except LookupError:
        return None
    if start["tri_segment"] != end["tri_segment"]:
        return None
    return labels.total_return(start["tri_close"], end["tri_close"])


def _breadth(values, population):
    present = [v for v in values if v is not None]
    return ((fmean(v > 0.0 for v in present) if present else None), len(present) / population)


def _features(row, prices, levels, days, index, sectors):
    previous = index - 1
    clock = row["decision_at"]
    features = {"t1_prediction": row["market"]}
    market = levels[MARKET]
    daily_market = _returns(market, days, previous, BETA_DAYS)
    for period in (1, 5, 20):
        features[f"spy_ret_{period}"] = _return(market, days, previous, period)
    features["spy_drawdown_20"] = _drawdown(market, days, previous)
    features["spy_downside_vol_20"] = _downside_volatility(daily_market)
    sector_features = {}
    daily_sectors = {}
    for sector in sectors:
        history = levels[sector]
        daily = _returns(history, days, previous, BETA_DAYS)
        daily_sectors[sector] = daily[-1] if daily else None
        sector_features[sector] = {
            "ret_20": _return(history, days, previous, 20),
            "downside_vol_20": _downside_volatility(daily),
            "downside_beta_60": _downside_beta(daily_market, daily),
        }
    features["sector_breadth_1"], _ = _breadth(daily_sectors.values(), len(sectors))
    features["sector_breadth_20"], features["sector_breadth_coverage"] = _breadth(
        (row["ret_20"] for row in sector_features.values()), len(sectors),
    )
    for period in (1, 20):
        available = (
            _stock_return(prices, asset, days[previous - period], days[previous], clock)
            for asset in row["universe"] if previous >= period
        )
        breadth, coverage = _breadth(available, len(row["universe"]))
        features[f"stock_breadth_{period}"] = breadth
        if period == 20:
            features["stock_breadth_coverage"] = coverage
    return features, sector_features


def _asset_path(prices, asset, days, maturity):
    try:
        entry = data._initial(prices, asset, days[0])
        closes = [data._initial(prices, asset, day) for day in days]
    except LookupError:
        return None
    if any(row["tri_segment"] != entry["tri_segment"] or row["published_at"] > maturity for row in closes):
        return None
    return tuple(labels.total_return(entry["tri_open"], row["tri_close"]) for row in closes)


def read_sessions(project, cutoff, binding):
    """Reuse the canonical joined cross-sections and attach strict pre-decision features and outcomes."""
    if freeze(project, cutoff) != binding:
        raise ValueError("T7 defensive source binding changed after registration")
    upstream = binding["upstream"]
    # Release the hierarchy reader's full price panel before loading the path projection.
    rows = [
        {key: value for key, value in row.items() if key != "returns"}
        for row in t7_hierarchy_inputs.read_sessions(project, cutoff, upstream)
    ]
    if not rows:
        return
    manifest, _, calendar, _, prices = t3_history.load(project.data, cutoff, include_unclassified=True)
    if manifest["version"] != upstream["t3_daily_manifest"]:
        raise ValueError("T7 defensive historical price delivery changed after registration")
    days = sorted(calendar)
    index = {day: offset for offset, day in enumerate(days)}
    levels = _etf_closes(project.data, binding["adjusted_etfs"], calendar)
    possible_prior_holdings = set()
    for row in rows:
        offset = index[row["decision_at"][:10]]
        outcome_days = days[offset + 1:offset + PATH_DAYS + 1]
        maturity = row["end_at"]
        feature_asof = calendar[days[offset - 1]][2]
        if (
            offset == 0 or feature_asof >= row["decision_at"] or len(outcome_days) != PATH_DAYS
            or calendar[outcome_days[0]][0] != row["entry_at"]
            or calendar[outcome_days[-1]][1] != row["valuation_at"]
            or calendar[outcome_days[-1]][2] != maturity
            or maturity >= cutoff + "T00:00:00+00:00"
        ):
            raise ValueError("T7 defensive features or outcome paths have inconsistent clocks")
        features, sector_features = _features(row, prices, levels, days, offset, upstream["sectors"])
        paths = {}
        for asset in sorted(possible_prior_holdings.union(row["universe"])):
            path = _asset_path(prices, asset, outcome_days, maturity)
            if path is not None:
                paths[asset] = path
        possible_prior_holdings.update(row["scores"])
        yield {
            **row,
            "feature_asof_at": feature_asof,
            "market_features": features,
            "sector_features": sector_features,
            "asset_paths": paths,
            "returns": {asset: path[-1] for asset, path in paths.items()},
            "cash_return": binding["cash_return"],
        }
