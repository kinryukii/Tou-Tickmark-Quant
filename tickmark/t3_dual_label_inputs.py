"""Point-in-time paired ordinary and SPY-residual T3 daily targets."""

from collections import Counter
from itertools import groupby

import numpy as np

from . import data, labels, t2_etf_data, t3_history, t3_residual_momentum, t3_rff
from .t3_challenger import _member_items


WINDOW = 120
RISK_LABEL = "T3-peer-minus-causal-120-session-spy-exposure-v1"
COLUMN_CLOSE = t3_history.COLUMNS.index("close")
COLUMN_BASIS = t3_history.COLUMNS.index("basis")
COLUMN_TRI_CLOSE = t3_history.COLUMNS.index("tri_close")
COLUMN_SEGMENT = t3_history.COLUMNS.index("segment")
ADJUSTED_TOTAL_RETURN_BASIS = next(
    basis for basis, meaning in t3_history.SOURCE.items() if meaning == "vendor_total_return_adjusted_ratios"
)
RULES = {
    "relative_beta": "OLS intercept and slope of stock minus industry simple total return on SPY simple total return",
    "beta_window": WINDOW,
    "required_session_closes": WINDOW + 1,
    "clock": "at or before the T3 decision, after the last completed session",
    "risk_label": "ordinary five-session peer-relative total return minus relative beta times SPY total return",
    "spy_hold": "adjusted open next session to adjusted close on the fifth session",
    "maturity": "maximum of incumbent label availability and SPY fifth-session bar clock",
    "price_evidence": "archived historical bar proxy; actual historical ETF first-publication and revision times unverified",
    "stock_history": "one continuous admitted stock TRI segment containing the entire 120-return window",
    "industry_history": "one adjacent total-return-adjusted archive per industry, on the same sessions",
}


def inventory(layout, cutoff, delivery_id):
    """Bind the existing SPY source declaration and cutoff before loading returns."""
    source = t3_residual_momentum.inventory(layout.data, cutoff)
    if source["t3_delivery_id"] != delivery_id:
        raise ValueError("SPY and T3 declarations do not match the registered historical delivery")
    return {
        "cutoff": source["cutoff"], "t3_delivery_id": delivery_id, "spy": source["spy"],
        "spy_receipt": source["spy_receipt"], "rules": RULES,
    }


def _market_levels(root, source, sessions, coverage):
    market = np.full((len(sessions), 2), np.nan)
    index = {session: i for i, session in enumerate(sessions)}
    hashes = {}
    seen = set()
    projection = dict(source, start=max(source["start"], sessions[0]))
    for bar in t2_etf_data._parquet(root, projection, t2_etf_data.ADJUSTED, hashes):
        day = bar["session"].isoformat()
        if day in seen or not projection["start"] <= day < source["end_exclusive"]:
            raise ValueError("SPY archive contains a duplicated session or exceeds the admitted bounds")
        seen.add(day)
        pos = index.get(day)
        if pos is None:
            continue
        values = (bar["adj_open"], bar["adj_close"])
        if all(value is not None and np.isfinite(value) and value > 0 for value in values):
            market[pos] = values
    if not seen:
        raise ValueError("SPY adjusted archive has no sessions in the T3 calendar bounds")
    coverage["spy_projection_rows"] = len(seen)
    coverage["spy_parquet_sha256"] = hashes[source["path"]]
    coverage["spy_calendar_bars"] = int(np.isfinite(market[:, 0]).sum())
    return market


def _returns(levels):
    if not np.isfinite(levels).all() or np.any(levels <= 0.0):
        return None
    return levels[1:] / levels[:-1] - 1.0


def _market_context(market, i):
    if i < WINDOW:
        return None, "insufficient_120_session_history"
    returns = _returns(market[i - WINDOW:i + 1, 1])
    if returns is None:
        return None, "missing_spy_beta_window"
    if np.ptp(returns) == 0.0:
        return None, "constant_spy_beta_window"
    centered = returns - returns.mean()
    denominator = float(centered @ centered)
    if not np.isfinite(denominator) or denominator <= 0:
        return None, "invalid_spy_beta_variance"
    return (centered, denominator), None


def _industry_covariance(prices, industry, i, centered):
    panel = prices.assets.get(industry)
    if panel is None:
        return None
    section = panel[i - WINDOW:i + 1]
    if not np.all(section[:, COLUMN_BASIS] == ADJUSTED_TOTAL_RETURN_BASIS):
        return None
    returns = _returns(section[:, COLUMN_CLOSE])
    return None if returns is None else float(centered @ returns)


def _stock_beta(prices, asset, i, centered, denominator, industry_covariance):
    panel = prices.assets.get(asset)
    if panel is None:
        return None
    start = i - WINDOW
    segment = panel[i, COLUMN_SEGMENT]
    if not np.isfinite(segment) or segment > start:
        return None
    returns = _returns(panel[start:i + 1, COLUMN_TRI_CLOSE])
    if returns is None:
        return None
    beta = (float(centered @ returns) - industry_covariance) / denominator
    return beta if np.isfinite(beta) else None


def _spy_hold(market, prices, i, cutoff):
    hold = market[i + 1:i + 6]
    if len(hold) != 5 or not np.isfinite(hold).all():
        return None, None
    maturity = prices.sessions[prices.days[i + 5]][2]
    if maturity[:10] >= cutoff:
        return None, None
    return labels.total_return(hold[0, 0], hold[-1, 1]), maturity


def _enrich(rows, prices, market, cutoff, coverage):
    previous = ""
    for clock, section in groupby(rows, key=lambda row: row["decision_at"]):
        day = clock[:10]
        if clock <= previous or day >= cutoff or prices.sessions[day][2] != clock:
            raise ValueError("T3 decision is outside its authorized historical clock")
        previous = clock
        i = prices.index[day]
        market_design, market_error = _market_context(market, i)
        market_y, spy_maturity = _spy_hold(market, prices, i, cutoff)
        industry_covariances = {}
        coverage["decision_dates"] += 1
        for row in section:
            industry = row["benchmark"]
            beta, risk_y, risk_at = None, None, None
            reason = market_error
            if market_design is not None:
                centered, denominator = market_design
                if industry not in industry_covariances:
                    industry_covariances[industry] = _industry_covariance(prices, industry, i, centered)
                cov = industry_covariances[industry]
                if cov is None:
                    reason = "missing_industry_beta_window"
                else:
                    beta = _stock_beta(prices, row["asset"], i, centered, denominator, cov)
                    if beta is None:
                        reason = "missing_continuous_stock_beta_window"
            if beta is not None:
                if row["y"] is None:
                    reason = "ordinary_label_unavailable"
                elif market_y is None:
                    reason = "spy_hold_unavailable"
                else:
                    maturity = row["label_available_at"]
                    if maturity is None or not row["end_at"] <= maturity or maturity[:10] >= cutoff:
                        raise ValueError("Ordinary T3 label lacks an admitted maturity time")
                    risk_y = row["y"] - beta * market_y
                    if not np.isfinite(risk_y):
                        raise ValueError("Non-finite paired T3 risk target")
                    risk_at = max(maturity, spy_maturity)
            row.update(relative_beta=beta, risk_y=risk_y, risk_label_available_at=risk_at,
                       risk_label_missing_reason=reason, feature_version=t3_history.REPLAY,
                       label_version=t3_rff.LABEL, risk_label_version=RISK_LABEL)
            coverage["candidate_rows"] += 1
            coverage["ordinary_label_rows"] += int(row["y"] is not None)
            coverage["beta_rows"] += int(beta is not None)
            coverage["paired_label_rows"] += int(risk_y is not None)
            coverage["paired_feature_label_rows"] += int(risk_y is not None and not row["missing_reason"])
            if reason is not None:
                coverage["risk_label_missing:" + reason] += 1
            yield row


def load(layout, cutoff, delivery_id, *, expected_inventory=None):
    """Return the bounded panel and a one-pass sample iterator with live coverage."""
    registered = inventory(layout, cutoff, delivery_id)
    if expected_inventory is not None and registered != expected_inventory:
        raise ValueError("T3 paired-target input declarations changed after registration")
    resolved = registered["cutoff"]
    loaded = t3_history.load(layout.data, resolved)
    manifest, panel_cutoff, _, _, prices = loaded
    if (manifest["version"], panel_cutoff) != (delivery_id, resolved):
        raise ValueError("The T3 historical panel differs from its registered provenance")
    coverage = Counter()
    market = _market_levels(layout.data, registered["spy"], prices.days, coverage)
    if inventory(layout, cutoff, delivery_id) != registered:
        raise ValueError("SPY or T3 archive declarations changed during load")
    rows = data._iter_loaded(loaded, 32, member_items=_member_items(loaded))
    return loaded, _enrich(rows, prices, market, resolved, coverage), coverage

