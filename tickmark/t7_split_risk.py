"""Decision-time downside overlap of actual T3 baskets and the remaining stock book."""
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

import numpy as np

from . import t3_history, t7_defense_inputs


LOOKBACK = 60
MIN_PAIRED = 40
MIN_REMAINING_DOWN = 10


def freeze(project, cutoff):
    """Resolve the unchanged defense vintage and freeze risk coverage rules."""
    return {
        "schema": "t7-split-risk-sources-v1",
        "upstream": t7_defense_inputs.freeze(project, cutoff),
        "basket_risk_rules": {
            "lookback_sessions": LOOKBACK,
            "minimum_complete_paired_sessions": MIN_PAIRED,
            "minimum_remaining_book_down_sessions": MIN_REMAINING_DOWN,
            "timing": "daily adjacent total returns through the session preceding the decision",
            "weights": "freeze today's positive equity weights; normalize each basket once; no per-date rescaling",
            "metric": "square root of mean product of nonnegative candidate and remaining-book losses",
        },
    }


def _asset_returns(panel, assets, first, stop):
    close_column = t3_history.COLUMNS.index("tri_close")
    segment_column = t3_history.COLUMNS.index("segment")
    history = {}
    for asset in sorted(assets):
        values = panel.assets.get(asset)
        if values is None:
            continue
        close = values[first:stop, close_column]
        segment = values[first:stop, segment_column]
        returns = np.full(len(close), np.nan)
        comparable = np.isfinite(close[1:]) & np.isfinite(close[:-1]) & (close[:-1] > 0)
        comparable &= segment[1:] == segment[:-1]
        np.divide(close[1:], close[:-1], out=returns[1:], where=comparable)
        returns[1:] -= 1.0
        returns.setflags(write=False)
        history[asset] = returns
    return history


def read_sessions(project, cutoff, binding):
    """Receive verified defense rows, then attach compact shared stock histories."""
    if freeze(project, cutoff) != binding:
        raise ValueError("T7 cash split source binding changed after registration")
    upstream = binding["upstream"]
    rows = list(t7_defense_inputs.read_sessions(project, cutoff, upstream))
    if not rows:
        return
    expected = upstream["upstream"]["t3_daily_manifest"]
    manifest, _, calendar, _, panel = t3_history.load(project.data, cutoff, include_unclassified=True)
    if manifest["version"] != expected:
        raise ValueError("Split-study stock return delivery changed after registration")
    offsets = [panel.index[row["decision_at"][:10]] for row in rows]
    first = max(0, offsets[0] - LOOKBACK - 1)
    assets = {asset for row in rows for asset in row["universe"]}
    assets.update(asset for row in rows for asset in row["asset_paths"])
    history = _asset_returns(panel, assets, first, offsets[-1])
    for row, offset in zip(rows, offsets, strict=True):
        if offset == 0 or calendar[panel.days[offset - 1]][2] != row["feature_asof_at"]:
            raise ValueError("Split-stock return clock differs from the preceding admitted daily close")
        if row["feature_asof_at"] >= row["decision_at"]:
            raise ValueError("A split-stock return would be read after the decision")
    del panel
    for row, offset in zip(rows, offsets, strict=True):
        row["basket_risk"] = BasketHistory(history, offset - first)
        yield row


def _positive_weights(weights):
    if any(not isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Basket downside overlap requires finite long-only stock weights")
    return {asset: weight for asset, weight in weights.items() if weight > 0}


def _weighted_returns(history, weights, start, stop):
    denominator = fsum(weights.values())
    combined = np.zeros(stop - start)
    for asset, weight in weights.items():
        series = history.get(asset)
        if series is None:
            return None
        combined += series[start:stop] * (weight / denominator)
    return combined


def _result(status, *, paired=0, book_down=0, joint_down=0, co_downside=None):
    return {
        "status": status,
        "co_downside": co_downside,
        "paired_days": paired,
        "remaining_down_days": book_down,
        "joint_down_days": joint_down,
        "joint_down_rate": joint_down / paired if paired else None,
    }


@dataclass(frozen=True, slots=True)
class BasketHistory:
    daily_returns: dict
    stop: int

    def compare(self, candidate_weights, remaining_weights):
        candidate_weights = _positive_weights(candidate_weights)
        remaining_weights = _positive_weights(remaining_weights)
        if not candidate_weights:
            return _result("empty_candidate")
        if not remaining_weights:
            return _result("empty_remaining_stock_book")
        start = max(0, self.stop - LOOKBACK)
        candidate = _weighted_returns(self.daily_returns, candidate_weights, start, self.stop)
        remaining = _weighted_returns(self.daily_returns, remaining_weights, start, self.stop)
        if candidate is None or remaining is None:
            return _result("missing_asset_history")
        valid = np.isfinite(candidate) & np.isfinite(remaining)
        candidate, remaining = candidate[valid], remaining[valid]
        paired = candidate.size
        book_down = int(np.count_nonzero(remaining < 0))
        joint_down = int(np.count_nonzero((candidate < 0) & (remaining < 0)))
        counts = dict(paired=paired, book_down=book_down, joint_down=joint_down)
        if paired < MIN_PAIRED:
            return _result("insufficient_complete_paired_sessions", **counts)
        if book_down < MIN_REMAINING_DOWN:
            return _result("insufficient_remaining_book_down_sessions", **counts)
        loss_product = np.minimum(candidate, 0.0) * np.minimum(remaining, 0.0)
        return _result("ok", co_downside=sqrt(float(np.mean(loss_product))), **counts)


def compare(row, candidate_weights, remaining_weights):
    """Return feature and coverage without using any candidate's prospective outcomes."""
    context = row.get("basket_risk")
    if context is None:
        return _result("missing_basket_history")
    return context.compare(candidate_weights, remaining_weights)
