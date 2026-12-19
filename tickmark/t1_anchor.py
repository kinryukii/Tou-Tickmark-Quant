"""Causal T1 mean forecasts and a sign-gated Ridge correction."""
from collections import defaultdict
from datetime import datetime
import heapq

from . import methods


METHOD = "historical_mean_adjusted_ridge"
DESIGN = {
    "method": METHOD,
    "anchor": "expanding object mean of outcomes strictly mature before the decision",
    "residual": "realized absolute target minus its decision-time anchor",
    "residual_model": {"method": "ridge", **methods.PARAMS["ridge"]},
    "gate": "freeze each fold using positive mean daily paired MAE gain by correction sign on prior OOF proposals mature before fold start",
    "gate_min_decision_dates": 20,
    "fallback": "return the object mean while the correction is unavailable or unsupported",
    "primary_comparison": "mean by decision date of paired absolute error improvement over the object mean",
    "additional_comparisons": ["ridge", "simple_trend"],
    "purpose": "exploratory development estimate of conditional deviations from the historical mean",
}


def object_means(metadata):
    totals = defaultdict(lambda: (0, 0.0))
    pending = []
    for row in metadata:
        clock = datetime.fromisoformat(row["decision_at"])
        asset = row["asset"]
        while pending and pending[0][0] < clock:
            _, name, value = heapq.heappop(pending)
            count, total = totals[name]
            totals[name] = count + 1, total + value
        if row["y"] is not None:
            heapq.heappush(pending, (datetime.fromisoformat(row["label_available_at"]), asset, row["y"]))
        count, total = totals[asset]
        yield row, total / count if count else None


def residual_rows(metadata, features):
    for row, anchor in object_means(metadata):
        target = row["y"]
        residual = target - anchor if target is not None and anchor is not None else None
        yield {**row, "features": features[row["sample_id"]], "simple_baseline": None,
               "label_version": row["label_version"] + "-mean-residual-v1",
               "missing_reason": row["missing_reason"] or ("no_mature_object_history" if anchor is None else ""),
               "label_missing_reason": ("no_mature_object_history" if anchor is None else row["label_missing_reason"]),
               "label_available_at": row["label_available_at"] if residual is not None else None,
               "y": residual}


class DeviationGate:
    def __init__(self):
        self.pending = []
        self.history = {1: {}, -1: {}}
        self.daily_sum = {1: 0.0, -1: 0.0}

    def advance(self, clock):
        while self.pending and self.pending[0][0] < clock:
            _, sign, decision_date, gain = heapq.heappop(self.pending)
            days = self.history[sign]
            count, total = days.get(decision_date, (0, 0.0))
            prior = total / count if count else 0.0
            days[decision_date] = count + 1, total + gain
            self.daily_sum[sign] += (total + gain) / (count + 1) - prior

    def apply(self, anchor, correction, row):
        clock = datetime.fromisoformat(row["decision_at"])
        if anchor is None or correction is None or correction == 0:
            return anchor, False
        sign = 1 if correction > 0 else -1
        active = (len(self.history[sign]) >= DESIGN["gate_min_decision_dates"]
                  and self.daily_sum[sign] > 0)
        if row["y"] is not None:
            error = row["y"] - anchor
            gain = abs(error) - abs(error - correction)
            heapq.heappush(self.pending, (datetime.fromisoformat(row["label_available_at"]), sign, clock.date(), gain))
        return (anchor + correction if active else anchor), active


def adjusted_forecasts(metadata, corrections, version):
    gate = DeviationGate()
    fold = None
    for (row, anchor), proposed in zip(object_means(metadata), corrections, strict=True):
        if (row["sample_id"], row["decision_at"]) != (proposed["sample_id"], proposed["decision_at"]):
            raise ValueError("T1 mean and residual forecasts are misaligned")
        if proposed["fold"] != fold:
            fold = proposed["fold"]
            gate.advance(datetime.fromisoformat(row["decision_at"]))
        correction = proposed["prediction"]
        value, active = gate.apply(anchor, correction, row)
        yield {**proposed, "method": METHOD, "method_version": version, "prediction": value,
               "label_version": row["label_version"],
               "historical_mean": anchor, "proposed_correction": correction, "correction_applied": active,
               "missing_reason": "no_mature_object_history" if anchor is None else ""}
