"""Within-industry calibration on previously issued, subsequently mature OOF forecasts."""
from collections import defaultdict

import numpy as np

FLAT = 0.001
MIN_ROWS = 100
MIN_DATES = 20
MIN_CLASS = 5
TEMPERATURES = (0.67, 0.8, 1.0, 1.25, 1.5, 2.0)
REGULARIZATION = 0.0001
RULES = {
    "min_rows": MIN_ROWS, "min_dates": MIN_DATES, "min_each_class": MIN_CLASS,
    "temperature_grid": TEMPERATURES, "affine_slope_penalty_towards_one": REGULARIZATION,
    "admission": "OOF predictions from prior validation blocks, labels strictly mature before application",
}


def _temperature(raw, t):
    values = np.log(np.clip(np.asarray(raw, dtype=float), 1e-12, 1.0)) / t
    values -= np.max(values, axis=-1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=-1, keepdims=True)


def _affine(values, observed, nonnegative=False):
    x, y = np.asarray(values, float), np.asarray(observed, float)
    dx, dy = x - x.mean(), y - y.mean()
    slope = max(0.0, float((np.mean(dx * dy) + REGULARIZATION) / (np.mean(dx ** 2) + REGULARIZATION)))
    return [float(y.mean() - x.mean() * slope), slope, nonnegative]


def _apply_affine(value, params):
    intercept, slope, nonnegative = params
    fitted = intercept + slope * value
    return max(0.0, fitted) if nonnegative else fitted


class History:
    def __init__(self):
        self.rows = defaultdict(list)

    def remember(self, row):
        y = row["own_return"]
        if y is None or not row["own_label_available_at"] or not row["direction_predictions"]:
            return
        self.rows[row["industry"]].append((row["own_label_available_at"], row["decision_at"][:10], y,
                                           row["direction_predictions"]))

    def fit(self, start):
        result = {}
        for industry, history in self.rows.items():
            mature = [(available, day, observed, guesses) for available, day, observed, guesses in history
                      if available < start]
            if len(mature) < MIN_ROWS or len({row[1] for row in mature}) < MIN_DATES:
                continue
            matched = defaultdict(list)
            for available, day, observed, guesses in mature:
                for name, value in guesses.items():
                    if not name.endswith("_calibrated"):
                        matched[name].append((available, day, observed, value))
            industry_fit = {}
            for name, matches in sorted(matched.items()):
                if len(matches) < MIN_ROWS or len({row[1] for row in matches}) < MIN_DATES:
                    continue
                y = np.asarray([row[2] for row in matches], dtype=float)
                values = [r[3] for r in matches]
                spec = {}
                if "probabilities" in values[0]:
                    classes = (y > FLAT).astype(int) - (y < -FLAT).astype(int) + 1
                    if min(np.bincount(classes, minlength=3)) >= MIN_CLASS:
                        actual = np.eye(3)[classes]
                        p = [v["probabilities"] for v in values]
                        spec["temperature"] = min(TEMPERATURES, key=lambda t: (
                            np.mean(np.sum((_temperature(p, t) - actual) ** 2, axis=1)), abs(1.0-t)))
                if "gain" in values[0]:
                    spec["gain"] = _affine([v["gain"] for v in values], np.maximum(y, 0), True)
                    spec["loss"] = _affine([v["loss"] for v in values], np.maximum(-y, 0), True)
                elif "return" in values[0]:
                    spec["return"] = _affine([v["return"] for v in values], y)
                if spec:
                    industry_fit[name] = {"n": len(matches), "days": len({r[1] for r in matches}),
                                          "latest_label": max(r[0] for r in matches), **spec}
            if industry_fit:
                result[industry] = industry_fit
        return result


def apply(predictions, calibration):
    result = {}
    for name, value in predictions.items():
        fitted = calibration.get(name)
        if not fitted:
            continue
        output = {}
        if "temperature" in fitted:
            output["probabilities"] = _temperature(value["probabilities"], fitted["temperature"]).tolist()
        if "gain" in fitted:
            output["gain"] = _apply_affine(value["gain"], fitted["gain"])
            output["loss"] = _apply_affine(value["loss"], fitted["loss"])
            output["return"] = output["gain"] - output["loss"]
        elif "return" in fitted:
            output["return"] = _apply_affine(value["return"], fitted["return"])
        if output:
            result[name + "_calibrated"] = output
    return result
