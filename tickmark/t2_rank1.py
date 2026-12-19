"""Five-round development study for T2 ETF rank-one return forecasts."""
import argparse
from dataclasses import asdict, dataclass, replace
import gzip
import json
import re
import shutil
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t2_etf, t2_etf_data, t2_etf_models as old
from .t2_rank1_model import fit_rank1
from .layout import safe_child
from .resources import JobMeter


VARIANT = "etf_rank_one"
MIN_TRAIN, FOLD = t2_etf.MIN_DATES, t2_etf.FOLD_DATES
INNER_BLOCKS, MIN_INNER_DATES = 8, 126
N_BOOT = 2000
CONTROLS = ("own_spy", "full_peer_ridge", "peer_inputs_removed", "market_only_refit")
BLOCKS = (10, 20, 40)
RANK_MODELS = ("round_1", "round_2", "round_3", "round_4", "rank_one")
VARIANTS = (*CONTROLS, *RANK_MODELS)
ROUNDS = (
    ("lags", ("legacy", "disjoint", "short")),
    ("penalty", (0.002, 0.02, 0.2, 2.0, 20.0)),
    ("base", ("residual", "direct")),
    ("cap", (None, 4.0)),
    ("scale_y", (False, True)),
)


@dataclass(frozen=True)
class Candidate:
    lags: str = "legacy"
    penalty: float = 0.02
    base: str = "residual"
    cap: float | None = None
    scale_y: bool = False


PROTOCOL = {
    "target": "T2", "variant": VARIANT, "scope": "development",
    "label": "simple adjusted return from the next regular open to the fifth regular close",
    "reference": "SPY", "decision_information": "completed sessions strictly preceding decision",
    "rounds": ROUNDS, "default": asdict(Candidate()),
    "regularization": "penalty times median positive training-label count",
    "solver": {"max_iter": 30, "alternate_start": True},
    "inner": {"previous_blocks": INNER_BLOCKS, "min_scored_sessions": MIN_INNER_DATES,
              "ties": "keep the incumbent", "objective": "paired object-date MAE"},
    "outer": {"first_train_dates": MIN_TRAIN, "block": FOLD,
              "purge": old.HORIZON, "metric": "object-date MAE"},
    "training": "expanding masked panel, positives only for availability; no complete-case filter",
    "comparisons": CONTROLS,
    "inference": {"reps": N_BOOT, "seed": 581392, "blocks": BLOCKS, "main_block": 20,
                  "unit": "NYSE session", "level": 0.95},
    "retain_gate": {"lower_95_positive": list(CONTROLS[:3]),
                    "positive_fold_fraction": 0.60, "positive_year_fraction": 0.60},
    "evidence": "development history previously used by the reference study",
}


def _window(returns, lo, hi):
    result = np.full_like(returns, np.nan)
    if len(returns) > hi:
        part = np.lib.stride_tricks.sliding_window_view(returns[:-lo], hi - lo + 1, axis=0)
        result[hi:] = np.prod(1.0 + part, axis=-1) - 1.0
    return result


class Panel:
    def __init__(self, data, cutoff):
        self.days = np.asarray(data["sessions"])
        self.symbols = tuple(data["symbols"])
        self.market = self.symbols.index("SPY")
        self.outputs = tuple(j for j in range(len(self.symbols)) if j != self.market)
        self.decision_at = data["decision_at"]
        returns, opened, close = old._check(data["sessions"], self.symbols, data["returns"],
                                             data["adjusted_open"], data["adjusted_close"], cutoff)
        self.y = old._target(returns, opened, close)[:, self.outputs]
        self.legacy = old._lag_features(returns, 2)
        observed = np.isfinite(self.legacy).all(axis=2)
        self.eligible = observed[:, self.outputs] & observed[:, self.market, None]
        self.legacy[~observed] = 0.0
        self.factors = {
            "legacy": np.where(observed[..., None], self.legacy, np.nan),
            "disjoint": np.stack((self.legacy[:, :, 0], self.legacy[:, :, 1],
                                  _window(returns, 3, 5), _window(returns, 6, 20)), axis=2),
            "short": np.stack((self.legacy[:, :, 0], self.legacy[:, :, 1],
                               _window(returns, 3, 5)), axis=2),
        }
        for features in self.factors.values():
            features[~observed] = np.nan
        self.old_args = data["sessions"], self.symbols, returns, opened, close

    def local_features(self, j, end):
        return np.concatenate((self.legacy[:end, self.outputs[j]], self.legacy[:end, self.market]), axis=1)

    def fit_local(self, end, mask):
        direct = np.zeros((end, len(self.outputs)))
        models = {}
        for j in np.flatnonzero(mask.sum(axis=0) >= MIN_TRAIN):
            x = self.local_features(j, end)
            rows = np.flatnonzero(mask[:, j])
            estimator = old._fit_ridge(x[rows], self.y[rows, j], reuse_buffer=True)
            direct[:, j] = estimator.predict(x)
            models[int(j)] = estimator
        return direct, models


def _transform(values, mean, scale, cap):
    x = np.subtract(values, mean) / scale
    x[np.isnan(x)] = 0.0
    if cap is not None:
        np.clip(x, -cap, cap, out=x)
    return x.reshape(len(x), -1)


def _fit(panel, candidate, start, end, mask, base, *, market_only=False):
    values = panel.factors[candidate.lags][:end]
    if market_only:
        values = values[:, [panel.market]]
    train_rows = mask.any(axis=1)
    observed = values[:start][train_rows]
    counts = np.isfinite(observed).sum(axis=0)
    mean = np.nansum(observed, axis=0) / np.maximum(counts, 1)
    std = np.sqrt(np.nansum((observed - mean)**2, axis=0) / np.maximum(counts, 1))
    # A feature unseen at fit time remains zero for the whole validation block.
    std = np.where(std > 1e-12, std, np.inf)
    x = _transform(values, mean, std, candidate.cap)
    y = np.where(mask, panel.y[:start], np.nan)
    offset = base if candidate.base == "residual" else np.zeros_like(base)
    scale = np.ones(y.shape[1])
    if candidate.scale_y:
        active = mask.any(axis=0)
        scale[active] = np.maximum(np.nanstd(y[:, active], axis=0), 1e-8)
    alpha = candidate.penalty * float(np.median(mask.sum(axis=0)[mask.any(axis=0)])) if train_rows.any() else 1.0
    result = fit_rank1(x[:start], y / scale, offset[:start] / scale,
                       alpha=alpha, **PROTOCOL["solver"])
    payload = {"candidate": asdict(candidate), "mean": mean, "scale": std,
               "coef": result.coef * scale, "intercept": result.intercept * scale,
               "diagnostics": result.diagnostics}
    return payload, x, offset


def _forecast(payload, x, offset):
    return offset + payload["intercept"] + x @ payload["coef"]


class Forward:
    def __init__(self, panel):
        self.panel = panel
        self.splits = {}
        self.forecasts = {}
        self.masks = {}
        self.starts = list(range(MIN_TRAIN, len(panel.days), FOLD))

    def split(self, start):
        if start not in self.splits:
            p = self.panel
            stop, end = start - old.HORIZON, min(start + FOLD, len(p.days))
            mask = p.eligible[:stop] & np.isfinite(p.y[:stop])
            mask &= mask.sum(axis=0) >= MIN_TRAIN
            base, _ = p.fit_local(end, mask)
            self.splits[start] = stop, end, mask, base
            self.masks[start] = p.eligible[start:end] & mask.any(axis=0)
        return self.splits[start]

    def predict(self, start, candidate, *, assess=False):
        key = start, candidate
        if key not in self.forecasts or assess:
            p = self.panel
            stop, end, mask, base = self.split(start)
            payload, x, direct = _fit(p, candidate, stop, end, mask, base)
            full = _forecast(payload, x[start:end], direct[start:end])
            full = np.where(self.masks[start], full, np.nan)
            self.forecasts[key] = full
            if assess:
                width = p.factors[candidate.lags].shape[2]
                coef = payload["coef"]
                factor_contribution = x[start:end, p.market * width:(p.market + 1) * width] @ (
                    coef[p.market * width:(p.market + 1) * width])
                for j, symbol in enumerate(p.outputs):
                    block = slice(symbol * width, (symbol + 1) * width)
                    factor_contribution[:, j] += x[start:end, block] @ coef[block, j]
                no_peers = direct[start:end] + payload["intercept"] + factor_contribution
                restricted, restricted_x, restricted_base = _fit(
                    p, candidate, stop, end, mask, base, market_only=True)
                market_only = _forecast(restricted, restricted_x[start:end], restricted_base[start:end])
                return full, np.where(self.masks[start], no_peers, np.nan), np.where(
                    self.masks[start], market_only, np.nan), payload["diagnostics"]
        return self.forecasts[key]

    def choose(self, current):
        p = self.panel
        previous = [start for start in self.starts if start < current][-INNER_BLOCKS:]
        cutoff = current - old.HORIZON
        intervals = []
        for start in previous:
            _, end, _, _ = self.split(start)
            valid_end = min(end, cutoff)
            truth = p.y[start:valid_end]
            valid = self.masks[start][:len(truth)] & np.isfinite(truth)
            intervals.append((start, truth, valid))
        dates = int(sum(np.count_nonzero(valid.any(axis=1)) for _, _, valid in intervals))
        rows = int(sum(valid.sum() for _, _, valid in intervals))
        candidate = Candidate()
        path, trace = [], []
        if dates < MIN_INNER_DATES:
            return (candidate,) * len(ROUNDS), {"inner_dates": dates, "inner_rows": rows, "rounds": []}
        scores = {}

        def score(option):
            if option not in scores:
                total = 0.0
                for start, truth, valid in intervals:
                    pred = self.predict(start, option)[:len(truth)]
                    total += np.abs(pred[valid] - truth[valid]).sum()
                scores[option] = float(total / rows)
            return scores[option]

        for field, values in ROUNDS:
            opponents = [candidate] + [replace(candidate, **{field: value}) for value in values
                                       if value != getattr(candidate, field)]
            winner = min(opponents, key=score)
            trace.append({"field": field, "winner": asdict(winner), "mae": score(winner),
                          "choices": [{"value": getattr(o, field), "mae": score(o)} for o in opponents]})
            candidate = winner
            path.append(candidate)
        return tuple(path), {"inner_dates": dates, "inner_rows": rows, "rounds": trace}

    def final_fit(self, candidate):
        p = self.panel
        end = len(p.days)
        stop = end - old.HORIZON
        mask = p.eligible[:stop] & np.isfinite(p.y[:stop])
        direct, local = p.fit_local(end, mask)
        fitted, x, offset = _fit(p, candidate, stop, end, mask, direct)
        payload = {"symbols": p.symbols, "outputs": p.outputs, "training_rows": mask.sum(axis=0),
                   "local_models": local if candidate.base == "residual" else {},
                   "first_decision": str(p.days[np.flatnonzero(mask.any(axis=1))[0]]),
                   "last_decision": str(p.days[np.flatnonzero(mask.any(axis=1))[-1]]),
                   "last_maturity": str(p.days[np.flatnonzero(mask.any(axis=1))[-1] + old.HORIZON]),
                   **fitted}
        return payload, _forecast(payload, x[-1:], offset[-1:])


def _summary(y, forecasts, selection):
    by_model = {key: float(np.abs(pred[selection] - y[selection]).mean())
                for key, pred in forecasts.items()}
    return {"rows": int(selection.sum()), "sessions": int(selection.any(axis=1).sum()),
            "mae": by_model, "gain": {key: by_model[key] - by_model["rank_one"] for key in CONTROLS}}


def _interval(x, weights, block):
    rng = np.random.default_rng(PROTOCOL["inference"]["seed"])
    n = len(x)
    block = min(block, n)
    complete, remainder = divmod(n, block)
    starts = rng.integers(n, size=(N_BOOT, complete + bool(remainder)))
    lengths = np.full(starts.shape[1], block)
    if remainder:
        lengths[-1] = remainder

    def block_totals(values):
        extended = np.concatenate((values, values[:block - 1]))
        prefix = np.concatenate(([0], np.cumsum(extended)))
        return (prefix[starts + lengths] - prefix[starts]).sum(axis=1)

    counts = block_totals(weights)
    valid = counts > 0
    return np.quantile(block_totals(x)[valid] / counts[valid], [0.025, 0.975]).tolist()


def _stats(panel, predictions, starts):
    y = panel.y
    mask = np.isfinite(y) & np.logical_and.reduce([np.isfinite(x) for x in predictions.values()])
    all_rows = _summary(y, predictions, mask)
    weights = mask.sum(axis=1)
    first, last = np.flatnonzero(weights)[[0, -1]]
    between = slice(first, last + 1)
    intervals = {}
    for name in CONTROLS:
        delta = np.abs(predictions[name] - y) - np.abs(predictions["rank_one"] - y)
        by_date = np.where(mask, delta, 0.0).sum(axis=1)
        intervals[name] = {str(b): _interval(by_date[between], weights[between], b) for b in BLOCKS}
    by_year = {}
    for year in sorted({str(d)[:4] for d in panel.days[mask.any(axis=1)]}):
        dates = np.char.startswith(panel.days, year)
        by_year[year] = _summary(y, predictions, mask & dates[:, None])
    by_fold = {}
    for start in starts:
        end = min(start + FOLD, len(y))
        section = np.zeros(len(y), dtype=bool)
        section[start:end] = True
        if mask[start:end].any():
            by_fold[str(panel.days[start])] = _summary(y, predictions, mask & section[:, None])
    by_etf = {}
    for j, i in enumerate(panel.outputs):
        selected = np.zeros_like(mask)
        selected[:, j] = mask[:, j]
        if selected.any():
            by_etf[panel.symbols[i]] = _summary(y, predictions, selected)
    gates = {}
    for name in PROTOCOL["retain_gate"]["lower_95_positive"]:
        fold_fraction = sum(s["gain"][name] > 0 for s in by_fold.values()) / len(by_fold)
        year_fraction = sum(s["gain"][name] > 0 for s in by_year.values()) / len(by_year)
        gates[name] = {"fold_fraction": fold_fraction, "year_fraction": year_fraction,
                       "passed": (intervals[name]["20"][0] > 0 and
                                  fold_fraction >= PROTOCOL["retain_gate"]["positive_fold_fraction"] and
                                  year_fraction >= PROTOCOL["retain_gate"]["positive_year_fraction"])}
    return {**all_rows, "by_year": by_year, "by_fold": by_fold, "by_etf": by_etf,
            "intervals": intervals, "retain_gate": gates,
            "retain": all(v["passed"] for v in gates.values()),
            "score_range": [str(panel.days[first]), str(panel.days[last])]}, mask


def _evaluate(panel, check_resources):
    cv = Forward(panel)
    old_preds, targets, _, _ = old._leading(*panel.old_args, 2, MIN_TRAIN, FOLD, False, panel.market)
    np.testing.assert_allclose(panel.y, targets[:, panel.outputs], equal_nan=True)
    predictions = {name: np.full_like(panel.y, np.nan) for name in VARIANTS}
    predictions["own_spy"] = old_preds[:, panel.outputs, 0]
    predictions["full_peer_ridge"] = old_preds[:, panel.outputs, 1]
    choices = []
    for start in cv.starts:
        stop, end, mask, _ = cv.split(start)
        if not mask.any():
            continue
        options, trace = cv.choose(start)
        full, ablated, market, diagnostics = cv.predict(start, options[-1], assess=True)
        for name, option in zip(RANK_MODELS[:-1], options[:-1]):
            predictions[name][start:end] = cv.predict(start, option)
        for name, values in zip(("rank_one", "peer_inputs_removed", "market_only_refit"), (full, ablated, market)):
            predictions[name][start:end] = values
        choices.append({"first": str(panel.days[start]), "last": str(panel.days[end - 1]),
                        "latest_label": str(panel.days[start - 1]), "train_rows": int(mask.sum()),
                        "parameters": asdict(options[-1]), "solver": diagnostics, **trace})
        if len(choices) % 12 == 0:
            check_resources()
    final, trace = cv.choose(len(panel.days))
    stats, matched = _stats(panel, predictions, cv.starts)
    for control in CONTROLS[:2]:
        old_mask = np.isfinite(predictions[control]) & np.isfinite(panel.y)
        np.testing.assert_array_equal(matched, old_mask)
    return cv, predictions, matched, stats, choices, final[-1], trace


def _predictions(path, panel, predictions, matched, cutoff):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
        for t, j in np.argwhere(matched):
            day = str(panel.days[t])
            label_end = str(panel.days[t + old.HORIZON])
            if label_end >= cutoff:
                raise ValueError("OOF row crosses development cutoff")
            row = {"session": day, "decision_at": panel.decision_at[t], "entry": str(panel.days[t + 1]),
                   "label_end": label_end, "symbol": panel.symbols[panel.outputs[j]],
                   "unit": "fractional_total_return", "label": float(panel.y[t, j]),
                   "predictions": {name: float(values[t, j]) for name, values in predictions.items()}}
            out.write(storage.encode(row) + b"\n")


def _acceptance():
    cutoff = pipeline.CUTOFF
    panel = Panel(t2_etf._fixture(), cutoff)
    meter = JobMeter()
    started = perf_counter()
    with threadpool_limits(limits=1):
        cv, _, matched, score, choices, candidate, trace = _evaluate(panel, lambda: None)
        payload, forecast = cv.final_fit(candidate)
    if not choices or not trace["rounds"] or np.linalg.matrix_rank(payload["coef"]) > 1:
        raise ValueError("Synthetic acceptance did not exercise all five rounds and the rank cap")
    if not np.isfinite(forecast).all() or int(payload["training_rows"].sum()) <= matched.sum():
        raise ValueError("Synthetic acceptance lost eligible final rows")
    broken = dict(t2_etf._fixture())
    broken["sessions"] = (*broken["sessions"][:-1], cutoff)
    try:
        Panel(broken, cutoff)
    except ValueError:
        pass
    else:
        raise ValueError("Development guard admitted the first formal-test session")
    return {"status": "synthetic_passed", "rows": score["rows"], "folds": len(choices),
            "final_rows": int(payload["training_rows"].sum()), "seconds": perf_counter() - started,
            "resources": meter.snapshot()}


def _binding(project, snapshot, reference_run):
    if not all(re.fullmatch("[a-f0-9]{64}", value or "") for value in (snapshot, reference_run)):
        raise ValueError("Supply full frozen snapshot and reference observation identities")
    state = t2_etf_data.preflight(project, pipeline.CONFIG, snapshot=snapshot)
    if not state["ready"]:
        raise ValueError(state["missing"])
    area = project.path("analysis", "development", "t2", "industry_observation", reference_run)
    report = storage.read(safe_child(area, "report.json"))
    if (report["cutoff"] != state["cutoff"] or report["run"] != reference_run
            or report["input_id"] != state["delivery_id"]):
        raise ValueError("The reference observation does not bind this development archive")
    return state, report["summary"]["leading"]["metrics"]


def _named_folders(project, key):
    return {domain: project.path(domain, "development", "t2", VARIANT, key)
            for domain in ("training", "results", "analysis")}


def _verify(folder, key, names):
    manifest = storage.read(safe_child(folder, "manifest.json"))
    if manifest["run"] != key or manifest["files"] != {name: storage.file_hash(safe_child(folder, name))
                                                       for name in names}:
        raise ValueError(f"Published rank-one artifact did not verify: {folder}")


def _publish(folder, key, names, build):
    def complete(tmp):
        build(tmp)
        storage.write(tmp / "manifest.json", {"run": key, "files": {n: storage.file_hash(tmp / n) for n in names}})
    created = storage.publish(folder, complete)
    _verify(folder, key, names)
    return created


def train(project, snapshot, reference_run):
    state, old_metrics = _binding(project, snapshot, reference_run)
    spec = {"protocol": PROTOCOL, "delivery_id": state["delivery_id"], "reference_run": reference_run,
            "cutoff": state["cutoff"], "implementation": pipeline._implementation(
                "t2_rank1", "t2_rank1_model", "t2_etf", "t2_etf_data", "t2_etf_models", "resources")}
    key = storage.digest(spec)
    paths = _named_folders(project, key)
    model_names, result_names = ("model.joblib", "fit.json"), ("oof.jsonl.gz", "summary.json")
    meter = JobMeter()

    def check_resources():
        r = meter.snapshot()
        if r["job_peak_commit_bytes"] > 3 * 1024**3 or r["io_write_bytes"] > 1024**3:
            raise ValueError("Rank-one study exceeded the project T2 resource budget")
        if min(shutil.disk_usage(project.training).free, shutil.disk_usage(project.results).free,
               shutil.disk_usage(project.analysis).free) < 256 * 1024**2:
            raise ValueError("Rank-one study reached the project T2 disk floor")
        return r

    scope = project.scope("training", "development")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    check_resources()
    with study.track(scope, "fit", spec) as attempt, threadpool_limits(limits=1):
        created_model = created_result = False
        if paths["results"].is_dir():
            _verify(paths["results"], key, result_names)
            _verify(paths["training"], key, model_names)
            summary = storage.read(safe_child(paths["results"], "summary.json"))
        else:
            data = t2_etf_data.load(project, state, returns_only=True)
            panel = Panel(data, state["cutoff"])
            cv, preds, matched, score, choices, candidate, selection = _evaluate(panel, check_resources)
            reference = {"own_spy": old_metrics["own_spy_mae"], "full_peer_ridge": old_metrics["own_spy_peer_mae"]}
            for name, expected in reference.items():
                if score["rows"] != expected["n"] or not np.isclose(score["mae"][name], expected["mean"], rtol=0, atol=1e-13):
                    raise ValueError(f"Old same-panel reference did not reproduce: {name}")

            def write_model(tmp):
                payload, expected = cv.final_fit(candidate)
                path = tmp / "model.joblib"
                joblib.dump(payload, path, compress=3)
                reload = joblib.load(path)
                x = panel.factors[candidate.lags][-1:]
                x = _transform(x, reload["mean"], reload["scale"], candidate.cap)
                direct = np.zeros((1, len(panel.outputs)))
                for j, model in reload["local_models"].items():
                    direct[:, j] = model.predict(panel.local_features(j, len(panel.days))[-1:])
                np.testing.assert_allclose(_forecast(reload, x, direct), expected, rtol=0, atol=1e-15)
                rows = dict(zip((panel.symbols[i] for i in panel.outputs), payload["training_rows"].tolist()))
                storage.write(tmp / "fit.json", {"params": asdict(candidate), "training_rows": rows,
                                                 "training_objects": sum(rows.values()),
                                                 "first_decision": payload["first_decision"],
                                                 "last_decision": payload["last_decision"],
                                                 "last_maturity": payload["last_maturity"],
                                                 "coefficients_rank": int(np.linalg.matrix_rank(payload["coef"])),
                                                 "solver": payload["diagnostics"], "reload_verified": True})

            created_model = _publish(paths["training"], key, model_names, write_model)
            fitted = storage.read(safe_child(paths["training"], "fit.json"))
            if fitted["params"] != asdict(candidate):
                raise ValueError("Recovered model does not match the new final selection")
            summary = {"run": key, "input": state["delivery_id"], "cutoff": state["cutoff"],
                       "protocol": PROTOCOL, "reference_run": reference_run,
                       "evidence": PROTOCOL["evidence"], "metrics": score,
                       "fold_selection": choices, "final_selection": selection, "final_fit": fitted,
                       "panel_sessions": len(panel.days), "sources": data["audit"],
                       "mature_eligible_rows": int((panel.eligible & np.isfinite(panel.y)).sum())}

            def write_result(tmp):
                _predictions(tmp / "oof.jsonl.gz", panel, preds, matched, state["cutoff"])
                storage.write(tmp / "summary.json", summary)

            created_result = _publish(paths["results"], key, result_names, write_result)
        report = safe_child(paths["analysis"], "report.json")
        score = summary["metrics"]
        brief = {"run": key, "cutoff": state["cutoff"], "reference_run": reference_run,
                 "evidence": summary["evidence"], "rows": score["rows"], "sessions": score["sessions"],
                 "score_range": score["score_range"], "mae": score["mae"], "gain": score["gain"],
                 "intervals": score["intervals"], "retain_gate": score["retain_gate"],
                 "retain": score["retain"], "mature_eligible_rows": summary["mature_eligible_rows"],
                 "final_fit": summary["final_fit"], "final_selection": summary["final_selection"],
                 "result": str(paths["results"] / "summary.json")}
        if not report.is_file():
            storage.atomic_write(report, brief)
        elif storage.read(report) != brief:
            raise ValueError("Existing rank-one report differs for the same study identity")
        attempt.result = {"run": key, "report": str(report), "model": str(paths["training"] / model_names[0])}
        usage = check_resources()
        return {**{k: v for k, v in brief.items() if k != "final_selection"}, **attempt.result,
                "status": "development_complete", "new_final_fit": created_model, "new_oof": created_result,
                "resources": usage, "attempt": attempt.attempt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "acceptance", "train"))
    parser.add_argument("--snapshot")
    parser.add_argument("--reference-run")
    args = parser.parse_args()
    if args.action == "acceptance":
        result = _acceptance()
    elif args.action == "status":
        state, _ = _binding(pipeline.LAYOUT, args.snapshot, args.reference_run)
        result = {k: state[k] for k in ("status", "cutoff", "delivery_id", "adjusted_bounds")}
    else:
        result = train(pipeline.LAYOUT, args.snapshot, args.reference_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

