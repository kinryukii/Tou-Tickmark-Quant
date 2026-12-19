"""Rolling development comparison of T1 historical analogs and market states."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import math

import numpy as np

from . import pipeline, storage, study, t1_jump, t1_market_data, t2_etf, t2_etf_data
from .layout import safe_child
from .resources import JobMeter


VARIANT = "market_environment_v1"
SYMBOLS = ("SPY", "QQQ")
FEATURES = ("trend_20", "downside_rms_20", "relative_dollar_volume_20", "pool_breadth")
MIN_TRAIN = 252
FOLD = 63
JUMP_HISTORY = 504
NEIGHBORS = 10
MIN_NEIGHBORS = 5
SEPARATION = 10
RADIUS = 1.5
BLOCK = 20
PRESSURE_RETURN = -.02
DESIGN = {
    "target": "T1", "variant": VARIANT, "symbols": SYMBOLS,
    "features": FEATURES, "price_cut": "last completed archive daily bar is the preceding session",
    "breadth_role": "shared 13F research pool, separate from index membership",
    "analog": {"choices": ("index_only", "index_plus_pool_breadth"), "parameters": "fold-training z-scores",
               "minimum_fit_rows": MIN_TRAIN, "neighbor_count": NEIGHBORS, "minimum_neighbors": MIN_NEIGHBORS,
               "minimum_neighbor_distance_in_sessions": SEPARATION, "maximum_scaled_rms_distance": RADIUS,
               "unavailable": "use causal expanding mean and down frequency",
               "blend_weights": (.5, .5), "blend_with": "expanding object mean and down frequency"},
    "jump": {**t1_jump.DESIGN, "input": FEATURES[:2], "training_max_sessions": JUMP_HISTORY,
             "comparator": "80th percentile of downside RMS within the same fold-training history",
             "pressure_label": "any next five adjusted close-to-close session returns at or below -2 percent"},
    "label": "adjusted-open next session to adjusted-close fifth session; assumed mature at sixth decision clock",
    "fit": {"fold_dates": FOLD, "warmup_sessions": MIN_TRAIN, "training_labels_strictly_before_fold": True},
    "validation": {"scope": "exploratory_development", "paired_bootstrap_session_block": BLOCK,
                   "bootstrap_repeats": 1000, "bootstrap_seed": 47,
                   "draws_unit": "whole chronological session blocks", "historical_exposure": "previously exposed development"},
    "account": "observation and validation of forecasts only",
}


def _lagged_down(raw):
    result = np.full_like(raw, np.nan)
    if len(raw) >= 21:
        windows = np.lib.stride_tricks.sliding_window_view(raw[:-1], 20, axis=0)
        result[20:] = np.sqrt(np.mean(np.minimum(windows, 0)**2, axis=-1))
    return result


def _features(loaded):
    raw = t2_etf_data.close_returns(loaded["close"])
    return raw, np.stack((
        t2_etf._compound(raw, 20, 2),
        _lagged_down(raw),
        t2_etf._relative_volume(loaded["raw_close"] * loaded["volume"], loaded["volume_source"], 2)-1,
        loaded["breadth"],
    ), axis=-1)


def _outcomes(loaded, raw):
    targets, pressure = np.full_like(raw, np.nan), np.full_like(raw, np.nan)
    if len(raw) > 6:
        complete = np.isfinite(np.lib.stride_tricks.sliding_window_view(raw[1:-1], 5, axis=0)).all(axis=-1)
        entry, endpoint = loaded["adjusted_open"][1:-5], loaded["close"][5:-1]
        good = complete & (entry > 0) & (endpoint > 0)
        targets[:-6] = np.where(good, endpoint / np.where(good, entry, 1)-1, np.nan)
        worst = np.min(np.lib.stride_tricks.sliding_window_view(raw[1:-1], 5, axis=0), axis=-1)
        pressure[:-6] = np.where(complete, worst <= PRESSURE_RETURN, np.nan)
    return targets, pressure


def _number(value):
    return round(float(value), 10) if math.isfinite(value) else None


def _analog_fit(features, labels, start):
    history = max(0, start-6)
    qualified = np.flatnonzero(np.isfinite(features[:history]).all(axis=1) & np.isfinite(labels[:history]))
    if len(qualified) < MIN_TRAIN:
        return None, {"train_rows": len(qualified)}
    values = features[qualified]
    mean, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale == 0] = 1
    return (qualified, (values-mean)/scale, mean, scale, labels[qualified]), {
        "train_rows": len(qualified), "trained_through_row": int(qualified[-1]),
        "location": mean.tolist(), "scale": scale.tolist(),
    }


def _analog(model, features, days, mean, down):
    result = {"mean": _number(mean), "down_frequency": _number(down), "mode": "expanding_history",
              "neighbors": [], "raw_nearest_concentration": None, "quantiles": None}
    if model is None or not np.isfinite(features).all():
        return result
    ids, history, center, scale, labels = model
    delta = history - (features-center)/scale
    distance = np.sqrt(np.einsum("ij,ij->i", delta, delta) / delta.shape[1])
    within = np.flatnonzero(distance <= RADIUS)
    ordered = within[np.argsort(distance[within], kind="stable")]
    raw_dates = ids[ordered[:NEIGHBORS]]
    concentration = max((int(np.sum((raw_dates >= d) & (raw_dates < d+SEPARATION))) for d in raw_dates), default=0)
    result["raw_nearest_concentration"] = concentration
    keep = []
    for candidate in ordered:
        if all(abs(ids[candidate]-ids[p]) >= SEPARATION for p in keep):
            keep.append(candidate)
            if len(keep) == NEIGHBORS:
                break
    for p in keep:
        result["neighbors"].append({"session": days[ids[p]], "distance": _number(distance[p]),
                                    "future_five_day_return": _number(labels[p]),
                                    "neighbor_minus_today_z": [_number(v) for v in delta[p]]})
    if len(keep) >= MIN_NEIGHBORS:
        realized = labels[keep]
        result.update(mode="analog", mean=_number(realized.mean()), down_frequency=_number((realized < 0).mean()),
                      quantiles=[_number(v) for v in np.quantile(realized, [.1,.5,.9])])
    return result


def _baseline(y):
    n = np.cumsum(np.isfinite(y))
    total = np.cumsum(np.where(np.isfinite(y), y, 0))
    negative = np.cumsum(y < 0)
    def lags(values):
        return np.r_[np.zeros(min(len(y), 7)), values[:max(0,len(y)-7)]]
    counts = lags(n)
    means, frequency = [np.divide(lags(s), counts, out=np.full(len(y), np.nan), where=counts > 0)
                        for s in (total, negative)]
    return means, frequency


def _jump_fold(features, start, stop):
    training = features[max(0,start-JUMP_HISTORY):start, :2]
    training = training[np.isfinite(training).all(axis=1)]
    current = features[start:stop,:2]
    usable = np.isfinite(current).all(axis=1)
    guessed = np.full(len(current), np.nan)
    threshold = np.nan
    impacts = np.full_like(current, np.nan)
    info = {"train_rows": len(training), "identifiable": False}
    if len(training) >= MIN_TRAIN:
        states, votes, diag = t1_jump.jump_states(training, current[usable])
        info.update(diag)
        if diag["identifiable"]:
            guessed[usable], impacts[usable] = states, votes
        threshold = np.quantile(training[:,1], .8)
    simple = np.where(usable & np.isfinite(threshold), current[:,1] >= threshold, np.nan)
    return guessed, simple, impacts, {**info, "baseline_threshold": _number(threshold)}


def _point(actual, forecast, base, probability, historical_down):
    target = actual < 0
    return (abs(forecast-actual), abs(base-actual), (probability-target)**2, (historical_down-target)**2)


def _loss(row):
    return dict(mae=row[0], historical_mean_mae=row[1], brier=row[2], historical_frequency_brier=row[3])


def _scores(indexed_points):
    if not indexed_points:
        return {"rows": 0}
    points = np.asarray([p for _,p in indexed_points], dtype=float)
    dates = np.asarray([i for i,_ in indexed_points])
    _, groups = np.unique(dates // BLOCK, return_inverse=True)
    block_count = np.bincount(groups)
    gains = np.column_stack((points[:,1]-points[:,0], points[:,3]-points[:,2]))
    block_sum = np.column_stack([np.bincount(groups, weights=gain) for gain in gains.T])
    result = {"rows": len(points), "time_blocks": len(block_count), **_loss(points.mean(axis=0))}
    if len(block_count) >= 2:
        draw = np.random.default_rng(47).integers(len(block_count),size=(1000,len(block_count)))
        means = block_sum[draw].sum(axis=1) / block_count[draw].sum(axis=1)[:,None]
        result["gain_interval_95"] = {key: np.quantile(means[:,i],[.025,.975]).tolist()
                                      for i,key in enumerate(("mae", "brier"))}
    return result


def _state_score(actual, left, right):
    paired = np.isfinite(actual) & np.isfinite(left) & np.isfinite(right)
    result = {"common_rows": int(paired.sum()), "eligible_proxy_rows": int(np.isfinite(actual).sum()),
              "pressure_days": int(np.sum(paired & (actual==1)))}
    events = np.split(np.flatnonzero(paired & (actual==1)),
                      np.flatnonzero(np.diff(np.flatnonzero(paired & (actual==1))) > 1)+1)
    events = [e for e in events if len(e)]
    for name, signal in (("jump",left),("volatility_threshold",right)):
        delays, releases = [], []
        for event_index,event in enumerate(events):
            calls = np.flatnonzero(signal[event] == 1)
            if len(calls):
                delays.append(int(calls[0]))
            after = int(event[-1])+1
            end = int(events[event_index+1][0]) if event_index+1<len(events) else len(paired)
            resolved = np.flatnonzero(paired[after:end] & (actual[after:end]==0) & (signal[after:end]==0))
            if len(calls) and len(resolved):
                releases.append(int(resolved[0]))
        quiet = int(np.sum(paired & (actual==0)))
        wrong = int(np.sum(paired & (actual==0) & (signal==1)))
        result[name] = {"events": len(events), "detected_events": len(delays),
                        "mean_detection_delay_sessions": float(np.mean(delays)) if delays else None,
                        "quiet_days": quiet, "quiet_false_alarms": wrong, "quiet_false_alarm_rate": wrong/quiet if quiet else None,
                        "resolved_detected_events": len(releases),
                        "mean_release_delay_sessions": float(np.mean(releases)) if releases else None,
                        "pressure_calls": int(np.sum(paired & (signal==1)))}
    return result


def evaluate(loaded, sink):
    days, clocks = loaded["days"], loaded["decision_at"]
    if len(days) != len(clocks) or any(b <= a for a,b in zip(days,days[1:])):
        raise ValueError("T1 needs an ascending and unique session grid")
    raw, feature_cube = _features(loaded)
    trend5, trend60 = (t2_etf._compound(raw, width, 2) for width in (5,60))
    targets, pressure = _outcomes(loaded, raw)
    fit_card, report = {}, {}
    for col, symbol in enumerate(SYMBOLS):
        features, outcome = feature_cube[:,col], targets[:,col]
        quoted = np.flatnonzero(np.isfinite(loaded["close"][:,col]))
        first_visible = int(quoted[0])+1 if len(quoted) else len(days)
        mean, p_down = _baseline(outcome)
        jump = np.full(len(days),np.nan)
        simple = np.full(len(days),np.nan)
        decisions, folds = [], []
        names = ("index_only", "index_plus_pool_breadth")
        overall = {key: [] for key in (*names,"equal_weight_blend","breadth_common_index_only","breadth_common_with_pool")}
        coverage = {name: {"feature_ready": 0, "analog_used": 0, "concentrated_raw_neighborhoods": 0} for name in names}
        impact = np.full((len(days),2),np.nan)
        models = (None,None)
        for i, day in enumerate(days):
            if i >= MIN_TRAIN and (i-MIN_TRAIN) % FOLD == 0:
                stop = min(i+FOLD,len(days))
                fits = [_analog_fit(features[:,:width],outcome,i) for width in (3,4)]
                models = tuple(m for m,_ in fits)
                jump[i:stop], simple[i:stop], impact[i:stop], jump_info = _jump_fold(features,i,stop)
                folds.append({"start": day, "end": days[stop-1], **dict(zip(names,(meta for _,meta in fits))),
                              "jump": jump_info})
            observations = features[i]
            if i < first_visible:
                continue
            decisions.append(i)
            samples = {}
            for name, model, width in zip(names,models,(3,4),strict=True):
                a = _analog(model, observations[:width], days, mean[i], p_down[i])
                samples[name] = a
                ready = model is not None and np.isfinite(observations[:width]).all()
                coverage[name]["feature_ready"] += int(ready)
                coverage[name]["analog_used"] += int(a["mode"]=="analog")
                coverage[name]["concentrated_raw_neighborhoods"] += int((a["raw_nearest_concentration"] or 0)>=7)
                if ready and math.isfinite(outcome[i]):
                    overall[name].append((i,_point(outcome[i],a["mean"],mean[i],a["down_frequency"],p_down[i])))
            base = samples["index_only"]
            blended_mean = _number((base["mean"]+mean[i])/2) if base["mean"] is not None else None
            blended_down = _number((base["down_frequency"]+p_down[i])/2) if base["down_frequency"] is not None else None
            if models[0] is not None and np.isfinite(observations[:3]).all() and math.isfinite(outcome[i]):
                overall["equal_weight_blend"].append((i,_point(outcome[i],blended_mean,mean[i],blended_down,p_down[i])))
                if models[1] is not None and np.isfinite(observations).all():
                    for name,key in zip(names,("breadth_common_index_only","breadth_common_with_pool"),strict=True):
                        a = samples[name]
                        overall[key].append((i,_point(outcome[i],a["mean"],mean[i],a["down_frequency"],p_down[i])))
            change = raw[i-1,col]
            divergence = None
            if np.isfinite(change) and np.isfinite(observations[3]):
                divergence = bool(change * (observations[3]-.5) < 0)
            sink({"asset":symbol,"session":day,"decision_at":clocks[i],
                  "official_calendar":bool(loaded["known_calendar"][i]),
                  "market": {"trend_1":_number(change),"trend_5":_number(trend5[i,col]),
                             "trend_60":_number(trend60[i,col]),"pool_direction_diverges":divergence,
                             **{k:_number(v) for k,v in zip(FEATURES,observations,strict=True)},
                             "pool_dispersion":_number(loaded["dispersion"][i,col]),
                             "pool_coverage":_number(loaded["breadth_coverage"][i,col])},
                  "historical_mean":_number(mean[i]), "historical_down_frequency":_number(p_down[i]),
                  "nearest":samples, "equal_weight_blend":{"mean":blended_mean,"down_frequency":blended_down},
                  "jump":{"state":_number(jump[i]),"relative_pressure_contribution":[_number(v) for v in impact[i]],
                          "rolling_threshold_state":_number(simple[i])}})
        qualified = {k:_scores(v) for k,v in overall.items()}
        fit_card[symbol] = folds
        report[symbol] = {"first":days[decisions[0]] if decisions else None,"last":days[decisions[-1]] if decisions else None,
                          "state_rows":len(decisions), "features":coverage,"paired_scores":qualified,
                          "stress_states":_state_score(pressure[:,col],jump,simple)}
    return report,fit_card


def _implementation():
    return pipeline._implementation("t1_market", "t1_market_data", "t1_jump", "t2_etf", "t2_etf_data", "t1_history_panel")


def train(project, config, meter, *, snapshot):
    from threadpoolctl import threadpool_limits
    state = t1_market_data.preflight(project,config,snapshot)
    if not state["ready"]:
        return state,2
    key = {"protocol":DESIGN,"delivery_id":state["delivery_id"],"cutoff":state["cutoff"],
           "implementation":_implementation(),"numpy":np.__version__}
    run = storage.digest(key)
    training = project.path("training","development","t1",VARIANT,run)
    results = project.path("results","development","t1",VARIANT,run)
    analysis = project.path("analysis","development","t1",VARIANT,run)
    folder = project.scope("training","development")
    safe_child(folder,"research_trials.sqlite3")
    with study.track(folder,"fit",key) as trial:
        if analysis.is_dir():
            saved = storage.read(safe_child(analysis,"manifest.json"))
            if saved["run"] != run or any(storage.file_hash(p)!=expected for p,expected in (
                   (safe_child(results,"markets.jsonl.gz"),saved["states_sha256"]),
                   (safe_child(training,"folds.json"),saved["folds_sha256"]),
                   (safe_child(analysis,"report.json"),saved["report_sha256"]),
            )):
                raise ValueError("T1 market environment existing output changed")
            reused = True
        else:
            with threadpool_limits(limits=1):
                loaded = t1_market_data.load(project,state)
                if any(datetime.fromisoformat(clock).astimezone(timezone.utc) >=
                       datetime.fromisoformat(state["cutoff"]).replace(tzinfo=timezone.utc)
                       for clock in loaded["decision_at"]):
                    raise ValueError("T1 market development clock reached cutoff")
                staged = {}
                def write_states(temporary):
                    with safe_child(temporary,"markets.jsonl.gz").open("wb") as f:
                        with gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as stream:
                            def sink(row): stream.write(storage.encode(row)+b"\n")
                            stage_report, folds = evaluate(loaded,sink)
                    staged.update(report=stage_report,folds=folds)
                created = storage.publish(results,write_states)
                if not staged:
                    # Reproduce and verify a state payload published by a prior partial attempt.
                    digest = hashlib.sha256()
                    with threadpool_limits(limits=1):
                        stage_report,folds = evaluate(loaded,lambda row:digest.update(storage.encode(row)+b"\n"))
                    with gzip.open(safe_child(results,"markets.jsonl.gz"),"rb") as stream:
                        if hashlib.file_digest(stream,"sha256").hexdigest() != digest.hexdigest():
                            raise ValueError("T1 market state differs from its frozen copy")
                    staged.update(report=stage_report,folds=folds)
                storage.publish(training,lambda p:storage.write(safe_child(p,"folds.json"),staged["folds"]))
                states_sha = storage.file_hash(safe_child(results,"markets.jsonl.gz"))
                folds_sha = storage.file_hash(safe_child(training,"folds.json"))
                if storage.read(safe_child(training,"folds.json")) != staged["folds"]:
                    raise ValueError("T1 folded market models differ from their frozen copy")
                def write_report(p):
                    report_path = safe_child(p,"report.json")
                    storage.write(report_path, {"run":run,"state":VARIANT,"cutoff":state["cutoff"],
                                  "evidence_mode":state["evidence_mode"],"inputs":loaded["audit"],
                                  "markets":staged["report"]})
                    storage.write(safe_child(p,"manifest.json"),{"run":run,"states_sha256":states_sha,
                                  "folds_sha256":folds_sha,"report_sha256":storage.file_hash(report_path)})
                storage.publish(analysis,write_report)
                reused = not created
        report_path = safe_child(analysis,"report.json")
        trial.result = {"target":"T1","variant":VARIANT,"run":run,"report":str(report_path),"reused":reused}
        receipt = project.path("training","development","t1",VARIANT,"attempts",f"{trial.attempt}.json")
        storage.atomic_write(receipt,{**trial.result,"study_id":trial.key,"resources":meter.snapshot()})
    return {**trial.result,"receipt":str(receipt),"markets":str(safe_child(results,"markets.jsonl.gz")),
            "fold_models":str(safe_child(training,"folds.json"))},0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("status","train"))
    parser.add_argument("--historical-snapshot",required=True)
    args = parser.parse_args()
    if args.action=="status":
        payload, code = t1_market_data.preflight(pipeline.LAYOUT,pipeline.CONFIG,args.historical_snapshot),0
    else:
        payload, code = train(pipeline.LAYOUT,pipeline.CONFIG,JobMeter(),snapshot=args.historical_snapshot)
    print(storage.encode(payload).decode())
    return code


if __name__=="__main__":
    raise SystemExit(main())
