"""Registered T4 five-method development pilot, using the frozen rolling teachers."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t4_data, t4_intraday as base
from . import t4_intraday_data as inputs
from . import t4_candidate_models as tab
from . import t4_candidate_rows as rows
from . import t4_candidate_sequence as sequence
from . import t4_candidate_scoring as scoring
from .layout import safe_child
from .resources import JobMeter

PARENT = "61b9b898f0f1bc1ef9916b50632a3790163d5035b8a2b51bfc39bc3280e9f81d"
FIRST = "2025-06-04"
SCORE_FROM = "2025-07-03"
LAST = "2025-10-31"
STEP = 15
SIZES = (10, 1000)
SOURCES = ("t4_candidate_run", "t4_candidate_scoring", "t4_candidate_models",
           "t4_candidate_sequence", "t4_candidate_rows", "t4_intraday",
           "t4_intraday_data", "t4_data", "t4_samples", "minutes", "account", "methods")


def notify(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False), flush=True)


def metadata(folder, filename):
    manifest = storage.read(safe_child(folder, "manifest.json"))
    if storage.file_hash(safe_child(folder, filename)) != manifest["sha256"]:
        raise ValueError(f"Checksum mismatch for {folder.name}/{filename}")
    return manifest


def parent_folds(root, prefix):
    folders = sorted(p for p in root.glob(prefix + "-20??-??-??")
                     if FIRST <= p.name[3:] <= LAST)
    if not folders or folders[0].name[3:] != FIRST:
        raise ValueError("Missing first frozen teacher fold")
    return {p.name[3:]: p for p in folders}


@lru_cache(maxsize=4)
def read_parent(folder):
    meta = metadata(folder, "models.joblib")
    start = folder.name[3:]
    if meta["predict_from"] != start or max(meta["train_sessions"]) >= start:
        raise ValueError(f"Invalid frozen fold clocks: {start}")
    return joblib.load(folder / "models.joblib"), meta


def fit_fold(folder, history, day, teacher_ids, meter):
    sessions = [d for d, _ in history]
    if len(sessions) != base.TEACHER_DAYS or max(sessions) >= day:
        raise ValueError("Insufficient earlier mature training history")
    proof = dict(train_sessions=sessions, predict_from=day, teachers=list(teacher_ids))
    def build(stage):
        fitted = {}
        counts = {}
        for side in ("buy", "sell"):
            batches = [parts[side] for _, parts in history if side in parts and len(parts[side][2])]
            if not batches:
                raise ValueError(f"No {side} candidate samples before {day}")
            X, S, y, assets = (np.concatenate(items) for items in zip(*batches))
            table = tab.fit_tabular(X, y, assets)
            temporal = sequence.fit_sequence(S, y, X)
            # These same-grid controls isolate estimator changes from the parent fit density.
            shared = base._estimators(X, y, len(inputs.HISTORICAL_FEATURES))
            fitted[side] = dict(table=table, temporal=temporal, controls=shared)
            counts[side] = int(len(y))
        joblib.dump(fitted, stage / "models.joblib", compress=3)
        storage.write(stage / "manifest.json", dict(**proof, fit_rows=counts,
                      sha256=storage.file_hash(stage / "models.joblib")))
    created = storage.publish(folder, build)
    manifest = metadata(folder, "models.joblib")
    if any(manifest[k] != v for k, v in proof.items()):
        raise ValueError("Candidate fold cache identity mismatch")
    return joblib.load(folder / "models.joblib"), manifest, created


def model_scores(bundle, X, S, assets, frozen_gbdt):
    table = {k: np.asarray(m.predict(X, assets), dtype=float).reshape(-1)
             for k, m in bundle["table"].items()}
    seq = {k: np.asarray(m.predict(S, X), dtype=float).reshape(-1)
           for k, m in bundle["temporal"].items()}
    linear, tree = (m.predict(X) for m in bundle["controls"]["realtime"])
    hist_linear, hist_tree = (m.predict(X[:, :len(inputs.HISTORICAL_FEATURES)])
                              for m in bundle["controls"]["historical"])
    mean = (linear + tree) / 2
    risk = table.pop("quantile_90")
    historical_risk = table.pop("historical_quantile_90")
    result = dict(**table, **seq, ridge=linear, gbdt=tree, equal=mean,
                  historical=(hist_linear + hist_tree) / 2,
                  str_blend=(table["str"] + frozen_gbdt.predict(X)) / 2,
                  str_control_blend=(table["str_no_interaction"] + frozen_gbdt.predict(X)) / 2)
    if any(len(z) != len(X) or not np.isfinite(z).all() for z in [*result.values(), risk, historical_risk]):
        raise ValueError("Nonfinite candidate prediction")
    # Positive upper-tail wait costs are a guard on marginal wait calls, not mean scores.
    for name, q in (("quantile_guard", risk), ("historical_guard", historical_risk)):
        result[name] = np.where((mean < 0) & (mean >= -1) & (q >= 10), 0., mean)
    return result


def evaluate_day(plans, fitted, parent):
    entries = [None] * len(plans)
    for i,p in enumerate(plans):
        entries[i] = dict(asset=p.asset, side=p.side, shares=str(p.quantity),
                          capacity=p.capacity_group, starts=None, outcomes=None)
    for side in ("buy", "sell"):
        parts = []
        for i,p in enumerate(plans):
            if p.side != side or p.maturity is None:
                continue
            X = p.realtime
            S = rows.seq_for_plan(p)
            valid = np.isfinite(X).all(axis=1) & np.isfinite(S).all(axis=(1,2))
            parts.append((i, valid, X[valid], S[valid]))
        # Bound prediction memory while sharing predictions across all candidate policies.
        for offset in range(0,len(parts),16):
            group = parts[offset:offset+16]
            X = np.concatenate([v[2] for v in group])
            S = np.concatenate([v[3] for v in group])
            ids = np.concatenate([np.repeat(plans[i].asset,len(x)) for i,_,x,_ in group])
            frozen_linear, frozen_tree = parent["realtime"][side]
            scores = (model_scores(fitted[side],X,S,ids,frozen_tree) if len(X)
                      else {name: np.empty(0) for name in scoring.MODEL_POLICIES})
            if set(scores) != set(scoring.MODEL_POLICIES):
                raise ValueError(f"Unexpected model names: {set(scores)^set(scoring.MODEL_POLICIES)}")
            cursor = 0
            for i,valid,x,_ in group:
                p = plans[i]
                stop = cursor+len(x)
                actions = {}
                for name,values in scores.items():
                    path = np.full(len(valid),np.nan)
                    path[valid] = values[cursor:stop]
                    actions[name] = base.choose(path,p.schedule)
                old = base._predict(parent["realtime"],[p],"realtime")[0]
                actions.update(parent108=base.choose(old,p.schedule), immediate=0,
                               wait_10m=min(10,len(valid)-1), capacity_schedule=int(p.schedule[0]))
                entries[i]["starts"] = actions
                entries[i]["outcomes"] = {}
                for scenario in ("base","stress"):
                    starts = sorted(set(actions.values()))
                    values = p.outcomes(np.array(starts),stress=scenario=="stress")
                    by_start = {idx: (v.tolist() if np.isfinite(v).all() else None)
                                for idx,v in zip(starts,values)}
                    entries[i]["outcomes"][scenario] = {k:by_start[v] for k,v in actions.items()}
                cursor = stop
    return entries


def evaluate_quantiles(plans, evaluation_rows, fitted):
    result = []
    for side, columns in evaluation_rows.items():
        X, _, y, assets, owners, _ = columns
        if not len(y):
            continue
        models = fitted[side]["table"]
        for name in ("quantile_90","historical_quantile_90"):
            prediction = models[name].predict(X,assets)
            if not np.isfinite(prediction).all():
                raise ValueError("Invalid conditional quantile")
            error = y-prediction
            loss = np.maximum(.9*error,-.1*error)
            for owner in np.unique(owners):
                selection = owners==owner
                p = plans[owner]
                result.append(dict(side=side, capacity=p.capacity_group, model=name,
                                   minutes=int(selection.sum()),pinball=float(loss[selection].mean()),
                                   coverage=float((error[selection]<=0).mean())))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","preflight"))
    args=parser.parse_args()
    layout=pipeline.LAYOUT
    gate=t4_data.preflight(layout.data,pipeline.CUTOFF,historical_replay=True)
    if (not gate["ready"] or gate["kind"]!="real" or
        not gate["first_decision"]<=FIRST<SCORE_FROM<=LAST<=gate["last_decision"]<gate["cutoff"]):
        raise ValueError("Candidate window is outside the approved historical delivery")
    parent_dir=layout.path("training","development","t4","intraday",PARENT)
    parent_report=layout.path("analysis","development","t4","intraday",PARENT,"report.json")
    r1=parent_folds(parent_dir,"r1")
    r2=parent_folds(parent_dir,"r2")
    score_folds=[d for d in r2 if d>=SCORE_FROM]
    if score_folds[0]!=SCORE_FROM or not parent_report.is_file():
        raise ValueError("Source parent unavailable")
    refs=storage.read(parent_report)
    if (refs["identity"]!=PARENT or refs["protocol"]["delivery"]!=gate["delivery_id"]
            or refs["protocol"]["execution"]!=gate["execution"] or refs["protocol"]["quantities"]!=list(SIZES)
            or refs["protocol"]["first_minute"]!=60 or refs["protocol"]["independent_test"]):
        raise ValueError("Frozen order/teacher contract changed")
    for name,digest in refs["protocol"]["implementation"].items():
        if pipeline._implementation(name)[name]!=digest:
            raise ValueError(f"Parent source drift: {name}")
    protocol=dict(target="T4",version="five-candidate-intraday-pilot-v1",
        parent=PARENT,parent_report_sha256=storage.file_hash(parent_report),delivery=gate["delivery_id"],
        scope="development; previously exposed; isolated minute-bar execution",independent_test=False,
        first_training_date=FIRST,score_dates=[SCORE_FROM,LAST],cutoff=gate["cutoff"],folds=score_folds,
        teacher="verified parent rolling R1 B; R2 continuous net advantage label",
        fit="previous 20 whole sessions; full admitted PIT roster; common evidence; separate sides",
        fit_step_minutes=STEP,evaluation="all trade-eligible plans, per minute, date equal",quantity=SIZES,
        blended_teacher="common archived R2 GBDT for STR and matched control blends",
        mask="X and 30 published causal minute states; missing features use frozen capacity fallback",
        quantile="q90 wait cost minus now cost; pinball and calibration per plan then day; marginal wait [-1,0) switches when q90>=10bp",
        candidates=tab.PARAMS, sequence=sequence.SEQUENCE_PARAMETERS,execution=gate["execution"],
        common_controls={"ridge":base.methods.PARAMS["ridge"],"gbdt":base.GBDT,"weight":.5},
        scoring=scoring.DESIGN, development_exposure="old T4 and 108; exploratory multiple comparisons",
        budget=dict(max_job_commit_bytes=5*1024**3,min_free_physical_bytes=512*1024**2),
        versions={p:version(p) for p in ("numpy","scikit-learn","scipy","pyarrow","joblib","torch")},
        implementation=pipeline._implementation(*SOURCES))
    if args.action=="preflight":
        notify("preflight",folds=score_folds,dates=[FIRST,LAST],training=str(parent_dir),methods=list(tab.PARAMS))
        return
    meter=JobMeter()
    with study.track(pipeline._study_scope("development"),"fit",{"protocol":protocol}) as trial:
        training=layout.path("training","development","t4","candidates",trial.key)
        results=layout.path("results","development","t4","candidates",trial.key)
        report_dir=layout.path("analysis","development","t4","candidates",trial.key)
        report_file=report_dir/"report.json"
        notify("registered",trial=trial.key,attempt=trial.attempt)
        history=deque(maxlen=base.TEACHER_DAYS)
        teachers=deque(maxlen=base.TEACHER_DAYS)
        sources=inputs.iter_days(layout.data,gate,FIRST,LAST,SIZES,first_minute=60,include_training_only=True)
        logs=[]
        eval_dirs=[]
        new_folds=0
        scored_plans=0
        current_parent=None
        with threadpool_limits(limits=2):
            for day,plans in sources:
                base._resource_guard(protocol["budget"],meter)
                if day in r1:
                    r1_model,_=read_parent(r1[day])
                    teacher_day=day
                if day in score_folds:
                    current_parent,meta=read_parent(r2[day])
                    if meta["train_sessions"] != [v[0] for v in history]:
                        raise ValueError("Fold not aligned with frozen parent")
                    start=time.perf_counter()
                    fitted,receipt,created=fit_fold(safe_child(training,"fold-"+day),history,day,teachers,meter)
                    new_folds+=int(created)
                    base._resource_guard(protocol["budget"],meter)
                    logs.append(dict(day=day,rows=receipt["fit_rows"]))
                    notify("fold",day=day,rows=receipt["fit_rows"],new=created,seconds=round(time.perf_counter()-start,2),
                           resources=meter.snapshot())
                if current_parent is not None:
                    folder=safe_child(results,day)
                    def publish_day(stage):
                        eligible=[p for p in plans if p.trade_eligible]
                        paths=evaluate_day(eligible,fitted,current_parent)
                        qrows=rows.fit_day(eligible,r1_model["realtime"],STEP,return_indices=True)
                        quantiles=evaluate_quantiles(eligible,qrows,fitted)
                        storage.write_lines(stage/"plans.jsonl",paths)
                        storage.write(stage/"quantile.json",quantiles)
                        storage.write(stage/"manifest.json",dict(rows=len(eligible),
                          sha256=storage.file_hash(stage/"plans.jsonl"),quantile_sha256=storage.file_hash(stage/"quantile.json")))
                    storage.publish(folder,publish_day)
                    state=metadata(folder,"plans.jsonl")
                    if state["quantile_sha256"]!=storage.file_hash(folder/"quantile.json"):
                        raise ValueError("Quantile scores checksum mismatch")
                    eval_dirs.append(folder)
                    scored_plans+=state["rows"]
                history.append((day,rows.fit_day(plans,r1_model["realtime"],STEP)))
                teachers.append(teacher_day)
        if not eval_dirs or len(logs)!=len(score_folds):
            raise ValueError("Incomplete pilot fold coverage")
        report=scoring.summarize(eval_dirs)
        report.update(identity=trial.key,parent=PARENT,protocol=protocol,folds=logs,plans=scored_plans,
                      evaluation_sessions=len(eval_dirs),status="development_candidate_pilot_complete",
                      results=str(results),training=str(training))
        storage.publish(report_dir,lambda stage:storage.write(stage/"report.json",report))
        if storage.digest(storage.read(report_file))!=storage.digest(report):
            raise ValueError("Published report inconsistent")
        trial.result=dict(trial=trial.key,attempt=trial.attempt,status=report["status"],report=str(report_file),
                          new_fold_fits=new_folds,evaluation_sessions=len(eval_dirs),plans=scored_plans,
                          training_bytes=storage.tree_bytes(training),results_bytes=storage.tree_bytes(results),
                          resources=meter.snapshot())
        notify("complete",**trial.result)


if __name__=="__main__":
    main()
