"""Recover only the T3 stock random-intercept probability solve on frozen folds."""
from collections import defaultdict
from pathlib import Path
import argparse

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import methods, pipeline, storage, study
from . import t3_sector_five as base
from . import t3_joint_models as joint
from . import t3_mixed_probability_repair as repair
from . import t3_sector_own_evaluation as own_evaluation
from .resources import JobMeter

DESIGN = "t3-sector-five-mixed-probability-solver-recovery-v1"


def _point(rows, model):
    usable = [r for r in rows if r["_tech"] is not None]
    if not usable or model is None:
        return {}
    x = np.asarray([r["_tech"] for r in usable])
    probabilities = repair.predict(model, x, np.asarray([r["asset"] for r in usable]))
    present = np.isfinite(probabilities).all(axis=1)
    if (probabilities[present] < 0).any() or not np.allclose(probabilities[present].sum(axis=1),1.):
        raise ValueError("Recovered mixed T3 probabilities violated simplex")
    return {r["sample_id"]: q.tolist() for r,q in zip(usable,probabilities,strict=True) if np.isfinite(q).all()}


def _train(tech, start, minimum, option):
    x,y,assets,days = base._training_arrays(tech, start)
    own, relative = np.isfinite(y[:,0]), np.isfinite(y[:,-1])
    if len(set(days[own])) < minimum:
        return None, {"status":"insufficient_mature_own_dates", "own_rows":int(own.sum())}
    ready = y.copy()
    if len(set(days[relative])) < minimum:
        ready[:,-1] = np.nan
    keep = np.isfinite(ready).any(axis=1)
    model = repair.fit(x[keep],ready[keep],assets[keep],days[keep],option)
    return model, model.audit


def _merge(earlier, uncorrected, forecast, probability, learned):
    result = {key: {**value} for key,value in uncorrected.items()}
    if probability is None:
        result.setdefault("mixed",{}).pop("probability",None)
    else:
        result.setdefault("mixed",{})["probability"] = probability
    for name in ("equal","learned"):
        result.setdefault(name,{}).pop("probability",None)
    vectors = [result.get(name,{}).get("probability") for name in base.FAMILIES]
    allow = all(p is not None for p in vectors) and all(
        result.get(k,{}).get("probability_state") != "historical_fallback" for k in base.RAW_CALIBRATION)
    if allow:
        a = np.asarray(vectors)
        result["equal"]["probability"] = a.mean(axis=0).tolist()
        result["learned"]["probability"] = a.mean(axis=0).tolist() if learned is None else (learned@a).tolist()
    if allow and forecast["_own_maturity"] is not None:
        target = base._event_target(forecast, "probability")
        earlier.fusion["probability"].append((forecast["_own_maturity"],forecast["decision_at"][:10],vectors,target))
    return result


def run(layout, config, meter, run_id):
    cutoff, minimum = config["development_end_exclusive"], config["first_train_dates"]
    parent = layout.path("analysis","development","t3","sector-five",run_id,"report.json")
    receipt = storage.read(parent)
    if (receipt["status"],receipt["cutoff"],receipt["run"],receipt["design"]) != ("complete",cutoff,run_id,base.DESIGN):
        raise ValueError("Mixed solve recovery needs the completed matching two-round parent")
    admission = base.status(layout,cutoff)
    spec = {"protocol":{"target":"T3","design":DESIGN,"only":"mixed own probability solver",
                        "original_objective":joint.PARAMS["mixed"],"solver":repair.PARAMS,
                        "source":{m.__name__:storage.file_hash(m.__file__) for m in (base,joint,repair,own_evaluation)},
                        "runner":storage.file_hash(__file__)},
            "original_report_sha256":storage.file_hash(parent),"parent":run_id,"training_data":receipt["data_id"],
            "admission":admission}
    with study.track(layout.scope("training","development"),"fit",spec) as trial, threadpool_limits(1):
        base.archive._progress("probability_repair_registered", study=trial.key[:16], parent=run_id)
        sectors,windows,calendar,projection,delivery,_,_,_ = base._prepare(layout,admission,cutoff)
        if (projection, delivery["delivery_id"]) != (receipt["projection_sha256"],receipt["data_id"]):
            raise ValueError("Recovery input is not the exact originally registered projection")
        tech = sectors["XLK"]
        subsets = {fold:[(i,r) for i,r in enumerate(rows) if r["industry"]=="XLK"]
                   for fold,rows in windows.items()}
        del sectors,windows
        key = storage.digest([trial.key,projection,run_id])
        base.archive._progress("probability_repair_panel_ready",run=key,training_stock_days=len(tech))
        train = layout.path("training","development","t3","mixed-probability-recovery",key)
        results = layout.path("results","development","t3","mixed-probability-recovery",key)
        state, completed = {}, []
        windows_clock = admission["parent"]["direction"]["folds"]
        for rd in receipt["rounds"]:
            number = rd["round"]
            round_name = f"round-{number}"
            option = joint.OPTIONS["mixed"][number-1]
            history, all_points, statuses = base._Past(), {}, defaultdict(int)
            folds = {}
            for i,(fold,subset) in enumerate(subsets.items(),1):
                start_iso = windows_clock[fold]["start"]
                start = methods._utc(start_iso)
                rows = [r for _,r in subset]
                forecast_path = Path(rd["result_root"])/fold/"calibrated"/"forecasts.jsonl"
                if storage.file_hash(forecast_path) != rd["folds"][fold]["calibrated_sha256"]:
                    raise ValueError("Frozen parent calibrated forecasts changed")
                parent_forecasts = storage.read_lines(forecast_path)
                available = {}
                for at,r in subset:
                    item = parent_forecasts[at]
                    if item["sample_id"] != r["sample_id"]:
                        raise ValueError("Recovered prediction has a different stock/day identity")
                    available[r["sample_id"]] = item["methods"]
                def build():
                    model,audit = _train(tech,start,minimum,option)
                    points = _point(rows,model)
                    return model,audit,{r["sample_id"]:{"probability":points.get(r["sample_id"])} for r in rows}
                _, ref, raw = base._raw_unit(train/round_name/fold,results/round_name/fold/"raw",rows,start_iso,build)
                status = ref["audit"]["status"]
                statuses[status]+=1
                weights = history.weights(start).get("probability")
                calibrated = []
                for row,point in zip(rows,raw,strict=True):
                    sample = row["sample_id"]
                    if sample != point["sample_id"]:
                        raise ValueError("Recovered probability point is outside its fold cohort")
                    probability = point["methods"]["probability"]
                    merged = _merge(history,available[sample],row,probability,weights)
                    all_points[sample] = merged
                    replacements = {k: merged[k].get("probability") for k in ("mixed","equal","learned")}
                    calibrated.append({"sample_id":sample, "probability_overrides":replacements,
                                       "fallback":None if probability is not None else status})
                sha = base._write_verified(results/round_name/fold/"calibrated","probabilities.jsonl",calibrated)
                folds[fold] = {"audit":ref["audit"],"probability_sha256":sha,"forecast_rows":len(rows),
                               "genuine_probability_rows":sum(p["probability_overrides"]["mixed"] is not None
                                                              for p in calibrated)}
                if i==1 or i%20==0:
                    base.archive._progress("probability_repair_checkpoint",round=number,folds=i,total=len(subsets))
            end = methods._utc(cutoff,cutoff=True)
            def terminal():
                model,audit = _train(tech,end,minimum,option)
                return model,audit,{}
            _, final, _ = base._raw_unit(train/round_name/"final",results/round_name/"final"/"raw",(),end.isoformat(),terminal)
            final_model = joblib.load(train/round_name/"final"/"models.joblib")
            if (final_model is None or final_model.audit != final["audit"]
                    or final["audit"]["status"] not in ("random","fixed_only_zero_estimated_stock_variance")):
                raise ValueError("Recovered terminal classifier failed reload")
            final_weights = history.weights(end).get("probability")
            state[number] = all_points
            completed.append({"round":number,"folds":folds,"optimization_statuses":dict(statuses),"terminal":final,
                              "terminal_probability_fusion_weights":None if final_weights is None
                              else dict(zip(base.FAMILIES,map(float,final_weights),strict=True))})
        rows = [r for subset in subsets.values() for _,r in subset]
        report,evidence = own_evaluation.evaluate_own(rows,state,sorted(calendar),cutoff)
        evidence_hash = {k:base._write_verified(results/k,f"{k}.jsonl",v) for k,v in evidence.items()}
        destination = layout.path("analysis","development","t3","mixed-probability-recovery",key,"report.json")
        base._report(destination,{"status":"complete","run":key,"parent":run_id,"cutoff":cutoff,
             "parent_report_sha256":spec["original_report_sha256"],"original_replay_identity":projection,
             "recovered_output":"XLK mixed/equal/learned probability only","training_root":str(train),
             "result_root":str(results),"rounds":completed,"own_evidence":report,"evidence_sha256":evidence_hash})
        trial.result = {"run":key,"report":str(destination),"resources":meter.snapshot()}
    return trial.result


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("parent")
    a=cmd.parse_args()
    print(storage.encode(run(pipeline.LAYOUT,pipeline.CONFIG,JobMeter(),a.parent)).decode())


if __name__=="__main__":
    main()
