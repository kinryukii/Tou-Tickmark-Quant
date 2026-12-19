"""Run the registered T3 32-specification development comparison."""
from collections import Counter, defaultdict
from time import perf_counter
import argparse
import json
import sqlite3

import joblib
from threadpoolctl import threadpool_limits

from . import data, methods, pipeline, storage, study
from . import t3_direction, t3_expanded_input, t3_refit, t3_tech_refit
from . import t3_latest_challenges as archive
from . import t3_sector_five as previous
from .resources import JobMeter
from .t3_rank_study import _old_reference, _old_scores, _report

DESIGN = "t3-daily-32-specifications-v1"
THREAD = "01a23c71-1e7b-7a00-937c-ae294fb33f9f"
PLAN_TURN = "01a2422f-e359-7450-99a6-fb51304dd9a7"
PARENT = "10f8bc2cc49fd19f8bb70664d42a612a86669a32ce53a7ce648e5ad8594ba100"
REPAIR = "9fe59d436a5028f12dee0457121e184f83c97d207471c2b3a0e9bd0e017401fe"
ACTIVE = frozenset(("XLK", "XLI", "XLY", "XLV", "XLC", "XLF"))
GROUPS = {head: [f"{head}{i:02d}" for i in range(1, n+1)] for head,n in
          (("T",13),("D",4),("F",4),("I",3),("C",4),("H",2),("S",2))}
PARAMS = {"target":"T3","design":DESIGN,"plan_turn":PLAN_TURN,"plan_thread":THREAD,
          "models":GROUPS, "cutoff":"2026-01-01", "seed":271828, "workers":1,
          "folds":"76 frozen chronological outer folds; fit only labels strictly mature by each origin",
          "scope":"one new development comparison, frozen base model scores are inputs",
          "population":"original PIT ranks; all eligible data within each target block",
          "labels":{"relative":"stock five sessions minus contemporaneous sector ETF",
                    "own":"next open to fifth close; down/flat/up with ±0.001 inclusive flat",
                    "up":"max(own,0)","down":"max(-own,0)"},
          "scale":"per-task date-equal training unless method is frozen or separately registered",
          "complexity_selection":"single preregistered complexity per new specification; no outer-result tuning",
          "f04_regime":"sign of T2 XLK trailing 20 completed sessions from prior-bar state",
          "conclusions":"previously exposed exploratory development; matched gross research returns"}


def _parts():
    from . import t3_next_tech, t3_next_risk_fusion, t3_next_sector, t3_next_evaluation
    return t3_next_tech, t3_next_risk_fusion, t3_next_sector, t3_next_evaluation


def _status(layout, cutoff):
    if cutoff != data.HARD_STOP:
        raise ValueError("T3 next study is bound to the original development freeze")
    tech, risk, sector, evaluation = _parts()
    baseline = previous.status(layout, cutoff)
    old_report = layout.path("analysis","development","t3","sector-five",PARENT,"report.json")
    patch_report = layout.path("analysis","development","t3","mixed-probability-recovery",REPAIR,"report.json")
    old, patch = storage.read(old_report), storage.read(patch_report)
    old_hash, repair_hash = storage.file_hash(old_report), storage.file_hash(patch_report)
    if (old["status"],old["cutoff"],old["run"]) != ("complete",cutoff,PARENT) or (
        patch["status"],patch["cutoff"],patch["run"],patch["parent"],patch["parent_report_sha256"]) != (
            "complete",cutoff,REPAIR,PARENT,old_hash):
        raise ValueError("T3 frozen anchor and its probability repair are not the registered compatible version")
    r2 = next(r for r in old["rounds"] if r["round"] == 2)
    p2 = next(r for r in patch["rounds"] if r["round"] == 2)
    clocks = baseline["parent"]["direction"]["folds"]
    if (list(clocks)!=list(r2["folds"]) or set(clocks)!=set(p2["folds"])
            or any(clocks[k]["n_validation"]!=r2["folds"][k]["rows"] for k in clocks)):
        raise ValueError("Frozen anchor forecasts do not match the 76-fold cohort")
    if patch["original_replay_identity"] != old["projection_sha256"]:
        raise ValueError("Past probability repair explicitly used a different source projection")
    roots = {role: str(layout.path(role,"development","t3","next-32"))
             for role in ("training","results","analysis")}
    anchors = {k:{"raw":r2["folds"][k]["calibrated_sha256"],"repair":p2["folds"][k]["probability_sha256"],
                  "rows":r2["folds"][k]["rows"],"repair_rows":p2["folds"][k]["forecast_rows"]}
               for k in clocks}
    return {"baseline":baseline,"anchor":PARENT,"anchor_sha256":old_hash,"anchor_data":old["data_id"],
            "repair":REPAIR,"repair_sha256":repair_hash,"anchor_folds":anchors,
            "supplemental_sources":tech.sources(layout,cutoff),"roots":roots,
            "module_options":{m.__name__:getattr(m,"PARAMS",{}) for m in (tech,risk,sector,evaluation)}}


def _t2_regimes(layout, cutoff, clocks, baseline):
    binding = baseline["parent"]["tech_sources"]
    if "state_sha256" not in binding:
        return {}
    t2 = t3_tech_refit
    result = {}
    for item in t2._rows(layout,t2.T2_VARIANT,t2.OBSERVATION,"state.jsonl.gz",binding["state_sha256"],cutoff):
        day = item["session"]
        val = item["state"].get("XLK",{}).get("return_20")
        if day in clocks and val is not None and methods._utc(item["decision_at"]) <= methods._utc(clocks[day][2]):
            result[day] = ("positive" if val >= 0. else "negative", item["decision_at"])
    return result


def _attach_frozen(layout, admitted, windows):
    coverage = defaultdict(Counter)
    for fold, rows in windows.items():
        src = layout.path("results","development","t3","sector-five",PARENT,"round-2",fold,
                          "calibrated","forecasts.jsonl")
        patched = layout.path("results","development","t3","mixed-probability-recovery",REPAIR,"round-2",fold,
                              "calibrated","probabilities.jsonl")
        specs = admitted["anchor_folds"][fold]
        if storage.file_hash(src)!=specs["raw"] or storage.file_hash(patched)!=specs["repair"]:
            raise ValueError("Frozen T3 score input failed checksum")
        replacement = storage.read_lines(patched)
        overlay = {row["sample_id"]:row["probability_overrides"] for row in replacement}
        if len(replacement)!=specs["repair_rows"] or len(overlay)!=len(replacement):
            raise ValueError("Frozen probability repair row identity mismatch")
        past_rows = storage.read_lines(src)
        if len(past_rows)!=specs["rows"]:
            raise ValueError("Frozen base score row count mismatch")
        for row,item in zip(rows,past_rows,strict=True):
            sample = row["sample_id"]
            if sample!=item["sample_id"]:
                raise ValueError("Current decision cohort does not reproduce the frozen T3 score identity")
            scores = item["methods"]
            row_type = row["industry"] or "unclassified"
            per = coverage[row_type]
            per["candidate_rows"] += 1
            per["mature_own_label_rows"] += int(row["own_return"] is not None)
            per["mature_relative_label_rows"] += int(row["y"] is not None)
            for key in ("historical","strength10","strength20","frozen_en","date_en"):
                if key in scores:
                    per[key+"_available_rows"] += 1
            if row_type == "XLK":
                for key,v in overlay.pop(sample).items():
                    target = scores.setdefault(key,{})
                    if v is not None:
                        target["probability"] = v
                    else:
                        target.pop("probability",None)
            if row["industry"] in ACTIVE:
                row["frozen"] = scores
        if overlay:
            raise ValueError("Probability repair has stock-days outside the frozen technology pool")
    return {k:dict(v) for k,v in coverage.items()}


def _prepare(layout, admission, cutoff, tech):
    baseline = admission["baseline"]
    loaded, delivery = t3_expanded_input.load(layout.data,cutoff,
        expected_inventory=baseline["parent"]["direction"]["daily_inventory"],include_unclassified=True)
    if delivery["delivery_id"] != admission["anchor_data"]:
        raise ValueError("Latest research plan keeps the frozen daily base delivery")
    shared = t3_tech_refit.project(loaded,layout,cutoff)
    context = tech.project(loaded,layout,cutoff,admitted=admission["supplemental_sources"])
    regimes = _t2_regimes(layout,cutoff,loaded[2],baseline)
    anchors = _old_scores(*_old_reference(layout,cutoff))
    def enrich(raw,_):
        row = tech.enrich(raw,context)
        if raw["benchmark"]=="XLK":
            row.update(t3_tech_refit.features(raw,shared))
            observed = regimes.get(raw["decision_at"][:10])
            if observed is not None and methods._utc(observed[1])<=methods._utc(raw["decision_at"]):
                row["t2_regime"],row["t2_regime_available_at"] = observed
        if raw["benchmark"]=="XLV":
            g = archive._gam_features(raw,loaded[-1])
            row.update({"gam_features":g,"gam_features_available_at":raw["decision_at"] if g is not None else None})
        return row
    rows,calendar,projection,coverage,missing = t3_direction._project(loaded,anchors,enrich=enrich)
    notes = {"technology":context.audit,"shared_tech_context":shared.audit,
             "t2_regime_dates":dict(Counter(r[0] for r in regimes.values()))}
    del loaded,shared,context,anchors
    t3_refit._bounds(rows,cutoff)
    for row in rows:
        if row.get("t2_regime_available_at") is not None and methods._utc(
                row["t2_regime_available_at"])>methods._utc(row["decision_at"]):
            raise ValueError("Fusion state became available after the stock decision")
    root = layout.path("training","development","t3","direction",archive.PARENT)
    windows = archive._windows(baseline["parent"]["direction"]["folds"],rows,root,cutoff)
    t3_refit._join_challenges(layout,baseline["parent"],windows)
    previous._bind_previous(layout,baseline,windows)
    frozen_coverage = _attach_frozen(layout,admission,windows)
    sectors = defaultdict(list)
    for r in rows:
        if r["industry"] not in ACTIVE:
            continue
        r["_own_maturity"] = methods._utc(r["own_label_available_at"]) if r["own_return"] is not None else None
        r["_relative_maturity"] = methods._utc(r["label_available_at"]) if r["y"] is not None else None
        if r["industry"]=="XLK":
            r["_tech"] = previous._tech(r)
        sectors[r["industry"]].append(r)
    active = {k:[r for r in batch if r["industry"] in ACTIVE] for k,batch in windows.items()}
    notes["frozen_coverage"] = frozen_coverage
    return sectors,active,calendar,projection,delivery["delivery_id"],coverage,missing,notes


def _build(sectors, prior, validation, start, minimum, cutoff, modules):
    tech,risk,sector,_ = modules
    scores = {row["sample_id"]:{} for row in validation}
    bundles, audit = {}, {}
    for key,module,args in (
        ("tech",tech,(sectors,validation,start,minimum,cutoff)),
        ("risk_fusion",risk,(sectors,prior,validation,start,minimum,cutoff)),
        ("sector",sector,(sectors,prior,validation,start,minimum,cutoff)),
    ):
        model, evidence, out = module.fit_predict(*args)
        bundles[key],audit[key] = model,evidence
        for sample, point in out.items():
            if scores[sample].keys() & point.keys():
                raise ValueError("T3 specification outputs have overlapping ownership")
            scores[sample].update(point)
    return bundles,audit,scores


def _attach_scores(scores, rows, payload):
    for row,item in zip(rows,payload,strict=True):
        key = row["sample_id"]
        if key!=item["sample_id"]:
            raise ValueError("T3 next OOF row identity mismatch")
        if item["methods"]:
            scores[key] = item["methods"]


def _walk(layout, admission, identity, sectors, windows, cutoff, minimum, meter, modules, reuse=None):
    train = layout.path("training","development","t3","next-32",identity)
    results = layout.path("results","development","t3","next-32",identity)
    clocks = admission["baseline"]["parent"]["direction"]["folds"]
    prior, scores = defaultdict(list), {}
    reused_folds = {}
    def remember(rows):
        for r in rows:
            prior[r["industry"]].append(r)
    def unit(name, rows, start):
        if reuse is not None:
            old_train = layout.path("training","development","t3","next-32",reuse,name)
            old_result = layout.path("results","development","t3","next-32",reuse,name)
            if (old_train/"receipt.json").is_file() and (old_result/"raw.jsonl").is_file():
                def forbidden():
                    raise ValueError("An earlier published unit must verify without additional fitting")
                prior_unit = previous._raw_unit(old_train,old_result,rows,start,forbidden)
                reused_folds[name]={"training":str(old_train),"results":str(old_result)}
                return prior_unit
        return previous._raw_unit(train/name,results/name,rows,start,
            lambda:_build(sectors,prior,rows,start,minimum,cutoff,modules))
    last=next((f for f in reversed(windows) if any(
        r["industry"]=="XLK" and r.get("_tech") is not None for r in windows[f])),None)
    if last is None:
        raise ValueError("No representative development fold has any eligible technology features")
    for fold,rows in windows.items():
        if fold==last:
            break
        remember(rows)
    tick=perf_counter()
    fresh, representative, payload = unit(last,windows[last],clocks[last]["start"])
    reality=Counter(k for i in payload for k in i["methods"])
    if not {"T01","D01"}.issubset(reality):
        raise ValueError("The representative T3 fold could not produce the registered core model outputs")
    probe={"fold":last,"elapsed_s":round(perf_counter()-tick,3),"resources":meter.snapshot(),
           "bytes":(train/last/"models.joblib").stat().st_size+(results/last/"raw.jsonl").stat().st_size,
           "model_score_rows":dict(reality)}
    archive._progress("representative_fold_complete",**probe)
    prior.clear()
    new=int(fresh)
    receipts={}
    for count,(fold,rows) in enumerate(windows.items(),1):
        if fold==last:
            receipt=representative
        else:
            fresh,receipt,payload0=unit(fold,rows,clocks[fold]["start"])
            new+=int(fresh)
            _attach_scores(scores,rows,payload0)
        if fold==last:
            _attach_scores(scores,rows,payload)
        remember(rows)
        receipts[fold]=receipt
        if count%15==0:
            archive._progress("walk_forward_checkpoint",folds=count,total=len(windows))
    end=methods._utc(cutoff,cutoff=True).isoformat()
    fresh,final,_=unit("final",(),end)
    new+=int(fresh)
    reloaded=joblib.load(train/"final"/"models.joblib")
    if set(reloaded)!={"tech","risk_fusion","sector"}:
        raise ValueError("T3 next terminal weights did not reload")
    return scores,{"folds":receipts,"terminal":final,"reused_folds":reused_folds,
                   "roots":{"training":str(train),"results":str(results)}},new,probe


def _previous_attempt(layout, key, current):
    if key is None:
        return None
    db=layout.path("training","development","research_trials.sqlite3")
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        row=conn.execute("SELECT spec FROM designs WHERE id=? AND stage='fit'",(key,)).fetchone()
    if row is None:
        raise ValueError("The requested prior T3 attempt identity does not exist")
    earlier=json.loads(row[0])
    expected={"input":current["input"],"protocol":{**current["protocol"],
              "runner_sha256":earlier.get("protocol",{}).get("runner_sha256")}}
    if storage.digest(earlier)!=storage.digest(expected):
        raise ValueError("Only runner orchestration changes can reuse the earlier published T3 units")
    return key


def run(layout, config, meter, resume_study=None):
    cutoff,minimum=config["development_end_exclusive"],config["first_train_dates"]
    modules=_parts()
    from . import t3_action_refit, t3_joint_models, t3_mixed_probability_repair, t3_sector_heads
    from . import t3_vote_change, t3_residual_momentum, t3_rank_evaluation
    from . import t3_sector_five_evaluation, t3_sector_own_evaluation
    admission=_status(layout,cutoff)
    spec={"input":admission,"protocol":{**PARAMS,"minimum":minimum,
           "source_hashes":{m.__name__:storage.file_hash(m.__file__) for m in (
               *modules,previous,t3_tech_refit,t3_direction,t3_expanded_input,t3_refit,methods,
               t3_action_refit,t3_joint_models,t3_mixed_probability_repair,t3_sector_heads,
               t3_vote_change,t3_residual_momentum,t3_rank_evaluation,
               t3_sector_five_evaluation,t3_sector_own_evaluation)},
           "runner_sha256":storage.file_hash(__file__)}}
    seed_run=_previous_attempt(layout,resume_study,spec)
    if seed_run is not None:
        spec["protocol"]["orchestration_recovery"]={"prior_study":seed_run,
            "reason":"The latest candidate dates lacked technology feature-complete rows; use a feature-supported representative fold."}
    with study.track(layout.scope("training","development"),"fit",spec) as trial, threadpool_limits(1):
        archive._progress("registered_and_loading",study=trial.key[:16],specifications=sum(map(len,GROUPS.values())))
        sectors,windows,calendar,projection,data_id,coverage,missing,notes=_prepare(layout,admission,cutoff,modules[0])
        identity=storage.digest([trial.key,projection,data_id])
        archive._progress("development_panel_ready",run=identity,folds=len(windows),
            covered_rows=sum(v["training_roster_stock_days"] for v in coverage.values()),
            active_rows=sum(map(len,sectors.values())))
        cache=storage.digest([seed_run,projection,data_id]) if seed_run is not None else None
        scores,weights,new,probe=_walk(layout,admission,identity,sectors,windows,cutoff,minimum,meter,modules,cache)
        archive._progress("full_fit_complete",run=identity,folds=len(windows),new_units=new)
        del sectors
        rows=[r for batch in windows.values() for r in batch]
        summary,evidence=modules[-1].evaluate(rows,scores,sorted(calendar),cutoff,modules[1],modules[2])
        coverage_by_spec=summary["spec_coverage"]
        for code in (item for group in GROUPS.values() for item in group):
            coverage_by_spec.setdefault(code,{"row_records":0})
        results=layout.path("results","development","t3","next-32",identity)
        hashes={name:previous._write_verified(results/name,name+".jsonl",output)
                for name,output in evidence.items()}
        path=layout.path("analysis","development","t3","next-32",identity,"report.json")
        _report(path,{"status":"complete","run":identity,"design":DESIGN,"trial":trial.key,"cutoff":cutoff,
            "classification":"exploratory_development_exposed","decision_interval":[min(calendar),max(calendar)],
            "data_id":data_id,"projection_sha256":projection,"training":weights,"coverage":coverage,"missing":missing,
            "inputs":notes,"frozen_baseline":PARENT,"frozen_probability_repair":REPAIR,"specifications":GROUPS,
            "metrics":summary,"evidence_root":str(results),"evidence_sha256":hashes,
            "account":admission["baseline"]["parent"]["direction"]["account"]})
        trial.result={"run":identity,"report":str(path),"new_units":new,"probe":probe,"resources":meter.snapshot()}
    return trial.result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("status","train"))
    parser.add_argument("--resume-study")
    args=parser.parse_args()
    if args.command=="status":
        a=_status(pipeline.LAYOUT,pipeline.CUTOFF)
        out={"roots":a["roots"],"specifications":GROUPS,"folds":len(a["anchor_folds"])}
    else:
        out=run(pipeline.LAYOUT,pipeline.CONFIG,JobMeter(),args.resume_study)
    print(storage.encode(out).decode())


if __name__=="__main__":
    main()
