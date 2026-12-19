"""Run the registered daily T6 proxy from a pinned development panel.

python -B -m tickmark.t6_a2_train pilot PANEL
python -B -m tickmark.t6_a2_train run PANEL
"""
import argparse
from collections import Counter
import gzip
import json
import shutil
from time import perf_counter
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from . import storage, study, t6_a2_engine as eng, t6_a2_fit as fit
from .resources import JobMeter
from .t6_a2_plan import (RECIPES, SCOPE, LAYOUT, PROTOCOL, END, FEATURES,
                         code, keyed, require, seal, check, folder)
from .layout import safe_child


def specification(key):
    panel=keyed("results","panel",key)
    meta=check(panel,key=key,cutoff=END)
    sources=meta["fields"]["code"]
    require(code(*sources)==sources,"Projection code changed. Rebuild panel first.")
    return dict(protocol=PROTOCOL,panel=key,panel_digest=meta["digest"],methods=fit.METHODS,
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,lightgbm=fit.light().__version__),
                code=code("t6_a2_fit","t6_a2_engine","t6_a2_train","t6_gap_fit",
                          "t6_gap_recalibrate","t6_gap","t6_overnight_proxy_fit","t2_tech_learners"))


def load_weights(path):
    with gzip.open(path/"weights.json.gz","rb") as stream:
        return json.load(stream)


def counts(model):
    tally=Counter()
    for h in model["heads"].values():
        tally["quantile_l2"]+=3*int("q" in h)
        tally["quantile_trees"]+=len(h.get("trees_q",[]))
        tally["logistic"]+=int("lr" in h)
        tally["elastic"]+=int("en" in h)
        tally["binary_trees"]+=int("gbm" in h)
    tally["severity"]+=2*int(bool(model.get("severity")))
    tally["survival"]+=int("model" in model.get("recovery",{}))
    tally["intercept"]+=int(model.get("calibration",{}).get("status")=="fit")
    return dict(tally)


def combine(rows):
    result={}
    for name in rows[0]:
        n=sum(x[name]["days"] for x in rows)
        avg=sum((x[name]["loss"] or 0.)*x[name]["days"] for x in rows)/n if n else None
        result[name]=dict(loss=avg,days=n,rows=sum(x[name]["rows"] for x in rows))
    return result


class Experiment:
    def __init__(self, spec, meter):
        self.spec=spec
        self.meter=meter
        self.key=storage.digest(spec)
        self.out=keyed("training","runs",self.key)
        self.results=keyed("results","oof",self.key)
        self.panel=p=eng.Panel(spec["panel"])
        require(p.seal==spec["panel_digest"], "Panel seal changed")
        self.inner,self.outer,self.full=eng.splits(p.days)
        self.edge=self.outer[0]["start"]
        self.new=Counter()
        self.records={}
        self.saved={}

    def step(self,tag,fold,choices,hist,*,inner=False,prior=None,final=False):
        t0=perf_counter()
        tr=safe_child(self.out,tag)
        rs=safe_child(self.results,tag)
        p=self.panel
        idx=p.at(fold)
        stage="inner" if inner else ("all_mature" if final else "outer")
        cal_deps=storage.digest([x[4] for x in hist])
        identity=dict(run=self.key,tag=tag,fold=fold,stage=stage,choices=choices,
                      oof_history=cal_deps,reference=prior)
        identity_key=storage.digest(identity)
        weights_spec=dict(protocol=PROTOCOL,unit=identity,panel=p.key)
        def train(tmp):
            with study.track(SCOPE,"fit",weights_spec) as trial:
                if not len(idx) and not final:
                    summary=dict(skip="no_input_on_these_sessions",fit_counts={},support={})
                else:
                    model=eng.train(p,fold,choices,[x[:4] for x in hist],inner=inner,prior=prior)
                    payload=storage.encode(model)
                    (tmp/"weights.json.gz").write_bytes(gzip.compress(payload,compresslevel=2,mtime=0))
                    summary=dict(fit_counts=counts(model),support=model["support"],
                                 calibration=model.get("calibration"),recovery={
                                     k:v for k,v in model.get("recovery",{}).items() if k!="model"},
                                 weights_digest=storage.digest(model))
                fields=dict(id=identity_key,study=trial.key,identity=identity,**summary,
                            elapsed=perf_counter()-t0,resources=self.meter.snapshot())
                seal(tmp,fields)
                trial.result=dict(identity=identity_key,weights=summary.get("weights_digest"),
                                  fits=summary["fit_counts"])
        created=storage.publish(tr,train)
        seal_t=check(tr,id=identity_key)
        info=seal_t["fields"]
        if created:
            self.new.update(info["fit_counts"])
            self.new["weights_artifacts"]+=1
        refs=dict(identity=identity_key,training=seal_t["digest"],tag=tag,rows=len(idx))
        self.saved[tag]=refs
        if final or not len(idx):
            return None
        def forecast(tmp):
            ev_spec=dict(protocol_id=storage.digest(PROTOCOL),fit_identity=refs,action="oof",
                         weights=info["weights_digest"],primary=PROTOCOL["metrics"])
            with study.track(SCOPE,"evaluation",ev_spec) as ev:
                model=load_weights(tr)
                require(storage.digest(model)==info["weights_digest"],"Weight round-trip")
                other=None
                if prior is not None:
                    src=safe_child(self.out,prior["ref"])
                    require(check(src)["digest"]==prior["digest"],"Inner dependency changed")
                    other=load_weights(src)
                pred=eng.predict(p,idx,model,other)
                if not inner:
                    eng.delivered(pred)
                require(np.isfinite(pred["q_E"]).all() and np.isfinite(pred["calibrated"]).all(),
                        "Missing primary probability or anchor")
                np.savez_compressed(tmp/"predictions.npz",**pred)
                metrics=eng.inner_metrics(p,pred,self.edge) if inner else None
                seal(tmp,dict(id=identity_key,training=seal_t["digest"],study=ev.key,metrics=metrics,
                              decision_rows=len(idx),forecast_seconds=perf_counter()-t0-info["elapsed"]
                              if created else perf_counter()-t0))
                ev.result=dict(predictions=len(idx),metrics=metrics)
        produced=storage.publish(rs,forecast)
        self.new["predictions"]+=int(produced)
        seal_r=check(rs,id=identity_key,training=seal_t["digest"])
        with np.load(rs/"predictions.npz",allow_pickle=False) as data:
            require(np.array_equal(idx,data["row"]), "Changed prediction trajectory")
            hist.append((*p.history(idx,{"logit_P":data["logit_P"]}),seal_r["digest"]))
        refs["predictions"]=seal_r["digest"]
        return seal_r["fields"]["metrics"]

    def tune(self,pilot):
        histories={}
        trace=[]
        for recipe in RECIPES[:1] if pilot else RECIPES:
            t0=perf_counter()
            rd=recipe["round"]
            history=histories[rd]=[]
            choices=eng.choices_for(recipe)
            metrics=[]
            for f,fold in enumerate(self.inner):
                tag="inner-%02d-%02d"%(rd,f)
                prior=None
                for prev in RECIPES[:rd-1]:
                    if prev["penalty"]==recipe["penalty"]:
                        src="inner-%02d-%02d"%(prev["round"],f)
                        prior=dict(ref=src,penalty=prev["penalty"],digest=self.saved[src]["training"])
                        break
                val=self.step(tag,fold,choices,history,inner=True,prior=prior)
                if val is not None:
                    metrics.append(val)
            record=dict(recipe=recipe,metrics=combine(metrics))
            trace.append(record)
            print("tune",rd,"seconds",round(perf_counter()-t0,2),
                  {k:round(v["loss"],8) if v["loss"] is not None else None
                   for k,v in record["metrics"].items()},flush=True)
        if pilot:
            return None,None
        selections={}
        for k in eng.SCORES:
            supported=[r for r in trace if r["metrics"][k]["loss"] is not None]
            require(len({(r["metrics"][k]["days"],r["metrics"][k]["rows"]) for r in supported})<=1,
                    "Unequal tuning support "+k)
            selections[k]=(min(supported,key=lambda r:r["metrics"][k]["loss"])["recipe"]
                           if supported else RECIPES[0])
        def better(names):
            return min(names,key=lambda k:trace[0]["metrics"][k]["loss"])
        choices=dict(run=self.key,rounds=trace,chosen=selections,
                     probability_reference=better(["average","stock"]),price_reference="E",
                     inner_dependencies=storage.digest(self.saved))
        ew=trace[selections["ewma"]["round"]-1]["metrics"]["ewma"]["loss"]
        if ew<trace[0]["metrics"]["E"]["loss"]:
            choices["price_reference"]="EWMA"
        freeze=safe_child(self.out,"frozen")
        def publish(tmp):
            storage.write(tmp/"choices.json",choices)
            seal(tmp,dict(run=self.key,selection=storage.digest(choices)))
        self.new["freeze"]+=int(storage.publish(freeze,publish))
        check(freeze,run=self.key,selection=storage.digest(choices))
        require(storage.read(freeze/"choices.json")==choices,"Frozen choices changed")
        print("frozen",{k:v["round"] for k,v in selections.items()},flush=True)
        return selections,histories[selections["logistic"]["round"]]

    def execute(self,pilot):
        def register(tmp):
            storage.write(tmp/"spec.json",self.spec)
            seal(tmp,dict(key=self.key))
        storage.publish(safe_child(self.out,"design"),register)
        check(self.out/"design",key=self.key)
        require(storage.digest(storage.read(self.out/"design/spec.json"))==self.key,"Bad protocol")
        print("run",self.key,"panel",self.panel.key,flush=True)
        pilot_path=safe_child(self.out,"pilot")
        if not pilot:
            rec=check(pilot_path,key=self.key)["fields"]
            mem=self.meter.snapshot()["system_available_physical_bytes"]
            require(mem>max(1200_000_000,rec["resources"]["process_peak_working_set_bytes"]*2),
                    "Available RAM too low to expand")
            require(shutil.disk_usage(LAYOUT.training).free>3_000_000_000,"Insufficient disk")
        selected,hist=self.tune(pilot)
        if pilot:
            def measured(tmp):
                seal(tmp,dict(key=self.key,dependencies=storage.digest(self.saved),resources=self.meter.snapshot(),
                              training_bytes=storage.tree_bytes(self.out),prediction_bytes=storage.tree_bytes(self.results)))
            storage.publish(pilot_path,measured)
            measured=check(pilot_path,key=self.key,dependencies=storage.digest(self.saved))
            print("pilot",measured["fields"],flush=True)
            return
        for f,fold in enumerate(self.outer):
            t0=perf_counter()
            tag="outer-%03d"%f
            self.step(tag,fold,selected,hist)
            n=self.saved[tag]["rows"]
            if n or f%10==0:
                print(tag,fold["decision"],"rows",n,"seconds",round(perf_counter()-t0,2),flush=True)
        self.step("final",self.full,selected,hist,final=True)
        manifest=dict(run=self.key,panel=self.panel.key,units=self.saved,
                      freeze=check(self.out/"frozen")["digest"],
                      forecast_units="decimal returns relative to proxy close. S,U,H are offsets. No live prices.",
                      coverage=self.panel.index["coverage"],exposed_2025=True,formal=False)
        def finish(tmp):
            storage.write(tmp/"manifest.json",manifest)
            seal(tmp,dict(run=self.key,manifest=storage.digest(manifest),resources=self.meter.snapshot()))
        storage.publish(safe_child(self.out,"complete"),finish)
        check(self.out/"complete",run=self.key,manifest=storage.digest(manifest))
        print("complete",len(self.outer),"outer folds",sum(v["rows"] for k,v in self.saved.items()
              if k.startswith("outer-")),"predictions",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["pilot","run"])
    cli.add_argument("panel")
    args=cli.parse_args()
    meter=JobMeter()
    with threadpool_limits(limits=1):
        spec=specification(args.panel)
        run=storage.digest(spec)
        with study.track(SCOPE,"fit",dict(spec,action=args.stage)) as trial:
            exp=Experiment(spec,meter)
            exp.execute(args.stage=="pilot")
            outcome=dict(run=run,attempt=trial.attempt,new=dict(exp.new),resources=meter.snapshot(),
                         training_bytes=storage.tree_bytes(exp.out),results_bytes=storage.tree_bytes(exp.results))
            trial.result=outcome
            print("receipt",outcome,flush=True)


if __name__=="__main__":
    main()
