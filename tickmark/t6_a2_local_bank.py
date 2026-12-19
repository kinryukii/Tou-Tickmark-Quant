"""Content-addressed T6 local fit units. Keep pilot weights as dependencies."""
from collections import Counter
import gzip
import json
from time import perf_counter
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from . import storage, study, t6_a2_local_models as lm
from .resources import JobMeter
from .layout import safe_child
from .t6_a2_local_plan import (PROTOCOL, END, SCOPE, deps, code, require, check, seal, path)


def specification(context):
    pub=path("results","context",context)
    rec=check(pub,key=context,cutoff=END)
    src=storage.read(pub/"sources.json")
    require(storage.digest(src)==context and storage.digest(src["protocol"])==storage.digest(PROTOCOL),
            "Input protocol changed")
    return dict(protocol=PROTOCOL,context=context,content=rec["digest"],parent=src["run"],
                code={**deps("plan","models","solver","bank"),
                      **code("t6_a2_plan","t6_a2_fit","t6_a2_engine","t6_gap_fit","t6_gap_recalibrate")},
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,lgb=lm.fit.light().__version__),
                fit="one independent parameter bank per supported group, compound keys by local identity. "
                    "Use only the natively fitted options. No substitute for lack of support.")


def locations(key):
    return path("training","runs",key),path("results","oof",key)


def pilots(inputs):
    return {max((k for k in inputs.units if k.startswith(prefix+"_")),
                key=lambda k:(inputs.groups[k]["one"],k)) for prefix in ("stock","sector","leaf")}


def packed(obj):
    return gzip.compress(storage.encode(obj),compresslevel=2,mtime=0)


def unpack(p):
    with gzip.open(p,"rb") as stream:
        return json.load(stream)


def identity(run,u,kind):
    return dict(version=run,unit=u.key,kind=kind,
                rows=storage.digest(u.ids.tolist()),blocks=storage.digest(u.blocks))


def unit_fit(run,u,kind,pilot=False):
    train,_=locations(run)
    dest=safe_child(train,kind,u.key)
    spec=identity(run,u,kind)
    if kind=="pilot":
        blocks=[u.blocks[-2]]
    elif pilot:
        prior=check(safe_child(train,"pilot",u.key),id=storage.digest(identity(run,u,"pilot")))
        spec["pilot"]=prior["digest"]
        blocks=u.blocks[:-2]+[u.blocks[-1]]
    else:
        blocks=u.blocks
    key=storage.digest(spec)
    def build(tmp):
        entry=dict(protocol=dict(target="T6",version=PROTOCOL["version"]),independent=spec)
        with study.track(SCOPE,"fit",entry) as trial:
            start=perf_counter()
            params,counts=lm.train_unit(u,blocks)
            elapsed=perf_counter()-start
            binary=packed(params)
            (tmp/"weights.json.gz").write_bytes(binary)
            seal(tmp,dict(id=key,fit=spec,trial=trial.key,counts=counts,fit_seconds=elapsed,
                          bytes=len(binary),origins=len(blocks)))
            trial.result=dict(key=key,counts=counts,artifact=storage.read(tmp/"seal.json")["digest"])
    new=storage.publish(dest,build)
    record=check(dest,id=key)
    return record,new


def weights(run,u):
    train,_=locations(run)
    loc=safe_child(train,"units",u.key)
    record=check(loc)
    spec=identity(run,u,"units")
    params=unpack(loc/"weights.json.gz")
    if "pilot" in record["fields"]["fit"]:
        prior=safe_child(train,"pilot",u.key)
        pilot=check(prior,id=storage.digest(identity(run,u,"pilot")))
        spec["pilot"]=pilot["digest"]
        extra=unpack(prior/"weights.json.gz")
        require(not params.keys()&extra.keys(),"Recomputed pilot")
        params.update(extra)
    require(record["fields"]["id"]==storage.digest(spec) and
            {int(k):v["stop"] for k,v in params.items()}==dict(u.blocks),"Unit fit mismatch")
    return params,record


def local_outputs(run,u,record):
    train,result=locations(run)
    route=safe_child(train,"decision",u.key)
    predictions=safe_child(result,u.key)
    spec=dict(protocol_id=storage.digest(PROTOCOL),fit_identity=dict(run=run,group=u.key,digest=record["digest"]),
              purpose="Local calibration and parameter selection from prior mature OOF, no current-fold labels")
    key=storage.digest(spec)
    previous={}
    def decide(tmp):
        with study.track(SCOPE,"evaluation",spec) as ev:
            bank,_=weights(run,u)
            raw=lm.forecast_unit(u,bank)
            previous["raw"]=raw
            choice=lm.decisions(u,bank,raw)
            (tmp/"choices.json.gz").write_bytes(packed(choice))
            seal(tmp,dict(id=key,trial=ev.key,unit=u.key,weight=record["digest"]))
            ev.result=dict(unit=u.key,choice=storage.digest(choice))
    new_decision=storage.publish(route,decide)
    frozen=check(route,id=key,weight=record["digest"])
    delivery=dict(protocol_id=storage.digest(PROTOCOL),fit_identity=dict(spec["fit_identity"],
                  selection=frozen["digest"]),purpose="frozen local forecasts")
    ref=storage.digest(delivery)
    def deliver(tmp):
        with study.track(SCOPE,"evaluation",delivery) as ev:
            raw=previous.get("raw")
            if raw is None:
                raw=lm.forecast_unit(u,weights(run,u)[0])
            selection=unpack(route/"choices.json.gz")
            result=lm.apply_decisions(u,raw,selection)
            require(not any(np.isinf(z).any() for z in result.values()),"Invalid model output")
            np.savez_compressed(tmp/"local.npz",row=u.ids,**result)
            seal(tmp,dict(id=ref,decision=frozen["digest"],trial=ev.key,unit=u.key,
                          q_names=lm.Q,p_names=lm.P,rows=len(u.ids)))
            ev.result=dict(unit=u.key,rows=len(u.ids),delivery=ref)
    new_delivery=storage.publish(predictions,deliver)
    produced=check(predictions,id=ref,decision=frozen["digest"])
    return frozen["digest"],produced["digest"],new_decision,new_delivery


def run_one(inputs,run,unit,has_pilot):
    clock=perf_counter()
    u=lm.Unit(inputs,unit)
    rec,new=unit_fit(run,u,"units",has_pilot)
    decision,result,new_d,new_r=local_outputs(run,u,rec)
    return dict(name=unit,seconds=perf_counter()-clock,
                record=dict(weight=rec["digest"],choice=decision,prediction=result),
                counts=rec["fields"]["counts"] if new else {},
                added=dict(unit=int(new),decision=int(new_d),prediction=int(new_r)))


def profile(inputs,run,meter):
    train,_=locations(run)
    dest=safe_child(train,"measurement")
    def build(tmp):
        measurements={}
        for name in sorted(pilots(inputs)):
            u=lm.Unit(inputs,name)
            before=meter.snapshot()
            receipt,new=unit_fit(run,u,"pilot")
            rec=receipt["fields"]
            weights=unpack(safe_child(train,"pilot",name,"weights.json.gz"))
            block=next(iter(weights.values()))
            timing=Counter()
            for h in ("q","p"):
                timing.update(block[h].get("seconds",{}))
            after=meter.snapshot()
            log=dict(block=u.blocks[-2],rows=len(u.ids),train=block["q"]["support"],
                     fits=rec["counts"],seconds=rec["fit_seconds"],by_model=dict(timing),
                     bytes=rec["bytes"],before=before,after=after,receipt=receipt["digest"])
            measurements[name]=log
            print("pilot",name,"seconds",round(log["seconds"],3),"raw",log["train"]["rows"],
                  "model_counts",log["fits"],"peak MiB",after["process_peak_working_set_bytes"]//1048576,
                  "slowest",[(k,round(v,3)) for k,v in timing.most_common(3)],flush=True)
        storage.write(tmp/"profile.json",measurements)
        seal(tmp,dict(key=run,resources=meter.snapshot()))
    fresh=storage.publish(dest,build)
    r=check(dest,key=run)
    return r,fresh
