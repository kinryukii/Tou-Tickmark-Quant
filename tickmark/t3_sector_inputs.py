"""One as-of feature panel shared by all industry experiments, no feature fitting."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (data, labels, storage, t3_challenger, t3_direction_features as paths,
               t3_expanded_input as extension, t3_history as history, t3_sector_plan as plan)
from .layout import safe_child

FIELDS = ("sample_id", "asset", "benchmark", "decision_at", "available_at", "end_at",
          "label_available_at", "own_label_available_at", "missing_reason", "label_missing_reason")
SCHEMA = pa.schema([(k, pa.string()) for k in FIELDS] +
                   [("rank", pa.int32()), ("trade_eligible", pa.bool_())] +
                   [(k, pa.float64()) for k in ("y", "own_return", "rs20", "fixed")] +
                   [(k, pa.list_(pa.float64())) for k in ("enhanced", "extra", "adapted")] +
                   [("feature_at", pa.string()), ("adapted_reason", pa.string())])


def identity(layout, reference):
    if len(reference) != 64 or set(reference) - set("0123456789abcdef"):
        raise ValueError("Supply the SHA256 of a development A/B design")
    suffix = ("development", "t3", "unsmoothed-ab-retrain", reference)
    prior = storage.read(layout.path("analysis", *suffix, "report.json"))
    fixed = layout.path("results", *suffix, "evaluation", "oof.jsonl")
    cutoff = data.HARD_STOP
    inventory = extension.inventory(layout.data, cutoff)
    if (prior["design"] != reference or prior["protocol"]["target"] != "T3"
            or prior["protocol"]["cutoff_exclusive"] != cutoff
            or prior["delivery"]["input_inventory"] != inventory
            or prior["final"]["settings"] != prior["protocol"]["fit"]["fixed_comparator"]
            or prior["final"]["feature_count"] != len(plan.BASE)):
        raise ValueError("Incompatible registered prior A/B forecast")
    plan.direction.status(layout, cutoff)
    return dict(target="T3", cutoff=cutoff, inventory=inventory, ab=str(fixed),
                ab_hash=prior["file_hashes"][str(fixed)], ab_design=reference,
                rank=[plan.direction.TRAIN_RANK, plan.direction.TRADE_RANK],
                roster=plan.ACTIVE, adapted=plan.ADAPTED, extra=plan.EXTRA, enhanced=plan.ENHANCED,
                implementation={m.__name__: storage.file_hash(m.__file__) for m in
                                (data, labels, history, extension, t3_challenger, paths)},
                projection=storage.file_hash(__file__))


def ab_predictions(spec):
    source = Path(spec["ab"])
    if storage.file_hash(source) != spec["ab_hash"]:
        raise ValueError("Prior A/B OOF changed")
    output = {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if (r["decision_at"][:10] >= spec["cutoff"] or r["fold_fit_at"] > r["decision_at"]
                    or r["unit"] != "return" or not np.isfinite(r["base_ab"])):
                raise ValueError("Invalid A/B date, origin or score")
            if r["peer"] in plan.ACTIVE:
                key = r["sample_id"]
                if key in output:
                    raise ValueError("Duplicate prior forecast")
                output[key] = r
    return output


def indicators(tri, volume, turnover):
    """Ratios only. chronological arrays end at the signal close."""
    x = np.asarray(tri, float)
    v = np.asarray(volume, float)
    dv = np.asarray(turnover, float)
    if not (len(x) == len(v) == len(dv) and len(x) >= 21 and np.isfinite([x, v, dv]).all()
            and np.all(x > 0) and np.all(v >= 0) and np.all(dv >= 0)):
        raise ValueError("Invalid daily indicator segment")
    gains = x[1:] / x[:-1] - 1
    out = {f"total_ret_{n}": x[-1] / x[-n-1] - 1 for n in (1,3,5,10,20,40,60,120) if len(x)>n}
    avg = {n: x[-n:].mean() for n in (10,20,50,120) if len(x)>=n}
    out.update({f"vs_ma{n}": x[-1]/val-1 for n,val in avg.items()})
    for a,b in ((10,20),(20,50),(50,120)):
        if b in avg:
            out[f"ma{a}_{b}"] = avg[a]/avg[b]-1
    for n in (5,10,20,60):
        if len(gains)>=n:
            out[f"vol{n}"] = gains[-n:].std()
    out["down20"] = np.sqrt(np.mean(np.minimum(gains[-20:],0)**2))
    out["up20"] = np.sqrt(np.mean(np.maximum(gains[-20:],0)**2))
    for n in (20,60):
        if len(x)>=n:
            window=x[-n:]
            out[f"high{n}"] = x[-1]/window.max()-1
            out[f"low{n}"] = x[-1]/window.min()-1
            out[f"drawdown{n}"] = (1-window/np.maximum.accumulate(window)).max()
    for a,b in ((5,20),(20,60)):
        if len(v)>=b and v[-b:].sum()>0:
            out[f"volume{a}_{b}"] = v[-a:].mean()/v[-b:].mean()
    for name,arr,n in (("volume_change20",v,20),("volume_change60",v,60),("turnover_change20",dv,20)):
        if len(arr)>=2*n and arr[-2*n:-n].sum()>0:
            out[name] = arr[-n:].mean()/arr[-2*n:-n].mean()-1
    return {key:float(val) for key,val in out.items() if np.isfinite(val)}


def window(panel, asset, day, clock, size):
    """Use only the panel's current contiguous segment; handle splits at their effective time."""
    now = paths._maybe_bar(panel, asset, day, clock)
    if not now:
        return {}, "missing_close"
    i = panel.index[day]
    start = max(panel.index[now["tri_segment_start"]], i-size+1)
    if i-start+1 < 21:
        return {}, "short_segment"
    closes, volumes, turnover = [], [], []
    scale = 1.
    for j in range(i,start-1,-1):
        row = paths._maybe_bar(panel,asset,panel.days[j],clock)
        if not row or row["tri_segment"] != now["tri_segment"]:
            break
        closes.append(row["tri_close"])
        volumes.append(row["volume"]*scale)
        turnover.append(row["volume"]*row["close"])
        if row["price_basis"] == "as_traded":
            scale *= panel.legacy.assets[asset][j,history.COLUMNS.index("split")]
    if len(closes)<21:
        return {}, "short_segment"
    computed=indicators(closes[::-1],volumes[::-1],turnover[::-1])
    if len(closes)<size:
        return computed, "short_segment"
    return computed, None if len(computed)==len(plan.ADAPTED) else "denominator"


def extend(row, panel):
    s=row["benchmark"]
    clock=row["decision_at"]
    day=clock[:10]
    x=row["enhanced_features"]
    if s == plan.SHORT:
        if row["strength20"] is None:
            return None,None,"no_RS20"
        ind,_=window(panel,row["asset"],day,clock,21)
        i=panel.index[day]
        a,b=(paths._maybe_bar(panel,sym,panel.days[i-5],clock) for sym in (row["asset"],s))
        u,v=(paths._maybe_bar(panel,sym,day,clock) for sym in (row["asset"],s))
        rel=paths._difference(paths._gain(a,u),paths._gain(b,v))
        if rel is None or "down20" not in ind:
            return None,None,"missing_short"
        return [row["strength20"],rel,ind["down20"],ind["high20"]],None,"short_only"
    if x is None:
        return None,None,"missing_base"
    if len(x)!=len(plan.ENHANCED) or not np.isfinite(x).all() or row["enhanced_features_available_at"]>clock:
        raise ValueError("Invalid enhanced support")
    ind,reason=window(panel,row["asset"],day,clock,121)
    combined={**dict(zip(plan.ENHANCED,x,strict=True)),**ind}
    extra_names=[k for k in plan.EXTRA[s] if k not in plan.ENHANCED]
    extra=[combined[k] for k in extra_names] if all(k in combined for k in extra_names) else None
    adapted=None if reason else [ind[k] for k in plan.ADAPTED]
    return extra,adapted,reason


def build(layout,spec,folder):
    loaded,receipt=extension.load(layout.data,spec["cutoff"],expected_inventory=spec["inventory"],
                                  include_unclassified=True)
    assemble(spec,folder,loaded,receipt)


def assemble(spec,folder,loaded,receipt):
    """Common feature/label path for admitted native and evidence-backed historical deliveries."""
    frozen = {} if spec.get("comparison_AB")=="same_fold_en8_tree8" else ab_predictions(spec)
    meta,limit,sessions,_,panel=loaded
    if limit!=data.HARD_STOP or max(sessions)>=limit:
        raise ValueError("Unexpected T3 development boundary")
    calendar={d:cl[2] for d,cl in sessions.items() if meta["first_decision"]<=d<=meta["last_decision"]}
    reasons=Counter()
    counts=defaultdict(Counter)
    masks=defaultdict(Counter)
    batch=[]
    dest=folder/"panel.parquet"
    with pq.ParquetWriter(dest,SCHEMA,compression="zstd") as writer:
        for raw in paths.iter_rows(loaded):
            if not 1<=raw["rank"]<=plan.direction.TRAIN_RANK:
                continue
            s=raw["benchmark"]
            c=counts[s or "unclassified"]
            c["candidate"]+=1
            c["trade"]+=int(raw["rank"]<=plan.direction.TRADE_RANK)
            if raw["missing_reason"]:
                reasons[raw["missing_reason"].split(":")[0]]+=1
            if s not in plan.ACTIVE:
                continue
            clock=raw["decision_at"]
            if not clock < raw["available_at"] < raw["end_at"] < limit:
                raise ValueError("Invalid development decision or label horizon")
            if raw["y"] is not None and not raw["end_at"]<=raw["label_available_at"]<limit:
                raise ValueError("Immature T3 target")
            if raw["own_return"] is not None and not raw["end_at"]<=raw["own_label_available_at"]<limit:
                raise ValueError("Immature T3 own return")
            prior=frozen.pop(raw["sample_id"],None)
            if prior and (prior["asset"]!=raw["asset"] or prior["peer"]!=s or prior["decision_at"]!=clock):
                raise ValueError("A/B constituent mismatch")
            extra,adapted,reason=extend(raw,panel)
            enhanced=raw["enhanced_features"] if s!=plan.SHORT else None
            for name,ok in (("base34",enhanced is not None),("custom",extra is not None),
                            ("adapted32",adapted is not None),("fixed",prior is not None),
                            ("rs20",raw["strength20"] is not None)):
                c[name]+=int(ok)
                c[name+"_mature"]+=int(ok and raw["y"] is not None)
            if enhanced is not None and raw["y"] is not None:
                missing=[name for name,val in zip(plan.ENHANCED,enhanced,strict=True)
                         if name.endswith("_present") and not val]
                masks[s].update(missing)
                c["complete34_mature"]+=int(not missing)
            record={k:raw[k] for k in (*FIELDS,"rank","trade_eligible","y","own_return")}
            record.update(rs20=raw["strength20"],fixed=prior["base_ab"] if prior else None,
                          extra=extra if adapted is None else [],enhanced=enhanced,adapted=adapted,adapted_reason=reason,
                          feature_at=clock if extra is not None or enhanced is not None else None)
            batch.append(record)
            if len(batch)>=4096:
                writer.write_table(pa.Table.from_pylist(batch,schema=SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch,schema=SCHEMA))
    if frozen:
        raise ValueError("Unlinked prior fixed forecasts: "+str(len(frozen)))
    storage.write(folder/"manifest.json",dict(id=storage.digest(spec),version=meta["version"],
        daily=receipt,calendar=calendar,counts=counts,missing=masks,failed_base=reasons,
        sha256=storage.file_hash(dest),bytes=dest.stat().st_size,columns=SCHEMA.names))


def verified(folder, spec):
    meta=storage.read(safe_child(folder,"manifest.json"))
    panel=safe_child(folder,"panel.parquet")
    if (meta["id"]!=storage.digest(spec) or max(meta["calendar"])>=data.HARD_STOP
            or meta["daily"]["cutoff"]!=data.HARD_STOP or storage.file_hash(panel)!=meta["sha256"]):
        raise ValueError("Changed or incompatible sector dataset")
    return meta


def prepare(layout, reference, meter):
    from . import study
    spec=identity(layout,reference)
    key=storage.digest(spec)
    root=layout.path("results","development","t3",plan.NAME,"inputs",key)
    registration=dict(protocol={**plan.RULES,"phase":"input_projection_only"},input=spec)
    with study.track(layout.scope("training","development"),"fit",registration) as trial:
        print("registered input",trial.key,"attempt",trial.attempt,flush=True)
        published=storage.publish(root,lambda folder:build(layout,spec,folder))
        info=verified(root,spec)
        trial.result={"input":key,"delivery":info["version"],"sha256":info["sha256"],
                      "created":published,"new_fits":0,"resources":meter.snapshot()}
        print(json.dumps(trial.result),flush=True)
    return info


if __name__=="__main__":
    import argparse
    from . import pipeline
    from .resources import JobMeter
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference",required=True)
    args=ap.parse_args()
    if pipeline.CUTOFF!=data.HARD_STOP:
        raise ValueError("Development boundary differs")
    prepare(pipeline.LAYOUT,args.reference,JobMeter())
