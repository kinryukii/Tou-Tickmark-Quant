"""Score T6 independent models only after full weight replay. Historical development only."""
from collections import Counter
import argparse
import csv
import gzip
import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage, study, t6_a2_local_models as lm, t6_a2_local_selection as routing,
               t6_a2_local_verify as replay, t6_a2_local_metrics as met, t6_a2_verify as parental)
from .t6_a2_local_plan import (SCOPE, END, PROTOCOL, ROUND, check, path, seal, require, deps, code)
from .t6_a2_plan import RECIPES
from .resources import JobMeter


LEVELS=dict(sector="行业",leaf="科技细分",stock="个股")
QPS=("q","p")
TASKS=dict(q="隔夜",p="五日")
L4=("winner","blend")


def eval_spec(verified):
    loc=path("results","verification",verified)
    receipt=check(loc,key=verified)
    audit=storage.read(loc/"replay.json")
    route=audit["spec"]["fit_identity"]["routing"]
    spec,manifest=replay.verify_spec(route)
    require(storage.digest(spec)==verified==storage.digest(audit["spec"]),"Unverified fit identity")
    require(audit["groups"]==len(manifest["groups"]) and [r["decay"] for r in ROUND]==
            [r["ewma_decay"] for r in RECIPES],"Inconsistent feature grid")
    return dict(protocol_id=storage.digest(PROTOCOL),fit_identity=spec["fit_identity"],audit=verified,
                receipt=receipt["digest"],comparisons=met.RULES,implementation={**deps("metrics","evaluate"),
                **code("t6_a2_verify","t6_a2_metrics")}),manifest,audit


def summary_of(audit,members):
    result=dict(units=len(members),blocks=0)
    fitted=Counter()
    cost=Counter()
    for name in members:
        item=audit["by_group"][name]
        result["blocks"]+=item["block_count"]
        fitted.update(item["fits"])
        cost.update(item["fit_seconds"])
    final=[audit["by_group"][k]["final"] for k in members]
    result.update(fits=dict(fitted),cost=dict(cost))
    for t in QPS:
        selected=Counter(f[t]["chosen"]["head"] for f in final if f[t]["chosen"])
        result[t]=dict(trained=sum(selected.values()),heads=dict(Counter(x for f in final for x in f[t]["heads"])),
                       chosen=dict(selected))
    result["both"]=sum(f["q"]["chosen"] is not None and f["p"]["chosen"] is not None for f in final)
    result["either"]=sum(f["q"]["chosen"] is not None or f["p"]["chosen"] is not None for f in final)
    result["severity"]=sum(bool(f["severity"]) for f in final)
    result["recovery"]=sum("reason" not in f["recovery"] for f in final)
    result["calibrated"]=sum(f["calibration"]["status"]=="fit" and bool(f["p"]["chosen"]) for f in final)
    return result


def reasons(group,task,info):
    if not group["rows"]:
        return "无合格量价行" if group["assets"]<=1 else "无合格交集"
    s=info[task]["support"]
    if s["admit"]:
        return "已独立拟合"
    missing=[]
    if s["dates"]<60:
        missing.append("日期<60")
    if task=="q":
        if s["low_dates"]<10:
            missing.append("下尾日期<10")
        if s["high_dates"]<10:
            missing.append("上尾日期<10")
    else:
        if min(s["events"],s["rows"]-s["events"])<10:
            missing.append("任一类别<10")
        if s["shock_dates"]<3:
            missing.append("冲击日期<3")
    require(missing,"Unknown group gate")
    return "、".join(missing)


def date_summary(data,key,audit):
    level,name=key.split("_",1)
    g=data.groups[key]
    f=audit["by_group"].get(key,{}).get("final",{})
    latest,ticker=data.info["aliases"].get(name,["",""]) if level=="stock" else ("","")
    z={"层级":LEVELS[level],"标识":name,"历史代码":ticker,"代码观察日":latest,
       "首个合格日":g["first"],"末个合格日":g["last"],"证券数":g["assets"],"合格行数":g["rows"],
       "隔夜成熟行":g["one"],"隔夜日期数":g["one_dates"],"五日成熟行":g["five"],
       "五日日期数":g["five_dates"],"五日阳性窗口":g["positive_windows"],
       "下尾日期":f["q"]["support"]["low_dates"] if f else 0,
       "上尾日期":f["q"]["support"]["high_dates"] if f else 0,
       "独立冲击日期":f["p"]["support"]["shock_dates"] if f else 0}
    for task in QPS:
        label=TASKS[task]
        chosen=f.get(task,{}).get("chosen")
        z[label+"状态"]=reasons(g,task,f) if g["rows"] or level=="stock" else "无合格交集"
        z[label+"末次组内选择"]=chosen["head"] if chosen else ""
        z[label+"可用模型"]=",".join(f[task]["heads"]) if f else ""
    z["条件幅度拟合"]="是" if f.get("severity") else "否"
    z["再发拟合"]="是" if f and "reason" not in f["recovery"] else "否"
    z["权重组"]=key if f else ""
    return z


def append_pair(rec,prefix,score,extra=False):
    s=score or {}
    rec[prefix+"可比行"]=s.get("rows",0)
    rec[prefix+"降损%"]=s.get("reduction_pct")
    if extra:
        rec[prefix+"日期数"]=s.get("dates",0)
        rec[prefix+"损失"]=s.get("loss")
        rec[prefix+"参照损失"]=s.get("reference")
        ci=s.get("ci95",{}).get("10") or [None,None]
        rec[prefix+"损失差下界"],rec[prefix+"损失差上界"]=ci


def csv_save(dest,records):
    names=list(records[0])
    require(all(list(x)==names for x in records),"Ragged comparison table")
    with dest.open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=names)
        writer.writeheader()
        writer.writerows(records)


def add_unique(bucket,pairs,rows,z):
    # The matched F3 must come from exactly the same contributing theme as the variant.
    for k in ("q","p","rate","severity","hazard"):
        old=bucket[k][rows]
        src=z[k]
        take=np.isfinite(src)&~np.isfinite(old)
        np.copyto(old,src,where=take)
        bucket[k][rows]=old
        if k in ("q","p","rate"):
            ref=z["p"][:,lm.P.index("F3")] if k=="rate" else z[k][:,1:2]
            matched=pairs[k][rows]
            np.copyto(matched,ref,where=take)
            pairs[k][rows]=matched
            if k=="q":
                crossed=bucket["cross"][rows]
                np.copyto(crossed,z["cross"],where=take[:,:,0])
                bucket["cross"][rows]=crossed
        else:
            other="sev_base" if k=="severity" else "hazard_base"
            matched=bucket[other][rows]
            np.copyto(matched,z[other],where=take)
            bucket[other][rows]=matched
    for k in QPS:
        source=lm.selected_values(z,k)
        target=bucket[k+"_selected"][rows]
        keep=np.isfinite(source)&~np.isfinite(target)
        np.copyto(target,source,where=keep)
        bucket[k+"_selected"][rows]=target


def split_metrics(d,a,gap,event,q,p,b,segments):
    out={}
    for key,use in segments.items():
        if use.any():
            dx,ax,y,v=[x[use] for x in (d,a,gap,event)]
            out[key]=dict(q=met.compare(dx,ax,y,q[use],b["q_D"][use],0),
                          p=met.compare(dx,ax,v,p[use],b["p_D"][use],0))
    return out


def export_lines(writer,data,idx,q,p,name):
    alive=np.isfinite(q[:,0])|np.isfinite(p)
    use=idx[alive]
    lines,bad=lm.fit.lines(q[alive],data.p.anchor[use])
    known=np.isfinite(q[alive,0])
    lines[~known]=np.nan
    def val(x):
        return "%.12g"%x if np.isfinite(x) else ""
    require(np.all(lines[known,1]>=lines[known,2]),"Inconsistent upper bounds")
    for i,(j,prices,odds) in enumerate(zip(use,lines,p[alive])):
        writer.writerow((data.p.days[data.p.d[j]],data.names[data.p.a[j]],name,
                         *map(val,prices),val(odds),int(bad[i]) if known[i] else ""))


def detailed_level(data,manifest,audit,level,b,shocks,segments,writer,individuals,tier):
    p=data.p
    idx=data.active
    n=len(idx)
    d,a,y,event=p.d[idx],p.a[idx],p.gap[idx],p.event[idx]
    require(lm.Q[1]==lm.P[1]=="F3","Unexpected control order")
    names=[s for s in data.units if s.startswith(level+"_")]
    z=lm.new_forecasts(n)
    del z["raw_logit"]
    z.update(q_selected=np.full((n,3),np.nan),p_selected=np.full(n,np.nan))
    pairs={k:np.full_like(z[k],np.nan) for k in ("q","p","rate")}
    claimed=np.zeros(n,np.int16)
    for name in names:
        ids,raw=routing.checked_unit(data,manifest,name)
        use=p.d[ids]>=data.edge
        ids=ids[use]
        raw={k:x[use] for k,x in raw.items()}
        loc=np.searchsorted(idx,ids)
        require(np.array_equal(idx[loc],ids),"Intrusive unit")
        control={k:v[loc] for k,v in b.items() if k in ("q_P","p_P","q_D","p_D")}
        individuals[name]=met.individual(p,ids,raw,control)
        if len(ids):
            claimed[loc]+=1
            add_unique(z,pairs,loc,raw)
            export_lines(writer,data,ids,lm.selected_values(raw,"q"),lm.selected_values(raw,"p"),name)
    require(level=="leaf" or claimed.max()<=1,"Unexpected overlapping groups")
    summary=summary_of(audit,names)
    summary.update(unique=int((claimed>0).sum()),multiple=int((claimed>1).sum()))
    for task in QPS:
        entries=[individuals[name].get(task+"_selected") for name in names]
        scores=[s for s in entries if s]
        summary[task].update(scored=len(scores),better=sum(s["delta"]<0 for s in scores),
                             scored60=sum(s["dates"]>=60 for s in scores),
                             better60=sum(s["dates"]>=60 and s["delta"]<0 for s in scores),
                             ci_better=sum(bool(s["ci95"]["10"]) and s["ci95"]["10"][1]<0 for s in scores))
    output=dict(summary=summary,variants=met.features(d,a,y,event,z,b,pairs))
    del pairs
    for tag in ("F3","selected"):
        q,pr=[z[k][:,1] if tag=="F3" else z[k+"_selected"] for k in QPS]
        output[tag]=met.primary_metrics(d,a,y,event,q,pr,b,b["stock"],shocks,2)
        output[tag]["slices"]=split_metrics(d,a,y,event,q,pr,b,segments)
        tier[level+"_"+tag]=(q.copy(),pr.copy())
    output["risk"]=met.risk_detail(p,idx,z)
    output["cross"]={k:int(z["cross"][:,i].sum()) for i,k in enumerate(lm.Q)}
    met.base.bootstrap_weights.cache_clear()
    met.starts.cache_clear()
    return output


def security_tables(tmp,data,audit,b,choice,rules,individuals,tier,forecasts):
    stock,groups=[],[]
    idx=data.active
    p=data.p
    names=rules["units"]
    level_codes=np.array([k.split("_",1)[0] for k in names])
    membership=level_codes[choice["unit"]]
    outer_pos=np.full(len(p.a),-1,np.int64)
    outer_pos[idx]=np.arange(len(idx))
    for key in sorted(data.groups):
        r=date_summary(data,key,audit)
        kind,name=key.split("_",1)
        direct=individuals.get(key,{})
        for task,label in TASKS.items():
            for tag,title in (("F1","32相对共享32"),("F3","40相对共享40"),("selected","组内选择相对共享40")):
                append_pair(r,label+title,direct.get(task+"_"+tag),tag=="selected")
        if kind!="stock":
            groups.append(r)
            continue
        a=data.position[name]
        loc=outer_pos[data.by_asset.get(a,np.empty(0,int))]
        loc=loc[loc>=0]
        ids=idx[loc]
        active=len(ids)>0 and p.d[ids[-1]]==len(p.days)-1
        r["截止日仍有合格行"]="是" if active else "否"
        r["外层行数"]=len(loc)
        r["外层行业"]=",".join(data.info["symbols"][x] for x in np.unique(data.sec[ids]) if x)
        r["外层科技细分"]=",".join(s for k,s in enumerate(lm.THEMES) if (data.z["tags"][ids]&(1<<k)).any())
        for j,(task,label) in enumerate(TASKS.items()):
            y=p.gap[ids] if not j else p.event[ids]
            d,assets=p.d[ids],p.a[ids]
            control=b[task+"_D"][loc]
            def paired(x):
                return met.compare(d,assets,y,x,control)
            simple=b["q_E" if j==0 else "average"][loc]
            append_pair(r,label+"共享40相对简单基准",met.compare(d,assets,y,control,simple))
            for group in ("sector","leaf"):
                for tag,title in (("F3","40"),("selected","组内选择")):
                    append_pair(r,label+LEVELS[group]+title,paired(tier[group+"_"+tag][j][loc]))
            for k in ("pooled","sector","leaf","stock"):
                r[label+"逐股选择"+LEVELS.get(k,"共享")+"行"]=int((membership[loc,j]==k).sum())
            for tag,title in (("winner","逐股切换"),("blend","逐股混合")):
                append_pair(r,label+title,paired(forecasts[task+"_"+tag][loc]))
            decision=rules["final"].get(str(a)+"_"+str((1,5)[j]))
            r[label+"末日历史规则"]=names[decision["unit"]] if decision else ("pooled_D" if active else "")
            r[label+"末日胜出所用历史日"]=decision["n"] if decision else None
        stock.append(r)
    require(len(stock)==len(data.names)==len({s["标识"] for s in stock}) and len(groups)==20,"Missing entries")
    csv_save(tmp/"stocks.csv",stock)
    csv_save(tmp/"groups.csv",groups)


def run_evaluation(tmp,spec,manifest,audit):
    meter=JobMeter()
    data=lm.Inputs(manifest["context"])
    p=data.p
    idx=data.active
    require(set(data.units)==set(audit["by_group"]) and len(idx)==audit["outer"],"Incomplete audit")
    b={k:v[idx] for k,v in routing.parent(data).items()}
    shocks=parental.shocks(p,idx)
    route=spec["fit_identity"]["routing"]
    tr=path("training","routing",route)
    rules=storage.read(tr/"rules.json")
    with np.load(tr/"decision.npz",allow_pickle=False) as src:
        choice=dict(src)
    with np.load(path("results","routing",route)/"forecasts.npz",allow_pickle=False) as src:
        forecasts=dict(src)
    require(np.array_equal(idx,choice["row"]) and rules["units"]==["pooled_D"]+data.units,"Decision mismatch")
    d,a,y,event=p.d[idx],p.a[idx],p.gap[idx],p.event[idx]
    dates=np.asarray(p.days)
    years=np.array([int(x[:4]) for x in p.days])[d]
    segments={str(x):years==x for x in range(int(lm.OUTER[:4]),int(dates[-1][:4])+1)}
    segments.update(met.contexts(data,idx))
    def score(q,pr):
        obj=met.primary_metrics(d,a,y,event,q,pr,b,b["stock"],shocks,2)
        obj["slices"]=split_metrics(d,a,y,event,q,pr,b,segments)
        return obj
    controls=dict(shared=score(b["q_D"],b["p_D"]),pooled32=score(b["q_P"],b["p_P"]),
                  risk=met.risk_detail(p,idx,b),ewma={})
    met.base.bootstrap_weights.cache_clear()
    for j,recipe in enumerate(ROUND):
        candidate=p.anchor[idx]*p.scale[idx,j,None]
        controls["ewma"][str(recipe["decay"])]=met.compare(d,a,y,candidate,b["q_E"],1)
    entities,results,tier={},{},{}
    with gzip.open(tmp/"lines.csv.gz","wt",encoding="utf-8",newline="",compresslevel=2) as out:
        writer=csv.writer(out)
        writer.writerow(("decision","cusip","source","S_minus_1","U_minus_1","H_minus_1","prob5","stop_fallback"))
        export_lines(writer,data,idx,b["q_D"],b["p_D"],"pooled_D")
        for level in LEVELS:
            results[level]=detailed_level(data,manifest,audit,level,b,shocks,segments,writer,entities,tier)
            print("scored",level,"units",len(entities),"elapsed",meter.snapshot()["elapsed_s"],flush=True)
        for tag in L4:
            q=forecasts["q_"+tag]
            pr=forecasts["p_"+tag]
            entry=score(q,pr)
            for j,t in enumerate(QPS):
                loc=choice["unit"][:,j]>0
                entry[t]["local_only"]=met.compare(d[loc],a[loc],(y,event)[j][loc],(q,pr)[j][loc],
                                                      b[t+"_D"][loc],2)
                entry[t]["routed_rows"]=int(loc.sum())
                entry[t]["routed_assets"]=len(np.unique(a[loc]))
                entry[t]["routes"]=dict(Counter(rules["units"][k].split("_",1)[0] for k in choice["unit"][:,j]))
            export_lines(writer,data,idx,q,pr,"L4_"+tag)
            results[tag]=entry
    security_tables(tmp,data,audit,b,choice,rules,entities,tier,forecasts)
    coverage=dict(assets=len(data.names),days=len(p.days),first=p.days[0],last=p.days[-1],first_active=p.days[p.d[0]],
                  dates=len(np.unique(p.d)),rows=len(p.a),stock_units=len(data.by_asset),empty=manifest["empty_cusips"],
                  one=int(np.isfinite(p.gap).sum()),five=int(np.isfinite(p.event).sum()),outer=len(d),
                  outer_days=len(np.unique(d)),outer_assets=len(np.unique(a)),outer_first=p.days[d[0]],
                  last_active=int((p.d==len(p.days)-1).sum()),
                  classified=int((data.sec>0).sum()),sector_assets=len(np.unique(p.a[data.sec>0])),
                  theme_rows=int((data.z["tags"]>0).sum()),theme_assets=len(np.unique(p.a[data.z["tags"]>0])),
                  annual={str(k):int((years==k).sum()) for k in np.unique(years)})
    storage.write(tmp/"units.json",entities)
    storage.write(tmp/"evaluation.json",dict(coverage=coverage,spec=spec,levels=results,
                  control=controls,resources=meter.snapshot(),context=data.context,run=manifest["key"],parent=data.parent))


def run(verification):
    meter=JobMeter()
    spec,manifest,audit=eval_spec(verification)
    key=storage.digest(spec)
    dest=path("results","evaluation",key)
    with study.track(SCOPE,"evaluation",spec) as ev:
        def build(tmp):
            run_evaluation(tmp,spec,manifest,audit)
            seal(tmp,dict(key=key,route=spec["fit_identity"]["routing"],audit=verification,trial=ev.key))
        fresh=storage.publish(dest,build)
        r=check(dest,key=key,audit=verification)
        ev.result=dict(key=key,digest=r["digest"],new=fresh,resources=meter.snapshot())
        print("evaluated",ev.result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification")
    with threadpool_limits(limits=1):
        run(parser.parse_args().verification)
