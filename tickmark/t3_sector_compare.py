"""Matched security/date tests on frozen OOF forecasts. Nothing here selects models."""
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import fmean

import numpy as np

from . import t3_common_ab, t3_sector_plan as plan
from .t3_direction_evaluation import _Gross
from .t3_dual_label_evaluation import Candidate, _select

VOL_RATIO=1.25
PRICE_KEYS=("fixed","rs20")
MAIN=("J",*PRICE_KEYS)
BRIDGE=("H8","H34","H32")
FACTORIAL=("P","L","F","M","J")
COSTS=tuple(plan.ROUND_TRIP_BPS)


def avg(values):
    vals=[x for x in values if x is not None]
    return fmean(vals) if vals else None


def candidate(row,arm):
    if arm=="random":
        score=int.from_bytes(sha256(("47|"+row["sample_id"]).encode()).digest()[:8],"big")/2**64
    else:
        score=row[arm]
    return Candidate(row["asset"],row["rank"],row["benchmark"],score,None,None,row["own_return"],row["y"])


def support(days,arms,*,exclude=None):
    """Never condition on any realized outcome when deciding who can compete."""
    selected={}
    for d,rows in days.items():
        group=[r for r in rows if r["asset"]!=exclude and all(r[arm] is not None for arm in arms)]
        if len(group)>=2:
            selected[d]=group
    return selected


def pick(group,arm):
    return _select(group,[r.baseline for r in group])


def view(days,arm):
    return {d:{(r["benchmark"],r["asset"]):candidate(r,arm) for r in rows} for d,rows in days.items()}


def compare(calendar,groups,arms,pairs,*,fallback=False):
    """Compute each turnover path first. Only then require observed outcomes across all arms."""
    panels={name:view(groups,name) for name in arms}
    reverted=set()
    if fallback:
        for d,rows in panels["J"].items():
            if any(r.baseline is None for r in rows.values()):
                panels["J"][d]=panels["fixed"][d]
                reverted.add(d)
    choices={arm:{d:pick(list(rows.values()),arm) for d,rows in panel.items()} for arm,panel in panels.items()}
    paired={d for d in groups if all(choices[a][d].own is not None for a in arms)
            or all(choices[a][d].relative is not None for a in arms)}
    details={}
    paths={}
    for a,b in pairs:
        _,days=t3_common_ab.compare(calendar,panels[b],panels[a])
        use=[r for r in days if r["date"] in paired]
        if any(r["gross_bps"] is None for r in use):
            raise ValueError("Inconsistent paired observations")
        label=a+"-"+b
        details[label]=stats(use,len(groups))
        paths[label]=days
    result={"days":len(groups),"names":sum(map(len,groups.values())),"paired":len(paired),
            "missing":len(groups)-len(paired),"fallback":len(reverted),"delta":details,
            "first":min(groups,default=None),"last":max(groups,default=None)}
    return result,paths,choices,paired


def stats(days,slots=None):
    return {"days":len(days),"slots":slots,"different":sum(r["different_picks"] for r in days),
            "gross":avg(r["gross_bps"] for r in days),
            "win":avg(r["gross_bps"]>0 for r in days),
            "switches":[sum(r["switches"][a] for r in days) for a in ("reference","challenger")],
            **{cost:avg(r["net_bps"][cost] for r in days) for cost in COSTS}}


def risk_ok(a,b):
    x,y=a["vol"],b["vol"]
    return x is not None and y is not None and min(x,y)>0 and max(x,y)<=min(x,y)*VOL_RATIO


def attribution(calendar,groups,sector,arm,days,picks,paired):
    """Attribute at security level and retain exposure/five-phase diagnostics."""
    g=_Gross()
    changed=_Gross()
    amounts=Counter()
    matched=[]
    by_year=defaultdict(list)
    phases=defaultdict(list)
    direction=defaultdict(list)
    first_difference=None
    active=set(groups)
    observations=[]
    for i,day in enumerate(days):
        d=day["date"]
        if d not in active:
            continue
        a,b=day["picks"][sector]
        if a!=b and first_difference is None:
            first_difference=d
        items={r["asset"]:r for r in groups[d]}
        before,after=items[a],items[b]
        if d not in paired:
            continue
        observations.append(day)
        g.add(before,after)
        if a!=b:
            changed.add(before,after)
            key="own_return" if before["own_return"] is not None and after["own_return"] is not None else "y"
            amounts[b]+=10000*after[key]
            amounts[a]-=10000*before[key]
        if risk_ok(before,after):
            matched.append(day)
        by_year[d[:4]].append(day)
        phases[i%5].append(day)
        if before["y"] is not None and before["own_return"] is not None:
            regime="positive" if before["own_return"]-before["y"]>0 else "nonpositive"
            direction[regime].append(day)
    for counter in (g,changed):
        parts=list(counter.report()["gross_contributions"].values())
        if not np.isclose(sum(v["sum_bps"]*(1 if i%2==0 else -1) for i,v in enumerate(parts)),
                          counter.report()["delta_bps"],atol=1e-8):
            raise ValueError("Gross attribution does not reconcile")
    top=max(amounts,key=amounts.get) if amounts else None
    reduced=support(groups,tuple(picks),exclude=top)
    reduced_stats=compare(calendar,reduced,tuple(picks),[("J",arm)])[0]["delta"]["J-"+arm] if top else None
    old={calendar[i+5] for i,d in enumerate(calendar[:-5]) if d in active}
    return {"all":g.report(),"changed":changed.report(),"first_different":first_difference,
            "entry_or_restart":len(active-old),"exit_or_gap":len(old-active),
            "most_contributing":top,"leave_top_out":reduced_stats,
            "volatility_matched":stats(matched),"volatility_unmatched":len(observations)-len(matched),
            "regimes_ex_post":{k:stats(v) for k,v in direction.items()},
            "years":{k:stats(v) for k,v in by_year.items()},
            "leave_year_out":{k:stats([r for r in observations if not r["date"].startswith(k)]) for k in by_year},
            "phases":{str(k):stats(phases[k]) for k in range(5)}}


def rank_metrics(support_days,choices,paired):
    result={}
    for arm,daily in choices.items():
        series=defaultdict(list)
        counts=Counter()
        for d,chosen in daily.items():
            rows=support_days[d]
            ties=sum(r[arm]==chosen.baseline for r in rows)
            counts["ties"]+=int(ties>1)
            if d not in paired:
                continue
            series["first_own_bp"].append(None if chosen.own is None else 10000*chosen.own)
            series["first_excess_bp"].append(None if chosen.relative is None else 10000*chosen.relative)
            if chosen.own is not None:
                series["first_loss_rate"].append(chosen.own<0)
            last=min(rows,key=lambda r:(r[arm],r["asset"]))
            if last["y"] is not None and chosen.relative is not None and last[arm]!=chosen.baseline:
                series["spread_bp"].append(10000*(chosen.relative-last["y"]))
            observed=[r for r in rows if r["y"] is not None]
            if len(observed)>=2:
                x,y=np.array([(r[arm],r["y"]) for r in observed]).T
                if np.ptp(x)>0 and np.ptp(y)>0:
                    def centered_rank(x):
                        return np.sign(x[:,None]-x[None,:]).sum(1)
                    a,b=centered_rank(x),centered_rank(y)
                    series["rank_ic"].append(float((a@b)/np.sqrt((a@a)*(b@b))))
                if arm!="rs20":
                    series["mae_bp"].append(10000*float(np.abs(x-y).mean()))
        result[arm]={"ties":counts["ties"],"rank_ic_days":len(series["rank_ic"]),
                     **{k:avg(v) for k,v in series.items()}}
    return result


def tails(days,thresholds,choices):
    counts=Counter()
    for d,rows in days.items():
        fold=thresholds[d]
        if not fold["admitted"]:
            continue
        for r in rows:
            if r["y"] is None:
                continue
            for name,flag in (("upper",r["y"]>=fold["q90"]),("lower",r["y"]<=fold["q10"])):
                if flag:
                    counts[name+"_in_pool"]+=1
                    counts[name+"_J_scored"]+=int(r["J"] is not None)
                    if d in choices["J"] and all(r[a] is not None for a in choices):
                        counts[name+"_common"]+=1
                        for a,selection in choices.items():
                            counts[name+"_"+a+"_chosen"]+=int(selection[d].asset==r["asset"])
    return dict(counts)


def simultaneous(series,reps=None):
    """Moving blocks drawn once per replicate across all comparisons. Max-t, one-sided."""
    protocol=plan.RULES["bootstrap"]
    reps=reps or protocol["draws"]
    width=2*len(plan.PRIMARY)
    if set(series)!={s+"/"+a for s in plan.PRIMARY for a in PRICE_KEYS}:
        raise ValueError("The registered comparison family must stay intact")
    values=np.asarray(list(series.values()),float).T
    n=len(values)
    count=np.isfinite(values).sum(0)
    center=np.nansum(values,axis=0)/np.maximum(count,1)
    result={}
    for length in protocol["blocks"]:
        if n<2*length:
            raise ValueError("Insufficient calendar")
        rng=np.random.default_rng(protocol["seed"])
        means=np.full((reps,width),np.nan)
        for start in range(0,reps,48):
            size=min(48,reps-start)
            b=rng.integers(0,n-length+1,(size,(n+length-1)//length))
            draw=values[(b[...,None]+np.arange(length)).reshape(size,-1)[:,:n]]
            num=np.isfinite(draw).sum(1)
            np.divide(np.nansum(draw,axis=1),num,where=num>0,out=means[start:start+size])
        valid=np.isfinite(means).all(1)
        se=means[valid].std(0,ddof=1) if valid.sum()>1 else np.zeros(width)
        estimable=(se>1e-12)&(count>=2*length)
        ok=bool(estimable.all() and valid.sum()>=.95*reps)
        critical=(float(np.quantile(np.max((means[valid]-center)/se,axis=1),1-plan.GATE["alpha"])) if ok else None)
        result[str(length)]={"critical":critical,"valid_joint_draws":int(valid.sum()),"n_paths":width,
                             "comparisons":{name:dict(n=int(count[i]),se=float(se[i]),estimable=bool(estimable[i]),
                              lower=float(center[i]-critical*se[i]) if ok else None) for i,name in enumerate(series)}}
    return result
