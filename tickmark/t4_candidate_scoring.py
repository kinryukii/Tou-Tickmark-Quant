"""Original-order and tail-risk scoring for the T4 five-method pilot."""
from collections import defaultdict
import numpy as np
from . import storage

MODEL_POLICIES = (
    "str", "str_no_interaction", "extra_trees", "mixed_slope", "lag_ridge", "tcn",
    "ridge", "gbdt", "equal", "historical", "str_blend", "str_control_blend",
    "quantile_guard", "historical_guard")
MAIN = ("str_blend", "extra_trees", "mixed_slope", "quantile_guard", "tcn")
CONTROLS = {"str_blend":"str_control_blend","str":"str_no_interaction",
            "extra_trees":"gbdt","mixed_slope":"ridge","tcn":"lag_ridge",
            "quantile_guard":"historical_guard"}
DESIGN = dict(main=MAIN,controls=CONTROLS,quantiles="pinball and coverage, per plan then date equal",
 baseline="wait_10m capped at deadline", original_controls=["immediate","parent108","historical","capacity_schedule"],
 minimum_net_bps=1.,max_fill_loss_pp=.5,exposure="pilot; previously inspected history",
 block="circular blocks of 20 consecutive evaluation dates, 2000 draws; simultaneous 95% one-sided bounds across methods, sides, and capacity groups per scenario and metric",
 family="five main policies on common base plans; primary wide buys; all other comparisons exploratory",
 tail="mean of lowest 10% plan-level paired net advantages; descriptive",seed=1085)


def summarize(folders):
    days=len(folders)
    cells={}
    tails=defaultdict(list)
    quantiles=defaultdict(lambda:np.zeros(5))
    for day,folder in enumerate(folders):
        per_q=defaultdict(list)
        for item in storage.read(folder/"quantile.json"):
            per_q[item["side"],item["capacity"],item["model"]].append(item)
        for key,items in per_q.items():
            quantiles[key]+=np.array([1,len(items),sum(x["minutes"] for x in items),
                np.mean([x["pinball"] for x in items]),np.mean([x["coverage"] for x in items])])
        for row in storage.read_lines(folder/"plans.jsonl"):
            for scenario in ("base","stress"):
                paths = (row["outcomes"] or {}).get(scenario,{})
                # All primary policies and deployable benchmarks must be scorable on this plan.
                common=all(paths.get(name) is not None for name in
                           (*MAIN,"wait_10m","immediate","parent108","historical","capacity_schedule"))
                checks=[("common",name,ref) for name in MAIN for ref in
                        ("wait_10m","immediate","parent108","historical","capacity_schedule")]
                checks.extend(("paired",p,ref) for p,ref in CONTROLS.items())
                checks.extend(("paired",p,"wait_10m") for p in
                              ("ridge","gbdt","equal","parent108","historical","lag_ridge","str","str_no_interaction"))
                for coverage,method,ref in checks:
                    key=(scenario,row["side"],row["capacity"],coverage,method,ref)
                    if key not in cells:
                        cells[key]=np.zeros((days,8))
                    vals=cells[key][day]
                    vals[0]+=1
                    a,b=paths.get(method),paths.get(ref)
                    if (coverage=="common" and not common) or a is None or b is None:
                        continue
                    net=a[0]-b[0]
                    vals[1:]+=np.array([1,net,100*(a[1]-b[1]),100*((a[1]==0)-(b[1]==0)),
                                         a[2]-b[2],100*a[1],100*b[1]])
                    if coverage=="common" and ref=="wait_10m":
                        tails[key].append(net)
    counts=np.random.default_rng(DESIGN["seed"]).integers(0,days,(2000,(days+19)//20,1))
    indices=((counts+np.arange(20))%days).reshape(2000,-1)[:,:days]
    def draw(v):
        subset=v[indices]
        n=np.isfinite(subset).sum(1)
        return np.divide(np.nansum(subset,axis=1),n,out=np.full(len(n),np.nan),where=n>0)
    results=[]; boot={}
    for key,stat in sorted(cells.items()):
        scenario,side,group,coverage,method,ref=key
        measured=stat[:,1]>0
        record=dict(scenario=scenario,side=side,capacity=group,coverage=coverage,method=method,baseline=ref,
            eligible_plans=int(stat[:,0].sum()),paired_plans=int(stat[:,1].sum()),paired_days=int(measured.sum()))
        if measured.any():
            daily=stat[measured,2:]/stat[measured,1:2]
            mean=daily.mean(axis=0)
            record.update(zip(("net_bps","fill_pp","zero_fill_pp","residual_opportunity_bps","fill_pct","baseline_fill_pct"),mean.tolist()))
            if key in tails:
                values=np.sort(tails[key])
                record["bottom_decile_net_bps"]=float(values[:int(np.ceil(len(values)/10))].mean())
                deltas=[]
                for j in (0,1):
                    v=np.full(days,np.nan);v[measured]=daily[:,j]
                    deltas.append(draw(v)-mean[j])
                boot[key]=deltas
        results.append(record)
    for scenario in ("base","stress"):
        selected=[d for k,d in boot.items() if k[0]==scenario]
        if not selected:
            continue
        # Simultaneous lower bounds from the upper quantile of the maximum centered error.
        penalty=[float(np.nanquantile(np.nanmax(np.asarray([x[j] for x in selected]),axis=0),.95))
                 for j in (0,1)]
        for rec in results:
            if rec["scenario"]==scenario and "bottom_decile_net_bps" in rec:
                rec["sim_lower95_net_bps"]=rec["net_bps"]-penalty[0]
                rec["sim_lower95_fill_pp"]=rec["fill_pp"]-penalty[1]
    risk=[dict(side=k[0],capacity=k[1],model=k[2],days=int(v[0]),plans=int(v[1]),minutes=int(v[2]),
               pinball_bps=float(v[3]/v[0]),coverage=float(v[4]/v[0])) for k,v in sorted(quantiles.items())]
    if not risk or any(not any(r["method"]==m and r["coverage"]=="common" and r["paired_plans"]>0 for r in results) for m in MAIN):
        raise ValueError("Five candidate methods need scored orders and out-of-fold quantile evaluation")
    return dict(comparisons=results,quantile_scores=risk)
