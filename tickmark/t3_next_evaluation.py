"""Same-pool ranking, individual outcomes and paired action evidence for T3 next."""
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean

import numpy as np

from . import methods, t3_rank_evaluation as rank
from . import t3_sector_five_evaluation as prev
from . import t3_sector_own_evaluation as own

T = tuple(f"T{i:02d}" for i in range(1,14))
F = ("F01","F02","F03","F04")
TECH_BASES = ("mixed","strength10","strength20","frozen_en")
PARAMS = {"principal_technology_ranking":"T01..13 against frozen mixed and 10-day strength",
          "principal_fusion_ranking":"F01..04 against frozen mixed; old equal and learned retained",
          "rank_only":["T11","F02"],"pairedbands":[5,20,40],"random_trials":10000,
          "primary_shared_examples":"frozen scores and challenger sets are identical within comparison",
          "multiplicity_scope":"corrected within technology rank, fusion rank, and each other sector pair family",
          "known_exposure":"2023, previously audited stock pairs and repeated historical periods",
          "short_security_history_rows":30,"stale_13f_calendar_days":126}


def _pair_summary(series):
    valid = [p for p in series.values() if p["gross"] is not None]
    switches = [p for p in valid if p["changed"]]
    def describe(rows):
        def avg(i):
            return mean(p["legs"][i] for p in rows) if rows else None
        return {"days":len(rows), "mean_bp":mean(p["gross"] for p in rows) if rows else None,
                "net_up_bp":mean(p["legs"][0]-p["legs"][1] for p in rows) if rows else None,
                "net_avoid_loss_bp":mean(p["legs"][2]-p["legs"][3] for p in rows) if rows else None,
                "legs_bp":{k:avg(i) for i,k in enumerate(prev.FIELDS)}}
    return {"scoreable_dates":len(valid), "candidate_dates":len(series),
            "switch_candidates":sum(p["changed"] for p in series.values()),
            "all":describe(valid),"switch":describe(switches),
            "break_even_switch_cost_bp":sum(p["gross"] for p in valid)/len(switches) if switches else None}


def _group_settings(sector):
    if sector=="XLK":
        comparisons = [(m,b) for m in (*T,*F) for b in TECH_BASES]
        comparisons += [(m,b) for m in F for b in ("equal","learned")]
        comparisons += [("T11","T10"),("T07","T06"),("T05","T03"),("T05","T04"),("T09","T08")]
        groups = {"technology":(*T,*TECH_BASES),"fusion":(*F,"mixed","equal","learned"),
                  "entire":(*T,*F,*TECH_BASES,"equal","learned")}
        primary = {(m,b) for m in T for b in ("mixed","strength10")} | {(m,"mixed") for m in F}
        return comparisons,groups,primary
    m = {"XLC":"S01","XLF":"S02"}[sector]
    pairs=[(m,b) for b in ("date_en","strength10","strength20","frozen_en")]
    return pairs,{"industry":(m,"date_en","strength10","strength20")},set(pairs[:3])


def _as_readable(data):
    if data is None:
        return None
    return {m:{k:{"dates":len(v),"mean":mean(v)} for k,v in items.items() if v}
            for m,items in data.items()}


def _remove_invalid_mae(stats):
    for name in PARAMS["rank_only"]:
        if name in stats:
            for key in list(stats[name]):
                if key=="mae_bps" or key.startswith("gap_"):
                    stats[name].pop(key)


def _rank_sector(rows, forecasts, calendar, name):
    comparisons, groups, primary = _group_settings(name)
    arms=tuple(sorted({x for p in comparisons for x in p}|{x for v in groups.values() for x in v}))
    coverage, paths, slices = Counter(), defaultdict(dict), defaultdict(lambda:defaultdict(dict))
    traces = []
    available=defaultdict(lambda:defaultdict(list))
    common={g:defaultdict(lambda:defaultdict(list)) for g in groups}
    for day, chunk in groupby(rows,key=lambda row:row["decision_at"][:10]):
        pool=list(prev._with_scores(chunk,forecasts,arms))
        coverage["days"]+=1
        coverage["stock_days"]+=len(pool)
        for m in arms:
            point=[p for p in pool if p[m] is not None]
            if len(point)>=2:
                prev._evaluation(available,point,m)
        for group, keys in groups.items():
            eligible=[p for p in pool if all(p[m] is not None for m in keys)]
            if len(eligible)<2:
                continue
            coverage[group+"_scoreable_pool_dates"]+=1
            coverage[group+"_in_pool_rows"]+=len(eligible)
            order={m:prev._evaluation(common[group],eligible,m) for m in keys}
            all_observed=all(a[0]["own"] is not None for a in order.values())
            for challenger,base in comparisons:
                if challenger not in order or base not in order:
                    continue
                key=f"{group}/{challenger}/{base}"
                prev._pair(day,key,order[base],order[challenger],paths,traces,
                    collect=(group in ("technology","fusion","industry") and (challenger,base) in primary),
                    pool_n=len(eligible),model=challenger,number=1,industry=name,score=all_observed)
        for challenger,base in comparisons:
            pair=[r for r in pool if r[base] is not None and r[challenger] is not None]
            if len(pair)<2:
                continue
            baseline,choice=(rank.ordering(pair,k) for k in (base,challenger))
            key=f"maximum_pair/{challenger}/{base}"
            prev._pair(day,key,baseline,choice,paths,traces,
                       collect=False,pool_n=len(pair),model=challenger,number=1,industry=name)
            if name=="XLK" and (challenger,base) in primary:
                def subtype(r):
                    event=r.get("signal_event") or {}
                    age=event.get("signal_age_sessions")
                    signed=event.get("signal_directional_realized_relative_change")
                    if age is None:
                        return "unavailable"
                    if age==0:
                        return "onset"
                    if signed is None or signed<=0.:
                        return "unrealized_or_reversed"
                    return "realized_day_1_4" if age<=4 else "realized_day_5_plus"
                selected=choice[0]["row"]
                state=selected.get("t2_regime","missing")
                phase=subtype(selected)
                slices[key]["regime_"+state][day]=paths[key][day]
                slices[key]["phase_"+phase][day]=paths[key][day]
                history=forecasts.get(selected["sample_id"],{}).get(challenger,{}).get("relative_asset_history_rows")
                if challenger in ("T01","T02") and history is not None:
                    kind="short" if history<PARAMS["short_security_history_rows"] else "established"
                    slices[key]["history_"+kind][day]=paths[key][day]
                if challenger in ("T04","T05"):
                    stale=selected.get("next_vote_days")
                    kind=("missing" if selected.get("next_vote_delta") is None or stale is None else
                          "stale" if stale>PARAMS["stale_13f_calendar_days"] else "recent")
                    slices[key]["vote_"+kind][day]=paths[key][day]
                masks={"T03":("next_residual20",),"T04":("next_vote_delta",),
                       "T05":("next_residual20","next_vote_delta"),
                       "T08":("next_exposure",),"T09":("next_exposure","next_peers")}
                fields=masks.get(challenger)
                if fields:
                    def present(value):
                        return any(v is not None for v in value) if isinstance(value, (list,tuple)) else value is not None
                    observed=[r for r in pair if all(present(r["row"].get(k)) for k in fields)]
                    if len(observed)>=2:
                        visible=tuple(rank.ordering(observed,k) for k in (base,challenger))
                        subset=f"feature_observed/{challenger}/{base}"
                        prev._pair(day,subset,*visible,paths,traces,collect=False,pool_n=len(observed),
                                   model=challenger,number=1,industry=name)
            if name in ("XLC","XLF"):
                observed=[r for r in pair if r["row"].get("next_residual20") is not None]
                if len(observed)>=2:
                    visible=tuple(rank.ordering(observed,k) for k in (base,challenger))
                    subset=f"feature_observed/{challenger}/{base}"
                    prev._pair(day,subset,*visible,paths,traces,collect=False,pool_n=len(observed),
                               model=challenger,number=1,industry=name)
    summarized = {key:_pair_summary(series) for key,series in paths.items()}
    significance=defaultdict(list)
    for key,series in paths.items():
        scope,model,base=key.split("/")
        if (model,base) not in primary or scope in ("entire","feature_observed"):
            continue
        family=("technology" if model in T else "fusion" if model in F else name)
        if summarized[key]["scoreable_dates"]:
            significance[family].append(key)
        if base in ("mixed","date_en") and scope in ("technology","fusion","industry"):
            summarized[key]["sensitivity"] = prev._sensitivity(series,calendar)
            summarized[key]["same_count_by_year_random"] = prev._random(series,PARAMS["random_trials"],271828)
    intervals={k:{"gross":prev._bands(paths,v,calendar,"gross"),
                  "upside":prev._bands(paths,v,calendar,"upside")} for k,v in significance.items()}
    for x in (available,*common.values()):
        _remove_invalid_mae(x)
    return {"coverage":dict(coverage),"paired":summarized,
            "full_candidate_pool_metrics":_as_readable(available),
            "matched_pool_metrics":{g:_as_readable(v) for g,v in common.items()},
            "slices":{k:{s:_pair_summary(v) for s,v in a.items()} for k,a in slices.items()},
            "intervals":intervals}, traces


def _outputs(rows, forecasts):
    combined = {}
    for row in rows:
        sample=row["sample_id"]
        legacy = row.get("frozen",{})
        added = forecasts.get(sample,{})
        point = dict(legacy)
        for method,heads in added.items():
            if not any(k in heads for k in ("probability","up","down","q10","relative")):
                continue
            record=dict(heads)
            if "up" in record and "down" in record:
                record["own"]=record["up"]-record["down"]
            point[method]=record
        combined[sample]=point
    return combined


def _shared_own(rows, forecasts, calendar, cutoff):
    limit=methods._utc(cutoff,cutoff=True)
    date_index={day:i for i,day in enumerate(calendar)}
    cohort=[(r,date_index[r["decision_at"][:10]],own._label(r,limit),forecasts[r["sample_id"]]) for r in rows]
    if not cohort:
        return {}
    arrays, live, _ = own._collect(cohort)
    y=np.asarray([part[2] if part[2] is not None else np.nan for part in cohort])
    dates=np.asarray([part[1] for part in cohort])
    actual=np.isfinite(y)
    labels=np.eye(3)[own.classify(np.where(actual,y,0.))]
    result={}
    for group, alternatives in (("technology",T),("fusion",("F01","F03","F04"))):
        result[group]={}
        arms=("historical",*alternatives)
        for head in ("probability","up","down"):
            if any(head not in live[m] for m in arms):
                result[group][head]={"rows":0,"dates":0}
                continue
            mask=actual.copy()
            for m in arms:
                mask &= live[m][head]
            reports = {m:own._summary(own._losses(head,arrays[m][head],y,labels),
                                      mask,dates,len(calendar)) for m in arms}
            result[group][head]={"rows":int(mask.sum()),"dates":len(np.unique(dates[mask])),"methods":reports}
    return result


def evaluate(rows, forecasts, calendar, cutoff, risk, sectors):
    if methods._utc(cutoff,cutoff=True)>methods._utc(methods.HARD_CUTOFF,cutoff=True):
        raise ValueError("T3 next evaluator cannot consume the formal test period")
    ordered=sorted(rows,key=lambda r:(r["decision_at"],r["industry"],r["asset"]))
    groups=defaultdict(list)
    for row in ordered:
        groups[row["industry"]].append(row)
    rankings, changes, counts={},[],defaultdict(Counter)
    for row in ordered:
        for key,heads in forecasts.get(row["sample_id"],{}).items():
            counts[key]["row_records"]+=1
            for h in ("relative","probability","up","down","q10","q90","tail_probability",
                      "tail_severity","tail_expected","switch","alert"):
                if heads.get(h) is not None:
                    counts[key][h]+=1
    for sector in ("XLK","XLC","XLF"):
        rows_for_sector=groups[sector]
        ranking, trace=_rank_sector(rows_for_sector,_outputs(rows_for_sector,forecasts),calendar,sector)
        rankings[sector]=ranking
        changes.extend(trace)
    own_rows=groups["XLK"]+groups["XLV"]
    own_points=_outputs(own_rows,forecasts)
    own_results, own_evidence = own.evaluate_own(own_rows,{1:own_points},calendar,cutoff)
    own_results["new_method_common_support"]=_shared_own(groups["XLK"],own_points,calendar,cutoff)
    risk_results = risk.evaluate(groups["XLK"],forecasts,calendar,cutoff)
    actions = sectors.evaluate(ordered,forecasts,calendar,cutoff)
    evidence={"rank_pair_decisions":changes,**own_evidence}
    if isinstance(risk_results,tuple):
        risk_results,risk_trace=risk_results
        if isinstance(risk_trace,dict):
            evidence.update(risk_trace)
        else:
            evidence["tail_and_fusion_review"]=risk_trace
    if isinstance(actions,tuple):
        actions,action_trace=actions
        if isinstance(action_trace,dict):
            evidence.update(action_trace)
        else:
            evidence["industry_pair_decisions"]=action_trace
    return ({"ranking":rankings,"own":own_results,"risk_fusion":risk_results,"industry":actions,
             "spec_coverage":{k:dict(v) for k,v in counts.items()}},evidence)
