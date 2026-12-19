"""Evaluation for T3 sector-five on identical decision-time pools."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

import numpy as np

from . import storage, t3_action_refit, t3_rank_evaluation as rank
from .evaluation import rank_ic

PARAMS = {"targets": ["date-equal MAE", "rank IC", "five-day head/runner/tail", "four-leg own return change"],
          "random": {"count": 10000, "seed": 271828, "conditioning": "same count within year"},
          "block_lengths": [5, 20, 40], "comparison_correction": "Bonferroni within round/sector ranking family",
          "gap_edges": [0.0025,0.005,0.01,0.02,0.05],
          "primary_support": "same candidate set from every registered method; actual labels applied after ranking"}
CORE = ("qrf", "pls", "krr", "knn", "mixed", "residual_tree", "equal", "learned")
BASE = ("frozen_en", "strength10", "strength20", "frozen_tree")
FIELDS = ("more_up", "foregone_up", "avoid_down", "added_down")


def _mean(values):
    return mean(values) if values else None


def _bp(value):
    return None if value is None else value*10000


def _with_scores(rows, forecasts, arms):
    for row in rows:
        rr = {k: forecasts.get(row["sample_id"], {}).get(k, {}).get("relative") for k in arms}
        yield {"asset": row["asset"], "y": row["y"], "own": row["own_return"], "row": row, **rr}


def _legs(left, right):
    a, b = left["own"], right["own"]
    if a is None or b is None:
        return None
    gain = _bp(max(b,0.)-max(a,0.))
    avoided = _bp(max(-a,0.)-max(-b,0.))
    return max(gain,0.), max(-gain,0.), max(avoided,0.), max(-avoided,0.)


def _gross(legs):
    return legs[0]-legs[1]+legs[2]-legs[3]


def _evaluation(stats, pool, method):
    if len(pool) < 2:
        return None
    ordered = rank.ordering(pool, method)
    first, second, tail = ordered[0], ordered[1], ordered[-1]
    evaluated = [r for r in pool if r["y"] is not None]
    info = stats[method]
    info["pool_size"].append(len(pool))
    ic = rank_ic([(r[method], r["y"]) for r in evaluated])
    if ic is not None:
        info["rank_ic"].append(ic)
    scaled = method not in ("strength10", "strength20", "frozen_extra_trees")
    if scaled and evaluated:
        info["mae_bps"].append(_bp(mean(abs(r[method]-r["y"]) for r in evaluated)))
    for key, item in (("head", first), ("runner", second), ("tail", tail)):
        for field in ("y", "own"):
            if item[field] is not None:
                info[key+"_"+field+"_bps"].append(_bp(item[field]))
    if scaled and first["y"] is not None and second["y"] is not None:
        delta = first[method]-second[method]
        bucket = int(np.searchsorted(PARAMS["gap_edges"], delta, side="right"))
        info[f"gap_{bucket}_prediction_bps"].append(_bp(delta))
        info[f"gap_{bucket}_outcome_bps"].append(_bp(first["y"]-second["y"]))
    return ordered


def _random(path, runs, seed):
    years = defaultdict(list)
    for day, info in path.items():
        if info["random"] is not None:
            years[day[:4]].append(info)
    rng = np.random.default_rng(seed)
    sums = np.zeros(runs)
    denom = sum(p["gross"] is not None for p in path.values())
    if not denom:
        return None
    for values in years.values():
        n = sum(v["changed"] and v["gross"] is not None for v in values)
        if not n:
            continue
        outcomes = np.asarray([v["random"] for v in values])
        total = np.zeros(runs)
        for offset in range(0, runs, 250):
            size = min(runs-offset,250)
            if n == len(outcomes):
                total[offset:offset+size] = outcomes.sum()
            else:
                take = np.argpartition(rng.random((size,len(outcomes))), n-1, axis=1)[:,:n]
                total[offset:offset+size] = outcomes[take].sum(axis=1)
        sums += total
    values = sums/denom
    actual = sum(p["gross"] for p in path.values() if p["gross"] is not None)/denom
    return {"runs": runs, "mean_bps": float(values.mean()), "interval": np.quantile(values,[.025,.975]).tolist(),
            "one_sided_random_p": float((1+np.sum(values>=actual))/(runs+1))}


def _sensitivity(path, calendar):
    valid = {day:x for day,x in path.items() if x["gross"] is not None}
    positions = {day:i for i,day in enumerate(calendar)}
    years, events, group_sums = defaultdict(list), [], Counter()
    last = {}
    for day, row in valid.items():
        years[day[:4]].append(row["gross"])
        if row["changed"]:
            key = tuple(row["pair"])
            group_sums[key] += row["gross"]
            if last.get(key) != positions[day]-1:
                events.append(row["gross"])
            last[key] = positions[day]
    largest = max(group_sums, key=lambda k:(abs(group_sums[k]),k)) if group_sums else None
    without = [r["gross"] for r in valid.values() if not largest or tuple(r["pair"]) != largest]
    return {"per_year": {k:{"n":len(v),"mean_bps":_mean(v)} for k,v in years.items()},
            "five_nonoverlap_phases": [_mean([r["gross"] for d,r in valid.items() if positions[d]%5==i])
                                        for i in range(5)],
            "first_consecutive_switch": {"n":len(events),"mean_bps":_mean(events)},
            "largest_abs_contribution_pair": list(largest) if largest else None,
            "without_largest_pair_bps": _mean(without),
            "drop_one_year_bps": {year:_mean([r["gross"] for day,r in valid.items() if day[:4]!=year])
                                   for year in years}}


def _pair(day, key, base, alt, path, decisions, *, collect, pool_n, model, number, industry, score=True):
    left, right = base[0], alt[0]
    change = left["asset"] != right["asset"]
    legs = _legs(left,right) if score else None
    other = right if change else alt[1]
    random_legs = _legs(left,other)
    point = {"changed":change, "gross":_gross(legs) if legs else None, "legs":legs,
             "random":_gross(random_legs) if random_legs and legs else None,
             "pair": [left["asset"], right["asset"]]}
    path[key][day] = point
    if collect:
        def describe(r):
            raw = r["row"]
            scores = r.get(model)
            return {"sample_id":raw["sample_id"], "asset":r["asset"], "industry": raw["industry"], "own_return":r["own"],
                    "relative_return":r["y"], "prediction_relative":scores, "decision_at":raw["decision_at"]}
        decisions.append({"day":day, "industry":industry, "round":number, "comparison":key, "candidate_count":pool_n,
                          "reference_top":describe(left), "challenger_top":describe(right),
                          "challenger_runner_up":describe(alt[1]), "changed":change, "gross_bp":point["gross"],
                          "decomposition_bp":dict(zip(FIELDS,legs,strict=True)) if legs else None,
                          "reference_source":"frozen selection proxy; recorded holdings unavailable"})


def _bands(paths, keys, calendar, field):
    output = defaultdict(dict)
    for i in range(0,len(keys),5):
        subset = keys[i:i+5]
        dates = []
        for day in calendar:
            row = []
            for key in subset:
                p = paths[key].get(day)
                if p is None or p["gross"] is None:
                    row.append(float("nan"))
                elif field == "upside":
                    row.append(p["legs"][0]-p["legs"][1])
                else:
                    row.append(p["gross"])
            dates.append(row)
        for length, result in rank._bands(dates,subset,comparison_count=len(keys)).items():
            output[length].update(result)
    return dict(output)


def _ranking(rows, scores, calendar, industry, number, decisions):
    if industry == "XLK":
        primary = (*BASE,*CORE)
        arms = (*primary, "frozen_three")
    elif industry == "XLI":
        primary = (*BASE,"date_en","industrial_path","frozen_peer_tree","frozen_extra_trees")
        arms = primary
    else:
        primary = ("frozen_en","strength10","strength20","date_en")
        arms = primary
    paths, stats, common_stats = defaultdict(dict), defaultdict(lambda:defaultdict(list)), defaultdict(lambda:defaultdict(list))
    dates = Counter()
    for day, same in groupby(rows,key=lambda r:r["decision_at"][:10]):
        pool = list(_with_scores(same,scores,arms))
        dates["industry_candidate_days"]+=1
        dates["candidate_rows"]+=len(pool)
        for method in arms:
            eligible = [r for r in pool if r[method] is not None]
            _evaluation(stats,eligible,method)
        common = [r for r in pool if all(r[m] is not None for m in primary)]
        common_order = {m:_evaluation(common_stats,common,m) for m in primary}
        if len(common)>=2:
            dates["all_method_common_days"]+=1
            dates["all_method_common_rows"]+=len(common)
        for alt in arms:
            if alt in primary and alt not in ("frozen_en","strength10","strength20") and len(common)>=2:
                score_all = all(x[0]["own"] is not None for x in common_order.values())
                for baseline in ("frozen_en","strength10","strength20"):
                    _pair(day,f"common/{alt}/{baseline}",common_order[baseline],common_order[alt],paths,
                          decisions,collect=industry=="XLK" and baseline=="frozen_en",pool_n=len(common),
                          model=alt,number=number,industry=industry,score=score_all)
            for base in ("frozen_en","strength10","strength20"):
                if alt==base:
                    continue
                pair = [r for r in pool if r[base] is not None and r[alt] is not None]
                if len(pair)>=2:
                    base_order, alt_order = (rank.ordering(pair,m) for m in (base,alt))
                    _pair(day,f"paired/{alt}/{base}",base_order,alt_order,paths,decisions,collect=(
                        industry=="XLI" and base=="frozen_en" and alt=="industrial_path"),
                          pool_n=len(pair),model=alt,number=number,industry=industry)
    horizon = {}
    for key, series in paths.items():
        observed = [p for p in series.values() if p["gross"] is not None]
        switches = sum(p["changed"] for p in observed)
        n = len(observed)
        best = {"candidate_dates":len(series), "scored_dates":n,
                "switch_dates":sum(p["changed"] for p in series.values()), "scored_switch_dates":switches,
                "mean_bps":_mean([p["gross"] for p in observed]),
                "upside_bp_per_day":_mean([p["legs"][0]-p["legs"][1] for p in observed]),
                "net_loss_avoided_bp_per_day":_mean([p["legs"][2]-p["legs"][3] for p in observed]),
                "break_even_cost_per_switch_bp":sum(p["gross"] for p in observed)/switches if switches else None,
                "mean_legs_bp":dict(zip(FIELDS,map(_mean,zip(*(p["legs"] for p in observed))),strict=True)) if n else None}
        if industry in ("XLK","XLI") and (key.startswith("common/") and key.endswith("/frozen_en")
                                              or key=="paired/industrial_path/frozen_en"):
            best["sensitivity"] = _sensitivity(series,calendar)
            best["same_count_by_year_random"] = _random(series,PARAMS["random"]["count"],PARAMS["random"]["seed"])
        horizon[key]=best
    keys = [k for k,v in horizon.items() if v["scored_dates"]]
    def aggregate(by):
        return {m:{k:{"dates":len(v),"mean":_mean(v)} for k,v in items.items()} for m,items in by.items()}
    return {"coverage":dict(dates), "available":aggregate(stats), "common":aggregate(common_stats),
            "paired":horizon, "gross_intervals":_bands(paths,keys,calendar,"gross"),
            "upside_intervals":_bands(paths,keys,calendar,"upside")}


def _per_industry(windows, roots, indices):
    output = {n:{} for n in roots}
    for fold, rows in windows.items():
        wanted = indices.get(fold, ())
        if not wanted:
            continue
        for number, result in roots.items():
            file = Path(result)/fold/"calibrated"/"forecasts.jsonl"
            forecasts = storage.read_lines(file)
            for i in wanted:
                row, score = rows[i], forecasts[i]
                if row["sample_id"]!=score["sample_id"]:
                    raise ValueError("Evaluation prediction identity mismatch")
                output[number][row["sample_id"]]=score["methods"]
    return output


def evaluate(windows, roots, calendar, cutoff):
    from . import t3_sector_own_evaluation
    industry_indices = defaultdict(lambda:defaultdict(list))
    grouped = defaultdict(list)
    for name, rows in windows.items():
        for i,row in enumerate(rows):
            if row["industry"]:
                industry_indices[row["industry"]][name].append(i)
                grouped[row["industry"]].append(row)
    decision_evidence, shared_errors, reports = [], [], {}
    for industry, rows in sorted(grouped.items()):
        forecasts = _per_industry(windows,roots,industry_indices[industry])
        own, extra = t3_sector_own_evaluation.evaluate_own(rows,forecasts,calendar,cutoff)
        for e in extra.values():
            shared_errors.extend(e)
        report = reports[industry] = {"own":own}
        for number, scores in forecasts.items():
            report[f"round_{number}_relative"] = _ranking(rows,scores,calendar,industry,number,decision_evidence)
        if industry=="XLY" and hasattr(t3_sector_own_evaluation,"consumer"):
            report["prior_risk_calibration"] = t3_sector_own_evaluation.consumer(rows,forecasts,calendar,cutoff)
    actions, _ = t3_action_refit.evaluate(grouped,calendar,cutoff)
    return ({"sectors":reports,"frozen_action_review":actions,
             "field_evidence":"independent outputs; developmental evidence only; holdings proxy for paired checks"},
            {"paired_selections":decision_evidence,"own_common_downside":shared_errors})
