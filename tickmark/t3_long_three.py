"""A stricter intersection of the original 8, adapted 32, and enhanced 34 histogram-tree picks."""
import numpy as np

from . import t3_long_metrics as mt,t3_long_inputs as li

PAIRS=('H32-H8','H34-H8','H34-H32')
COSTS=('gross','normal','high')
RULE=dict(method='histogram boosting, identical training support and predictions from paired-controls',
          selection='never choose again. Require all three existing selections observable after their original costs',
          status='additional exposed development diagnostic following unequal pairwise outcome counts',
          pairs=PAIRS,metrics=mt.RULES,blocks='synchronized by session with original missing calendar days',
          intervals='for high costs only. Within each group, Bonferroni on three pairs in two directions',
          losses='paired full stock sample. Cannot subtract the two table means before intersecting their dates')


def agree(a,b):
    if a is None or b is None:
        return a is None and b is None
    return np.isclose(a,b,rtol=0,atol=1.e-8)


def common(dates,contrasts):
    base,other,bridge=[contrasts[k] for k in PAIRS]
    ref=base['error']
    for entry in (other,bridge):
        if any(ref[k]!=entry['error'][k] for k in ('rows','days','first','last','common')):
            raise ValueError('Inconsistent error denominator')
    if not (agree(ref['reference_mae'],other['error']['reference_mae'])
        and agree(ref['candidate_mae'],bridge['error']['reference_mae'])
        and agree(other['error']['candidate_mae'],bridge['error']['candidate_mae'])):
        raise ValueError('Methods do not share training and forecast coverage')
    a,b=other['picks'],bridge['picks']
    if any(len(a)!=c['top']['slots'] for c in (base,other,bridge)) or len(a)!=len(b):
        raise ValueError('Inconsistent decisions')
    location={s:i for i,s in enumerate(dates)}
    if sorted(location)!=dates or dates[-1]>=li.END:
        raise ValueError('Changed calendar')
    for picks,entry in ((a,other),(b,bridge)):
        rows=[v for v in picks if v['paired']]
        if len(rows)!=entry['top']['days'] or any(
              not agree(mt.average(np.asarray([r[k] for r in rows],float)),entry['top'][k]) for k in COSTS):
            raise ValueError('Source deltas changed')
    ix=-1
    names=0
    changed=np.zeros(3,dtype=int)
    amounts=np.full((len(dates),3,3),np.nan)
    for x,y in zip(a,b,strict=True):
        if (any(x[k]!=y[k] for k in ('day','eligible','candidate')) or x['eligible']<2
                or x['day'] not in location or ix>=location[x['day']]):
            raise ValueError('Prior ordering or roster changed')
        ix=location[x['day']]
        names+=x['eligible']
        if not (x['paired'] and y['paired']):
            continue
        vx=np.asarray([x[k] for k in COSTS],float)
        vy=np.asarray([y[k] for k in COSTS],float)
        if not (np.isfinite(vx).all() and np.isfinite(vy).all()):
            raise ValueError('Missing costs for an observed day')
        amounts[ix]=[vx-vy,vx,vy]
        changed+=[x['reference']!=y['reference'],x['candidate']!=x['reference'],y['candidate']!=y['reference']]
    present=np.flatnonzero(np.isfinite(amounts[:,0,2]))
    if len(present)>base['top']['days']:
        raise ValueError('More triplets than pairs')
    for j,c in enumerate((base,other,bridge)):
        if len(present)!=c['top']['days']:
            continue
        if any(not agree(mt.average(amounts[:,j,i]),c['top'][k]) for i,k in enumerate(COSTS)):
            raise ValueError('Wrong sign or turnover basis')
    results={}
    for j,k in enumerate(PAIRS):
        e=contrasts[k]['error']
        results[k]=dict(rows=e['rows'],mae=e['candidate_mae'],reference_mae=e['reference_mae'],
                      pair_days=contrasts[k]['top']['days'],different=int(changed[j]),
                      **{cost:mt.average(amounts[:,j,i]) for i,cost in enumerate(COSTS)})
    seen=len(present)
    summary=dict(days=seen,slots=len(a),missing=len(a)-seen,names=names,results=results,
                 first=dates[present[0]] if seen else None,last=dates[present[-1]] if seen else None)
    return summary,{k:amounts[:,j,2] for j,k in enumerate(PAIRS)}


def compare(dates,contrasts):
    summary,paths=common(dates,contrasts)
    if not summary['days']:
        return summary
    bounds=mt.bounds({**paths,**{'inverse_'+k:-v for k,v in paths.items()}})
    for pair,stats in summary['results'].items():
        low=mt.lower(bounds,pair)
        high=mt.lower(bounds,'inverse_'+pair)
        stats['lower']=low
        stats['upper']={k:(-v if v is not None else None) for k,v in high.items()}
    return summary


def rows(groups):
    for n,s in groups.items():
        for name,r in s['results'].items():
            intervals=[]
            for j in (5,20,40):
                for k in ('lower','upper'):
                    intervals.append(r.get(k,{}).get(str(j),r.get(k,{}).get(j)))
            yield [n,name,r['rows'],r['mae'],r['reference_mae'],s['names'],s['slots'],r['pair_days'],
                   s['days'],s['missing'],s['first'],s['last'],r['different'],r['gross'],r['normal'],r['high'],*intervals]


HEADER=('分组 比较 误差共同行 候选MAE 基准MAE 共同候选行 共同决策日 两两结果日 三版结果日 至少一版缺失日 '
        '首个共同结果日 末个共同结果日 不同首选日 毛差 常规净差 高成本净差 下限5 上限5 下限20 上限20 下限40 上限40')
