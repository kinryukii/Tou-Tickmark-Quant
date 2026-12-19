"""Decision-time pairing, daily weights and original T3 five-session selection accounting."""
from collections import defaultdict

import numpy as np

from . import (storage,t3_long_inputs as li,t3_long_bank as bank,t3_rff_evaluation as interval,
               t3_sector_plan as plan,t3_common_ab as ab,t3_sector_compare as cm)

RULES=dict(cutoff_exclusive=li.END,targets='own and relative not interchangeable for error',
    pairs='same timestamp, security, candidate screen, horizon and realized target for paired forecast errors',
    choices='at least two scoreable names before observing outcomes, top 150 only, no replacement or shadow positions',
    weights='each date equal, then equal observed stocks. Clock aggregates average available clock effects per date first',
    gains='reference minus challenger MAE in bp. Top delta challenger minus reference in bp, gross and net',
    selection=interval.EVALUATION_PROTOCOL,uncertainty=dict(blocks=interval.BLOCK_DAYS,reps=interval.REPLICATES,
    family='one endpoint x fixed cohort list, missing calendar observations stay absent, one-sided 95% Bonferroni lower by family'),
    interpretation='exposed exploratory development. No independent test, global selection claim or trading recommendation')
DEPS=(__file__,cm.__file__,ab.__file__,interval.__file__,plan.__file__,bank.__file__)


def eligible(d,g):
    use=g.trade & g.fit & ~g.shadow & (g.day>=d.starts[0])
    if np.any(use & (g.rank>bank.RANK)) or d.days[-1]>=li.END:
        raise ValueError('Off-grid forecast or invalid rank')
    return use


def number(v):
    return float(v) if np.isfinite(v) else None


def present(a):
    return [float(x) if np.isfinite(x) else None for x in a]


def average(a):
    n=np.isfinite(a).sum()
    return float(np.nansum(a)/n) if n else None


def dates(day,values,n):
    if not np.isfinite(values).all() or np.any(day<0) or np.any(day>=n):
        raise ValueError('Daily aggregate contains an invalid input')
    size=np.bincount(day,minlength=n)
    return np.divide(np.bincount(day,weights=values,minlength=n),size,out=np.full(n,np.nan),where=size>0)


def stats(d,g,mask):
    ix=np.flatnonzero(mask)
    if not len(ix):
        return dict(rows=0,days=0,first=None,last=None)
    return dict(rows=len(ix),days=len(np.unique(g.day[ix])),first=d.days[g.day[ix[0]]],last=d.days[g.day[ix[-1]]])


def point(d,g,value,actual,mask):
    use=mask & np.isfinite(value)
    paired=use & np.isfinite(actual)
    result=stats(d,g,paired)
    delta=(value[paired]-actual[paired])*10000
    def mean(v):
        return average(dates(g.day[paired],v,len(d.days)))
    mse=mean(delta*delta)
    result.update(scored=int(use.sum()),missing_y=int((use&~paired).sum()),mae=mean(np.abs(delta)),
                  bias=mean(delta),rmse=float(np.sqrt(mse)) if mse is not None else None)
    return result


def errors(d,g,a,b,actual,mask):
    shared=mask&np.isfinite(a)&np.isfinite(b)
    ix=np.flatnonzero(shared&np.isfinite(actual))
    da=np.abs(a[ix]-actual[ix])*10000
    db=np.abs(b[ix]-actual[ix])*10000
    def agg(values):
        return dates(g.day[ix],values,len(d.days))
    path=agg(db-da)
    r=stats(d,g,shared&np.isfinite(actual))
    r.update(common=int(shared.sum()),candidate_mae=average(agg(da)),reference_mae=average(agg(db)),
             gain=average(path),observed_fraction=len(ix)/int(shared.sum()) if shared.any() else None)
    return r,path


def groups(d,g,a,b,mask):
    shared=mask&np.isfinite(a)&np.isfinite(b)
    many=np.bincount(g.day[shared],minlength=len(d.days))>=2
    use=shared&many[g.day]
    v=(g.x['peer'][:,bank.PEER.index('vol_20')] if g.kind=='leaf' else
       g.x['base'][:,plan.BASE.index('volatility_20')] if 'base' in g.x else np.full(len(g.ids),np.nan))
    rows=defaultdict(list)
    for i in np.flatnonzero(use):
        rows[d.days[g.day[i]]].append(dict(asset=str(g.asset[i]),rank=int(g.rank[i]),benchmark=g.target,
            sample_id=str(g.ids[i]),own_return=number(g.own[i]),y=number(g.y[i]),vol=number(v[i]),
            J=float(a[i]),control=float(b[i]),idx=int(i)))
    return rows


def selection(d,g,a,b,mask,*,attribute=False,rank=False,keep=False,parent=None):
    matched=groups(d,g,a,b,mask)
    detail,paths,picks,paired=cm.compare(d.days,matched,('J','control'),[('J','control')])
    rows=paths['J-control']
    result=detail['delta']['J-control']
    result.update({k:detail[k] for k in ('names','missing','first','last')})
    result['possible']=int((np.bincount(g.day[mask])>=2).sum())
    result['coverage']=detail['days']/result['possible'] if result['possible'] else None
    if matched and rank:
        result['ranking']=cm.rank_metrics(matched,picks,paired)
        # A unitless ranking score is never a return forecast. Errors have their own paired mask.
        for v in result['ranking'].values():
            v.pop('mae_bp',None)
    if matched and attribute:
        result['attribution']=cm.attribution(d.days,matched,g.target,'control',rows,picks,paired)
    series=np.full(len(d.days),np.nan)
    records=[]
    split=[]
    for j,v in enumerate(rows):
        today=v['date']
        if today not in matched:
            continue
        if today in paired:
            series[j]=v['net_bps']['high']
        if parent is not None or keep:
            a,b=picks['J'][today],picks['control'][today]
            if parent is not None and today in paired:
                i=next(r['idx'] for r in matched[today] if r['asset']==a.asset)
                if np.isfinite(g.y[i]) and np.isfinite(parent[i]):
                    split.append((g.y[i],parent[i]-g.y[i],parent[i]))
            if keep:
                records.append(dict(day=today,eligible=len(matched[today]),candidate=a.asset,reference=b.asset,
                        paired=today in paired,gross=v['gross_bps'],normal=v['net_bps']['normal'],high=number(series[j])))
    if parent is not None:
        z=dict(rows=len(split))
        if split:
            x,y,w=np.mean(np.asarray(split)*10000,axis=0)
            if not np.isclose(x+y,w,atol=1e-8):
                raise ValueError('Parent decomposition failed')
            z.update(stock_minus_fund=float(x),fund_minus_parent=float(y),stock_minus_parent=float(w))
        result['decomposition']=z
    if int(np.isfinite(series).sum())!=detail['paired'] or (detail['paired'] and
        not np.isclose(result['high'],average(series),atol=1e-10)):
        raise ValueError('Turnover reconciliation mismatch')
    return result,series,records


def bounds(series):
    family=list(series)
    if not family:
        raise ValueError('Empty inference family')
    values=np.column_stack([series[k] for k in family])
    if np.isinf(values).any():
        raise ValueError('Nonfinite paired endpoint')
    return interval._block_confidence(values,family,interval.REPLICATES)


def lower(intervals,name):
    return {k:v[name]['lower_95pct_one_sided_familywise_bps'] for k,v in intervals.items()}


def finish(values,manifest,roots,stage):
    """Publish separate immutable evaluation and audit receipts; fail if rerun produces different outputs."""
    key=manifest['evaluation']
    report=dict(**manifest,metrics=storage.digest(values))
    dst=roots['results']
    def write(tmp):
        storage.write(tmp/'evaluation.json',values)
        storage.write(tmp/'receipt.json',report)
    if not stage:
        storage.publish(dst,write)
    if (storage.digest(storage.read(dst/'receipt.json'))!=storage.digest(report)
            or storage.digest(storage.read(dst/'evaluation.json'))!=report['metrics']):
        raise ValueError('Changed evaluation receipt '+key)
    return report
