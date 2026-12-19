"""Post-coverage attribution with the frozen nine-way peer forecasts. Never refit or replace a missing outcome."""
import gc

import numpy as np

from . import (storage,t3_long_bank as bank,t3_long_compare as paired,t3_long_metrics as mt,
               t3_long_read as read,t3_long_same as same)
from .layout import safe_child

NAME='fund-attribution'
LAYERS=('union','restricted','fund')
VIEWS=('AB8','J')
RULES=dict(method=mt.RULES,source=same.RULES,
     purpose='exploratory after different signs and sizes for pools and ETF intersections, no forecasting changes',
     scopes='all nine themes and 27 filing sets. No retrospective filtering on significance or successful fit',
     steps='8 and 34 equal weights. Full theme on nine-eligible theme, same forecasts on intersection, single ETF on intersection',
     calendar='need at least two common securities. Compute each five-day turnover on the full calendar before requiring all six observed picks',
     change='delta in 34 over 8. Separate eligibility of the candidate slate from replacing scores at unchanged slate',
     stress='within original nine-way comparison, remove the largest gross contributor from candidates and re-rank all nine with all costs. No change to fitting or peer context',
     intervals='paired lower bounds on change in high-cost delta, corrected across ETF registrations for each pre-specified step. No independent test')


def previous(layout,b,ek):
    key,spec,roots,inputs=same.design(layout,b,ek,'themes')
    receipt=storage.read(safe_child(roots['results'],'receipt.json'))
    if receipt!=dict(evaluation=key,protocol_id=spec['protocol_id'],fit_identity=spec['fit_identity'],
               classification='exploratory_development',metrics=paired.li.digest_key(receipt['metrics'])):
        raise ValueError('Changed common-sample evidence')
    return inputs,roots['results'],receipt


def design(layout,b,ek,scope):
    if scope!='themes':
        raise ValueError('No additional sector estimates')
    inputs,_,receipt=previous(layout,b,ek)
    names=sorted(same.members.verified(layout,b)[1]['mapping'])
    return paired.identity(layout,scope,NAME,dict(RULES,parent=storage.digest(receipt)),inputs,names,
                [__file__,same.__file__,paired.__file__,read.__file__,*mt.DEPS])


def panel(d,g,inputs):
    def stage(k,fields):
        key,roots,m=inputs[k]
        return read.stage(d,g,key,roots,fields,expected=m['groups'][g.name]['manifest'],weights=True).values
    x=stage('features',['AB8','AB34','peer'])
    values=dict(AB8=x['AB8'],J=x['AB34'],industry=x['peer'],control=g.rs)
    values.update(stage('rank',same.RANK))
    values.update(stage('pool',[same.LEARN]))
    mask=mt.eligible(d,g)
    for v in values.values():
        mask&=np.isfinite(v)
    groups=mt.groups(d,g,values['J'],values['control'],mask)
    for rows in groups.values():
        for r in rows:
            i=r['idx']
            r.update({k:float(v[i]) for k,v in values.items()})
            r['linked']=(g.decision[i],g.entry[i],g.end[i],int(g.source[i]))
    return groups


def stress(days,groups,target,prior):
    arms=tuple('J' if a=='AB34' else 'control' if a=='rs20' else a for a in same.ARMS)
    result,paths,picks,observed=mt.cm.compare(days,groups,arms,[('J','control'),('AB8','control')])
    if any(result[k]!=prior[k] for k in ('paired','days','names')):
        raise ValueError('Wrong original decision set')
    out={}
    for arm in ('J','AB8'):
        name='AB34' if arm=='J' else arm
        before=prior['delta'][name+'-rs20']
        label=arm+'-control'
        value=result['delta'][label]
        if before['different']!=value['different'] or any(
            (before[k]!=value[k] and (before[k] is None or value[k] is None or
             not np.isclose(before[k],value[k],rtol=0,atol=1e-8))) for k in ('gross','normal','high')):
            raise ValueError('Different costed result')
        if not observed:
            out[name]=dict(paired=0,stats=value,top=None,reranked=None)
            continue
        if arm=='AB8':
            rows={d:[dict(r,J=r['AB8'],AB8=r['J']) for r in v] for d,v in groups.items()}
            pick=dict(picks,J=picks['AB8'],AB8=picks['J'])
        else:
            rows,pick=groups,picks
        a=mt.cm.attribution(days,rows,target,'control',paths[label],pick,observed)
        out[name]=dict(paired=len(observed),stats=value,top=a['most_contributing'],
                    reranked=a['leave_top_out'],leave_year_out=a['leave_year_out'],regimes=a['regimes_ex_post'],
                    gross_components=a['all']['gross_contributions'])
    return dict(observed=len(observed),slots=len(groups),contrasts=out)


def shared(theme,fund):
    union,restricted,local={},{},{}
    for date in sorted(theme.keys() & fund.keys()):
        def keyed(rows):
            values={r['sample_id']:r for r in rows}
            if len(values)!=len(rows) or len({r['asset'] for r in rows})!=len(rows):
                raise ValueError('Repeated stock in eligible slate')
            return values
        a,b=keyed(theme[date]),keyed(fund[date])
        common=sorted(a.keys()&b.keys())
        if len(common)<2:
            continue
        for i in common:
            if any(a[i][k]!=b[i][k] for k in ('linked','asset','rank','benchmark','own_return','y')):
                raise ValueError('Changed member or return basis on common date')
        union[date]=theme[date]
        restricted[date]=[a[i] for i in common]
        local[date]=[b[i] for i in common]
    return union,restricted,local


def contrasts(days,rows):
    """Six selections. Costs on real t-5 positions, not on the sequence of observed responses."""
    if not days or days!=sorted(set(days)) or days[-1]>=paired.li.END:
        raise ValueError('Wrong analysis calendar')
    choices={}
    paths={}
    for k,layer in zip(LAYERS,rows,strict=True):
        for arm in VIEWS:
            view=mt.cm.view(layer,arm)
            choices[k,arm]={d:mt.cm.pick(list(c.values()),arm) for d,c in view.items()}
            paths[k,arm]=view
    slots=set(rows[0])
    if any(set(p)!=slots for p in choices.values()):
        raise ValueError('Different active days')
    observed={d for d in slots if all(p[d].own is not None for p in choices.values()) or
              all(p[d].relative is not None for p in choices.values())}
    series={}
    detail={}
    pairs={k:((k,'J'),(k,'AB8')) for k in LAYERS}
    for arm in VIEWS:
        suffix='34' if arm=='J' else '8'
        pairs['slate'+suffix]=(('restricted',arm),('union',arm))
        pairs['scores'+suffix]=(('fund',arm),('restricted',arm))
    for label,(pos,neg) in pairs.items():
        _,data=mt.ab.compare(days,paths[neg],paths[pos])
        picked=[r for r in data if r['date'] in observed]
        if len(picked)!=len(observed) or any(r['gross_bps'] is None for r in picked):
            raise ValueError('Unresolved date or outcome')
        detail[label]=mt.cm.stats(picked,len(slots))
        series[label]=np.array([r['net_bps']['high'] if r['date'] in observed else np.nan for r in data])
    effects=dict(slate=series['restricted']-series['union'],scores=series['fund']-series['restricted'],
                 total=series['fund']-series['union'])
    for k in ('slate','scores'):
        if not np.allclose(effects[k],series[k+'34']-series[k+'8'],rtol=0,atol=1e-8,equal_nan=True):
            raise ValueError('Incorrect turnover decomposition')
    if not np.allclose(effects['total'],effects['slate']+effects['scores'],rtol=0,atol=1e-8,equal_nan=True):
        raise ValueError('Non-additive ranking decomposition')
    years={}
    for i,d in enumerate(days):
        if d in observed:
            years.setdefault(d[:4],[]).append(i)
    return dict(days=len(slots),paired=len(observed),missing=len(slots)-len(observed),
       first=min(observed,default=None),last=max(observed,default=None),primary=sum(map(len,rows[0].values())),
       common=sum(map(len,rows[1].values())),relative=detail,effects={k:dict(high=mt.average(x),
             annual={y:dict(days=len(ix),high=mt.average(x[ix])) for y,ix in years.items()})
       for k,x in effects.items()}),effects


def execute(layout,b,ek,inputs):
    orig,f,receipt=previous(layout,b,ek)
    if {k:v[0] for k,v in orig.items()}!={k:v[0] for k,v in inputs.items()}:
        raise ValueError('Upstream versions changed')
    prior=storage.read(safe_child(f,'evaluation.json'))
    if storage.digest(prior)!=receipt['metrics']:
        raise ValueError('Common assessment altered')
    d=bank.Bank(layout,b)
    mapping=d.groups['mapping']
    summaries,paths={},{}
    for tag in sorted(set(mapping.values())):
        g=d.leaf(tag)
        ref=panel(d,g,inputs)
        summaries[tag]=dict(theme=tag,stress=stress(d.days,ref,g.target,prior['groups'][tag]))
        for name in sorted(n for n in mapping if n!=tag and mapping[n]==tag):
            if not name.startswith('fund_'):
                raise ValueError('Invalid mapping')
            group=d.leaf(name)
            data=panel(d,group,inputs)
            check=stress(d.days,data,g.target,prior['groups'][name])
            attribution,paths[name]=contrasts(d.days,shared(ref,data))
            summaries[name]=dict(theme=tag,stress=check,attribution=attribution)
            del data,group
        del g,ref
        gc.collect()
        print('fund evidence',tag,len(summaries),flush=True)
    if set(summaries)!=set(mapping) or len(paths)!=27:
        raise ValueError('Incomplete filing comparison')
    for axis in ('slate','scores','total'):
        limits=mt.bounds({k:v[axis] for k,v in paths.items()})
        for k in paths:
            summaries[k]['attribution']['effects'][axis].update(lower=mt.lower(limits,k),family_size=len(paths))
    return dict(scope='themes',groups=summaries)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda v:execute(layout,b,ek,v),verify)
