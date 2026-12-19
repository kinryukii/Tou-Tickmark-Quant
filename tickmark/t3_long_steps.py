"""After separate pair results, reconcile two increments on identical dates and test security concentration."""
import gc
from collections import defaultdict

import numpy as np

from . import (t3_long_bank as bank,t3_long_compare as paired,t3_long_features as features,
               t3_long_metrics as mt,t3_long_members as members,t3_long_read as read,
               t3_long_runner as runner)

NAME='context-steps'
ARMS=('local','fund','peer')
PAIRS=(('fund','local'),('peer','fund'),('peer','local'))
EXCLUDE='67066G104'
CONFIG=dict(metrics=mt.RULES,methods=ARMS,pairs=PAIRS,features=features.peer.ARMS,
    study='post-exposure decomposition of 5/10/14 ridge after pairwise results. No refit or choice of winners',
    roster='same screened rows, trade rank, targets, terminal date and all three picks observable after selection',
    gross='per day, verify 14-5 equals (10-5) plus (14-10). Reconcile both cost assumptions and gross.',
    check='exclude one security before ranking across all groups, require two remaining competitors. Keep training and peer variables unchanged',
    exclude=EXCLUDE,reason='predefined single-security sensitivity check on exposed development history',
    uncertainty='one high-cost contrast at a time across 9 themes or 27 funds. No cross-study or exclusion inference')


def design(layout,b,ek,scope):
    if scope!='themes':
        raise ValueError('Not a peer cohort')
    key,_,roots=runner.design(layout,b,features)
    inputs={'features':paired.source(key,roots)}
    names=sorted(members.verified(layout,b)[1]['mapping'])
    return paired.identity(layout,scope,NAME,CONFIG,inputs,names,
            [__file__,paired.__file__,read.__file__,*mt.DEPS])


def matched(d,panel):
    result,paths,_,days=mt.cm.compare(d.days,panel,ARMS,PAIRS)
    values={}
    for label,rows in paths.items():
        if [row['date'] for row in rows]!=d.days:
            raise ValueError('Unexpected session ordering')
        triplet=np.array([[r['gross_bps'],r['net_bps']['normal'],r['net_bps']['high']]
                          if r['date'] in days else [np.nan]*3 for r in rows],dtype=float)
        if np.isinf(triplet).any() or not np.all(np.isfinite(triplet).sum(axis=0)==len(days)):
            raise ValueError('Incomplete joint comparison')
        v=result['delta'][label]
        if days and not np.allclose(np.nanmean(triplet,axis=0),[v[k] for k in ('gross','normal','high')],
                                rtol=0,atol=1.e-8):
            raise ValueError('Inconsistent joint day counts')
        values[label]=triplet
    if not np.allclose(values['fund-local']+values['peer-fund'],values['peer-local'],
                       rtol=0,atol=1.e-8,equal_nan=True):
        raise ValueError('Inconsistent picks or turnover across steps')
    result.update(first_result=min(days,default=None),last_result=max(days,default=None))
    return result,{k:v[:,2] for k,v in values.items()}


def compare(d,g,pred):
    valid=mt.eligible(d,g)
    if set(pred)!=set(ARMS) or any(not np.array_equal(np.isfinite(v),np.isfinite(pred['local']))
                                 or np.isinf(v).any() for v in pred.values()):
        raise ValueError('Inputs did not share the original scoring cohort')
    rows=mt.groups(d,g,pred['local'],pred['peer'],valid)
    for stocks in rows.values():
        for r in stocks:
            for arm,x in pred.items():
                r[arm]=float(x[r['idx']])
    result,paths=matched(d,rows)
    exposures=sum(any(r['asset']==EXCLUDE for r in stocks) for stocks in rows.values())
    if exposures:
        checked=mt.cm.support(rows,ARMS,exclude=EXCLUDE)
        if any(r['asset']==EXCLUDE for stocks in checked.values() for r in stocks):
            raise ValueError('Exclusion did not apply')
        removed,_=matched(d,checked)
        if removed['days']>result['days']:
            raise ValueError('Larger candidate set after exclusion')
    else:
        removed=None
    for label,path in paths.items():
        phase={};years=defaultdict(list)
        for day,v in zip(d.days,path,strict=True):
            if np.isfinite(v):
                years[day[:4]].append(v)
        for i in range(5):
            phase[str(i)]=mt.average(path[i::5])
        result['delta'][label].update(years={k:mt.average(np.array(v)) for k,v in sorted(years.items())},phase=phase)
    result.update(anchor=g.target,exposures=exposures,removed=removed)
    return result,paths


def execute(layout,b,inputs):
    d=bank.Bank(layout,b)
    key,roots,manifest=inputs['features']
    groups={}
    paths={}
    for name in sorted(d.groups['mapping']):
        g=d.leaf(name)
        forecasts=read.stage(d,g,key,roots,ARMS,weights=True,expected=manifest['groups'][name]['manifest'])
        if any(v!='excess_return' for v in forecasts.units.values()):
            raise ValueError('Wrong score units')
        groups[name],paths[name]=compare(d,g,forecasts.values)
        del forecasts,g
        gc.collect()
    for fund,expected in [(False,9),(True,27)]:
        family=[n for n in groups if n.startswith('fund_')==fund]
        if len(family)!=expected:
            raise ValueError('Changed peer families')
        for a,b0 in PAIRS:
            contrast=a+'-'+b0
            bounds=mt.bounds({n:paths[n][contrast] for n in family})
            for n in family:
                groups[n]['delta'][contrast].update(lower=mt.lower(bounds,n),family_size=expected)
    return dict(scope='themes',groups=groups)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda v:execute(layout,b,v),verify)
