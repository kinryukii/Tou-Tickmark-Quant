"""Post-hoc same-universe sensitivity analysis. Reuse locked scores, no new estimator or chosen winner."""
from collections import defaultdict
import gc
import numpy as np

from . import (t3_sector_plan as plan,t3_long_compare as paired,t3_long_bank as bank,
               t3_long_metrics as mt,t3_long_read as read,t3_deep as deep,t3_long_runner as runner,
               t3_long_members as members,t3_long_features as features,t3_long_rank as rank,
               t3_long_blend as blend,t3_long_wide as wide)

NAME='common-selection'
RANK=('pairwise','lambdamart','mlp','extra')
LEARN='Pool2Learned_relative'
ARMS=('AB8','rs20','AB34','industry',*RANK,LEARN)
REFERENCES=('AB8','rs20')
PAIRS=tuple((a,b) for b in REFERENCES for a in ARMS if a!=b and (a,b)!=('rs20','AB8'))
RULES=dict(metrics=mt.RULES,methods=ARMS,contrasts=PAIRS,reference=REFERENCES,
    study='additional exploratory diagnostic after observing separate coverage of methods; no retuning',
    support='all nine orderings finite before realized results; choose first on one shared slate then account',
    labels='common observed own result or common relative for all selected names; retain missing observations',
    repetition='uncertainty for fifteen high-cost differences within each group, not across groups or studies',
    sector='long 8 and 34 equal blends, 20-day strength, industry-specific J, four 34-column rankers and learned pool',
    leaves='same plus peer ridge as industry comparator and all four rankers plus learned pool on 34, peer-eligible',
    restriction='do not mix rank scores and return predictions for forecast losses. No selection or promotion')


def design(layout,b,ek,scope):
    inputs={}
    if scope=='sector':
        key,_,r,_=deep.design(layout,b,ek)
        inputs['control']=paired.source(key,r)
        names=list(plan.PRIMARY)
        for tag,module in [('rank',rank),('pool',blend.Pool(layout,b,ek,scope))]:
            key,_,r,_=deep.design(layout,b,ek,module)
            inputs[tag]=paired.source(key,r)
    elif scope=='themes':
        names=sorted(members.verified(layout,b)[1]['mapping'])
        for tag,module in [('features',features),('rank',wide.Full(scope)),('pool',wide.Pool(layout,b,ek))]:
            key,_,r=runner.design(layout,b,module)
            inputs[tag]=paired.source(key,r)
    else:
        raise ValueError('Unknown common comparison')
    return paired.identity(layout,scope,NAME,RULES,inputs,names,
            [__file__,paired.__file__,read.__file__,*mt.DEPS])


def compare(d,g,values):
    if set(values)!=set(ARMS) or g.name==plan.SHORT:
        raise ValueError('Incomplete or unsupported arm set')
    mask=mt.eligible(d,g)
    eligible={k:int((mask&np.isfinite(v)).sum()) for k,v in values.items()}
    shared=mask.copy()
    for s in values.values():
        shared&=np.isfinite(s)
    panel=mt.groups(d,g,values['AB8'],values['rs20'],shared)
    for names in panel.values():
        for entry in names:
            entry.update({k:float(x[entry['idx']]) for k,x in values.items()})
    summary,paths,picks,paired_days=mt.cm.compare(d.days,panel,ARMS,PAIRS)
    metrics=mt.cm.rank_metrics(panel,picks,paired_days)
    for item in metrics.values():
        item.pop('mae_bp',None)
    spread={}
    for key,days in paths.items():
        if [row['date'] for row in days]!=d.days:
            raise ValueError('Changed comparison path')
        spread[key]=np.array([r['net_bps']['high'] if r['date'] in paired_days else np.nan for r in days],float)
        record=summary['delta'][key]
        if int(np.isfinite(spread[key]).sum())!=len(paired_days) or (
           paired_days and not np.isclose(mt.average(spread[key]),record['high'],atol=1e-9,rtol=0)):
            raise ValueError('Unreconciled portfolio paths')
        years=defaultdict(list)
        phases=defaultdict(list)
        for i,row in enumerate(days):
            if row['date'] in paired_days:
                years[row['date'][:4]].append(row)
                phases[i%5].append(row)
        record.update(years={s:mt.cm.stats(v) for s,v in sorted(years.items())},
                      phases={str(j):mt.cm.stats(phases[j]) for j in range(5)})
    for challenger in ARMS[2:]:
        if not np.allclose(spread[challenger+'-AB8']+spread['AB8-rs20'],spread[challenger+'-rs20'],
                           rtol=1e-10,atol=1.e-8,equal_nan=True):
            raise ValueError('Order or turnover depends on comparator')
    if paired_days:
        ranges=mt.bounds(spread)
        for name,r in summary['delta'].items():
            r['lower']=mt.lower(ranges,name)
            r['family_size']=len(PAIRS)
    summary['ranks']=metrics
    summary['eligible']=mt.stats(d,g,mask)
    summary['candidate_rows']=eligible
    summary['all_scores']=int(shared.sum())
    summary['possible']=int((np.bincount(g.day[mask])>=2).sum())
    summary['target']=g.target
    return summary


def execute(layout,b,ek,scope,inputs):
    if scope=='sector':
        ready=deep.panels(layout,b,ek)
        base,roots,manifest=inputs['control']
        ref=read.reference(base,roots,weights=True)
        names=plan.PRIMARY
    else:
        d=bank.Bank(layout,b)
        names=sorted(d.groups['mapping'])
    groups={}
    for n in names:
        if scope=='sector':
            d=deep.Extended(layout,b,ready,n)
        g=d.group(n)
        def stage(tag,fields):
            key,r,manifest=inputs[tag]
            return read.stage(d,g,key,r,fields,weights=True,expected=manifest['groups'][n]['manifest']).values
        base=read.aligned(d,g,ref) if scope=='sector' else stage('features',['AB8','AB34','peer'])
        v=dict(AB8=base['AB8'],AB34=base['AB34'],rs20=g.rs,industry=base['J' if scope=='sector' else 'peer'])
        v.update(stage('rank',RANK))
        v.update(stage('pool',[LEARN]))
        groups[n]=compare(d,g,v)
        print('common horizon',n,groups[n]['days'],groups[n]['paired'],flush=True)
        del g,v,base
        if scope=='sector':
            del d
        gc.collect()
    return dict(scope=scope,groups=groups)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),
                                 lambda inputs:execute(layout,b,ek,scope,inputs),verify)
