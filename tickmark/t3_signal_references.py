"""Post-screen check of locally positive own-return forecasters against five common controls."""
import argparse
import csv
from types import SimpleNamespace
import sys

import numpy as np

from . import (storage,pipeline,t3_signal_study as parent,t3_signal_math as sm,t3_signal_models as models,
         t3_signal_brief as brief,t3_signal_publication as pub,t3_long_inputs as li,t3_signal_guide as guide,
         t3_long_metrics as mt,t3_fold_projection as columns)
from .layout import safe_child

PART='references-themes'
CANDIDATES=('slope_own','mixed0_own','mixed1_own','C_own_ridge','pls4_own')
REFS=('AB8','AB34','rs20','peer','own_ridge')
INPUTS={'features':('AB8','AB34','peer'),'structure':('own_ridge',CANDIDATES[0],CANDIDATES[1],CANDIDATES[2],
            CANDIDATES[4]),'joint-calibration':(CANDIDATES[3],)}
RULES=dict(controls=REFS,selected=CANDIDATES,inputs=INPUTS,
        rationale='post hoc, exactly the locally positive selected original-input own-return methods in first daily supplement',
        purpose='assess sensitivity to the control. Same ten forecasts finite before outcome in every theme or fund',
        outcome='all ten choices jointly realized after decisions and costs, no missing replacements, no pooling across ETFs',
        uncertainty='same T3 block envelope, both tails over 25 contrasts per group only, no global selection claim',
        across='report all 36 groups regardless of whether a method had a previous local positive result')


def design(ctx,prior=None):
    job=parent.design(ctx,'models-themes')
    prior=prior or brief.source(ctx)
    proof=pub.require(prior)
    protocol=dict(job.spec['protocol'],design=li.NAME+'-'+parent.NAME+'-'+PART,method=RULES,
         first=prior.uid,receipt=proof)
    spec=dict(job.spec,protocol=protocol,protocol_id=storage.digest(protocol),
        code=[*job.spec['code'],storage.file_hash(__file__),storage.file_hash(guide.__file__)])
    uid=storage.digest(dict(stage='evaluation',spec=spec))
    return SimpleNamespace(**dict(vars(job),part=PART,task='references',spec=spec,uid=uid,prior=prior,
             engine=sys.modules[__name__],root=li.path(ctx.layout,'results',parent.NAME,PART,uid)))


def original(job):
    with safe_child(job.prior.root,'selections.csv').open(encoding='utf-8-sig',newline='') as f:
        labels={(r['组别'],r['方法']) for r in csv.DictReader(f) if r['组别'] in job.mapping
                   and r['输入']=='models' and r['净差证据']=='区间全正' and r['输出量纲']=='own_return'}
    if {arm for _,arm in labels}!=set(CANDIDATES):
        raise ValueError('Prior evidence changed')
    return labels


def check(d,g,v,labels):
    arms=(*CANDIDATES,*REFS)
    if set(v)!=set(arms):
        raise ValueError('Missing common control')
    eligible=mt.eligible(d,g)
    shared=eligible.copy()
    for k in arms:
        shared&=np.isfinite(v[k])
    support=np.flatnonzero(shared)
    n=len(d.days)
    score=np.column_stack([v[k][support] for k in arms])
    day,assets=g.day[support],g.asset[support]
    own,rel=g.own[support],g.y[support]
    pick=sm.choices(n,day,assets,score)
    active=pick[:,0]>=0
    ok=np.zeros(n,bool)
    ok[active]=np.isfinite(own[pick[active]]).all(axis=1)|np.isfinite(rel[pick[active]]).all(axis=1)
    joint=int(ok.sum())
    results=[]
    paths=[]
    for j,name in enumerate(CANDIDATES):
        series=sm.payoffs(n,day,assets,own,rel,score[:,[j,*range(len(CANDIDATES),len(arms))]])
        for key,p in series.items():
            p[~ok]=np.nan
            if np.isfinite(p).sum()!=len(REFS)*joint:
                raise ValueError('Inconsistent realized endpoints')
        for k,ref in enumerate(REFS):
            x=series['high'][:,k]
            a=models.describe(d,x)
            results.append(dict(arm=name,reference=ref,changed=int(np.nansum(series['flip'][:,k])),
                 gross=mt.average(series['gross'][:,k]),normal=mt.average(series['normal'][:,k]),high=a['mean'],
                 selected=(g.name,name) in labels,days=joint,first=a['first'],last=a['last'],years=a['years']))
            paths.append(x)
    for k,r in zip(sm.intervals(np.column_stack(paths)),results,strict=True):
        r['interval']=k
        r['status']=guide.result(joint,r['years'],k,r['changed'])
    for i in range(len(REFS)):
        for j in range(1,len(CANDIDATES)):
            if not np.allclose(paths[j*len(REFS)+i]-paths[j*len(REFS)],paths[i]-paths[0],
                               rtol=0,atol=1.e-8,equal_nan=True):
                raise ValueError('Control depends on alternative')
    return dict(anchor=g.target,eligible=int(eligible.sum()),shared=len(support),slots=int(active.sum()),
            possible=int(np.sum(np.bincount(g.day[eligible])>=2)),days=joint,contrasts=results)


def run(job,names):
    labels=original(job)
    d,inputs,_,_,_=models.inventory(job)
    for name in names:
        g=d.group(name)
        v={'rs20':g.rs}
        for tag,fields in INPUTS.items():
            q=columns.load(d,g,inputs[tag],list(fields),weights=False)
            for k in fields:
                if q.units[k]!=('own_return' if k in (*CANDIDATES,'own_ridge') else 'excess_return'):
                    raise ValueError('Unexpected output unit '+k)
            v.update(q.values)
        yield name,check(d,g,v,labels)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('run','verify'))
    for opt in ('cash-supplement','industry','early','continuous-report','history-report'):
        p.add_argument('--'+opt,type=li.digest_key,required=True)
    a=p.parse_args(argv)
    return parent.execute(design(parent.inputs(pipeline.LAYOUT,a)),a.action=='verify')


if __name__=='__main__':
    main()
