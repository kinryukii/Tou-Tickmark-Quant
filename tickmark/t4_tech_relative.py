"""Direct comparisons on the *same* original equity order across T4 research contexts."""
from argparse import ArgumentParser
from contextlib import contextmanager
from types import SimpleNamespace
import gc
import numpy as np
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_clock as clock,t4_tech_time_rules as rules,t4_tech_views as view,t4_tech_inputs as themes,
               t4_tech_groups as extra,t4_tech_cards as cards,t4_tech_stock as stock,
               t4_wide as w,t4_wide_book as book,t4_wide_bank as b,t4_wide_context as context,
               t4_wide_stats as stats,t4_wide_run as run)
from .resources import JobMeter
from .t4_sector import single_writer

BASIC=('ridge_unrestricted','all34_with_fallback')
METHODS=BASIC+tuple(stock.MATCHED)
POLICY=dict(target='T4',stage='same-order pooled and per-security ridge contrasts at open+29',
    cutoff_exclusive=w.END,clock=clock.POLICY,arms=METHODS,weight=.5,
    evidence='development only, earlier T4 results exposed. No change to parameters, no security selection.',
    rules='Compare an individual stock to its own current training group, and a theme or ETF holdings pool to the historical '
          'industry on the overlapping days only. Membership as of first release. No post hoc model choice.',
    labels='signed cost of the reference minus focal cost in bp, fill of focal minus reference. Same order size and side.',
    operational='unrestricted minute and all34 fallback retain all outcomes and fallback codes. Require evidence for '
                'both decisions, immediate and wait-10 under normal and stress.',
    matched='six views require direct decisions with full execution evidence for both scopes on the identical twelve streams.',
    aggregation=cards.RULE['metrics'],uncertainty=cards.RULE['uncertainty'],
    exclusions='do not compare a fund as a traded asset against constituents or create a sector for an unclassified name',
    multiplicity='all comparisons exploratory. No family-wide inference or deployment claim.')
CODE=('t4_tech_relative','t4_tech_groups','t4_tech_cards','t4_tech_stock','t4_wide_context','t4_wide_book',
      't4_tech_time_rules','t4_wide_run','t4_wide_stats','t4_research_score')


@contextmanager
def provider(cfg,name):
    if name in (view.P,*themes.THEMES):
        with cards.provider(cfg.binding,name,None,None) as result:
            yield result
    else:
        with cards.provider(cfg.key,name,cfg.profile,cfg.serial) as result:
            yield result


def linkage(cfg,name):
    with provider(cfg,name) as (ref,label):
        if max(ref.days)>=w.END or ref.first_minute!=29:
            raise ValueError('Not a current opening scope')
        module,group=(stock,stock.GROUP) if name==view.ALL else (context,'context')
        spec=run.design(module,group,ref,False)
        fit=run.key_for(spec)
        arms=tuple(group+'.'+k for k in spec['protocol']['rule']['arms'])
        cat=SimpleNamespace(fits={group:fit},specs={group:spec},arms=arms)
        series=storage.file_hash(run.locations(fit,label)[0]/'complete.json')
        return SimpleNamespace(name=name,label=label,fit=fit,group=group,cat=cat,links={group:series},
                          identity=dict(original=ref.id,fit=fit,series=series,label=label))


def snapshot(cfg,src,keep=False):
    with provider(cfg,src.name) as (ref,label):
        if src.label!=label or storage.digest(src.identity['original'])!=storage.digest(ref.id):
            raise ValueError('Pooled reference changed')
        bank=b.Bank(ref,label)
        indices=np.flatnonzero((bank.meta['day']>=bank.day0+b.FIRST)&(bank.meta['rank']<=150))
        get=[src.group+'.'+k for k in METHODS]
        starts,codes=extra.columns(bank,src.cat,indices,'paired_scope',src.links,requested=get)
        if len(indices)==0 or np.any(starts[...,:len(BASIC)]<0):
            raise ValueError('Lost operational orders')
        check={k:bank.meta[k][indices] for k in ('row','day','rank','width','asset','feed','daily')}
        return SimpleNamespace(name=src.name,starts=starts,codes=codes,indices=indices,
            calendar=storage.digest([bank.day0,bank.stop,bank.ref.days]),keys=check,bank=bank if keep else None)


def align(small,large,complete):
    if small.calendar!=large.calendar:
        raise ValueError('Different session calendars')
    left=small.keys['row']
    right=large.keys['row']
    if len(np.unique(left))!=len(left) or len(np.unique(right))!=len(right):
        raise ValueError('Repeated original plan')
    _,i,j=np.intersect1d(left,right,assume_unique=True,return_indices=True)
    order=np.argsort(i)
    i,j=i[order],j[order]
    if complete and len(i)!=len(left):
        raise ValueError('Individual comparison cannot drop a group member')
    for k,a in small.keys.items():
        if not np.array_equal(a[i],large.keys[k][j],equal_nan=a.dtype.kind in 'fc'):
            raise ValueError('Canonical T4 order or supply changed: '+k)
    return i,j


def evidence(values,codes,starts):
    count=len(METHODS)
    normal=(np.isfinite(values).all(axis=-1)&(values[...,2:]>=0).all(axis=-1))
    joint=normal[...,-2]&normal[...,-1]
    direct=(starts>=0)&(codes<=1)
    use=normal[...,:2*count]&(starts>=0)
    paired=use[...,:count]&use[...,count:]&joint[...,None]
    restricted=direct[...,:count]&direct[...,count:]&paired
    paired[...,len(BASIC):]=restricted[...,len(BASIC):].all(axis=-1,keepdims=True)
    return paired,direct


def compare(bk,indices,starts,codes,values,focal,reference):
    n=len(METHODS)
    days=bk.meta['day'][indices].astype(int)-bk.day0-b.FIRST
    sessions=bk.stop-bk.day0-b.FIRST
    weights=stats.blocks(sessions)
    paired,direct=evidence(values,codes,starts)
    result=[]
    for k,name in enumerate(METHODS):
        for side in (0,1):
            use=paired[:,:,side,k]
            ix,q,delta=cards.comparison(values[:,:,side,k,:],values[:,:,side,n+k,:],use)
            if k>=len(BASIC) and ((codes[:,:,side,k]>1)|(codes[:,:,side,n+k]>1))[use].any():
                raise ValueError('Fallback reached the direct-only cohort')
            for size in (None,0,1):
                sel=np.ones(len(ix),bool) if size is None else q==size
                row=dict(focal=focal,reference=reference,arm=name,side=w.SIDES[side],
                    support='direct_joint' if k>=len(BASIC) else 'operational',
                    quantity='all' if size is None else str(w.SHARES[size]),
                    plans=len(indices)*(2 if size is None else 1))
                relevant=(ix[sel],q[sel],side)
                direct_x=direct[...,k][relevant]
                direct_y=direct[...,n+k][relevant]
                row.update(focal_direct=int(direct_x.sum()),reference_direct=int(direct_y.sum()),
                           equal_starts=int((starts[...,k][relevant]==starts[...,n+k][relevant]).sum()))
                point=cards.row_summary(row,days[ix[sel]],delta[sel],sessions,weights)[0]
                result.append(point)
    return result


def build(stage,key,source,other,individual,meter):
    bank=source.bank
    left,right=align(source,other,individual)
    if not len(left):
        raise ValueError('No overlapping original stock orders')
    ordered=[(source,left),(other,right)]
    if individual:
        ordered.reverse()
    times=np.concatenate([v.starts[x] for v,x in ordered],axis=-1)
    codes=np.concatenate([v.codes[x] for v,x in ordered],axis=-1)
    ids=source.indices[left]
    # At most 2 x 8 policies. Missing matched signals can reference an already requested anchor only
    # for the lookup, and are masked before constructing any statistic.
    with rules.activate():
        cost=cards.outcomes(bank,ids,np.maximum(times,0),lambda:w.guard(meter))
    cost[...,:-2,:][times<0]=np.nan
    focal,reference=[v.name for v,_ in ordered]
    results=compare(bank,ids,times,codes,cost,focal,reference)
    book.csvfile(stage/'paired.csv',results)
    info=dict(cohort=source.name,focal=focal,reference=reference,
              stock_days=len(left),plans=4*len(left),unmatched_in_cohort=len(source.indices)-len(left),
              names=len(np.unique(source.keys['asset'][left])))
    w.seal(stage,key,coverage=info,clock=clock.POLICY,component='T4')


def execute(key,profile,serial,names,against):
    _,frozen,binding=view.stock_reference(key)
    cfg=SimpleNamespace(key=key,profile=profile,serial=serial,binding=binding)
    individual=against==view.ALL
    if not individual and (against not in w.SECTORS or any(k in w.SECTORS for k in names)):
        raise ValueError('Use the historical industry or the original security')
    if not names or len(set(names))!=len(names):
        raise ValueError('No cohorts or repeated cohorts')
    if any(s not in set(frozen['coverage']).union(themes.THEMES)-{view.ALL,against} for s in names):
        raise ValueError('Wrong comparison universe')
    baseline=linkage(cfg,against)
    other=None
    with threadpool_limits(limits=1):
        for name in names:
            src=linkage(cfg,name)
            if src.fit==baseline.fit:
                raise ValueError('Repeated fits')
            spec=dict(protocol=POLICY,protocol_id=storage.digest(POLICY),weight=.5,
                      input=dict(index=key,binding=binding,cohort=src.identity,against=baseline.identity),
                      fit_identity={name:src.fit,against:baseline.fit},code=w.pipeline._implementation(*CODE))
            meter=JobMeter()
            with study.track(w.scope(),'evaluation',spec,planned_fit=src.fit,weight=.5) as trial:
                dest=w.path('results','cards',trial.key)
                w.emit('paired_start',attempt=trial.attempt,cohort=name,against=against)
                with single_writer(w.path('training','locks',trial.key,'paired')):
                    if other is None and not dest.is_dir():
                        other=snapshot(cfg,baseline)
                        w.guard(meter)
                    made=storage.publish(dest,lambda tmp:build(tmp,trial.key,snapshot(cfg,src,True),other,individual,meter))
                    m=w.verify(dest,trial.key)
                gc.collect()
                trial.result=dict(report=trial.key,coverage=m['coverage'],subject=name,group='paired_scope',
                    new_fits=0,new_bytes=storage.tree_bytes(dest) if made else 0,resources=w.guard(meter))
                w.emit('paired_end',attempt=trial.attempt,name=name,report=trial.key,added=trial.result['new_bytes'],
                       coverage=m['coverage'])


if __name__=='__main__':
    p=ArgumentParser()
    for k in ('index','profile','serial'):
        p.add_argument(k)
    p.add_argument('cohorts',nargs='+')
    p.add_argument('--against',default=view.ALL)
    args=p.parse_args()
    execute(args.index,args.profile,args.serial,args.cohorts,args.against)
