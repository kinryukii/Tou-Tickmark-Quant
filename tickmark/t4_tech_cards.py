"""Per-security attribution of fixed T4 policies. No use of results for model or parameter selection."""
from argparse import ArgumentParser
from contextlib import contextmanager
import gc
import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_tech_train as complete,t4_tech_stock as stock,t4_tech_views as view,
               t4_tech_open_bank as early,t4_tech_universe as universe,t4_wide as w,t4_wide_run as run,
               t4_wide_stats as stats,t4_wide_bank as b,t4_wide_book as book,t4_wide_two as two)
from .resources import JobMeter
from .t4_sector import single_writer

METHODS=dict(intraday=('r2_realtime',),individual=('ridge_unrestricted',stock.ALL,stock.LOCAL))
RULE=dict(target='T4',stage='fixed-policy attribution by original security and side',cutoff_exclusive=w.END,
    question='did the fixed stock policy or 108 R2 improve cost while retaining fills? Attribute coverage per issuer.',
    clocks=universe.clock.POLICY,actions=METHODS,references=stats.BOTH,source='committed, chronological OOF; terminal never graded',
    scope='all original 10 and 1000 share buy/sell instructions at rank <= 150. No survivor screen.',
    unit='paired basis points saved, fill fraction difference on identical actions. Positive favors model.',
    support='same model, immediate, delay ten and both execution scenarios jointly observed. Include operational fallback. Show direct use separately.',
    metrics='equal weight per exchange day. Repeated eligible securities kept once per group. Overlaps across groups never pooled.',
    uncertainty='fixed calendar five-session moving blocks and 400 draws, marginal 95 percent intervals. Per-issuer summaries descriptive.',
    interpretation='exploratory historical development only. No new screening, no parameter selection or independent evidence.')
CODE=('t4_tech_cards','t4_tech_stock','t4_wide_run','t4_wide_book','t4_wide_stats','t4_research_score')


@contextmanager
def provider(key,name,profile,serial):
    if name in early.UNIVERSES:
        if profile or serial:
            raise ValueError('Original early core cannot accept a second binding')
        with early.provider(key,name) as (tape,ref,_):
            yield ref,universe.P
    else:
        with complete.model_scope(key,profile,serial,name) as (_,ref,_,_):
            yield ref,name


def choose(ref,label,group):
    if group not in METHODS or (group==stock.GROUP)!=(label==view.ALL) or ref.first_minute!=29:
        raise ValueError('Wrong policy domain')
    module=two if group=='intraday' else stock
    design=run.design(module,group,ref,False)
    fit=run.key_for(design)
    fitdir,oof=run.locations(fit,label)
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,fit_identity={group:fit},
              upstream=dict(ref=ref.id,series=storage.file_hash(fitdir/'complete.json')),code=w.pipeline._implementation(*CODE))
    return spec,fit,fitdir,oof


def decisions(bk,inputs,group,ids):
    spec,fit,root,oof=inputs
    link=storage.read(root/'complete.json')
    times=bk.folds()
    age=storage.digest(bk.commits)
    previous=None
    if (age!=link['source'] or fit!=link['design'] or bk.sector!=link['sector'] or
            len(times)!=len(link['folds']) or storage.file_hash(root/'complete.json')!=spec['upstream']['series']):
        raise ValueError('Wrong group, folds or benchmark identity')
    arms=METHODS[group]
    starts=np.full((len(ids),2,2,len(arms)),-1,np.int16)
    reasons=np.full(starts.shape,6,np.int8)
    fields=[link['arms'].index(x) for x in arms]
    seen=0
    for i,(date,batch) in enumerate(zip(times,link['folds'],strict=True)):
        stamp=batch[0]
        expected=bk.name(date) if date!=bk.stop else 'terminal'
        meta=storage.read(root/stamp/'manifest.json')
        a=meta['info']
        if (expected!=stamp or storage.file_hash(root/stamp/'manifest.json')!=batch[1] or a['previous']!=previous
            or a['inputs']!=age or a['study']!=fit or a['sector']!=bk.sector or a['origin']!=date
            or a['cutoff_ns']!=bk.cutoff(date)):
            raise ValueError('Wrong fitted order origin')
        previous=storage.digest(batch)
        if date==bk.stop:
            if len(batch)!=2:
                raise ValueError('In-sample terminal scores')
            continue
        manifest=storage.read(oof/stamp/'manifest.json')
        if (storage.file_hash(oof/stamp/'manifest.json')!=batch[2] or manifest['fit']!=batch[1]
            or manifest['arms']!=link['arms'] or manifest['id']!=meta['id']):
            raise ValueError('Wrong forecast link')
        chunk=bk.dates(date,times[i+1])
        if len(chunk)!=manifest['rows']:
            raise ValueError('Wrong forward bounds')
        if not len(chunk):
            continue
        ff=run.read_output(oof/stamp,('day','row','start','reason'))
        if any(not np.array_equal(ff[k],bk.meta[k][chunk]) for k in ('row','day')):
            raise ValueError('Misaligned order labels')
        mask=bk.meta['rank'][chunk]<=150
        count=int(mask.sum())
        end=seen+count
        if not np.array_equal(ids[seen:end],chunk[mask]):
            raise ValueError('Roster denominator changed')
        starts[seen:end]=ff['start'][mask][...,fields]
        reasons[seen:end]=ff['reason'][mask][...,fields]
        seen=end
    if (seen!=len(ids) or np.any(starts<0) or np.any(starts>=bk.meta['width'][ids,None,None,None])
            or (reasons==6).any()):
        raise ValueError('Unassigned ordinary instruction')
    return starts,reasons


def outcomes(bk,ids,starts,guard):
    # Only a RAM view of the distinct starts. Existing per-order decisions and paths are the durable evidence.
    count=starts.shape[-1]+2
    values=np.empty((len(ids),2,2,count,4),dtype='f8')
    for lo in range(0,len(ids),96):
        if lo%960==0:
            guard()
        part=slice(lo,lo+96)
        tape=bk.load(ids[part],fields=('paths',))
        k=len(tape['row'])
        actions=np.empty((k,2,2,count),dtype='i2')
        actions[:,:,:,:-2]=starts[part]
        actions[:,:,:,-2]=0
        actions[:,:,:,-1]=10
        plan,idx,data,where=book.lookup(actions.reshape(4*k,count),tape['paths'].reshape(4*k,2,b.WIDTH,2))
        if np.any(where<0) or not np.array_equal(plan[where],np.broadcast_to(np.arange(4*k)[:,None],where.shape)):
            raise ValueError('Unexpected event index')
        if not np.array_equal(idx[where],actions.reshape(4*k,count)):
            raise ValueError('Start time mismatch')
        value=data.transpose(0,2,1).reshape(-1,4)[where]
        if np.any(np.isfinite(value[...,:2])&~(value[...,2:]>=0)):
            raise ValueError('Missing proof of execution')
        values[part]=value.reshape(k,2,2,count,4)
    return values


def comparison(model,base,usable):
    first,last=np.nonzero(usable)
    a=model[first,last]
    ref=base[first,last]
    change=(ref-a)*np.array([1.,1.,-1.,-1.])
    if not np.isfinite(change).all():
        raise ValueError('Invalid paired economics')
    return first,last,change


def row_summary(keys,day,delta,nd,weights=None):
    count,sums=stats.combine(day,delta,nd)
    # An empty weighted bincount can return integers. Keep empty comparisons float64,
    # so their bootstrap estimates stay missing while the orders count stays zero.
    sums=np.asarray(sums,dtype=np.float64)
    record=dict(**keys,**stats.paired_measures(count,sums))
    record['enough']=record['orders']>=stats.MIN_PLANS and record['days']>=stats.MIN_DAYS
    if weights is not None:
        _,draws=stats.bootstrap(np.vstack((count,sums))[None,:,:],weights)
        stats.bounds(record,draws[0])
    return record,count,sums


def aggregate(bk,ids,values,starts,reasons,group,name):
    days=bk.meta['day'][ids].astype(int)-bk.day0-b.FIRST
    dates=bk.ref.days[bk.day0+b.FIRST:bk.stop]
    years=np.array([int(x[:4]) for x in dates])
    assets=bk.meta['asset'][ids]
    if days.min()<0 or days.max()>=len(dates):
        raise ValueError('Outside scoring calendar')
    tags=list(stock.groups(assets))
    if any(np.any(np.diff(days[i])<=0) for _,i in tags):
        raise ValueError('Repeated security or out-of-order day')
    nd=len(dates)
    weights=stats.blocks(nd)
    full=np.isfinite(values).all(axis=-1)&(values[...,2:]>=0).all(axis=-1)
    joint=full[..., -2]&full[..., -1]
    summary=[]
    per_name=[]
    annual=[]
    for ai,arm in enumerate(METHODS[group]):
        for side in (0,1):
            can=joint[:,:,side]&full[:,:,side,ai]
            observed=values[:,:,side,ai,:]
            direct=reasons[:,:,side,ai]<=1
            for j,reference in enumerate(stats.BOTH):
                at,q,delta=comparison(observed,values[:,:,side,j-2,:],can)
                base=dict(name=name,arm=arm,side=w.SIDES[side],reference=reference)
                for size in (None,0,1):
                    choose=np.ones(len(at),bool) if size is None else q==size
                    active=np.array([0,1]) if size is None else np.array([size])
                    n=len(ids)*len(active)
                    detail=dict(base,quantity='all' if size is None else str(w.SHARES[size]),plans=n,
                         direct=int(direct[:,active].sum()),first_decision=int((starts[:,active,side,ai]==0).sum()),
                         prior34=int(np.isfinite(bk.meta['daily'][ids]).all(axis=1).sum())*len(active))
                    record,counts,sums=row_summary(detail,days[at[choose]],delta[choose],nd,weights)
                    record['missing_evidence']=n-record['orders']
                    record['paired_direct']=int(direct[at[choose],q[choose]].sum())
                    summary.append(record)
                    if size is not None:
                        continue
                    for year in np.unique(years):
                        mask=years==year
                        annual.append(dict(base,year=int(year),plans=int(np.isin(days,np.flatnonzero(mask)).sum())*2,
                                             **stats.paired_measures(counts[mask],sums[:,mask])))
                # Each asset has at most one day row. Sum its two quantity plans before giving dates equal weight.
                raw=np.zeros((len(days),2,4),float)
                raw[at,q]=delta
                daily=raw.sum(axis=1)
                possible=can.sum(axis=1)
                for symbol,ix in tags:
                    ns=possible[ix]
                    comp=stats.paired_measures(ns,daily[ix].T)
                    per_name.append(dict(base,asset=symbol,plans=len(ix)*2,direct=int(direct[ix].sum()),
                        paired_direct=int((direct[ix]&can[ix]).sum()),records=len(ix),
                        first=dates[days[ix[0]]],last=dates[days[ix[-1]]],**comp,
                        enough=comp['days']>=stats.MIN_DAYS and comp['orders']>=stats.MIN_PLANS))
    return summary,per_name,annual


def build(stage,identity,inputs,bk,name,group,meter):
    ids=np.flatnonzero((bk.meta['day']>=bk.day0+b.FIRST)&(bk.meta['rank']<=150))
    if not len(ids):
        raise ValueError('No eligible stock plans')
    starts,reasons=decisions(bk,inputs,group,ids)
    values=outcomes(bk,ids,starts,lambda:w.guard(meter))
    parts=aggregate(bk,ids,values,starts,reasons,group,name)
    for f,records in zip(('policy','issuers','years'),parts,strict=True):
        book.csvfile(stage/(f+'.csv'),records)
    coverage=dict(stock_days=len(ids),plans=len(ids)*4,tickers=len(set(bk.meta['asset'][ids])))
    w.seal(stage,identity,name=name,group=group,coverage=coverage,fit=inputs[1],
           series=inputs[0]['upstream']['series'],policies=list(METHODS[group]),clock=universe.clock.POLICY)


def execute(key,name,group,profile=None,serial=None):
    with provider(key,name,profile,serial) as (ref,label),threadpool_limits(limits=1):
        inputs=choose(ref,label,group)
        spec,fit,root,oof=inputs
        meter=JobMeter()
        with study.track(w.scope(),'evaluation',spec,planned_fit=fit,weight=.5) as trial:
            w.emit('attribution',attempt=trial.attempt,subject=name,group=group,identity=trial.key)
            dest=w.path('results','cards',trial.key)
            with single_writer(w.path('training','locks',trial.key,'attribution')):
                def publish(stage):
                    bk=b.Bank(ref,label)
                    build(stage,trial.key,inputs,bk,name,group,meter)
                made=storage.publish(dest,publish)
                report=w.verify(dest,trial.key)
                if report['fit']!=fit or report['series']!=storage.file_hash(root/'complete.json'):
                    raise ValueError('Forecasts replaced since evaluation')
            gc.collect()
            trial.result=dict(report=trial.key,coverage=report['coverage'],group=group,subject=name,
                  new_fits=0,new_bytes=storage.tree_bytes(dest) if made else 0,resources=w.guard(meter))
            w.emit('attribution_end',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('key')
    p.add_argument('subject',nargs='+')
    p.add_argument('--group',choices=tuple(METHODS),default='intraday')
    p.add_argument('--profile')
    p.add_argument('--serial')
    args=p.parse_args()
    for name in args.subject:
        execute(args.key,name,args.group,args.profile,args.serial)
