"""Equal-date T4 economics. One original plan is the unit of all comparisons."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import gc

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_wide as w,t4_wide_book as book,t4_wide_context as context,
               t4_candidate_scoring as candidates,t4_research as four,t4_research_score as score,
               t4_timing_report as old)
from .resources import JobMeter
from .t4_sector import single_writer

ADAPT='context.adaptive'
FULL='context.all34_with_fallback'
INTRA='context.ridge_unrestricted'
R2='intraday.r2_realtime'
TEN='legacy.ten_gbr'
BOTH=('immediate','wait_10m')
CORE=(ADAPT,FULL,INTRA,R2,TEN,'window.v_mars','backward.b_mars','context.hist_all34',
      'context.ridge_all34','context.ridge_local16','context.hist_local16')
MATCHED=tuple('context.'+x for x in context.MATCHED)
MIN_DAYS=60
MIN_PLANS=200
ROLL=('cost_base','cost_stress','fill_base','fill_stress')
SUBGROUPS=(('both','all'),('buy','all'),('sell','all'),('buy','10'),('buy','1000'),('sell','10'),('sell','1000'))


def contrasts(arms):
    items=[]
    def add(a,b,mode='policy'):
        item=(a,b,mode)
        if a!=b and item not in items:
            if a not in arms or b not in arms:
                raise ValueError('Unknown T4 comparison '+str(item))
            items.append(item)
    for a in arms:
        for ref in BOTH:
            add(a,ref)
        if a in CORE:
            for ref in (R2,TEN,'capacity','simple_frozen','deadline','wait_matched'):
                add(a,ref)
    for a in (ADAPT,FULL):
        add(a,INTRA)
    add(ADAPT,FULL)
    for ref in (*BOTH,INTRA,FULL,R2,'context.ridge_all34','context.hist_all34'):
        add(ADAPT,ref,'direct34')
    for algorithm in context.ALGORITHMS:
        for v in context.VIEWS:
            a='context.'+algorithm+'_'+v
            for reference in ('minute','base8','all34'):
                add(a,'context.'+algorithm+'_'+reference,'direct34')
    for v in context.VIEWS:
        add('context.hist_'+v,'context.ridge_'+v,'direct34')
    for name in ('intraday','pilot15'):
        for step in ('r1_','r2_'):
            add(name+'.'+step+'realtime',name+'.'+step+'historical')
        add(name+'.r2_realtime',name+'.r1_realtime')
    add(R2,'pilot15.r2_realtime')
    for a,b in candidates.CONTROLS.items():
        add('candidates.'+a,'candidates.'+b)
    for a,b in four.PAIRED.items():
        for r in ('r1_','r2_'):
            g=next(x.split('.')[0] for x in arms if x in [q+'.'+r+a for q in ('smooth','denseforest','densesequence')])
            add(g+'.'+r+a,g+'.'+r+b)
    for a in arms:
        if a.startswith(('smooth.','denseforest.','densesequence.','candidates.','paired.','densepairedseq.','window.')):
            add(a,R2)
        if '.r2_' in a:
            add(a,a.replace('.r2_','.r1_'))
    for r in ('r1_','r2_'):
        for v in ('hist_gbdt','ridge'):
            add('denseforest.'+r+'fusion','denseforest.'+r+v)
        add('smooth.'+r+'gam','smooth.'+r+'ridge')
    add('densepairedseq.tcn','densepairedseq.sequence_linear')
    for p,q in [('mars','ridge_delta'),('mars_sector','mars'),('mars_sector_bias','mars'),
                ('mars_sector','mars_sector_bias'),('ridge_delta','ridge_paths')]:
        add('paired.'+p,'paired.'+q)
    def tr(s):
        if s=='frozen_108':
            return R2
        if s=='legacy_10m':
            return TEN
        return s if s in book.BASE else 'backward.'+s
    for a,b in old.COMPARISONS:
        add(tr(a),tr(b))
    for a in arms:
        if a.startswith('window.'):
            add(a,'window.a_mars')
            add(a,'window.v_mars')
    add('legacy.ten_34','legacy.ten_control','direct34')
    return tuple(items)


def specification(cat):
    pairs=contrasts(cat.arms)
    metrics=dict(book.METRICS,views=SUBGROUPS,comparisons=pairs,common='for standard baselines, jointly with immediate and ten-minute waits',
        model_support='matched context arms and legacy require a usable direct forecast. adaptive and all34_with_fallback include fallback. causal no-fit flags retained in broad economics.',
        daily='one row per industry, arm, scenario and stratum. aggregate pairs: total plan weight one per supported calendar date across all sectors.',
        uncertainty='prior 5-day moving block rule with 400 draws and shared array, 95 percent marginal intervals. adjusted family requires both scenarios, both directions evaluated separately.',
        warmup=30,units='bp; fill_delta and fill are fractions, elapsed minutes from open+60',
        safeguards='no inference from missing exposures or model fallbacks alone')
    spec=dict(protocol=dict(target='T4',design=w.NAME,stage='evaluate sector execution and paired support',config=metrics),
          fit_identity=cat.fits,protocol_id=storage.digest(metrics),weight=.5,
          ledger=cat.key,code=w.pipeline._implementation('t4_wide_stats','t4_research_score'))
    return spec,storage.digest(dict(stage='evaluation',spec=spec)),pairs


def folder(key,sector):
    return w.path('results','scores',key,sector)


def mean(x):
    v=x[np.isfinite(x)]
    return float(v.mean()) if len(v) else None


def rate(n,total):
    return n/total if total else None


def dmean(d,x,count):
    ok=np.isfinite(x)
    sums=np.bincount(d[ok],weights=x[ok],minlength=count)
    n=np.bincount(d[ok],minlength=count)
    return np.divide(sums,n,out=np.full(count,np.nan),where=n>0)


def tails(days,values):
    if not len(days):
        return None,None
    return score._upper_tail(np.split(values,np.flatnonzero(np.diff(days))+1))


def sample_indices(side,q,capacity):
    full=np.ones(len(side),bool)
    result={}
    for s,qty in SUBGROUPS:
        use=full if s=='both' else (side==w.SIDES.index(s))
        if qty!='all':
            use=use&(q==int(qty))
        result[s,qty]=use
    return result


class Ledger:
    def __init__(self,cat,sector):
        root=book.where(cat,sector)
        m=w.verify(root,book.seal_identity(cat,sector))
        if m['arms']!=list(cat.arms) or m['identities']!=cat.fits:
            raise ValueError('Policy book identity mismatch')
        self.sector=sector
        self.root=root
        self.order=cat.arms
        self.receipt=storage.file_hash(root/'manifest.json')
        self.dates=m['calendar']
        self.nd=len(self.dates)
        self.years=np.array([int(d[:4]) for d in self.dates])
        self.order_count=m['coverage']['plans']
        self.maps=np.load(root/'index.npy',mmap_mode='r',allow_pickle=False)
        e=pq.read_table(root/'events.parquet',use_threads=False)
        p=pq.read_table(root/'stock_days.parquet',columns=['day','width','reference','terminal_price','prior34',
                'capacity_frac_10','capacity_frac_1000','history_10','history_1000','vendor'],use_threads=False)
        if self.maps.shape!=(4*len(p),len(cat.arms)) or len(e)!=m['coverage']['distinct_events']:
            raise ValueError('Sector ledger dimensions changed')
        self.plan=e['plan'].to_numpy()
        self.minute=e['minute'].to_numpy()
        self.outcome=np.column_stack([e[k].to_numpy() for k in ('base_cost_bp','stress_cost_bp','base_fill','stress_fill')])
        days={d:i for i,d in enumerate(self.dates)}
        self.day=np.repeat([days[d] for d in p['day'].to_pylist()],4).astype(np.int32)
        if np.any(np.diff(self.day)<0):
            raise ValueError('Out of order dates in sector book')
        n=len(self.day)
        self.size=n
        self.side=(np.arange(n)%2).astype(np.int8)
        self.qty=np.asarray(w.SHARES)[np.arange(n)//2%2]
        self.has34=np.repeat(p['prior34'].to_numpy(),4)
        self.mark=np.repeat(10000*(p['terminal_price'].to_numpy()/p['reference'].to_numpy()-1),4)*(1-2*self.side)
        self.dead=np.repeat(p['width'].to_numpy()-1,4)
        self.vendor=np.repeat(p['vendor'].to_numpy(),4)
        frac=np.repeat(np.column_stack([p['capacity_frac_'+str(q)].to_numpy() for q in w.SHARES]).reshape(-1),2)
        hist=np.repeat(np.column_stack([p['history_'+str(q)].to_numpy() for q in w.SHARES]).reshape(-1),2)
        from .t4_intraday_data import WIDE_FILL_THRESHOLD
        self.capacity=np.where(hist==0,-1,(frac>=float(WIDE_FILL_THRESHOLD)).astype(int))
        self.views=sample_indices(self.side,self.qty,self.capacity)
        self.positions=np.arange(n,dtype=np.int32)
        self.get=lru_cache(maxsize=7)(self.read)

    def read(self,k):
        x=self.maps[:,self.order.index(k)]
        reason=(x%8).astype(np.int8)
        idx=x//8-1
        ok=idx>=0
        if (np.any(self.plan[idx[ok]]!=self.positions[ok]) or np.any(ok!=(reason!=6))
                or np.any(self.minute[idx[ok]]>self.dead[ok])):
            raise ValueError('Policy-to-order link error')
        values=self.outcome[idx]
        values[~ok]=np.nan
        cost=values[:,:2]
        f=values[:,2:]
        proof=f>=0
        if np.any(np.isfinite(cost)&~proof):
            raise ValueError('Scored cost without sufficient fill evidence')
        fill=np.where(proof,f,np.nan)
        opp=(1.-fill)*self.mark[:,None]
        direct=ok&(reason<=1)
        admit=direct if k in MATCHED or k.startswith('legacy.') else ok
        return SimpleNamespace(key=k,cost=cost,fill=fill,lower=np.where(f<0,-1-f,f),opp=opp,
                complete=np.isfinite(values).all(axis=1)&proof.all(axis=1)&admit,admit=admit,ok=ok,
                direct=direct,start=np.where(ok,self.minute[idx],-1),reason=reason)

    def release(self):
        self.get.cache_clear()
        self.get=None


def absolutes(book1,a):
    dates=book1.nd
    for (side,q),use in book1.views.items():
        if q!='all' and a.key not in CORE+book.BASE:
            continue
        total=int(use.sum())
        p=use&a.admit
        m=int(p.sum())
        direct=int((use&a.direct).sum())
        count=[int((use&(a.reason==j)).sum()) for j in range(8)]
        values=dict(sector=book1.sector,arm=a.key,side=side,quantity=q,all_plans=total,
                    assigned=int((use&a.ok).sum()),admitted=m,direct=direct,coverage=rate(m,total),
                    direct_share=rate(direct,total),mean_wait=mean(dmean(book1.day[p],a.start[p],dates)),
                    at_deadline=int((p&(a.start==book1.dead)).sum()),
                    **{'reason_'+str(j):v for j,v in enumerate(count)})
        for i,scenario in enumerate(book.REGIMES):
            cost=p&np.isfinite(a.cost[:,i])
            fill=p&np.isfinite(a.fill[:,i])
            c=a.cost[cost,i]
            f=a.fill[fill,i]
            tail= tails(book1.day[cost],c) if q=='all' else (None,None)
            yield dict(values,scenario=scenario,cost_orders=len(c),proven_fill_orders=len(f),
                       missing_cost=m-len(c),unproved_fill=m-len(f),zero=int((f==0).sum()),
                       partial=int(((f>0)&(f<1)).sum()),full=int((f==1).sum()),
                       cost_bp=mean(dmean(book1.day[cost],c,dates)),fill=mean(dmean(book1.day[fill],f,dates)),
                       lower_bound_fill=mean(dmean(book1.day[p],a.lower[p,i],dates)),
                       residual_bp=mean(dmean(book1.day[cost],a.opp[cost,i],dates)),
                       cost_q90_bp=tail[0],worst_decile_cost_bp=tail[1])


def combine(day,diff,n):
    counts=np.bincount(day,minlength=n)
    sums=np.array([np.bincount(day,weights=x,minlength=n) for x in diff.T])
    return counts,sums


def reduce_rows(counts,sums):
    used=counts>0
    if not used.any():
        return [None]*len(sums)
    return (sums[:,used]/counts[None,used]).mean(axis=1).tolist()


def paired_measures(counts,sums):
    summary=reduce_rows(counts,sums)
    return dict(orders=int(counts.sum()),days=int(np.count_nonzero(counts)),
            base_saved_bp=summary[0],stress_saved_bp=summary[1],
            base_fill_delta=summary[2],stress_fill_delta=summary[3])


def contrast(ledger,a,ref,mode):
    use=a.admit&ref.admit
    if mode=='direct34':
        use&=ledger.has34&a.direct
        if ref.key not in book.BASE:
            use&=ref.direct
    joint=use&a.complete&ref.complete
    if ref.key in BOTH:
        # Match immediate and delay baselines to the very same policies and plans.
        joint&=ledger.get('immediate').complete&ledger.get('wait_10m').complete
    i=np.flatnonzero(joint)
    delta=np.column_stack((ref.cost[i]-a.cost[i],a.fill[i]-ref.fill[i],
                       ref.opp[i]-a.opp[i],a.start[i]-ref.start[i],a.cost[i],ref.cost[i],
                       a.fill[i],ref.fill[i]))
    if not np.isfinite(delta).all():
        raise ValueError('Missing economic data on a verified pair')
    return use,i,delta


def sample_summary(ledger,a,ref,mode,writer,yearly,capacity):
    use,matched,diff=contrast(ledger,a,ref,mode)
    d=ledger.day[matched]
    important=(a.key in CORE and ref.key in (*BOTH,R2,INTRA,FULL,TEN,'simple_frozen','wait_matched'))
    detailed=important or mode=='direct34'
    for c,((side,q),mask) in enumerate(ledger.views.items()):
        if c>=3 and not detailed:
            continue
        keep=mask[matched]
        counts,sums=combine(d[keep],diff[keep],ledger.nd)
        if c<3:
            writer[c,0]=counts
            writer[c,1:]=sums[:4]
        base=dict(sector=ledger.sector,arm=a.key,reference=ref.key,scope=mode,side=side,quantity=q)
        extra=reduce_rows(counts,sums[4:])
        allowed=mask&use
        expected=int(mask.sum())
        assigned=int(allowed.sum())
        values=paired_measures(counts,sums)
        i=values['orders']
        row=dict(base,**values,pool=expected,admissible=assigned,dropped_before_evidence=expected-assigned,
                 evidence_gaps=assigned-i,support=rate(i,expected),
                 base_residual_saved_bp=extra[0],stress_residual_saved_bp=extra[1],wait_delta_min=extra[2],
                 base_cost_bp=extra[3],stress_cost_bp=extra[4],base_ref_cost_bp=extra[5],stress_ref_cost_bp=extra[6],
                 base_fill=extra[7],stress_fill=extra[8],base_ref_fill=extra[9],stress_ref_fill=extra[10])
        yield row
        if detailed and q=='all':
            for yr in np.unique(ledger.years):
                select=ledger.years==yr
                yearly.append(dict(base,year=int(yr),**paired_measures(counts[select],sums[:,select])))
        if important and q=='all' and side!='both':
            for label,ids in [('capacity',ledger.capacity),('vendor',ledger.vendor)]:
                for level in np.unique(ids):
                    take=keep&(ids[matched]==level)
                    n,total=combine(d[take],diff[take,:4],ledger.nd)
                    name={-1:'unknown',0:'tight',1:'wide'}[level] if label=='capacity' else str(level)
                    capacity.append(dict(base,attribute=label,category=name,pool=int((mask&(ids==level)).sum()),
                                         **paired_measures(n,total)))


def blocks(count):
    draws=score._blocks(range(count))
    if draws is None:
        return None
    return np.stack([np.bincount(day,minlength=count) for day in draws]).astype(float)


def bootstrap(values,weights):
    # Bincount products have the same joint exchange-session bootstrap as explicit indexing.
    n=values[:,0,:]
    used=n>0
    daily=np.divide(values[:,1:,:],n[:,None,:],out=np.zeros_like(values[:,1:,:]),where=used[:,None,:])
    width=daily.shape[-1]
    days=used.sum(axis=1)
    centered=np.divide(daily.sum(axis=2),days[:,None],out=np.full(daily.shape[:2],np.nan),where=days[:,None]>0)
    if weights is None:
        return centered,np.full((*centered.shape,score.DRAWS),np.nan)
    numerator=(daily.reshape(-1,width)@weights.T).reshape(len(values),4,-1)
    denominator=(used.astype(float)@weights.T)[:,None,:]
    samples=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
    samples[days<score.MIN_SUPPORTED_DAYS]=np.nan
    return centered,samples


def bounds(row,samples):
    for name,draw in zip(ROLL,samples,strict=True):
        ci=score._interval(draw)
        row[name+'_lo95']=ci['lower'] if ci else None
        row[name+'_hi95']=ci['upper'] if ci else None


def intervals(book_data,contrasts,weights):
    pending=[]
    for start in range(0,len(contrasts),24):
        batch=contrasts[start:start+24]
        v=np.stack([book_data[pair,c] for pair,c,row in batch])
        means,draw=bootstrap(v,weights)
        for j,(pair,c,row) in enumerate(batch):
            bounds(row,draw[j])
            if row['arm']==ADAPT and row['reference'] in BOTH and row['side']!='both' and row['scope']=='policy':
                pending.append((row,means[j],draw[j]))
    return pending


def summarize(cat,bk,key,pairs,stage,meter):
    ledger=Ledger(cat,bk)
    policies=[]
    yearly=[]
    cohorts=[]
    comparisons=[]
    draw_rows=[]
    seen=set()
    data=np.lib.format.open_memmap(stage/'daily.npy',dtype='float64',mode='w+',shape=(len(pairs),3,5,ledger.nd))
    for j,(left,right,scope) in enumerate(pairs):
        a=ledger.get(left)
        ref=ledger.get(right)
        if left not in seen:
            policies.extend(absolutes(ledger,a))
            seen.add(left)
        for i,row in enumerate(sample_summary(ledger,a,ref,scope,data[j],yearly,cohorts)):
            comparisons.append(row)
            if i<3:
                draw_rows.append((j,i,row))
        if j%30==0:
            w.guard(meter)
    if seen!=set(cat.arms):
        raise ValueError('Missing a policy summary')
    ledger.release()
    data.flush()
    del data,ledger.maps,ledger.plan,ledger.minute,ledger.outcome,ledger.vendor,a,ref
    gc.collect()
    data=np.load(stage/'daily.npy',mmap_mode='r')
    intervals(data,draw_rows,blocks(ledger.nd))
    del data
    book.csvfile(stage/'absolute.csv',policies)
    book.csvfile(stage/'contrasts.csv',comparisons)
    book.csvfile(stage/'years.csv',yearly)
    book.csvfile(stage/'subgroups.csv',cohorts)
    w.seal(stage,storage.digest([key,bk]),sector=bk,ledger=cat.key,receipt=ledger.receipt,pairs=pairs,
           strata=SUBGROUPS[:3],dates=ledger.dates,columns=['orders',*ROLL],policies=len(policies),contrasts=len(comparisons))


def execute(cat,sectors):
    meter=JobMeter()
    spec,key,pairs=specification(cat)
    with study.track(w.scope(),'evaluation',spec,planned_fit=cat.fits['context'],weight=.5) as trial,threadpool_limits(limits=1):
        if trial.key!=key:
            raise ValueError('Wrong score study')
        w.emit('scores',attempt=trial.attempt,identity=trial.key,arms=len(cat.arms),pairs=len(pairs))
        sizes=0
        commits={}
        for s in sectors:
            target=folder(key,s)
            with single_writer(target.parent/('lock-'+s)):
                if storage.publish(target,lambda temp:summarize(cat,s,key,pairs,temp,meter)):
                    sizes+=storage.tree_bytes(target)
                result=w.verify(target,storage.digest([key,s]))
                if result['receipt']!=storage.file_hash(book.where(cat,s)/'manifest.json'):
                    raise ValueError('Changed settlements')
                commits[s]=storage.file_hash(target/'manifest.json')
                w.emit('scored',sector=s,comparisons=result['contrasts'],bytes=sizes,resources=w.guard(meter))
                gc.collect()
        trial.result=dict(summary=key,commits=commits,new_fits=0,new_bytes=sizes,resources=meter.snapshot())
        w.emit('scores_end',attempt=trial.attempt,bytes=sizes,resources=trial.result['resources'])


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    parser.add_argument('sectors',nargs='+')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    sectors=w.SECTORS if args.sectors==['all'] else args.sectors
    if set(sectors)-set(w.SECTORS) or len(set(sectors))!=len(sectors):
        raise ValueError('Unrecognized T4 sector')
    execute(book.catalog(args.tape,args.pilot),sectors)


if __name__=='__main__':
    main()
