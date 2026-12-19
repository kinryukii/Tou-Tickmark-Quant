"""Long-history and actual-anchor intraday studies with independently recoverable OOF corrections."""
from collections import Counter
from copy import copy
from datetime import timedelta
import gc
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (labels,storage,study,t3_long_inputs as li,t3_long_bank as bank,t3_deep as deep,
               t3_long_review as base,t3_long_runner as runner,t3_long_members as members,
               t3_sector_plan as plan,t3_sector_estimators as models,t3_review_bars as bars,
               t3_review_join as link,t3_peer_groups as policy)
from .layout import safe_child
from .resources import JobMeter

NAME='intraday'
CORRECTIONS={'Cum8':('AB8','minute'),'Cum34':('AB34','minute'),'Last8':('AB8','last')}
PROTOCOL=dict(base.PARAMS,design=li.NAME+'-'+NAME,clock=link.RULES,
  observed='price path and relative path at last completed print; total observed shares through prior minute',
  compare=CORRECTIONS,correction='shallow tree fit to earlier matured y minus OOF blend at identical review; no in-sample substitutes',
  parent='2013+ previous classified sector and review eligibility both required; XLP only four-input short Ridge',
  fine='separate fit by historical theme and individual filing group; require peer features for 8/34, compare 14-column Ridge',
  support='no fitted intraday basis without a real pre-cutoff ETF and stock review entry for historic labels',
  weight='equal date, then equal stock, no forward success filter on prediction',
  coverage='explicitly report unsupported folds and missing entry pairs, available minute fractions and age',
  models='base and residual are distinct stages; retained terminal refits, reconstruction from frozen folds and linked OOF',
  availability='daily basis uses previous decision, correction at review, execution open only for label')


def design(layout,b,ek,scope):
    if scope not in ('sector','themes'):
        raise ValueError('Unknown minute universe')
    clock={}
    parents={}
    for part in ('shared',scope):
        spec,_,m,_,meta=link.design(layout,b,ek,part)
        f,receipt=link.verified(layout,spec)
        if m['calendar']!=receipt['calendar'] or m['panels']!=meta['id']:
            raise ValueError('Changed projections')
        clock[part]=(f,receipt)
        parents[part]=storage.digest(receipt)
    if clock['shared'][1]['calendar']!=clock[scope][1]['calendar']:
        raise ValueError('Changed sessions')
    if scope=='themes':
        _,manifest=members.verified(layout,b)
        names=sorted(manifest['mapping'],key=lambda n:(n!='ai_and_robotics',n.startswith('fund_'),n))
        parents['membership']=storage.digest(manifest)
    else:
        names=sorted(plan.ACTIVE,key=lambda n:(n!='XLK',n))
    spec=dict(protocol=dict(PROTOCOL,universe=scope,groups=names,slots=bars.SLOTS),inputs=parents,panel=meta['id'],
        implementations=[storage.file_hash(f) for f in (__file__,bank.__file__,base.__file__,runner.__file__,
                           models.__file__,plan.__file__,deep.__file__,policy.__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,NAME,scope,key) for r in ('training','results')}
    return key,spec,roots,clock


def ranks(clock):
    f=clock['shared'][0]
    t=pq.read_table(f/'eligible.parquet',use_threads=False)
    if len(t)!=pc.count_distinct(t['sample_id']).as_py():
        raise ValueError('Duplicate stock-day mask')
    return t


def lookup(names,dates,table):
    asset=pa.array(names,type=pa.string())
    k=pc.binary_join_element_wise(asset,pa.array(dates,type=pa.string()),'|')
    return pc.index_in(k,value_set=table)


def select_flags(r,prior):
    ix=pc.index_in(pa.array(prior.ids,type=pa.string()),value_set=r['sample_id'])
    if ix.null_count!=int(prior.shadow.sum()) or not np.array_equal(ix.is_null().to_numpy(zero_copy_only=False),prior.shadow):
        raise ValueError('Missing original stock-day')
    return tuple(pc.fill_null(pc.take(r[k],ix),0).to_numpy() for k in ('fit','trade'))


def full_keys(clock,scope,slot):
    return pa.concat_tables([pq.read_table(clock[x][0]/f'r{slot}.parquet',use_threads=False)
                              for x in ('shared',scope)])


def minute_values(t,assets,days,anchor):
    keys=pc.binary_join_element_wise(t['asset'],t['day'],'|')
    if pc.count_distinct(keys).as_py()!=len(keys):
        raise ValueError('Overlapping supplements')
    ix=lookup(assets,days,keys)
    etf=lookup([anchor]*len(days),days,keys)
    def get(col,index):
        return np.asarray(pc.take(t[col],index).to_numpy(),dtype=float)
    own,peer=get('entry',ix),get('entry',etf)
    b=get('path',etf)
    path,last=get('volume_path',ix),get('last_path',ix)
    cum=np.column_stack([path,get('relvol',ix),path-b])
    minute=np.column_stack([last,get('last_relvol',ix),last-b])
    return own,peer,cum,minute,get('coverage',ix),get('lag',ix)


def review_outcome(own,excess,stock_ratio,fund_ratio):
    if any(np.any(np.isfinite(v)&(v<=0)) for v in (stock_ratio,fund_ratio)):
        raise ValueError('Nonpositive execution ratio')
    return (1+own)/stock_ratio-(1+own-excess)/fund_ratio


def group(g,scope,clock,flags,slot):
    if slot not in bars.SLOTS:
        raise ValueError('Unknown review point')
    bit=1<<(slot//30-1)
    n=clock['shared'][1]['calendar']
    dates=np.array([e[:10] for e in g.entry],dtype=object)
    open_session=np.array([slot<n[d] for d in dates],dtype=bool)
    selected=(g.fit & ~g.shadow & open_session & ((flags[0]&bit)>0))
    ids=np.flatnonzero(selected)
    assets=g.asset[ids]
    day=dates[ids]
    entry=np.array([(labels.timestamp(t)+timedelta(minutes=slot)).isoformat() for t in g.entry[ids]],dtype=object)
    if np.any(entry<=g.entry[ids]) or np.any(g.decision[ids]>=entry):
        raise ValueError('Incorrect intraday sequence')
    keys=np.array([f'{d}|{slot}|{a}|{g.target}' for d,a in zip(day,assets,strict=True)],dtype=object)
    t=full_keys(clock,scope,slot)
    a,b,cum,last,coverage,lag=minute_values(t,assets,day,g.target)
    y=review_outcome(g.own[ids],g.y[ids],a,b)
    reason=np.select([~np.isfinite(g.y[ids]),~np.isfinite(a),~np.isfinite(b),~np.isfinite(cum).all(axis=1)],
                 ['daily_label_unavailable','stock_execution','anchor_execution','minute_feature'],default='')
    fields=['custom'] if g.parent==plan.SHORT else ['base','enhanced']
    if scope=='themes':
        fields.append('peer')
    x={k:g.x[k][ids] for k in fields}
    if scope=='themes':
        for k in ('base','enhanced'):
            x[k][~g.ok['peer'][ids]]=np.nan
    names={k:g.names[k] for k in fields}
    x.update(minute=cum,last=last)
    names.update(minute=bars.NAMES,last=bars.hm.FEATURES)
    fit=np.ones(len(ids),bool)
    trade=g.trade[ids]&((flags[1][ids]&bit)>0)
    return bank.validate(SimpleNamespace(name=base.site(g.name,slot),slot=slot,kind='review',parent=g.parent,
        fine=scope=='themes',target=g.target,idx=ids,prior=g.ids[ids],ids=keys,asset=assets,rank=g.rank[ids],
        day=g.day[ids],trade=trade,fit=fit,shadow=~fit,decision=g.decision[ids],entry=entry,end=g.end[ids],
        y=y,mature=g.mature[ids],own=np.full(len(ids),np.nan),own_mature=g.own_mature[ids],
        reason=reason,names=names,x=x,coverage=coverage,lag=lag,
        eligible_original=int((g.trade & g.fit & open_session).sum()),excluded=int((~selected & g.trade & g.fit & open_session).sum())))


def baseline(g,start,origin,test,terminal):
    out=base.fit(g,start,origin,test,terminal)
    if not g.fine:
        return out
    view='peer'
    ids=bank.training(g,start,origin,g.ok[view])
    stats,ready=models.support(g.day[ids])
    use=g.ok[view][test]
    v=np.full(len(test),np.nan)
    reason=np.where(use,2,1).astype(np.uint8)
    if len(ids):
        stats['last']=str(max(g.mature[ids]))
    if ready:
        model=models.fit('ridge',g.names[view],g.x[view][ids],g.y[ids],bank.date_weights(g.day[ids]))
        v[use]=models.predict(model,g.x[view][test[use]])
        reason[use]=0
        out['model']['Peer14']=model
        out['fits']+=1
    out['stats']['peer']=stats
    out['pred']['Peer14']=v
    out['status']['Peer14']=reason
    out['units']['Peer14']='review_excess_return'
    return out


def residual(g,start,origin,test,terminal):
    out=dict(pred={},status={},units={},stats={},fits=0,model={})
    for head,(baseline_key,view) in CORRECTIONS.items():
        y0=g.oof[baseline_key]
        ids=bank.training(g,start,origin,g.ok[view]&np.isfinite(y0))
        counts,ready=models.support(g.day[ids])
        if len(ids):
            counts['last']=str(max(g.mature[ids]))
        valid=g.ok[view][test]&np.isfinite(y0[test])
        v=np.full(len(test),np.nan)
        reason=np.where(~g.ok[view][test],1,np.where(valid,2,5)).astype(np.uint8)
        if ready:
            model=models.fit('tree',g.names[view],g.x[view][ids],g.y[ids]-y0[ids],bank.date_weights(g.day[ids]))
            v[valid]=y0[test[valid]]+models.predict(model,g.x[view][test[valid]])
            reason[valid]=0
            out['model'][head]=model
            out['fits']+=1
        out['stats'][head]=counts
        out['pred'][head]=v
        out['status'][head]=reason
        out['units'][head]='review_excess_return'
    return out


def corrected(g,d,roots,key,records):
    c=copy(g)
    c.name=g.name+'_minute'
    c.decision=c.entry
    c.oof={k:np.full(len(g.ids),np.nan) for k in ('AB8','AB34')}
    for rec,start in zip(records,d.windows(),strict=True):
        if not rec['oof']:
            continue
        file=roots['results']/g.name/rec['tag']/'oof.parquet'
        t=pq.read_table(file,columns=['group_row','sample_id','decision_at','available_at','end_at',*c.oof],use_threads=False)
        ids=bank.forward(g,start,len(d.days))
        if (t.schema.metadata[b'fit']!=key.encode() or t.schema.metadata[b'origin']!=d.origin(start).encode() or
             not np.array_equal(ids,np.asarray(t['group_row'])) or not np.array_equal(g.ids[ids],bank.strings(t,'sample_id'))
             or any(not np.array_equal(bank.strings(t,k),v[ids]) for k,v in (
                ('decision_at',g.decision),('available_at',g.entry),('end_at',g.end)))):
            raise ValueError('Unpaired earlier fold')
        for k in c.oof:
            c.oof[k][ids]=t[k].to_numpy()
    return c

def run_clock(d,g,stage,job,verify):
    key,roots,meter,n=job
    module=SimpleNamespace(fit=stage,HEAVY=True)
    probe_dir=roots['training']/('probe' if stage is baseline else 'probe-minute')
    new=0
    if not verify and not (probe_dir/'budget.json').is_file():
        r=runner.checkpoint(d,g,module,d.starts[-1],key,roots)
        new+=r['created']
        if not r['fits']:
            raise ValueError('Insufficient support at representative review')
        if stage is baseline:
            deep.register_probe(roots,r['tag'],r['elapsed_s'],g.name+'/'+r['tag'],g.name,
                                meter,n,int(len(g.day)))
        else:
            state=meter.snapshot()
            plan_=dict(system=state,thread_count=1,review=g.name,elapsed_s=r['elapsed_s'],forecast='residual',
                 estimated_upper_s=round(n*r['elapsed_s']),epochs=n,rows=len(g.ids))
            if state['system_available_physical_bytes']<min(state['process_peak_working_set_bytes'],512*1024**2):
                raise RuntimeError('Review batch would exceed available physical memory')
            storage.publish(probe_dir,lambda f:storage.write(f/'budget.json',plan_))
    records=[]
    for start in d.windows():
        r=runner.checkpoint(d,g,module,start,key,roots,verify=verify)
        new+=r.pop('created')
        r.pop('elapsed_s')
        records.append(r)
    value=base.save_group(g,d,records,roots,key,verify)
    return records,new,value


def group_run(d,raw,clock,flags,slot,scope,job,verify):
    g=group(raw,scope,clock,flags,slot)
    records,new,base_val=run_clock(d,g,baseline,job,verify)
    metrics=dict(candidates=g.eligible_original,removed=g.excluded,eligible=int(g.trade.sum()),
                 complete=int((g.trade & g.ok['minute'] & np.isfinite(g.y)).sum()),
                 entry_and_label=int((g.trade & np.isfinite(g.y)).sum()),
                 minute=int((g.trade & g.ok['minute']).sum()),dense=int((g.trade & (g.coverage==1)).sum()),
                 reasons=Counter(map(str,g.reason[g.trade])),anchor=g.target,baseline=base_val)
    if g.parent!=plan.SHORT:
        c=corrected(g,d,job[1],job[0],records)
        _,added,res_val=run_clock(d,c,residual,job,verify)
        new+=added
        metrics['correction']=res_val
    return new,metrics


def run(layout,b,ek,scope,*,verify=False,subset=None,slots=None):
    meter=JobMeter()
    key,spec,roots,clock=design(layout,b,ek,scope)
    names=spec['protocol']['groups']
    if (subset and not set(subset)<=set(names)) or (slots and not set(slots)<=set(bars.SLOTS)):
        raise ValueError('Unregistered clock or industry')
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Incorrect scope')
        sizes=deep.sizes(roots)
        flagset=ranks(clock)
        if scope=='sector':
            panels=deep.panels(layout,b,ek)
        else:
            d=bank.Bank(layout,b)
        stats={}
        new=0
        for name in names:
            if subset and name not in subset:
                continue
            if scope=='sector':
                d=deep.Extended(layout,b,panels,name)
            g=d.group(name)
            flags=select_flags(flagset,g)
            job=(key,roots,meter,len(names)*len(bars.SLOTS)*len(d.windows()))
            total=0
            for slot in bars.SLOTS:
                if slots and slot not in slots:
                    continue
                site=base.site(name,slot)
                n,r=group_run(d,g,clock,flags,slot,scope,job,verify)
                stats[site]=r
                new+=n
                total+=n
                if not verify and (slot==30 or slot%120==0):
                    print(site,r['complete'],r['baseline']['final'],r.get('correction',{}).get('final',0),
                          total,round(meter.snapshot()['elapsed_s']),flush=True)
            del g,flags
            if scope=='sector':
                del d
            gc.collect()
        if not subset and not slots:
            value=dict(fit=key,scope=scope,groups=stats,dependencies=spec['inputs'])
            dest=roots['training']/'summary'
            if not verify:
                storage.publish(dest,lambda f:storage.write(f/'fit.json',value))
            previous=storage.read(safe_child(dest,'fit.json'))
            if storage.digest(previous)!=storage.digest(value):
                raise ValueError('Changed combined intraday fit')
        after=deep.sizes(roots)
        trial.result=dict(fit=key,new_fits=new,sites=len(stats),manifest=storage.digest(stats),
             earlier_fits=sum(m['baseline']['fits']+m.get('correction',{}).get('fits',0) for m in stats.values())-new,
             terminal=sum(m['baseline']['final']+m.get('correction',{}).get('final',0) for m in stats.values()),
             complete=sum(m['complete'] for m in stats.values()),
             new_bytes=sum(after.values())-sum(sizes.values()),resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
