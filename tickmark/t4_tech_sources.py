"""Refreeze the actual information set at +29. Retain only differences from the existing raw XLK tapes."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (storage,study,t4_tech_clock as clock,t4_tech_inputs as tech,t4_tech_prior as earlier,t4_wide as w,
               t4_wide_daily as daily,t4_wide_frames as frames,t4_wide_bars as bars)
from .resources import JobMeter
from .t4_sector import single_writer
from .t4_research_ten_hooks import temporary

PARENT=tech.PARENT


def source_spec(binding):
    m,old=tech.verify(binding)
    tape=bars.verified(w.path('training','tapes',m['tape']))
    prior,meta=earlier.source(binding)
    index=w.path('training','inventory',tape['inventory_owner'])
    if (tape['daily']!=old['input']['daily'] or max(meta['calendar'])>=w.END
        or storage.file_hash(index/'files.json')!=tape['inventory']):
        raise ValueError('Wrong upstream inputs')
    spec=w.register('earlier roster, fund clocks and minute source choice',
         dict(binding=binding,tape=m['tape'],daily=prior.name,archive=tape['archive'],inventory=tape['inventory']),
         ('t4_tech_clock','t4_tech_sources','t4_tech_prior','t4_wide_bars','t4_wide_frames','t4_wide_daily','t4_tech_inputs'),
         source_rule='use minute offsets 0..27 only, then deterministic original feed priority. No present quote means no decision; subsequent tape used only to update later sessions.',
         controls=tech.PLAN,study_groups=[PARENT,*tech.THEMES],terminal=old['protocol']['terminal'],
         plans=old['protocol']['plans'])
    spec['protocol']=clock.protocol(spec['protocol'])
    return spec,tape,prior,meta,index,old


def roster_check(calendar,old,meter):
    """Check the disclosures for every theme and date under the revised clock."""
    book,_,_=tech.inputs.fund_book(w.LAYOUT,old['input']['membership'])
    previous=None
    active_changes={}
    for i,d in enumerate(sorted(calendar)):
        if i%80==0:
            w.guard(meter)
        stamp=clock.clocks(*calendar[d][:2])['decision_from']
        active={k:v['sources'] for k,v in book.at(d,stamp).items()}
        if active!=previous:
            active_changes[d]=active
            previous=active
    return active_changes,Counter(days=len(calendar))


def xlk_index(prior,calendar):
    output={}
    offset=0
    cols=['day','asset','quarter','sector','rank','published','prior_at']
    times={d:clock.clocks(*v[:2])['decision_from'] for d,v in calendar.items()}
    for batch in pq.ParquetFile(prior/'prior.parquet').iter_batches(columns=cols,batch_size=8192,use_threads=False):
        for j,(d,a,q,s,rank,p,lag) in enumerate(zip(*(batch[k].to_pylist() for k in cols))):
            if s!=PARENT:
                continue
            if d>=w.END or p>times[d] or (lag and lag>=d) or not 1<=rank<=200:
                raise ValueError('Late or invalid XLK assignment')
            rows=output.setdefault(d[:7],{})
            if (d,a) in rows:
                raise ValueError('Duplicate XLK assignment')
            rows[d,a]=(offset+j,q,PARENT)
        offset+=len(batch)
    return output


def classify(tape):
    """Rank only observations that have been published at the first decision."""
    where=np.flatnonzero(np.isfinite(tape[:clock.KNOWN,4]))
    if len(where):
        return int(len(where)),0
    later=np.flatnonzero(np.isfinite(tape[:,4]))
    # Empty first windows cannot be admitted. Keep the original late-source choice for future history only.
    return (0,-int(later[0])) if len(later) else None


def earlier_rows(entries,roster,calendar,month,audit):
    dates=sorted(d for d in calendar if d[:7]==month)
    hours={}
    for d in dates:
        op,cl=map(daily.labels.timestamp,calendar[d][:2])
        hours[d]=(int(op.timestamp())*1_000_000,int((cl-op).total_seconds()//60))
    symbols={a for d,a in roster}
    output={}
    with temporary(bars,'classify',classify):
        for i,item in enumerate(entries if symbols else ()):
            if item[1]<=dates[-1] and item[2]>=dates[0]:
                bars.load_source(i,item,dates,roster,hours,symbols,output,audit)
    return output


def select_month(folder,key,month,entries,roster,calendar,tape,previous):
    audit=Counter()
    new=earlier_rows(entries,roster,calendar,month,audit)
    eligible={r[0] for r in roster.values()}
    linking={previous[k][0]:v[0] for k,v in roster.items() if k in previous and previous[k][1]==v[1]}
    old={k for k,v in previous.items() if v[2]==PARENT}
    audit.update(removed_xlk=len(old-set(roster)),added_xlk=len(set(roster)-old),
                 same_xlk=len(old&set(roster)),changed_ids=sum(i!=j for i,j in linking.items()))
    if any(i!=j for i,j in linking.items()):
        storage.write(folder/'links.json',{str(i):j for i,j in linking.items()})
    pf,_=frames.verified_tape(tape,month)
    changed=[]
    for b in pq.ParquetFile(pf).iter_batches(batch_size=128,use_threads=False):
        for j,old_id in enumerate(b['row'].to_pylist()):
            if old_id not in linking:
                continue
            idx=linking[old_id]
            if idx not in new:
                raise ValueError('Lost covered XLK quote')
            priority,vid,fid,prices=new.pop(idx)
            ready=np.flatnonzero(np.isfinite(prices[:,4]))
            first=int(ready[0])
            if (priority[0]>0)!=(first<clock.KNOWN):
                raise ValueError('Late quote activated the opening policy')
            audit['archived']+=1
            audit['eligible_at_decision']+=int(first<clock.KNOWN)
            raw=prices.astype('<f8',copy=False).tobytes()
            if (vid,fid)!=(b['vendor'][j].as_py(),b['source_id'][j].as_py()):
                changed.append(dict(row=idx,vendor=vid,source_id=fid,n=len(ready),first=first,tape=raw))
            elif raw!=b['tape'][j].as_py():
                raise ValueError('Prior raw bar payload changed')
    for idx,(_,vid,fid,prices) in new.items():
        if idx in linking.values():
            raise ValueError('Unrecognized new XLK archive')
        valid=np.flatnonzero(np.isfinite(prices[:,4]))
        audit['archived']+=1
        audit['eligible_at_decision']+=int(valid[0]<clock.KNOWN)
        changed.append(dict(row=idx,vendor=vid,source_id=fid,n=len(valid),first=int(valid[0]),
                            tape=prices.astype('<f8',copy=False).tobytes()))
    audit.update(roster=len(eligible),changed=len(changed),absent=len(eligible)-audit['archived'])
    if changed:
        pq.write_table(pa.Table.from_pylist(changed,schema=bars.COLUMNS),folder/'changes.parquet',compression='zstd')
    w.seal(folder,key,coverage=audit,month=month)


def location(key,*parts):
    if len(key)!=64 or set(key)-set('0123456789abcdef'):
        raise ValueError('Unrecognized opening study')
    return w.path('training',clock.NAME,'sources',key,*parts)


def execute(binding):
    meter=JobMeter()
    spec,tape,prior,meta,index,old=source_spec(binding)
    key=storage.digest(spec)
    root=location(key)
    with study.track(w.scope(),'fit',spec) as trial,single_writer(root):
        w.emit('sources_registered',attempt=trial.attempt,identity=key)
        added=0
        witness=root/'roster'
        if not witness.exists():
            def check(tmp):
                changes,count=roster_check(meta['calendar'],old,meter)
                original=storage.read(tech.root(binding)/'releases.json')['changes']
                count['fund_differences']=sum(original.get(d)!=changes.get(d) for d in set(changes)|set(original))
                count['fund_changes']=len(changes)
                count['valid_parent']=meta['counts'][PARENT]['plans']
                if count['fund_differences']:
                    storage.write(tmp/'asof.json',changes)
                w.seal(tmp,key,coverage=count)
            if storage.publish(witness,check):
                added+=storage.tree_bytes(witness)
        attested=w.verify(witness,key)
        w.emit('prior_verified',counts=attested['coverage'],resources=w.guard(meter))
        path=root/'ready'
        if not path.is_dir():
            roster=xlk_index(prior,meta['calendar'])
            previous=bars.daily_index(daily.source()[0])
            entries=storage.read(index/'files.json')
            if any(e[2]>=w.END for e in entries):
                raise ValueError('Unbounded minute file')
            total=Counter()
            commits={}
            for j,month in enumerate(sorted(tape['months'])):
                w.guard(meter)
                members={k:v for k,v in roster.pop(month,{}).items() if v[2]==PARENT}
                before=previous.pop(month,{})
                k=storage.digest([key,month])
                target=root/month
                if storage.publish(target,lambda tmp:select_month(tmp,k,month,entries,members,meta['calendar'],tape,before)):
                    added+=storage.tree_bytes(target)
                outcome=w.verify(target,k)
                total.update(outcome['coverage'])
                commits[month]=storage.file_hash(target/'manifest.json')
                if j%15==0:
                    w.emit('source_progress',month=month,rows=total['archived'],changes=total['changed'],resources=w.guard(meter))
            if total['roster']!=attested['coverage']['valid_parent']:
                raise ValueError('Inconsistent earlier source support')
            if storage.publish(path,lambda tmp:w.seal(tmp,key,source=spec,months=commits,coverage=total)):
                added+=storage.tree_bytes(path)
        state=w.verify(path,key)
        if storage.digest(state['source'])!=key:
            raise ValueError('Bad source identity')
        trial.result=dict(fit=trial.key,identity=key,new_fits=0,new_bytes=added,coverage=state['coverage'],resources=w.guard(meter))
        w.emit('source_complete',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    execute(p.parse_args().binding)
