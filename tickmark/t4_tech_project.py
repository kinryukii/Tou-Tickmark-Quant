"""Project the full T4 execution paths for the first permitted fill at open + 30 minutes."""
from argparse import ArgumentParser
from collections import Counter
from time import perf_counter
import numpy as np
import pyarrow.parquet as pq

from . import (storage,study,t4_tech_clock as clock,t4_tech_inputs as groups,
               t4_tech_sources as sources,t4_wide as w,t4_wide_bars as bars,
               t4_wide_pack as pack,t4_wide_frames as frames,
               t4_wide_bank as bank)
from .resources import JobMeter
from .t4_minute_index import verified_payload
from .t4_sector import single_writer
from .t4_research_ten_hooks import temporary

PARENT=groups.PARENT
WIDTH=clock.width(390)
SHORT=clock.width(210)


def config(source):
    ready=w.verify(sources.location(source,'ready'),source)
    previous=ready['source']
    if storage.digest(previous)!=source or previous['code']!=w.pipeline._implementation(*previous['code']):
        raise ValueError('Changed earlier membership rules')
    old=previous['input']
    tape=bars.verified(w.path('training','tapes',old['tape']))
    prior,meta=sources.earlier.source(old['binding'])
    if (prior.name!=old['daily'] or max(meta['calendar'])>=w.END
        or set(ready['months'])!=set(tape['months'])):
        raise ValueError('Unrecognized clock or monthly coverage')
    spec=w.register('T4 at 30 minutes, XLK shared counterfactuals',
          dict(**old,sources=source,calendar=storage.digest(meta['calendar'])),
          (*pack.CODE,'t4_wide_frames','t4_tech_clock','t4_tech_sources','t4_tech_project'),
          terms=dict(pack.TERMS,width=WIDTH,short=SHORT),outcomes='counterfactuals every minute until close minus seven',
          subset='one shared XLK projection across all themes, missing first quote kept in denominators')
    spec['protocol']=clock.protocol(spec['protocol'])
    return spec,ready,tape,prior,meta


def changes(source,ready,month):
    target=sources.location(source,month)
    if storage.file_hash(target/'manifest.json')!=ready['months'][month]:
        raise ValueError('Earlier tape receipt changed')
    file,info=verified_payload(target,storage.digest([source,month]),'changes.parquet')
    changed={}
    if info['coverage']['changed']:
        for x in pq.ParquetFile(file).iter_batches(batch_size=128,use_threads=False):
            changed.update((r['row'],r) for r in x.to_pylist())
    if len(changed)!=info['coverage']['changed']:
        raise ValueError('Missing earlier minute sources')
    links={int(i):v for i,v in storage.read(target/'links.json').items()} if info['coverage']['changed_ids'] else None
    return changed,links


def adjusted_plans(original):
    def make(*args,**kw):
        if kw.get('first_minute')!=clock.OLD_DECISION:
            raise ValueError('Expected original T4 wide call site')
        kw['first_minute']=clock.FIRST
        plans=original(*args,**kw)
        if len(plans)!=4:
            raise ValueError('Missing order size or side')
        for p in plans:
            if (p.first_at!=p._minutes.opened+clock.FIRST*pack.CLOCK or
                p.deadline_at!=p._minutes.closed-clock.BUFFER*pack.CLOCK or
                len(p.schedule)!=clock.width(len(p._minutes.rows)) or
                p._minutes.latest_known[clock.FIRST]>=clock.KNOWN or
                p._window!=clock.WINDOW):
                raise ValueError('Broken opening schedule or publication time')
        return plans
    return make


def padded(values):
    n=len(values['live'])
    if n==WIDTH:
        return values
    if n!=SHORT:
        raise ValueError('Unknown short session')
    for name,axis,missing in (('history',1,0),('anchor',0,-1),('live',0,np.nan),
                              ('paths',3,np.nan),('schedule',1,SHORT-1)):
        v=values[name]
        shape=list(v.shape)
        if shape[axis]!=SHORT:
            raise ValueError('Unaligned short data')
        shape[axis]=WIDTH-SHORT
        values[name]=np.concatenate([v,np.full(shape,missing,v.dtype)],axis=axis)
    return values


def archive(tape,source,ready,month,names):
    file,_=frames.verified_tape(tape,month)
    new,links=changes(source,ready,month)
    if not links and not new:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128,use_threads=False):
            for i,r in enumerate(batch['row'].to_pylist()):
                if r in names:
                    yield {k:batch[k][i].as_py() for k in ('row','vendor','first','tape')}
        return
    found=dict(new)
    for batch in pq.ParquetFile(file).iter_batches(batch_size=128,use_threads=False):
        for i,idx in enumerate(batch['row'].to_pylist()):
            r=links.get(idx) if links is not None else idx
            if r in names and r not in found:
                found[r]=dict(row=r,**{k:batch[k][i].as_py() for k in ('vendor','first','tape')})
    for row in sorted(set(found)&set(names),key=lambda i:(names[i]['day'],names[i]['asset'])):
        yield found[row]


def project_month(folder,identity,month,history,tape,source,ready,names,*,warm_from=None):
    """Reuse the bank's day ordering, history, minute windows, execution ledger and sequence features."""
    selected={i:r for i,r in names.items() if r['sector']==PARENT}
    rows=[]
    count=Counter(roster=len(selected))
    seen=set()
    audit=set()
    for raw in archive(tape,source,ready,month,selected):
        r=raw['row']
        if r in seen:
            raise ValueError('Repeated projection identity')
        seen.add(r)
        x=selected[r]
        day=x['day']
        if warm_from and day<warm_from:
            continue
        if x['published']>clock.clocks(*history.calendar[day][:2])['decision_from']:
            raise ValueError('Found an unreleased holding')
        quotes=np.frombuffer(raw['tape'],dtype='<f8').reshape(-1,5)
        first=int(np.flatnonzero(np.isfinite(quotes[:,4]))[0])
        if first!=raw['first']:
            raise ValueError('Wrong first published quote')
        warm=warm_from is not None or first>=clock.KNOWN
        witness=not warm and len(quotes) not in audit
        values,prior=history.accept(x,raw['vendor'],quotes,warm=warm,audit=witness)
        if warm:
            count['not_at_first']+=1
            continue
        audit.add(len(quotes))
        n=clock.width(len(quotes))
        if (values['paths'].shape!=(2,2,2,n,2) or len(values['live'])!=n or
            np.isfinite(values['live'][:clock.WARM,6:]).any() or np.any(values['anchor'][:clock.WARM]>=0)
            or np.any(values['schedule']<np.arange(n)) or np.any(values['schedule']>=n)):
            raise ValueError('Broken clock, 30-bar leak or action shape')
        count.update(days=1,trade=int(x['rank']<=150),prior34=int(x['x34'] is not None),
                     trade34=int(x['rank']<=150 and x['x34'] is not None),audits=int(witness),short=int(n==SHORT),
                     marks=int(np.isfinite(values['prices']).all()),
                     eligible_minutes=int(np.isfinite(values['live']).all(axis=1).sum()),
                     sequence_minutes=int((values['anchor']>=0).sum()))
        rows.append(dict(**padded(values),row=np.int32(r),day=np.int16(history.i),width=np.int16(n),
             asset=x['asset'],rank=np.int16(x['rank']),daily=np.full(34,np.nan) if x['x34'] is None else np.array(x['x34']),
             supplementary=x['supplement'],feed=np.int8(raw['vendor']),prior=np.int8(prior)))
    if warm_from is not None:
        return
    count['absent']=len(selected)-len(seen)
    if count['days']+count['absent']+count['not_at_first']!=len(selected):
        raise ValueError('Projection coverage')
    if rows:
        fields={k:np.stack([x[k] for x in rows]) for k in rows[0]}
        if set(fields)!=set(bank.ALL_FIELDS) or np.any(np.diff(fields['day'])<0):
            raise ValueError('Projection alignment')
        np.savez(folder/(PARENT+'.npz'),**fields)
    w.seal(folder,identity,month=month,coverage=count,sectors={PARENT:count},clock=clock.POLICY)


def commit(folder,key,spec,months,summary):
    w.seal(folder,key,configuration=spec,tape=spec['input']['tape'],daily=spec['input']['daily'],
           months=months,coverage=summary,sectors={PARENT:summary},clock=clock.POLICY)


def execute(source,lower=None,upper=None):
    meter=JobMeter()
    spec,ready,tape,prior,meta=config(source)
    key=storage.digest(spec)
    calendar=meta['calendar']
    dates=sorted(calendar)
    months=sorted(tape['months'])
    selected=[m for m in months if (not lower or m>=lower) and (not upper or m<=upper)]
    if not selected:
        raise ValueError('No requested development sessions')
    def path(m):
        return w.path('training','projections',key,m)
    with study.track(w.scope(),'fit',spec) as trial:
        w.emit('project_registered',attempt=trial.attempt,projection=key,first=selected[0],last=selected[-1])
        added=0
        missing=[m for m in selected if not path(m).exists()]
        if missing:
            history=frames.History(calendar)
            start=next(i for i,d in enumerate(dates) if d[:7]==missing[0])
            warm_from=dates[max(0,start-20)]
            necessary={d[:7] for d in dates if d>=warm_from and d[:7]<=missing[-1]}
            elapsed=perf_counter()
            with temporary(pack.orders,'_plans',adjusted_plans(pack.orders._plans)):
                for month,names in frames.daily_by_month(prior,necessary):
                    identity=storage.digest([key,month])
                    if month not in missing:
                        project_month(None,identity,month,history,tape,source,ready,names,warm_from=warm_from)
                        continue
                    w.guard(meter)
                    with single_writer(w.path('training','locks',key,month)):
                        f=path(month)
                        if not storage.publish(f,lambda tmp:project_month(tmp,identity,month,history,tape,source,ready,names)):
                            raise ValueError('Overlapping T4 projection')
                        w.verify(f,identity)
                        added+=storage.tree_bytes(f)
                    n=missing.index(month)+1
                    if n<3 or n%8==0 or n==len(missing):
                        s=w.guard(meter)
                        w.emit('project_progress',projection=key,month=month,done=n,of=len(missing),
                            elapsed=round(perf_counter()-elapsed,1),peak_mib=s['process_peak_working_set_bytes']//2**20,
                            free_mib=s['system_available_physical_bytes']//2**20)
        summary=Counter()
        full=all(path(m).is_dir() for m in months)
        if full:
            commits={}
            for m in months:
                data=w.verify(path(m),storage.digest([key,m]))
                summary.update(data['coverage'])
                commits[m]=storage.file_hash(path(m)/'manifest.json')
            if (summary['days']!=ready['coverage']['eligible_at_decision']
                or summary['roster']!=ready['coverage']['roster']):
                raise ValueError('Unexplained XLK exclusions')
            target=w.path('training','inputs',key)
            if storage.publish(target,lambda tmp:commit(tmp,key,spec,commits,summary)):
                added+=storage.tree_bytes(target)
            if frames.source(key)[1]['months']!=commits:
                raise ValueError('Changed month identity')
        trial.result=dict(fit=trial.key,projection=key,new_fits=0,new_bytes=added,complete=full,coverage=summary,
                          first=selected[0],last=selected[-1],resources=w.guard(meter))
        w.emit('project_end',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('source')
    p.add_argument('--start')
    p.add_argument('--end')
    args=p.parse_args()
    execute(args.source,args.start,args.end)
