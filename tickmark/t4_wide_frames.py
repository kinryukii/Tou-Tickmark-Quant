"""T4 single-writer monthly projections with restartable sector shards."""
from argparse import ArgumentParser
from collections import Counter,defaultdict,deque
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from . import storage,study,t4_wide as w,t4_wide_bars as bars,t4_wide_pack as pack
from .layout import safe_child
from .t4_minute_index import verified_payload
from .resources import JobMeter
from .t4_sector import single_writer


def contracts(key):
    if len(key)!=64 or any(ch not in '0123456789abcdef' for ch in key):
        raise ValueError('Expected tape identity')
    tape=bars.verified(w.path('training','tapes',key))
    prior,meta=bars.daily.source()
    if prior.name!=tape['daily'] or max(meta['calendar'])>=w.END:
        raise ValueError('Daily projection mismatch')
    spec=w.register('execution inputs, all minute counterfactuals and legacy labels only',
           dict(tape=key,daily=prior.name,calendar=storage.digest(meta['calendar'])),
           (*pack.CODE,'t4_wide_frames'),terms=pack.TERMS)
    return spec,tape,prior,meta


def verified_tape(tape,month):
    parent=tape['owners'][month]
    folder=w.path('training','blocks',parent,month)
    if storage.file_hash(safe_child(folder,'manifest.json'))!=tape['months'][month]:
        raise ValueError('Substituted T4 monthly commitment')
    return verified_payload(folder,storage.digest([parent,month]),'bars.parquet')


def daily_by_month(prior,needed):
    row=0
    current=None
    names={}
    cols=['day','asset','sector','rank','published','legacy','supplement','prior_at','x34']
    for b in pq.ParquetFile(prior/'prior.parquet').iter_batches(columns=cols,batch_size=4096,use_threads=False):
        for i,d in enumerate(b['day'].to_pylist()):
            month=d[:7]
            if month!=current:
                if current in needed:
                    yield current,names
                current=month
                names={}
            if month in needed and b['sector'][i].as_py()!='unknown':
                names[row]={k:b[k][i].as_py() for k in cols}
            row+=1
        if current>max(needed):
            break
    if current in needed:
        yield current,names


class History:
    def __init__(self,calendar):
        self.calendar=calendar
        self.index={d:i for i,d in enumerate(sorted(calendar))}
        self.records=defaultdict(deque)
        self.last={}
        self.i=-1

    def step(self,day):
        idx=self.index[day]
        if idx<self.i:
            raise ValueError('Market days out of order')
        if idx!=self.i:
            self.i=idx
            for key in list(self.records):
                q=self.records[key]
                while q and q[0][0]<idx-20:
                    q.popleft()
                if not q:
                    del self.records[key]
            self.last={k:a for k,a in self.last.items() if a[0]>=idx-1}

    def accept(self,info,vendor,tape,*,warm=False,audit=False):
        day,a=info['day'],info['asset']
        self.step(day)
        times=self.calendar[day]
        op,closed=map(datetime.fromisoformat,times[:2])
        if info['published']>(op+60*pack.CLOCK).isoformat() or (info['prior_at'] and info['prior_at']>=day):
            raise ValueError('Look-ahead in projected inputs')
        key=(a,vendor,len(tape))
        q=self.records[key]
        daily=info['legacy']
        source=1 if daily is not None else 0
        earlier=self.last.get((a,vendor))
        if daily is None and earlier and earlier[0]==self.i-1 and bars.VENDORS[vendor]=='finnhub_archive':
            daily=earlier[1]
            source=2
        if q and q[-1][0]>=self.i:
            raise ValueError('Duplicate security within session')
        if warm:
            _,profile=pack.indexed(a,op,closed,tape)
            capture=pack.local._Features.capture(profile,5)
            values=None
        else:
            values,capture=pack.project(a,day,times,tape,tuple(x for _,x in q),daily,info['rank']<=150,audit=audit)
        q.append((self.i,capture))
        if np.isfinite(tape[:,4]).all() and tape[0,4]>0 and tape[-1,4]>0:
            self.last[a,vendor]=(self.i,[tape[-1,3]/tape[0,0]-1,np.log1p(tape[:,4].sum())])
        return values,source


def pad(values):
    width=values['live'].shape[0]
    if width==pack.WIDTH:
        return
    if width!=144:
        raise ValueError('Unrecognized session')
    for name,axis,blank in (('history',1,0),('anchor',0,-1),('live',0,np.nan),('paths',3,np.nan),('schedule',1,143)):
        current=values[name]
        shape=list(current.shape)
        shape[axis]=pack.WIDTH-width
        values[name]=np.concatenate((current,np.full(shape,blank,current.dtype)),axis=axis)


def emit_month(folder,key,month,tape,names,history,*,warm_from=None):
    pf,meta=verified_tape(tape,month)
    if len(names)!=meta['coverage']['classified']:
        raise ValueError('Missing projected plans')
    groups=defaultdict(list)
    counts=defaultdict(Counter)
    seen=set()
    for b in pq.ParquetFile(pf).iter_batches(batch_size=128,use_threads=False):
        for row in b.to_pylist():
            idx=row['row']
            info=names[idx]
            if idx in seen:
                raise ValueError('Duplicate T4 tape')
            seen.add(idx)
            if warm_from and info['day']<warm_from:
                continue
            x=np.frombuffer(row['tape'],dtype='<f8').reshape(-1,5)
            # No quote at minute 60 means no reference. No routing or historical features from future quotes.
            warm=bool(warm_from) or row['first']>=59
            value,source=history.accept(info,row['vendor'],x,warm=warm)
            if warm:
                if not warm_from:
                    counts[info['sector']]['no_eligible_print']+=1
                continue
            sector=info['sector']
            c=counts[sector]
            c['days']+=1
            c['legacy_prior.'+str(source)]+=1
            c['trade']+=int(info['rank']<=150)
            c['supplement']+=int(info['supplement'])
            c['prior34']+=int(info['x34'] is not None)
            duration=len(x)
            c['short']+=int(duration==210)
            c['marks']+=int(np.isfinite(value['prices']).all())
            c['priced']+=int(np.isfinite(value['paths'][:,:,0,:,0]).any())
            c['legacy_fit_rows']+=int(np.isfinite(value['legacy'][:,:17]).all(axis=1).sum())
            c['eligible_minutes']+=int(np.isfinite(value['live']).all(axis=1).sum())
            c['sequence_minutes']+=int((value['anchor']>=0).sum())
            pad(value)
            groups[sector].append(dict(**value,row=np.int32(idx),day=np.int16(history.i),
                       width=np.int16(duration-66),asset=info['asset'],rank=np.int16(info['rank']),
                       daily=np.full(34,np.nan) if info['x34'] is None else np.array(info['x34']),
                       supplementary=info['supplement'],feed=np.int8(row['vendor']),prior=np.int8(source)))
    if warm_from:
        return
    if len(seen)!=meta['coverage']['archived']:
        raise ValueError('Missing source rows')
    for idx,info in names.items():
        c=counts[info['sector']]
        c['roster']+=1
        c['all_trade']+=int(info['rank']<=150)
        if idx not in seen:
            c['absent']+=1
    for sector in sorted(groups):
        raw=groups.pop(sector)
        fields={name:np.stack([record[name] for record in raw]) for name in raw[0]}
        if np.any(np.diff(fields['day'])<0):
            raise ValueError('Unsorted T4 block')
        np.savez(folder/(sector+'.npz'),**fields)
        del raw,fields
    total=Counter()
    for s,c in counts.items():
        if c['days']+c['absent']+c['no_eligible_print']!=c['roster']:
            raise ValueError('Plan denominator mismatch')
        total.update(c)
    w.seal(folder,key,month=month,sectors=counts,coverage=total)


def source(key):
    f=w.path('training','inputs',key)
    m=w.verify(f,key)
    return f,m


def plan(tape,start=None,end=None):
    meter=JobMeter()
    spec,t,prior,meta=contracts(tape)
    ident=storage.digest(spec)
    months=sorted(t['months'])
    calendar=meta['calendar']
    all_days=sorted(calendar)
    with study.track(w.scope(),'fit',spec) as trial:
        w.emit('registered',attempt=trial.attempt,design=trial.key,inputs=ident,first=start,last=end)
        want=[m for m in months if (not start or m>=start) and (not end or m<=end)]
        if not want:
            raise ValueError('No scheduled T4 input months')
        def dest(m):
            return w.path('training','projections',ident,m)
        need=[m for m in want if not dest(m).is_dir()]
        counts=Counter()
        inc=0
        if need:
            history=History(calendar)
            first=next(i for i,d in enumerate(all_days) if d[:7]==need[0])
            warm_from=all_days[max(0,first-20)]
            sequence={d[:7] for d in all_days if warm_from<=d and d[:7]<=need[-1]}
            clock=perf_counter()
            n=0
            for m,names in daily_by_month(prior,sequence):
                folder=dest(m)
                k=storage.digest([ident,m])
                if m not in need:
                    emit_month(None,k,m,t,names,history,warm_from=warm_from)
                    continue
                with single_writer(w.path('training','locks',ident,m)):
                    w.guard(meter)
                    made=storage.publish(folder,lambda tmp:emit_month(tmp,k,m,t,names,history))
                    block=w.verify(folder,k)
                    if not made:
                        raise ValueError('Concurrent overlapping T4 lanes')
                    inc+=storage.tree_bytes(folder)
                counts.update(block['coverage'])
                n+=1
                resources=w.guard(meter)
                elapsed=perf_counter()-clock
                if n<=2 or n%6==0 or m==need[-1]:
                    w.emit('projection',month=m,done=n,total=len(need),rows=counts['days'],elapsed=round(elapsed,2),
                         bytes=inc,job_peak=resources['job_peak_commit_bytes'],available=resources['system_available_physical_bytes'],
                         eta=round((len(need)-n)*elapsed/n))
        all_done=all(dest(m).is_dir() for m in months)
        if all_done:
            commits={}
            sectors=defaultdict(Counter)
            whole=Counter()
            for m in months:
                f=dest(m)
                block=w.verify(f,storage.digest([ident,m]))
                commits[m]=storage.file_hash(f/'manifest.json')
                whole.update(block['coverage'])
                for s,c in block['sectors'].items():
                    sectors[s].update(c)
            if whole['roster']!=meta['coverage']['classified']:
                raise ValueError('Projection changed disclosed coverage')
            f=w.path('training','inputs',ident)
            if storage.publish(f,lambda tmp:w.seal(tmp,ident,tape=tape,daily=prior.name,
                                     months=commits,sectors=sectors,coverage=whole)):
                inc+=storage.tree_bytes(f)
            source(ident)
        trial.result=dict(fit=trial.key,inputs=ident,new_fits=0,new_bytes=inc,all_complete=all_done,
                          months=[want[0],want[-1]],coverage=counts,resources=meter.snapshot())
        w.emit('projection_end',**trial.result)


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    parser.add_argument('--start')
    parser.add_argument('--end')
    args=parser.parse_args()
    plan(args.tape,args.start,args.end)


if __name__=='__main__':
    main()
