"""Lossless compressed stock-day grid for the broadened T4 study, reusing the exact opening-clock projector."""
from argparse import ArgumentParser
from collections import Counter
from types import SimpleNamespace
from contextlib import contextmanager
from datetime import datetime
import gc,json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (storage,study,t4_tech_universe as scope,t4_tech_clock as clock,t4_tech_project as project,
               t4_tech_sources as source,t4_wide_bank as b,t4_wide_frames as frames,t4_wide as w)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary
from .t4_sector import single_writer

REST='other'
LAYOUT='ordered per stock-day zstd compressed numeric arrays with a separate routing index, no downcast'
GRID=(*b.NORMAL,'prices','legacy')
CODEC=pa.Codec('zstd',compression_level=1)


def configuration(binding):
    spec,key,prior,meta,tape,inventory=scope.setup(binding)
    ready=w.verify(source.location(key,'ready'),key)
    if (storage.digest(ready['source'])!=key or set(ready['months'])!=set(tape['months'])
        or max(meta['calendar'])>=w.END or spec['input']['daily']!=prior.name):
        raise ValueError('Unverified historical sources')
    data=dict(spec['input'],source=key,calendar=storage.digest(meta['calendar']),
              month_inputs=storage.digest(ready['months']))
    projection=dict(protocol=dict(scope.PLAN,stage='all additional stock paths',layout=LAYOUT,
                  computation='same minute labels, 20-session capacity lookback and cutoff as parent technology'),
             input=data,code=w.pipeline._implementation('t4_tech_blocks','t4_tech_universe','t4_tech_project',
                    't4_tech_clock','t4_wide_pack','t4_wide_frames','t4_wide_bank','t4_wide_bars','t4_research_replay'))
    return projection,storage.digest(projection),prior,meta,tape,ready


def daily_batches(folder,routing,needed):
    fields=['day','asset','sector','rank','published','legacy','supplement','prior_at','x34']
    current=None
    bank={}
    offset=0
    top=max(needed)
    for batch in pq.ParquetFile(folder/'prior.parquet').iter_batches(columns=fields,batch_size=4096,use_threads=False):
        lo,hi=np.searchsorted(routing['row'],(offset,offset+len(batch)))
        ix=routing['row'][lo:hi]
        if len(ix):
            for rid,tag,r in zip(ix,routing[lo:hi],batch.take(ix-offset).to_pylist(),strict=True):
                m=r['day'][:7]
                if m!=current:
                    if current in needed:
                        yield current,bank
                    bank={}
                    current=m
                    if current>top:
                        return
                if m in needed and r['sector']!=scope.P:
                    if r['sector']=='unknown' and not tag['funds']:
                        raise ValueError('No usable historical membership')
                    bank[int(rid)]=dict(r,original_sector=r['sector'],sector=REST,groups=tag['groups'],funds=tag['funds'])
        offset+=len(batch)
    if current in needed:
        yield current,bank


def dtype_of(layout):
    return np.dtype([(k,v,tuple(shape)) for k,v,shape in layout])


def compress_file(folder,fields,extras):
    """Only the bounded projection differs physically. Decompress into precisely the original byte layout."""
    n=len(fields['day'])
    layout=[(k,fields[k].dtype.str,fields[k].shape[1:]) for k in GRID]
    dt=dtype_of(layout)
    if not n or dt.hasobject or set(fields)!=set(b.ALL_FIELDS) or any(len(v)!=n for v in fields.values()):
        raise ValueError('Invalid execution block')
    offsets=[0]
    with (folder/'grid.bin').open('wb') as out:
        for i in range(0,n,64):
            batch=np.empty(min(64,n-i),dt)
            for k in GRID:
                batch[k]=fields[k][i:i+len(batch)]
            for j,row in enumerate(batch):
                content=row.tobytes()
                compressed=CODEC.compress(content)
                if j==0 and CODEC.decompress(compressed,dt.itemsize).to_pybytes()!=content:
                    raise ValueError('Non-lossless day projection')
                out.write(compressed)
                offsets.append(out.tell())
    if len(offsets)!=n+1 or min(np.diff(offsets))<=0:
        raise ValueError('Grid index mismatch')
    stock={k:fields[k] for k in b.META}
    np.savez(folder/'index.npz',**stock,**extras,offset=np.asarray(offsets,dtype='<i8'))
    storage.write(folder/'layout.json',layout)
    return dict(stock_days=n,uncompressed=n*dt.itemsize,compressed=offsets[-1])


class Writer:
    def __init__(self,names):
        self.names=names

    def __getattr__(self,k):
        return getattr(np,k)

    def savez(self,path,**fields):
        meta=[self.names[int(i)] for i in fields['row']]
        extras={k:np.asarray([r[k] for r in meta]) for k in ('original_sector','groups','funds')}
        compress_file(path.parent,fields,extras)


def month(folder,key,m,history,tape,source_id,ready,names,warm_from=None):
    with temporary(project,'PARENT',REST),temporary(project,'np',Writer(names)):
        project.project_month(folder,storage.digest([key,m]),m,history,tape,source_id,ready,names,warm_from=warm_from)


def export(binding,lower=None,upper=None):
    spec,key,folder,meta,tape,ready=configuration(binding)
    calendar=meta['calendar']
    months=sorted(ready['months'])
    selected=[m for m in months if (not lower or lower<=m) and (not upper or m<=upper)]
    if not selected:
        raise ValueError('No dates requested')
    meter=JobMeter()
    source_id=spec['input']['source']
    path=lambda m:w.path('training','projections',key,m)
    with study.track(w.scope(),'fit',spec) as trial:
        w.emit('grid_start',attempt=trial.attempt,projection=key,first=selected[0],last=selected[-1])
        added=0
        pending=[m for m in selected if not path(m).is_dir()]
        if pending:
            r=scope.root(spec['input']['roster'],'membership','routing.npy')
            routing=np.load(r,mmap_mode='r',allow_pickle=False)
            history=frames.History(calendar)
            days=sorted(calendar)
            first=next(j for j,d in enumerate(days) if d[:7]==pending[0])
            warm_from=days[max(0,first-20)]
            needed={d[:7] for d in days if warm_from<=d and d[:7]<=pending[-1]}
            done=0
            with temporary(project.pack.orders,'_plans',project.adjusted_plans(project.pack.orders._plans)):
                for m,names in daily_batches(folder,routing,needed):
                    w.guard(meter)
                    args=(key,m,history,tape,source_id,ready,names)
                    if m not in pending:
                        month(None,*args,warm_from=warm_from)
                        continue
                    with single_writer(w.path('training','locks',key,m)):
                        if not storage.publish(path(m),lambda t:month(t,*args)):
                            raise ValueError('Simultaneous T4 grid')
                        w.verify(path(m),storage.digest([key,m]))
                        added+=storage.tree_bytes(path(m))
                    done+=1
                    gc.collect()
                    if done<=2 or done%8==0:
                        state=w.guard(meter)
                        w.emit('grid_progress',month=m,done=done,total=len(pending),peak=state['process_peak_working_set_bytes']//2**20,
                               seconds=round(state['elapsed_s']),mib=added//2**20)
            if done!=len(pending):
                raise ValueError('Month missing from routing')
        total=Counter()
        closed=all(path(m).is_dir() for m in months)
        if closed:
            commits={}
            for m in months:
                evidence=w.verify(path(m),storage.digest([key,m]))
                total.update(evidence['coverage'])
                commits[m]=storage.file_hash(path(m)/'manifest.json')
            if total['days']!=ready['coverage']['eligible_at_decision'] or total['roster']!=ready['coverage']['roster']:
                raise ValueError('Missing orders in industry grid')
            final=w.path('training','inputs',key)
            with single_writer(w.path('training','locks',key,'seal')):
                if storage.publish(final,lambda tmp:w.seal(tmp,key,months=commits,coverage=total,
                       configuration=spec,tape=spec['input']['tape'],daily=spec['input']['daily'],clock=clock.POLICY)):
                    added+=storage.tree_bytes(final)
                if frames.source(key)[1]['months']!=commits:
                    raise ValueError('Substituted industry grid')
        trial.result=dict(projection=key,new_fits=0,new_bytes=added,coverage=total,complete=closed,
                          first=selected[0],last=selected[-1],resources=w.guard(meter))
        w.emit('grid_end',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('--start')
    p.add_argument('--end')
    args=p.parse_args()
    export(args.binding,args.start,args.end)
