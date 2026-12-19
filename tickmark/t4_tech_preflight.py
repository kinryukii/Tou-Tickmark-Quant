"""Exercise real short and normal sessions before launching full stock and ETF fits."""
from argparse import ArgumentParser
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import gc
import numpy as np
from . import (storage,study,t4_tech_views as view,t4_tech_blocks as blocks,t4_tech_sampled as sample,
               t4_tech_universe as universe,t4_tech_open_bank as opened,t4_tech_stock as individual,
               t4_wide as w,t4_wide_bank as b,t4_tech_inputs as inputs,t4_wide_context as ctx)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

MONTH='2024-11'


def subset(binding,grid):
    m,_=inputs.verify(binding)
    base,_=opened.reference(m['parent'])
    block,key,_,meta,_,other=blocks.configuration(binding)
    if key!=grid or MONTH not in base.months:
        raise ValueError('No registered pilot')
    roster=block['input']['roster']
    root=universe.root(roster,'membership')
    membership=w.verify(root,roster)
    one={MONTH:base.hashes[MONTH]}
    md=w.path('training','projections',grid,MONTH)
    two={MONTH:storage.file_hash(md/'manifest.json')}
    sources=[]
    for k,r in ((base.id,base.ready),(grid,other)):
        manifest=w.verify(w.path('training','projections',k,MONTH),storage.digest([k,MONTH]),all_files=False)
        if manifest['month']!=MONTH:
            raise ValueError('Bad opening month')
        sources.append((storage.digest(r['source']),
                        dict(r,coverage=dict(eligible_at_decision=manifest['coverage']['days']))))
    ref=SimpleNamespace(**{**vars(base),'months':[MONTH],'projections':[base.id,grid],
              'commits_by_grid':[one,two],'raw_sources':sources,'symbols':membership['universe'],
              'hashes':[one,two],'tape_key':m['tape']})
    return ref,root


def equal(left,right):
    if left.keys()!=right.keys():
        raise ValueError('Different fields')
    for k in left:
        a,d=left[k],right[k]
        if a.dtype!=d.dtype or not np.array_equal(a,d,equal_nan=a.dtype.kind in 'fc'):
            raise ValueError('Changed '+k)


def measured(bk,meter):
    contents=bk.order
    take=np.unique(np.concatenate([np.flatnonzero((contents['which']==which)&(bk.meta['width']==length))[:12]
                   for which in (0,1) for length in (b.WIDTH,b.SHORT)]))
    if len(take)<24 or len(np.unique(bk.meta['width'][take]))<2:
        raise ValueError('Pilot lacks both widths')
    before=perf_counter()
    data=bk.load(take,blocks.GRID)
    elapsed=perf_counter()-before
    for side,stress in ((0,None),(0,1),(1,0),(1,1)):
        piece=bk.load(take,blocks.GRID,side=side,stress=stress)
        equal(piece,dict(data,paths=view.path_subset(data['paths'],side,stress)))
    for code in bk.groups:
        g=bk.groups[code]
        indices=np.flatnonzero(bk.which[take]==code)
        if not len(indices):
            continue
        positions=contents['pos'][take[indices]]
        if not g.which:
            with np.load(g.path,allow_pickle=False) as source:
                for k in blocks.GRID:
                    equal({k:data[k][indices]},{k:source[k][positions]})
        else:
            with g.path.open('rb') as f:
                for i,j in zip(indices,positions):
                    start,end=g.offset[j:j+2]
                    f.seek(int(start))
                    blob=blocks.CODEC.decompress(f.read(int(end-start)),g.dtype.itemsize)
                    if b''.join(data[k][i].tobytes() for k in blocks.GRID)!=blob.to_pybytes():
                        raise ValueError('Compressed fields changed')
    raw=bk.raw(take)
    if raw.shape!=(len(take),390,5) or not np.isfinite(raw[:,:28,4]).any(axis=1).all():
        raise ValueError('Delayed enrollment')
    del raw
    bk.quotes.clear()
    first=bk.day0
    counts={}
    for side in (0,1):
        q=ctx.train_rows(bk,take,side)
        if len(q[0])<len(take) or not np.isfinite(q[2]).all():
            raise ValueError('Missing pilot training labels')
        counts[str(side)]=len(q[0])
    if len(bk.history(first+1))!=np.count_nonzero(contents['day']==first):
        raise ValueError('Clock mismatch')
    limited=bk.dates(first,first+6)[:384]
    table={}
    individual.accumulate(table,bk,limited,lambda:w.guard(meter))
    if not table:
        raise ValueError('No independent names')
    one=next(iter(table))
    rows=limited[bk.meta['asset'][limited]==one]
    for side in (0,1):
        direct=individual.blank()
        ctx.add_minutes(bk,rows,side,direct)
        for name,state in direct.items():
            actual=table[one][side][name]
            np.testing.assert_allclose(state['gram'],actual['gram'],rtol=1.e-10,atol=1.e-7)
            if any(state[k]!=actual[k] for k in ('days','plans','rows')):
                raise ValueError('Sufficient statistics lost orders')
    return dict(verified=len(take),sample_seconds=elapsed,coverage=len(contents),labels=counts,
                individual=len(table),ticker_inputs=len(limited))


def execute(binding,grid,profile):
    m,acc=sample.certify(binding,profile)
    spec=dict(protocol=dict(universe.PLAN,stage='opening bank integration checks and resource pilot',month=MONTH,
              test='direct byte parity, paths, both sides, normal and short days, maturity, per-stock versus plain moments'),
              input=dict(binding=binding,grid=grid,optimizer=acc),code=w.pipeline._implementation(*view.CODE,
                    't4_tech_preflight','t4_tech_stock','t4_tech_sampled','t4_tech_fast'))
    key=storage.digest(spec)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial:
        w.emit('preflight',attempt=trial.attempt)
        ref,root=subset(binding,grid)
        with TemporaryDirectory(dir=w.path('training','progress'),prefix='.grid-check-') as temp:
            dest=Path(temp)
            view.create_index(dest,spec,key,ref,root,meter)
            support=w.verify(dest,key)
            with temporary(view,'index_location',lambda i:dest),view.provider(ref,support,key,view.ALL,acc) as (_,base):
                with sample.apply(acc,'individual'):
                    bank=b.Bank(base,view.ALL)
                    result=measured(bank,meter)
                    del bank
                    gc.collect()
        trial.result=dict(**result,new_fits=0,new_bytes=0,resources=w.guard(meter))
        w.emit('preflight_ok',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('grid')
    p.add_argument('profile')
    a=p.parse_args()
    execute(a.binding,a.grid,a.profile)
