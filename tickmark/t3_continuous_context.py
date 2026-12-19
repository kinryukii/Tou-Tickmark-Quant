"""Reproject existing specialist features over the expanded support, keeping their own clocks."""
from collections import Counter
import gc
import json

import pyarrow.parquet as pq

from . import (storage,study,t3_continuous_market as market,t3_early_market as early,t3_long_inputs as li,
               t3_long_context as context,t3_long_scales as scales)
from .resources import JobMeter

OPTIONS=('mechanisms','scales')


def design(layout,b,ek,kind):
    if kind not in OPTIONS:
        raise ValueError('Unknown continuous context')
    dirs,meta=market.panels(layout,b,ek)
    if kind=='scales':
        config,_,before=scales.design(layout,b,ek)
        old=config['source']
    else:
        old,_,before=context.design(layout,b,ek)
    if before['id']!=meta['source']['parent']:
        raise ValueError('Context and continuous coverage mismatch')
    code=[storage.file_hash(f) for f in (market.__file__,__file__)]
    spec=dict(old,panels=meta['id'],source_panels=meta['source'],code=old['code']+code,
              protocol=dict(old['protocol'],benchmark=market.RULES,
                        proxy='adjusted ETF ratios for lagged residuals only; confirmed raw ETF returns for labels',
                        variant='continuous eligibility, unchanged lagged residual and filing definitions'))
    if kind=='scales':
        spec=dict(config,source=spec,code=config['code']+code)
    return spec,dirs,meta


def mechanisms(tmp,layout,b,ek,spec,dirs,meta):
    tech=context.tech
    spy,receipt=tech.residual.load_market(layout.data,li.END,expected_inventory=spec['residual'])
    vote,observed=context.votes(layout,spec)
    series={k:dict(context.market.etf._tech_rows(layout.data,v,{})) for k,v in spec['etfs'].items()}
    counts=Counter()
    audits=[]
    file=tmp/'features.parquet'
    with pq.ParquetWriter(file,context.SCHEMA,compression='zstd') as writer:
        for i,src in enumerate(dirs):
            loaded,_=li.market(layout,b) if i else early.load(layout,b,early.bind(layout,b,ek))
            audits.append(context.layer(src,writer,loaded,series,spy,vote,meta['calendar'],counts,layout,spec))
            del loaded
            gc.collect()
    storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),panels=meta['id'],counts=counts,
                  spy=receipt['delivery_id'],votes=observed,audits=audits,sha256=storage.file_hash(file)))


def verified(layout,b,ek,kind):
    spec,_,_=design(layout,b,ek,kind)
    return (context if kind=='mechanisms' else scales).verified(layout,spec)


def run(layout,b,ek,kind,*,verify=False):
    spec,dirs,meta=design(layout,b,ek,kind)
    if kind=='mechanisms':
        dest,build,check=context.folder(layout,spec),mechanisms,context.verified
    else:
        dest,build,check=scales.directory(layout,spec),scales.build,scales.verified
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        changed=not verify and storage.publish(dest,lambda f:build(f,layout,b,ek,spec,dirs,meta))
        _,m=check(layout,spec)
        trial.result=dict(id=m['id'],summary=storage.digest(m),new_fits=0,
            counts=m['counts'],new_bytes=storage.tree_bytes(dest) if changed else 0,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
