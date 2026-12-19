"""Single-pass loading for new T3 second stages. Uses the frozen OOF and fold receipt schemas."""
from collections import Counter
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import storage,t3_long_read as read,t3_long_runner as runner,t3_long_bank as bank
from .layout import safe_child


def windows(d,g):
    """Only examine the contiguous day slice. Rows can have different trading eligibility."""
    starts=np.asarray(d.windows(),dtype=np.int64)
    if (len(starts)==0 or starts[-1]!=len(d.days) or np.any(g.day[1:]<g.day[:-1])
        or np.any(np.diff(starts)<=0) or (len(g.day) and (g.day[0]<0 or g.day[-1]>=len(d.days)))):
        raise ValueError('Unordered day grid')
    lo=g.day.searchsorted(starts)
    hi=g.day.searchsorted(starts+bank.plan.BLOCK)
    for s,i,j in zip(starts,lo,hi,strict=True):
        yield int(s),np.flatnonzero(g.trade[i:j])+i


def payload(path,digest):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Changed receipt or OOF payload')
    return raw


def consume(data,g,idx,key,origin,units,doc,values,tally,reasons):
    columns=[*read.KEYS,'group_row','shadow',*units,*[k+'_reason' for k in units]]
    with pq.ParquetFile(pa.BufferReader(data)) as f:
        t=f.read(columns=columns,use_threads=False)
    meta=t.schema.metadata or {}
    if (origin>=read.li.END or len(t)!=len(idx) or meta.get(b'fit')!=key.encode()
        or meta.get(b'origin')!=origin.encode() or meta.get(b'group')!=g.name.encode()
        or meta.get(b'target')!=g.target.encode() or json.loads(meta[b'units'])!=doc['units']
        or not np.array_equal(t['group_row'].to_numpy(),idx)
        or not np.array_equal(t['shadow'].to_numpy(),g.shadow[idx])):
        raise ValueError('Incorrect OOF identity, clock or row numbers')
    for col,field in read.KEYS.items():
        if not np.array_equal(t[col].to_numpy(),getattr(g,field)[idx]):
            raise ValueError('Unaligned OOF field '+col)
    for k in units:
        v=t[k].to_numpy()
        reason=t[k+'_reason'].to_numpy()
        if (reason.dtype.kind not in 'iu' or np.any(reason<0) or np.any(reason>max(runner.CODES))
            or np.isinf(v).any() or not np.array_equal(np.isfinite(v),reason==0)):
            raise ValueError('Invalid or untracked forecast')
        counts=np.bincount(reason,minlength=1)
        if int(counts[0])!=doc['valid'][k]:
            raise ValueError('Changed scored row count')
        values[k][idx]=v
        tally[k]+=int(counts[0])
        for j in np.flatnonzero(counts[1:])+1:
            reasons[k,int(j)]+=int(counts[j])


def stage(d,g,key,roots,fields=None,*,expected,weights=False):
    """Read each receipt and projection once. Keep provenance, model digests and reason counts."""
    if not expected:
        raise ValueError('Expected group receipt required')
    r=read.checked_group(roots,key,g.name,expected=expected)
    if (r['target']!=g.target or r['rows']!=len(g.ids) or r['eligible']!=int(g.trade.sum())
        or len(r['folds'])!=len(d.windows())):
        raise ValueError('Unmatched groups')
    tally,reasons,warning,selected=(Counter() for _ in range(4))
    values,units={},{}
    for (start,idx),record in zip(windows(d,g),r['folds'],strict=True):
        tag=d.days[start] if start<len(d.days) else 'terminal'
        origin=d.origin(start)
        if record['tag']!=tag:
            raise ValueError('Incorrect fold')
        home=roots['training']/g.name/tag
        doc=json.loads(payload(safe_child(home,'receipt.json'),record['receipt']))
        if (doc['fit']!=key or doc['origin']!=origin or doc['tag']!=tag or doc['group']!=g.name
            or doc['terminal']!=(tag=='terminal') or record['rows']!=len(idx) or doc['rows']!=len(idx)
            or bool(len(idx))!=bool(doc['oof']) or any(record[k]!=doc[k] for k in ('oof','fits','valid'))
            or any(v.get('last','')>=origin for v in doc['stats'].values() if isinstance(v,dict))):
            raise ValueError('Incorrect fold identity, counts or label release')
        if weights and doc['model'] and storage.file_hash(safe_child(home,'weights.z'))!=doc['model']:
            raise ValueError('Changed model')
        if not units:
            units={k:v for k,v in doc['units'].items() if fields is None or k in fields}
            if not units or fields is not None and set(fields)!=set(units):
                raise ValueError('Unregistered model fields')
            values={k:np.full(len(g.ids),np.nan) for k in units}
        if any(doc['units'][k]!=v for k,v in units.items()):
            raise ValueError('Forecast units changed')
        warning.update(doc['warnings'])
        chosen=doc['selected']
        if isinstance(chosen,dict):
            chosen=chosen.get('selected',[])
        if isinstance(chosen,list):
            selected.update(v for v in chosen if isinstance(v,int))
        if len(idx):
            p=safe_child(roots['results']/g.name/tag,'oof.parquet')
            consume(payload(p,doc['oof']),g,idx,key,origin,units,doc,values,tally,reasons)
    return SimpleNamespace(values=values,units=units,counts=tally,reasons=reasons,warning=warning,
                           selected=selected,receipt=r,id=storage.digest(r))


def load(d,g,source,fields=None,*,weights=True):
    k,r,m=source
    return stage(d,g,k,r,fields,expected=m['groups'][g.name]['manifest'],weights=weights)
