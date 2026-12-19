"""Bind OOF rows to their exact training origin, sample identities, endpoints and units."""
from collections import Counter
from types import SimpleNamespace
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (storage,t3_long_inputs as li,t3_long_bank as bank,t3_long_runner as runner,
               t3_sector_train as controls,t3_sector_plan as plan,t3_deep as deep)
from .layout import safe_child

KEYS=dict(sample_id='ids',decision_at='decision',available_at='entry',end_at='end',asset='asset')


def verify_keys(t,g,idx,key,origin):
    if not (t.schema.metadata and t.schema.metadata.get(b'fit')==key.encode() and
        t.schema.metadata.get(b'origin')==origin.encode() and origin<li.END and len(t)==len(idx)):
        raise ValueError('Unexpected OOF origin')
    if any(not np.array_equal(bank.strings(t,k),getattr(g,field)[idx]) for k,field in KEYS.items()):
        raise ValueError('Mismatched OOF identity or execution clock')


def checked_group(roots,key,name,*,expected=None):
    folder=roots['training']/name/'summary'
    r=storage.read(safe_child(folder,'fit.json'))
    if (r['fit']!=key or r['group']!=name or not r['folds'] or r['folds'][-1]['tag']!='terminal'
        or expected is not None and expected!=storage.digest(r)):
        raise ValueError('Unverified output group '+name)
    return r


def stage(d,g,key,roots,fields=None,*,expected=None,weights=False):
    r=checked_group(roots,key,g.name,expected=expected)
    if (r['target']!=g.target or r['rows']!=len(g.ids) or
        r['eligible']!=int(g.trade.sum()) or len(r['folds'])!=len(d.windows())):
        raise ValueError('Different cohort or target '+g.name)
    values={}
    tally=Counter()
    units={}
    selected=Counter()
    warning=Counter()
    reasons=Counter()
    for start,rec in zip(d.windows(),r['folds'],strict=True):
        origin=d.origin(start)
        tag=d.days[start] if start<len(d.days) else 'terminal'
        if rec['tag']!=tag:
            raise ValueError('Unaligned validation grid')
        dest=roots['training']/g.name/tag
        out=roots['results']/g.name/tag
        doc=runner.read_checkpoint(dest,out,key,origin,tag,g.name,deep=weights)
        if (rec['receipt']!=storage.file_hash(dest/'receipt.json') or doc['oof']!=rec['oof'] or
            doc['fits']!=rec['fits'] or rec['valid']!=doc['valid'] or
            any(a.get('last','')>=origin for a in doc['stats'].values() if isinstance(a,dict))):
            raise ValueError('Changed checkpoint or immature outcome')
        if not units:
            units={k:v for k,v in doc['units'].items() if fields is None or k in fields}
            if fields is not None and set(fields)!=set(units):
                raise ValueError('Absent model arm '+str(set(fields)-set(units)))
            values={k:np.full(len(g.ids),np.nan) for k in units}
        if any(doc['units'].get(k)!=v for k,v in units.items()):
            raise ValueError('Prediction units changed')
        warning.update(doc['warnings'])
        chosen=doc['selected']
        if isinstance(chosen,dict):
            chosen=chosen.get('selected',[])
        if isinstance(chosen,list):
            selected.update(int(v) for v in chosen if isinstance(v,int))
        idx=bank.forward(g,start,len(d.days))
        if len(idx)!=doc['rows'] or bool(len(idx))!=bool(doc['oof']):
            raise ValueError('Different scoreable records')
        if not len(idx):
            continue
        p=safe_child(out,'oof.parquet')
        if not weights and storage.file_hash(p)!=doc['oof']:
            raise ValueError('OOF not from this training fold')
        t=pq.read_table(p,columns=[*KEYS,'group_row','shadow',*units,*[k+'_reason' for k in units]],use_threads=False)
        verify_keys(t,g,idx,key,origin)
        if (t.schema.metadata[b'group']!=g.name.encode() or t.schema.metadata[b'target']!=g.target.encode() or
            json.loads(t.schema.metadata[b'units'])!=doc['units'] or
            not np.array_equal(t['group_row'].to_numpy(),idx) or
            not np.array_equal(np.asarray(t['shadow']),g.shadow[idx])):
            raise ValueError('Forecast cohort changed')
        for k in units:
            v=t[k].to_numpy()
            z=t[k+'_reason'].to_numpy()
            if (not np.array_equal(np.isfinite(v),z==0) or int((z==0).sum())!=doc['valid'][k]
                or np.isinf(v).any() or np.any(z>max(runner.CODES))):
                raise ValueError('Unexplained missing forecast')
            values[k][idx]=v
            tally[k]+=int((z==0).sum())
            reasons.update({(k,j):int(n) for j,n in enumerate(np.bincount(z)) if n and j})
    return SimpleNamespace(values=values,units=units,counts=tally,reasons=reasons,warning=warning,
                            selected=selected,receipt=r,id=storage.digest(r))


def reference(key,roots,*,weights=False):
    manifest=controls.verified_manifest(roots,key)
    tables=[]
    tags=[]
    for row in manifest['folds']:
        tag=row['window']
        dest=roots['training']/tag
        r=storage.read(safe_child(dest,'receipt.json'))
        origin=r['origin']
        if (row['fit_receipt']!=storage.file_hash(dest/'receipt.json') or r['fit']!=key or
            any(m['last_maturity']>=origin for m in r['models'].values())):
            raise ValueError('Broken training receipt or late label')
        if weights and storage.file_hash(safe_child(dest,'fit.joblib'))!=r['sha256']:
            raise ValueError('Wrong weights')
        if tag=='terminal':
            if origin[:10]!=li.END or not r['terminal']:
                raise ValueError('Invalid final origin')
            continue
        if tag>=li.END or tag!=origin[:10] or r['terminal']:
            raise ValueError('Unexpected forward fold')
        out=roots['results']/tag
        ref=controls.checked(out,'oof.parquet',key,origin)
        if (ref['fit_receipt']!=row['fit_receipt'] or ref['rows']!=row['rows'] or
            storage.file_hash(out/'receipt.json')!=row['oof_receipt']):
            raise ValueError('Unpaired model receipt')
        t=pq.read_table(out/'oof.parquet',use_threads=False)
        if (t.schema.metadata[b'fit']!=key.encode() or t.schema.metadata[b'origin']!=origin.encode()
            or t.schema.metadata[b'data']!=manifest['version'].encode() or len(t)!=row['rows']
            or pc.max(t['end_at']).as_py() and pc.max(t['end_at']).as_py()>=li.END):
            raise ValueError('Unexpected control forecasts')
        tables.append(t.append_column('origin',pa.array([origin]*len(t),type=pa.string())))
        tags.append(tag)
    result=pa.concat_tables(tables)
    if len(result)!=manifest['rows'] or pc.count_distinct(result['sample_id']).as_py()!=len(result):
        raise ValueError('Incomplete or repeated control sample')
    return SimpleNamespace(table=result,manifest=manifest,origins=tags)


def aligned(d,g,ref,*,shorter=False):
    if g.kind!='sector':
        raise ValueError('Sector-only controls')
    tab=ref.table.filter(pc.equal(ref.table['benchmark'],g.name))
    order=pc.index_in(tab['sample_id'],value_set=pa.array(g.ids,type=pa.string()))
    if order.null_count:
        raise ValueError('Outside the declared comparison')
    idx=order.to_numpy()
    if any(not np.array_equal(bank.strings(tab,k),getattr(g,field)[idx]) for k,field in KEYS.items()):
        raise ValueError('Changed control dates')
    starts={d.days[s]:s for s in d.starts}
    when=np.array([starts.get(v[:10],-1) for v in bank.strings(tab,'origin')],dtype=int)
    if (np.any(when<0) or np.any(when>g.day[idx]) or
        np.any(g.day[idx]-when>=plan.BLOCK) or not g.trade[idx].all()):
        raise ValueError('Fold misalignment')
    expected=np.flatnonzero(g.trade & (g.day>=d.starts[0]))
    if not shorter and not np.array_equal(idx,expected):
        raise ValueError('Control coverage changed')
    names=plan.arms(g.name)
    values={k:np.full(len(g.ids),np.nan) for k in names}
    for k in names:
        values[k][idx]=tab[k].to_numpy()
        if not np.array_equal(np.isfinite(values[k][idx]),tab[k+'_reason'].is_null().to_numpy(zero_copy_only=False)):
            raise ValueError('Untracked missing controls')
    if g.name!=plan.SHORT:
        for n in ('8','34'):
            values['AB'+n]=(values['EN'+n]+values['Tree'+n])/2
    return values
