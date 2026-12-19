"""T2 daily models for physical ETFs and T3 group context. One recoverable unit per target."""
from collections import Counter
from hashlib import sha256
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import (pipeline, storage, t2_etf as etf, t2_etf_models as model,
               t2_tech_features as f, t3_long_baseline as baseline)
from .layout import safe_child

UNIT='simple_return_USD'
TARGETS=('total','excess_xlk')
MIN={'etf':etf.MIN_DATES,'context':f.plan.MINIMUM['dates']}
OOF='oof.parquet'
WEIGHTS='ridge.npz'


def publish(path,identity,names,build):
    def save(dest):
        result=build(dest)
        storage.write(dest/'manifest.json',dict(identity=identity,result=result,files={
            k:storage.file_hash(dest/k) for k in names}))
    added=storage.publish(path,save)
    return verify(path,identity,names),storage.tree_bytes(path) if added else 0


def verify(path,identity,names):
    record=pipeline._verified_manifest(path,names)
    if storage.digest(record['identity'])!=storage.digest(identity):
        raise ValueError('Wrong T2 unit or upstream inputs')
    return record


def table(path,cols):
    pq.write_table(pa.table(cols),path,compression='zstd',row_group_size=8192)


def checksum(*arrays):
    digest=sha256()
    for x in arrays:
        z=np.ascontiguousarray(x,dtype='<f8')
        digest.update(storage.encode(list(z.shape)))
        digest.update(z.tobytes())
    return digest.hexdigest()


def fold_grid(panel):
    days,clock=panel['sessions'],panel['decision_at']
    starts=baseline.grid(dict(zip(days,clock,strict=True)))
    if panel.get('calendar_t3'):
        lookup=panel['positions']
        shared=panel['calendar_t3']
        ref=[lookup[sorted(shared)[i]] for i in baseline.grid(shared)]
        if [i for i in starts if days[i] in shared]!=ref:
            raise ValueError('T2 and T3 fold boundaries differ')
    return starts


def fit_view(x,y,starts,minimum):
    """Each record includes the fold cutoff, training count, last maturity and both Ridge heads."""
    good=np.isfinite(x).all(axis=1)
    train=np.flatnonzero(good & np.isfinite(y).all(axis=1))
    n=len(x)
    records=[]
    expected=np.full((n,2),np.nan)
    for start in [*starts,n]:
        right=min(n,start+f.plan.BLOCK)
        test=np.flatnonzero(good[start:right])+start
        count=int(np.searchsorted(train,start-f.MATURITY))
        if count<minimum or (not len(test) and start<n):
            continue
        ids=train[:count]
        last=int(ids[-1]+f.MATURITY)
        if last>=start:
            raise ValueError('Immature training label')
        fitted=model._fit_ridge(x[ids],y[ids],reuse_buffer=True)
        scaler,ridge=fitted.steps[0][1],fitted.steps[1][1]
        records.append(np.concatenate(([start,count,last],scaler.mean_,scaler.scale_,
                                       ridge.coef_.ravel(),ridge.intercept_)))
        if len(test):
            expected[test]=fitted.predict(x[test])
    return np.asarray(records,dtype=float).reshape(-1,5+4*x.shape[1]),expected


def apply(x,record):
    d=x.shape[1]
    mean,scale=record[3:3+d],record[3+d:3+2*d]
    coef=record[3+2*d:-2].reshape(2,d)
    return ((x-mean)/scale)@coef.T+record[-2:]


def replay(x,y,starts,minimum,records):
    good=np.isfinite(x).all(axis=1)
    ids=np.flatnonzero(good & np.isfinite(y).all(axis=1))
    n=len(x)
    pred=np.full((n,2),np.nan)
    reason=np.where(good,'insufficient_mature_dates',f.MISSING).astype('U42')
    if starts:
        reason[:starts[0]]='before_grid'
    if records.shape[1]!=5+4*x.shape[1] or not np.isfinite(records).all():
        raise ValueError('Malformed Ridge artifact')
    j=0
    for left in [*starts,n]:
        test=np.flatnonzero(good[left:left+f.plan.BLOCK])+left
        count=int(np.searchsorted(ids,left-f.MATURITY))
        if count<minimum or (not len(test) and left<n):
            continue
        if j>=len(records) or not np.array_equal(records[j,:3],[left,count,ids[count-1]+f.MATURITY]):
            raise ValueError('Misaligned saved fold or training history')
        row=records[j]
        j+=1
        if left==n:
            check=apply(x[ids[-1:]],row)
            if not np.isfinite(check).all():
                raise ValueError('Invalid terminal Ridge')
            continue
        pred[test]=apply(x[test],row)
        reason[test]=''
    if j!=len(records) or not np.array_equal(np.isfinite(pred).all(axis=1),reason==''):
        raise ValueError('Inconsistent Ridge coverage')
    return pred,reason


def bounds(days,mask):
    ids=np.flatnonzero(mask)
    return dict(n=len(ids),first=days[ids[0]] if len(ids) else None,
                last=days[ids[-1]] if len(ids) else None)


def stamps(panel,key,symbol,starts):
    days,clocks=panel['sessions'],panel['decision_at']
    n=len(days)
    def shift(v,h):
        return list(v[h:])+[None]*h
    block=[None]*n
    for left in starts:
        k=min(n-left,f.plan.BLOCK)
        block[left:left+k]=[clocks[left]]*k
    return dict(sample_id=[key+'@'+d for d in days],session=days,decision_at=clocks,
                target_etf=[symbol]*n,unit=[UNIT]*n,fold_start=block,
                etf_through=[None]+list(days[:-1]),execution_start=shift(panel['opened'],1),
                end_at=shift(panel['closed'],f.H),mature_at=shift(clocks,f.MATURITY))


def unit(training,results,run,panel,key,symbol,xs,y,starts,*,member_counts=None,rs=None):
    kind='etf' if member_counts is None else 'context'
    schema=f.VIEWS if kind=='etf' else f.CONTEXT
    minimum=MIN[kind]
    if set(xs)!=set(schema) or any(x.shape!=(len(y),len(schema[k])) for k,x in xs.items()):
        raise ValueError('Feature layout mismatch')
    days=panel['sessions']
    identity=dict(run=run,key=key,symbol=symbol,kind=kind,first=days[0],last=days[-1],
                  training_inputs=checksum(y,*[xs[k] for k in sorted(xs)]),
                  schema=schema,heads=TARGETS,minimum=minimum)
    expected={}
    def build(folder):
        weights={}
        for name,x in xs.items():
            weights[name],expected[name]=fit_view(x,y,starts,minimum)
        np.savez_compressed(folder/WEIGHTS,**weights)
        return dict(fits=sum(map(len,weights.values())),folds={k:len(v) for k,v in weights.items()})
    t=safe_child(training,key)
    info,tb=publish(t,identity,[WEIGHTS],build)
    cols=stamps(panel,key,symbol,starts)
    if member_counts is not None:
        cols['usable_members']=member_counts
    else:
        cols['rs20']=rs
    rows={}
    with np.load(t/WEIGHTS,allow_pickle=False) as archive:
        if set(archive.files)!=set(xs):
            raise ValueError('Missing trained view')
        for k,x in xs.items():
            records=archive[k]
            pred,why=replay(x,y,starts,minimum,records)
            if k in expected:
                np.testing.assert_allclose(pred,expected[k],atol=2e-12,rtol=2e-12,equal_nan=True)
            for j,head in enumerate(TARGETS):
                cols[k+'_'+head]=pa.array(pred[:,j],from_pandas=True)
            good=np.isfinite(x).all(axis=1)
            if member_counts is not None:
                why[member_counts<2]='fewer_than_two_visible_members'
            cols[k+'_reason']=why.tolist()
            rows[k]=dict(features=bounds(days,good),predictions=bounds(days,np.isfinite(pred[:,0])),
                        training=bounds(days,good & np.isfinite(y).all(axis=1)),
                        terminal=bool(len(records) and records[-1,0]==len(x)),
                        oof_folds=int((records[:,0]<len(x)).sum()),
                        reasons=dict(Counter(why.tolist())),prediction_digest=checksum(pred))
    def write(dest):
        table(dest/OOF,cols)
        return rows
    r=safe_child(results,key)
    output,rb=publish(r,dict(run=run,key=key,weights=storage.digest(info)),[OOF],write)
    if output['result']!=rows:
        raise ValueError('Replayed predictions differ from published unit')
    for k,v in rows.items():
        if v['terminal'] != (v['training']['n']>=minimum):
            raise ValueError('Terminal fit availability mismatch')
    return dict(key=key,symbol=symbol,kind=kind,training=storage.digest(info),
                results=storage.digest(output),fits=info['result']['fits'],views=rows),dict(
                training=tb,results=rb,fits=info['result']['fits'] if tb else 0)


def targets(panel,y,j):
    return np.column_stack((y[:,j],y[:,j]-y[:,0]))


def labels(dest,panel,y):
    """Single physical label per ETF-day. Context models reference these same labels."""
    cols=dict(session=panel['sessions'])
    for j,symbol in enumerate(panel['symbols'][1:],1):
        z=targets(panel,y,j)
        for i,head in enumerate(TARGETS):
            cols[symbol+'_'+head]=pa.array(z[:,i],from_pandas=True)
        reason=np.where(np.isfinite(z).all(axis=1),'','missing_or_segment_break').astype('U40')
        reason[-f.MATURITY:]='not_mature_by_cutoff'
        cols[symbol+'_reason']=reason.tolist()
    table(dest/'labels.parquet',cols)
    return dict(calendar=len(y),last_eligible=panel['sessions'][-f.MATURITY-1],
                price_history={s:bounds(panel['sessions'],np.isfinite(panel['adjusted_close'][:,j]))
                               for j,s in enumerate(panel['symbols']) if j})
