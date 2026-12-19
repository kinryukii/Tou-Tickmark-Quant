"""Bounded, single-thread, independently resumable waves for T3. A full wave is one study."""
from collections import Counter
import gc
import json
import pickle
import platform
import shutil
import time
import warnings
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_long_bank as bk,t3_long_members as lm,t3_long_inputs as li,
               t3_long_baseline as bas,t3_sector_plan as sectors)
from .layout import safe_child
from .resources import JobMeter

CODES={0:'scored',1:'input_or_peers_missing',2:'insufficient_mature_support',
       3:'insufficient_classes',4:'failed_estimator',5:'earlier_oof_unavailable',6:'not_eligible'}
VERSIONS=[platform.python_version(),np.__version__,scipy.__version__,sklearn.__version__,pa.__version__]


def design(layout,b,module):
    spec=dict(protocol=dict(module.SPEC,scope='exposed development only',grid='20 sessions aligned to original outer, expanding to earliest eligible',
        minimum=sectors.MINIMUM,trade_rank=sectors.direction.TRADE_RANK,train_rank=sectors.direction.TRAIN_RANK,
        targets=li.PLAN['targets'],excluded='energy, utilities, materials, real estate and unclassified; supplemental never trained',
        reason_codes=CODES,versions=VERSIONS),input=storage.digest(b),members=storage.digest(lm.identity(b)),
        code=[storage.file_hash(f) for f in (__file__,bk.__file__,bas.__file__,*module.DEPENDENCIES)])
    if spec['protocol']['target']!='T3' or spec['protocol']['cutoff_exclusive']!=li.END:
        raise ValueError('Boundary mismatch')
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={k:li.path(layout,k,module.NAME,key) for k in ('training','results')}
    return key,spec,roots


def table(g,ids,block,key,origin):
    out=pa.table({k:pa.array(getattr(g,field)[ids],type=pa.string()) for k,field in (
        ('sample_id','ids'),('asset','asset'),('decision_at','decision'),('available_at','entry'),('end_at','end'))})
    out=out.append_column('group_row',pa.array(ids,type=pa.int64())).append_column('shadow',pa.array(g.shadow[ids]))
    if not block['pred'].keys()==block['status'].keys()==block['units'].keys():
        raise ValueError('Incomplete prediction metadata')
    for k,v in block['pred'].items():
        status=block['status'][k]
        if (len(v)!=len(ids) or len(status)!=len(ids) or np.isinf(v).any() or
                not np.array_equal(np.isfinite(v),status==0) or not np.isin(status,list(CODES)).all()):
            raise ValueError('Invalid score vector '+k)
        out=out.append_column(k,pa.array(v,mask=status!=0,type=pa.float64()))
        out=out.append_column(k+'_reason',pa.array(status,type=pa.uint8()))
    return out.replace_schema_metadata(dict(fit=key,group=g.name,origin=origin,target=g.target,
                    units=storage.encode(block['units']),reasons=storage.encode(CODES)))


def read_checkpoint(dest,oof,key,origin,tag,name,*,deep=True):
    if not dest.is_dir():
        raise ValueError('Missing fit '+name+'/'+tag)
    receipt=storage.read(safe_child(dest,'receipt.json'))
    if (receipt['fit']!=key or receipt['origin']!=origin or receipt['group']!=name or
            receipt['tag']!=tag):
        raise ValueError('Wrong fold binding')
    if deep:
        if receipt['model'] and storage.file_hash(safe_child(dest,'weights.z'))!=receipt['model']:
            raise ValueError('Model checksum failed')
        if receipt['oof'] and storage.file_hash(safe_child(oof,'oof.parquet'))!=receipt['oof']:
            raise ValueError('OOF checksum failed')
    return receipt


def checkpoint(d,g,module,s,key,roots,*,verify=False):
    n=len(d.days)
    terminal=s==n
    tag='terminal' if terminal else d.days[s]
    origin=d.origin(s)
    f=safe_child(roots['training'],g.name,tag)
    out=safe_child(roots['results'],g.name,tag)
    created=0
    ids=bk.forward(g,s,n)
    if not f.is_dir() and not verify:
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as notice:
            warnings.simplefilter('once')
            block=module.fit(g,s,origin,ids,terminal)
        counts=Counter(type(w.message).__name__+': '+str(w.message)[:120] for w in notice)
        payload=table(g,ids,block,key,origin)
        oof_hash=None
        if not terminal and len(ids):
            def forecast(tmp):
                pq.write_table(payload,tmp/'oof.parquet',compression='zstd')
            if not storage.publish(out,forecast):
                prior=pq.read_table(safe_child(out,'oof.parquet'),use_threads=False)
                if not prior.equals(payload,check_metadata=True):
                    raise ValueError('Different predictions at same identity')
            oof_hash=storage.file_hash(out/'oof.parquet')
        if any(r.get('last','')>=origin for r in block['stats'].values() if isinstance(r,dict)):
            raise ValueError('Immature training record')
        def train(tmp):
            # Expensive training-set-based objects are retained at the terminal refit. Earlier outputs
            # retain immutable inputs, configuration, support, selection, algorithm and forecast digests.
            model=None
            if block['fits'] and (terminal or not module.HEAVY):
                buf=pickle.dumps(block['model'],protocol=5)
                path=tmp/'weights.z'
                path.write_bytes(zlib.compress(buf,1))
                check=zlib.decompress(path.read_bytes())
                if check!=buf or type(pickle.loads(check)) is not type(block['model']):
                    raise ValueError('Weights reload failed')
                model=storage.file_hash(path)
            receipt=dict(fit=key,group=g.name,origin=origin,tag=tag,model=model,oof=oof_hash,
                fits=block['fits'],stats=block['stats'],selected=block.get('selected',{}),
                units=block['units'],warnings=dict(counts),elapsed_s=round(time.perf_counter()-t,5),
                valid={k:int(np.isfinite(v).sum()) for k,v in block['pred'].items()},
                rows=len(ids),shadow=int(g.shadow[ids].sum()),terminal=terminal)
            storage.write(tmp/'receipt.json',receipt)
        if storage.publish(f,train):
            created=block['fits']
        del block,payload
    r=read_checkpoint(f,out,key,origin,tag,g.name)
    if r['rows']!=len(ids) or bool(r['oof'])!=bool(len(ids)):
        raise ValueError('Forecast row mismatch')
    return dict(tag=tag,receipt=storage.file_hash(f/'receipt.json'),rows=r['rows'],fits=r['fits'],
                created=created,elapsed_s=r['elapsed_s'],oof=r['oof'],valid=r['valid'])


def probe(d,module,roots,key,meter,groups):
    name=module.PROBE if hasattr(module,'PROBE') else 'ai_and_robotics'
    g=d.group(name)
    i=d.starts[-1]
    rec=checkpoint(d,g,module,i,key,roots)
    dest=roots['training']/'probe'
    if not rec['fits']:
        raise ValueError('Representative fold has no fit')
    snap=meter.snapshot()
    peak=snap['job_peak_commit_bytes'] or snap['process_peak_working_set_bytes']
    free=shutil.disk_usage(roots['training']).free
    size=sum(storage.tree_bytes(root/name/rec['tag']) for root in roots.values())
    count=len(groups)*(len(d.starts)+1)
    budget=dict(system=snap,sample=name,origin=rec['tag'],fits=rec['fits'],thread_count=1,
        elapsed_fold_s=rec['elapsed_s'],estimated_upper_s=round(count*rec['elapsed_s']),
        comparable_folds=count,estimated_bytes=count*size,disk_free=free)
    if not dest.exists():
        storage.publish(dest,lambda f:storage.write(f/'budget.json',budget))
    if snap['system_available_physical_bytes']<peak or free<2*count*size:
        raise RuntimeError('Insufficient memory or disk to expand the study')
    print('probe',json.dumps(budget),flush=True)
    return rec['created']


def _job(layout,b,module,roots,key,groups,verify,meter):
    d=bk.Bank(layout,b)
    available=[s for s in (*sectors.ACTIVE,*d.groups['mapping']) if module.include(s)]
    before={k:storage.tree_bytes(root) for k,root in roots.items()}
    count=0
    if not verify and not (roots['training']/'probe'/'budget.json').is_file():
        count=probe(d,module,roots,key,meter,available)
    if groups==['probe']:
        return dict(fit=key,new_fits=count,probe=True,resources=meter.snapshot())
    if groups and (not set(groups)<=set(available) or len(set(groups))!=len(groups)):
        raise ValueError('Unknown or duplicated group')
    names=groups or available
    info={}
    for name in names:
        g=d.group(name)
        records=[]
        for s in d.windows():
            rec=checkpoint(d,g,module,s,key,roots,verify=verify)
            count+=rec.pop('created')
            rec.pop('elapsed_s')
            records.append(rec)
        receipt=dict(fit=key,group=name,target=g.target,folds=records,rows=len(g.ids),
             calendar=storage.digest(d.meta['calendar']),eligible=int(g.trade.sum()),
             last_support=int(records[-1]['fits']),total_fits=sum(v['fits'] for v in records))
        done=roots['training']/name/'summary'
        if not verify:
            storage.publish(done,lambda f:storage.write(f/'fit.json',receipt))
        if storage.digest(storage.read(done/'fit.json'))!=storage.digest(receipt):
            raise ValueError('Incomplete group '+name)
        info[name]=dict(manifest=storage.digest(receipt),fits=receipt['total_fits'],
                predictions=sum(r['rows'] for r in records),final=receipt['last_support'])
        if not verify:
            print('trained',name,info[name]['fits'],info[name]['final'],round(meter.snapshot()['elapsed_s'],1),flush=True)
        del g
        gc.collect()
    if not groups:
        dest=roots['training']/'summary'
        value=dict(fit=key,groups=info,source=storage.digest(b),members=storage.digest(d.groups))
        if not verify:
            storage.publish(dest,lambda f:storage.write(f/'fit.json',value))
        if storage.digest(storage.read(dest/'fit.json'))!=storage.digest(value):
            raise ValueError('Wave manifest mismatch')
    after={k:storage.tree_bytes(root) for k,root in roots.items()}
    return dict(fit=key,new_fits=count,total_fits=sum(v['fits'] for v in info.values()),groups=list(info),
           terminal=[k for k,v in info.items() if v['final']],summary=storage.digest(info),bytes=after,
           new_bytes=sum(after.values())-sum(before.values()),resources=meter.snapshot())


def run(layout,b,module,*,groups=None,verify=False):
    meter=JobMeter()
    key,spec,roots=design(layout,b,module)
    with study.track(li.scope(layout),'fit',spec) as trial, threadpool_limits(limits=1):
        if key!=trial.key:
            raise ValueError('Inconsistent study key')
        li.record(trial)
        trial.result=_job(layout,b,module,roots,key,groups,verify,meter)
        print('wave',key,trial.result['new_fits'],trial.result.get('total_fits'),trial.result.get('new_bytes'),
              json.dumps(trial.result['resources']),flush=True)
        return trial.result
