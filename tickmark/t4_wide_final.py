"""Full-history end-of-development fit of the 108 parent without revising any forward policy."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import gc
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
import shutil

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_wide as w,t4_wide_run as runner,t4_wide_bank as b,
               t4_wide_two as parent,methods)
from .t4_sector import single_writer
from .resources import JobMeter

LIMIT=5*1024**3
BLOCK=65536
WIDTH=14
RULE=dict(source=108,target='both rounds of net advantage, all mature paired development minutes and plans',
          price='positive means starting now has a lower total cost on the same original plan',
          rounds=['capacity','earlier forward R1 real-time forecasts only'],views=['historical','realtime'],
          split=5,models=dict(ridge=methods.PARAMS['ridge'],histogram=parent.intra.GBDT,weight=.5),
          storage='one order batch at a time. temporary maps under training, float32 features and float64 labels',
          scaling='training only, incremental StandardScaler on contiguous blocks before the ordinary Ridge fit',
          trees='native histogram boosting on all rows; float32 exposed exactly to the float64 input routine',
          commitment_limit=LIMIT,terminal='no in-sample or post-cutoff performance claim')


def contract(tape,pilot):
    ref=b.frames_for(tape,runner.PILOT if pilot else None)
    upstream=runner.key_for(runner.design(parent,'intraday',ref,pilot))
    spec=w.register('108 end-of-history fit only',dict(projection=ref.id,
          blocks=storage.digest(ref.hashes),parent=upstream,pilot=pilot),
          ('t4_wide_final','t4_wide_two','t4_wide_bank','t4_wide_run',*parent.DEPENDENCIES),
          rule=RULE,block=BLOCK,end=ref.months[-1],sectors=w.SECTORS)
    return spec,ref,upstream


def target(key,sector):
    return w.path('training','fits',key,sector)


def parent_chain(bk,upstream):
    origin,result=runner.locations(upstream,bk.sector)
    series=storage.read(origin/'complete.json')
    if (series['source']!=storage.digest(bk.commits) or series['design']!=upstream or
            series['sector']!=bk.sector or len(series['folds'])!=len(bk.folds())):
        raise ValueError('Missing the earlier 108 forward series')
    chain=storage.file_hash(origin/'complete.json')
    return result,series,chain


def sample(bk,result,series,stage,side,guard):
    from types import SimpleNamespace
    engine=SimpleNamespace(bk=bk)
    origins=[bk.day0,*bk.folds()]
    for f,(left,right) in enumerate(zip(origins,origins[1:])):
        if not f and stage==2:
            continue
        ids=bk.history(right,right-left)
        if not len(ids):
            continue
        guard()
        previous=None
        if stage==2:
            day,fit_hash,pred_hash=series['folds'][f-1]
            path=result/day
            if day!=bk.name(left) or storage.file_hash(path/'manifest.json')!=pred_hash:
                raise ValueError('Wrong earlier R1 projection')
            if storage.read(path/'manifest.json')['fit']!=fit_hash:
                raise ValueError('Changed 108 teacher model')
            earlier=runner.read_output(path,('later','row','day'))
            if not (np.array_equal(earlier['row'],bk.meta['row'][ids])
                    and np.array_equal(earlier['day'],bk.meta['day'][ids])):
                raise ValueError('Mismatched teacher dates')
            previous=earlier['later']
        yield from parent.rows(engine,ids,side,previous,1,200)


@contextmanager
def mapped(file,dtype,shape,mode='r'):
    file.flush()
    view=np.memmap(file,dtype=dtype,mode=mode,shape=shape)
    try:
        yield view
    finally:
        view._mmap.close()


@contextmanager
def scratch(folder,dtype,shape):
    with TemporaryFile(dir=folder,prefix='.108-scratch-') as tmp:
        tmp.truncate(int(np.prod(shape))*np.dtype(dtype).itemsize)
        with mapped(tmp,dtype,shape,mode='r+') as view:
            yield view


def portions(n):
    for start in range(0,n,BLOCK):
        yield slice(start,start+BLOCK)


def fit_all(folder,data,target_y,guard):
    # The standard scaler and estimator definitions are the ones registered for 108.
    fitted={}
    for name,width in (('historical',5),('realtime',WIDTH)):
        x=data[:,:width]
        n=len(x)
        model=methods._model('ridge')
        scaler,ridge=model.steps[0][1],model.steps[1][1]
        for loc in portions(n):
            scaler.partial_fit(x[loc])
        guard()
        with scratch(folder,np.float32,x.shape) as z:
            for loc in portions(n):
                z[loc]=scaler.transform(x[loc])
            z.flush()
            ridge.set_params(copy_X=False)
            ridge.fit(z,target_y)
            ridge.set_params(copy_X=True)
        guard()
        with scratch(folder,np.float64,x.shape) as z:
            for loc in portions(n):
                z[loc]=x[loc]
            z.flush()
            tree=HistGradientBoostingRegressor(**parent.intra.GBDT).fit(z,target_y)
        if (not np.isfinite(model.predict(x[:16])).all() or not np.isfinite(tree.predict(x[:16])).all()):
            raise ValueError('Nonfinite final model')
        fitted[name]=model,tree
        guard()
    return fitted


def measure_fit(stage,bk,result,series,round_id,side,guard,*,audit=False):
    count=0
    used=set()
    only=0
    with TemporaryFile(dir=stage,prefix='.orders-') as features,TemporaryFile(dir=stage,prefix='.y-') as labels:
        for x,y,rows,k in sample(bk,result,series,round_id,side,guard):
            if x.dtype!=np.float32 or not np.isfinite(y).all() or not np.isfinite(x).all():
                raise ValueError('Nonfinite full fit')
            x.tofile(features)
            y.astype(np.float64,copy=False).tofile(labels)
            count+=len(x)
            used.update(np.unique(bk.meta['day'][rows]).tolist())
            only+=int((bk.meta['rank'][rows]>150).sum())
        details=dict(rows=count,sessions=len(used),training_only=only,
             first=bk.name(min(used)) if used else None,last=bk.name(max(used)) if used else None)
        if not count:
            return {},details
        if features.tell()!=count*WIDTH*4 or labels.tell()!=count*8:
            raise ValueError('Incomplete final training matrices')
        state=guard()
        if shutil.disk_usage(stage).free<w.RESERVE+count*WIDTH*8:
            raise OSError('Insufficient scratch reserve')
        if state['system_available_physical_bytes']<w.MIN_FREE+count*60:
            raise MemoryError('Insufficient currently available physical RAM for all-minute final fit')
        with mapped(features,np.float32,(count,WIDTH)) as x,mapped(labels,np.float64,(count,)) as y:
            fits=fit_all(stage,x,y,guard)
            if audit:
                # Engineering parity only. No economic scores or selection use these predictions.
                original=parent.intra._estimators(x,y,5)
                for k in ('historical','realtime'):
                    test=x[::max(1,count//1024),:5 if k=='historical' else WIDTH]
                    for j in (0,1):
                        p=fits[k][j].predict(test)
                        q=original[k][j].predict(test)
                        if j==1:
                            np.testing.assert_array_equal(p,q)
                        else:
                            np.testing.assert_allclose(p,q,atol=5e-5,rtol=1e-5)
                details['parity']=True
        return fits,details


def one(bk,key,upstream,pilot,meter):
    result,series,commit=parent_chain(bk,upstream)
    folder=target(key,bk.sector)
    added=made=total=0
    brief={}
    def guard():
        return w.guard(meter,LIMIT)
    with single_writer(folder):
        for round_id in (1,2):
            for side in (0,1):
                name=f'r{round_id}_{w.SIDES[side]}'
                dest=folder/name
                ident=storage.digest([key,bk.sector,name,commit])
                def build(stage):
                    start=perf_counter()
                    fits,details=measure_fit(stage,bk,result,series,round_id,side,guard,audit=pilot)
                    joblib.dump(fits,stage/'models.joblib',protocol=5,compress=('zlib',2))
                    w.seal(stage,ident,details=details,sector=bk.sector,name=name,parent=commit,
                         cutoff_ns=int(bk.cutoff(bk.stop)),models=len(fits)*2,seconds=perf_counter()-start)
                guard()
                new=storage.publish(dest,build)
                manifest=w.verify(dest,ident)
                params=runner.read_model(dest,manifest)
                if 2*len(params)!=manifest['models']:
                    raise ValueError('Lost an all-history parameter pair')
                total+=manifest['models']
                if new:
                    made+=manifest['models']
                    added+=storage.tree_bytes(dest)
                brief[name]=dict(manifest['details'],sha256=storage.file_hash(dest/'manifest.json'))
                w.emit('terminal',sector=bk.sector,view=name,details=manifest['details'],created=new,
                       resources=guard())
                del params
                gc.collect()
        proof=dict(fit=key,sector=bk.sector,original=upstream,parent=commit,parameters=total,parts=brief)
        file=folder/'complete.json'
        if not file.exists():
            storage.atomic_write(file,proof)
            added+=file.stat().st_size
        if storage.digest(storage.read(file))!=storage.digest(proof):
            raise ValueError('Unexpected terminal receipt')
    return dict(new_fits=made,new_bytes=added,parameters=total,receipt=storage.file_hash(file))


def execute(tape,sectors,pilot):
    meter=JobMeter()
    spec,ref,upstream=contract(tape,pilot)
    with study.track(w.scope(),'fit',spec) as trial,threadpool_limits(limits=1):
        w.emit('all_history',key=trial.key,attempt=trial.attempt,sectors=sectors,pilot=pilot)
        state={}
        for s in sectors:
            if s not in w.SECTORS or s in state:
                raise ValueError('Invalid sector')
            bk=b.Bank(ref,s)
            state[s]=one(bk,trial.key,upstream,pilot,meter)
            del bk
            gc.collect()
        trial.result=dict(fit=trial.key,by_sector=state,resources=meter.snapshot(),
                new_fits=sum(x['new_fits'] for x in state.values()),new_bytes=sum(x['new_bytes'] for x in state.values()))
        w.emit('all_history_done',attempt=trial.attempt,new_fits=trial.result['new_fits'],added=trial.result['new_bytes'])


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    parser.add_argument('sectors',nargs='+')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    execute(args.tape,w.SECTORS if args.sectors==['all'] else args.sectors,args.pilot)


if __name__=='__main__':
    main()
