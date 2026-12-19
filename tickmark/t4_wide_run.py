"""Reproducible sector fits and out-of-fold T4 policy decisions."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
import gc
from time import perf_counter
import traceback

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import storage,study,t4_wide as w,t4_wide_bank as bank
from .layout import safe_child
from .resources import JobMeter
from .t4_sector import single_writer

PILOT=('2023-02','2023-04')
CODES={0:'model',1:'deadline',2:'capacity at first missing signal',3:'no prior fit, capacity',
       4:'no enhanced daily view, basic policy',5:'earlier information layer',6:'no applicable plan',
       7:'prior selection defaults to registered policy'}
CONTRACT=dict(oof_unit='one original plan; row = registered prior panel id; axes [row, 10/1000, buy/sell, arm]',
    lag='first at open+60m; start=extra minutes to commitment, fill from +1m (stress +2), at most 5m, terminal close',
    evidence='historical proxy, no original-vintage tape or venue guarantee, no production promotion',
    unknown='baseline and archived denominator in projection, omitted forecasts counted; no cross-sector fallback',
    codes=CODES,save='model per completed fold, OOF policy and support code per original plan',
    time='integer exchange calendar index. current day never admitted into model, even on a short day',
    all_scored='rank<=150; rank 151..200 retained for training and out-of-fold teachers',
    dependency='terminal refit through last eligible 2025 session, no 2026 observations')


class Output:
    def __init__(self,bk,rows,arms):
        self.rows=rows
        self.bk=bk
        self.arms=tuple(arms)
        if len(set(arms))!=len(arms):
            raise ValueError('Duplicate policy')
        self.where={name:i for i,name in enumerate(arms)}
        shape=(len(rows),2,2,len(arms))
        self.start=np.full(shape,-1,np.int16)
        self.reason=np.full(shape,6,np.int8)
        self.initial=np.full(shape,np.nan,np.float32)
        self.final=self.initial.copy()
        self.extra={}

    def put(self,side,arm,result,*,indices=None):
        if indices is None:
            indices=slice(None)
        mask=indices,slice(None),side,self.where[arm]
        shape=self.start[mask].shape
        for target,value in zip((self.start,self.reason,self.initial,self.final),result):
            if value is None:
                continue
            target[mask]=np.broadcast_to(np.asarray(value).reshape(-1),(int(np.prod(shape)),)).reshape(shape)

    def save(self):
        m=self.bk.meta
        ix=self.rows
        bound=m['width'][ix,None,None,None]
        if np.any(self.start>=bound) or np.any((self.start<0)!=(self.reason==6)):
            raise ValueError('Invalid plan or policy support')
        for name,x in self.extra.items():
            if x.dtype.kind=='O':
                raise ValueError('Unserializable OOF column '+name)
        return dict(row=m['row'][ix],day=m['day'][ix],start=self.start,reason=self.reason,initial=self.initial,
                    final=self.final,**self.extra)


def locations(key,sector):
    return tuple(w.path(k,'fits' if k=='training' else 'oof',key,sector) for k in ('training','results'))


def key_for(spec):
    return storage.digest(dict(stage='fit',spec=spec))


def read_model(f,meta=None):
    if meta is None:
        meta=storage.read(safe_child(f,'manifest.json'))
    target=safe_child(f,'models.joblib')
    if storage.file_hash(target)!=meta['files']['models.joblib']:
        raise ValueError('Unexpected model')
    return joblib.load(target)


def read_output(f,fields=None):
    meta=storage.read(safe_child(f,'manifest.json'))
    p=safe_child(f,'orders.npz')
    if storage.file_hash(p)!=meta['files']['orders.npz']:
        raise ValueError('Unexpected OOF')
    with np.load(p,allow_pickle=False) as obj:
        return {k:obj[k] for k in (fields or obj.files)}


def family_module(name):
    if not name.isidentifier():
        raise ValueError('Invalid family')
    return import_module('.t4_wide_'+name,package='tickmark')


def design(module,group,ref,pilot):
    rule=module.protocol(group)
    spec=w.register('fit and emit precommitted T4 policy forecasts',
            dict(projection=ref.id,blocks=storage.digest(ref.hashes),scope='resource pilot' if pilot else 'full'),
            ('t4_wide_run','t4_wide_bank',module.__name__.split('.')[-1],*module.DEPENDENCIES),
            family=group,rule=rule,operational=CONTRACT,targets=w.SECTORS,
            schedule='end-exclusive exchange indices, expanding until cutoff unless specified in rule',
            verification='on creation verify serialized model and bounds; on resume verify chain and prior payloads')
    if not rule['arms'] or rule['step']<=0:
        raise ValueError('Missing precommitted T4 rules')
    return spec


class Engine:
    def __init__(self,bk,spec,module,meter):
        self.bk=bk
        self.spec=spec
        self.key=key_for(spec)
        self.module=module
        self.meter=meter
        self.group=spec['protocol']['family']
        self.rule=spec['protocol']['rule']
        self.arms=tuple(self.rule['arms'])
        self.training,self.result=locations(self.key,bk.sector)
        self.counts=Counter()
        self.origins=bk.folds(step=self.rule['step'],first=self.rule.get('first',bank.FIRST))
        self.cache={}
        self.completed=[]
        self.previous=None
        self.source=storage.digest(bk.commits)

    def guard(self):
        return w.guard(self.meter,self.rule.get('peak_limit_bytes',3*1024**3))

    def data(self,start,end,fields=bank.NORMAL,**kwargs):
        rows=self.bk.dates(start,end)
        return self.bk.load(rows,fields,**kwargs) if len(rows) else None

    def predict(self,models,detail,rows):
        out=Output(self.bk,rows,self.arms)
        if len(rows):
            self.module.predict(self,models,detail,out)
        return out.save()

    def _fit(self,stage,info):
        start=perf_counter()
        models,details,n_fits=self.module.train(self)
        if n_fits<0:
            raise ValueError('Invalid fit count')
        seconds=perf_counter()-start
        self.guard()
        joblib.dump(models,stage/'models.joblib',compress=('zlib',2),protocol=5)
        del models
        w.seal(stage,info['key'],info=info,details=details,models=int(n_fits),seconds=round(seconds,4))
        self.counts['new_fits']+=int(n_fits)
        self.counts['new_training_blocks']+=1

    def _predict(self,stage,info,meta):
        folder=self.training/info['label']
        models=read_model(folder,meta)
        started=perf_counter()
        outcome=self.predict(models,meta['details'],self.forward)
        if len(outcome['row'])!=len(self.forward):
            raise ValueError('Lost T4 forecasts')
        np.savez_compressed(stage/'orders.npz',**outcome)
        w.seal(stage,info['key'],fit=storage.file_hash(folder/'manifest.json'),rows=len(self.forward),
               seconds=round(perf_counter()-started,4),arms=self.arms)
        self.counts['new_prediction_blocks']+=1

    def fold(self,number):
        o=self.origins[number]
        until=self.origins[number+1] if number+1<len(self.origins) else o
        self.number,self.origin,self.end=number,o,until
        self.forward=self.bk.dates(o,until)
        name='terminal' if o==self.bk.stop else self.bk.name(o)
        self.name=name
        desc=dict(study=self.key,inputs=self.source,sector=self.bk.sector,label=name,origin=int(o),
                  predict_from=self.bk.name(o),cutoff_ns=int(self.bk.cutoff(o)),end_exclusive=self.bk.name(until),
                  previous=self.previous)
        info=dict(desc,key=storage.digest(desc))
        folder=self.training/name
        if storage.publish(folder,lambda tmp:self._fit(tmp,info)):
            self.counts['training_bytes']+=storage.tree_bytes(folder)
        meta=w.verify(folder,info['key'])
        if meta['info']!=info:
            raise ValueError('Different sector or forward clock in saved model')
        entry=[name,storage.file_hash(folder/'manifest.json')]
        self.counts['saved_fits']+=meta['models']
        self.counts['origins']+=1
        self.counts['has_fit']+=int(meta['models']>0)
        if o!=self.bk.stop:
            result=self.result/name
            if storage.publish(result,lambda tmp:self._predict(tmp,info,meta)):
                self.counts['result_bytes']+=storage.tree_bytes(result)
            receipt=w.verify(result,info['key'])
            if receipt['fit']!=entry[-1] or receipt['rows']!=len(self.forward) or tuple(receipt['arms'])!=self.arms:
                raise ValueError('Misaligned OOF chain')
            entry.append(storage.file_hash(result/'manifest.json'))
            self.counts['forward_stock_days']+=len(self.forward)
        self.previous=storage.digest(entry)
        self.completed.append(entry)
        if self.number%10==0:
            gc.collect()

    def process(self,progress):
        with single_writer(self.training):
            start=perf_counter()
            for j in range(len(self.origins)):
                self.guard()
                self.fold(j)
                if j==0 or (j+1)%10==0 or j+1==len(self.origins):
                    state=self.guard()
                    w.emit('sector_progress',sector=self.bk.sector,group=self.group,fold=j+1,total=len(self.origins),
                         origin=self.name,new=self.counts['new_fits'],elapsed=round(perf_counter()-start,1),
                         peak=state['job_peak_commit_bytes'],available=state['system_available_physical_bytes'])
                    storage.atomic_write(progress,dict(job=self.key,sector=self.bk.sector,group=self.group,
                                     fold=j+1,of=len(self.origins),current=self.name,counts=self.counts,resources=state))
            if self.counts['forward_stock_days']!=len(self.bk.dates(self.origins[0],self.bk.stop)):
                raise ValueError('Incomplete forward coverage')
            path=self.training/'complete.json'
            final=dict(design=self.key,sector=self.bk.sector,arms=self.arms,source=self.source,folds=self.completed,
                       fits=self.counts['saved_fits'],eligible=self.counts['has_fit'],days=self.counts['forward_stock_days'])
            if not path.exists():
                storage.atomic_write(path,final)
            elif storage.digest(storage.read(path))!=storage.digest(final):
                raise ValueError('Saved training chain changed')
        return self.counts


def execute(tape,module,group,sectors,pilot=False):
    meter=JobMeter()
    ref=bank.frames_for(tape,PILOT if pilot else None)
    module=family_module(module)
    spec=design(module,group,ref,pilot)
    if len(set(sectors))!=len(sectors) or set(sectors)-set(w.SECTORS):
        raise ValueError('Unregistered sector')
    with study.track(w.scope(),'fit',spec) as trial,threadpool_limits(limits=1):
        w.emit('registered',attempt=trial.attempt,design=trial.key,group=group,sectors=sectors,pilot=pilot)
        progress=w.path('training','progress',f'{trial.attempt}.json')
        state={}
        try:
            for s in sectors:
                bk=bank.Bank(ref,s)
                engine=Engine(bk,spec,module,meter)
                state[s]=dict(engine.process(progress))
                del engine,bk
                gc.collect()
        except BaseException as exc:
            storage.atomic_write(progress,dict(attempt=trial.attempt,design=trial.key,group=group,
                completed=state,failed=str(type(exc).__name__),detail=str(exc)[:500],traceback=traceback.format_exc()[-1500:]))
            raise
        trial.result=dict(fit=trial.key,resources=meter.snapshot(),by_sector=state,
                        new_fits=sum(c.get('new_fits',0) for c in state.values()),
                        new_bytes=sum(c.get('training_bytes',0)+c.get('result_bytes',0) for c in state.values()))
        storage.atomic_write(progress,trial.result)
        w.emit('done',attempt=trial.attempt,group=group,sectors=sectors,resources=trial.result['resources'],
               fits=trial.result['new_fits'],added=trial.result['new_bytes'])


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    parser.add_argument('module')
    parser.add_argument('group')
    parser.add_argument('sectors',nargs='+')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    execute(args.tape,args.module,args.group,w.SECTORS if args.sectors==['all'] else args.sectors,args.pilot)


if __name__=='__main__':
    main()
