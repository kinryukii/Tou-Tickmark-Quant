"""Do not store both triangles or duplicate copies of bit-identical training Grams."""
from contextlib import contextmanager
from io import BytesIO
import hashlib
import numpy as np
import joblib
from . import (storage,study,t4_wide as w,t4_wide_run as run,t4_tech_store as baseline,
               t4_tech_binary as fast,t4_sector_models as solver)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

RULE=dict(baseline.RULE,algorithm='exact symmetric float64 triangle, deduplicate equal moments within fold, Zstd-4',
    accept='byte-exact reconstruction in original joblib, at least 25% smaller than the first lossless profile and no CPU slowdown over 10%')


def encode(model):
    if model is None:
        return None
    slots={}
    grams=[]
    states=[]
    for side in model['states']:
        encoded=[]
        for head in side:
            gram=head.gram
            if gram.ndim!=2 or gram.shape[0]!=gram.shape[1] or gram.dtype!=np.float64:
                raise ValueError('Different moment layout')
            key=(gram.shape,hashlib.sha256(gram.tobytes()).digest())
            if key not in slots:
                slots[key]=len(grams)
                n=len(gram)
                symmetric=np.array_equal(gram.view('u8'),gram.view('u8').T)
                grams.append((n,gram[np.tril_indices(n)] if symmetric else gram))
            encoded.append((slots[key],head.cross,head.square))
        states.append(encoded)
    return dict(model,states=(grams,states))


def decoded(item):
    if item is None:
        return None
    packed,states=item['states']
    grams=[]
    for n,values in packed:
        if values.ndim==1:
            lower=np.tril_indices(n)
            g=np.empty((n,n),np.float64)
            g[lower]=values
            g[lower[1],lower[0]]=values
        else:
            g=values
        grams.append(g)
    lists=tuple(tuple(solver._Stats(grams[index].copy(),cross,square) for index,cross,square in side) for side in states)
    return dict(item,states=lists)


class Model:
    def __init__(self,item):
        self.payload=fast.Payload(encode(item))

    def __reduce__(self):
        return decoded,(self.payload,)


class Packed:
    load=staticmethod(joblib.load)
    @staticmethod
    def dump(model,path,*,protocol,compress):
        if protocol!=5 or compress!=('zlib',2):
            raise ValueError('Unrecognized format')
        return joblib.dump(Model(model),path,compress=0,protocol=5)


@contextmanager
def enable(profile,phase):
    if phase=='window' and profile['gram']:
        with temporary(run,'joblib',Packed):
            yield
    else:
        with fast.enable(profile,phase):
            yield


def verify(key):
    root=baseline.location(key)
    w.verify(root,key)
    report=storage.read(root/'profile.json')
    spec=report['spec']
    if (storage.digest(report)!=key or spec['code']!=w.pipeline._implementation(*spec['code'])
        or storage.digest(RULE)!=storage.digest(spec['protocol'])):
        raise ValueError('Changed window compression')
    return dict(fast.verify(spec['input']['profile']),gram=report['passed'],gram_id=key)


def measure(profile,fit):
    opts=fast.verify(profile)
    if 'window' not in opts['storage']:
        raise ValueError('Unknown previous window setting')
    spec=dict(protocol=RULE,input=dict(profile=profile,fit=fit),code=w.pipeline._implementation('t4_tech_gram',
              't4_tech_binary','t4_tech_store','t4_sector_models','t4_windowed_models'))
    root=run.locations(fit,'XLK')[0]
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial:
        commit=storage.read(root/'complete.json')
        result=[]
        for entry in (commit['folds'][3],commit['folds'][len(commit['folds'])//2],commit['folds'][-1]):
            folder=root/entry[0]
            if storage.file_hash(folder/'manifest.json')!=entry[1] or commit['design']!=fit:
                raise ValueError('Different frozen model')
            model=run.read_model(folder)
            packet=BytesIO()
            Packed.dump(model,packet,compress=('zlib',2),protocol=5)
            packet.seek(0)
            exact=baseline.data(joblib.load(packet))==baseline.data(model)
            x=baseline.bench(model,baseline.Packed)
            y=baseline.bench(model,Packed)
            ok=exact and y['size']<=x['size']*.75 and y['cpu']<=x['cpu']*1.1
            item=dict(label=entry[0],exact=exact,passed=ok,before=x,after=y)
            w.emit('gram',**item)
            result.append(item)
        proof=dict(spec=spec,test=result,passed=all(row['passed'] for row in result))
        key=storage.digest(proof)
        def publish(root):
            storage.write(root/'profile.json',proof)
            w.seal(root,key,attempt=trial.attempt)
        new=storage.publish(baseline.location(key),publish)
        active=verify(key)
        trial.result=dict(profile=key,passed=active['gram'],new_fits=0,
              new_bytes=storage.tree_bytes(baseline.location(key)) if new else 0,resources=w.guard(meter))
        w.emit('gram_proof',attempt=trial.attempt,**trial.result)
