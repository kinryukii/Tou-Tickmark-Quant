"""Speed up serialization of many small arrays in trusted, checksum-verified T4 training evidence."""
from contextlib import contextmanager
from io import BytesIO
import hashlib,pickle
import joblib
from . import (study,storage,t4_tech_store as first,t4_wide as w,t4_wide_run as run)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

RULE=dict(first.RULE,algorithm='Python protocol 5 in verified joblib envelope, Zstd, one contiguous buffer',
    control='previously accepted lossless compact joblib if applicable, otherwise original',
    accept='100% identical model arrays and types in the original joblib representation, <=85% median wall, <=110% disk, no CPU regression')


def restore(size,checksum,content):
    if not 0<size<512*2**20:
        raise ValueError('Invalid T4 model packet')
    raw=first.CODEC.decompress(content,size)
    if hashlib.sha256(raw).digest()!=checksum:
        raise ValueError('Mismatch: trained T4 model')
    # The enclosing joblib is local to TRAINING and is SHA-256 verified by run.read_model before loading.
    return pickle.loads(raw)


class Payload:
    def __init__(self,model):
        buf=pickle.dumps(model,protocol=5)
        self.state=(len(buf),hashlib.sha256(buf).digest(),first.CODEC.compress(buf).to_pybytes())

    def __reduce__(self):
        return restore,self.state


class Packed:
    load=staticmethod(joblib.load)
    @staticmethod
    def dump(model,path,*,compress,protocol):
        if protocol!=5 or compress!=('zlib',2):
            raise ValueError('Different T4 persistence contract')
        return joblib.dump(Payload(model),path,compress=0,protocol=protocol)


@contextmanager
def enable(profile,phase):
    if phase in profile['fast']:
        with temporary(run,'joblib',Packed):
            yield
    else:
        with first.enable(profile['storage'],phase):
            yield


def verify(key):
    w.verify(first.location(key),key)
    proof=storage.read(first.location(key)/'profile.json')
    spec=proof['spec']
    if (storage.digest(proof)!=key or storage.digest(spec['protocol'])!=storage.digest(RULE)
        or spec['code']!=w.pipeline._implementation(*spec['code'])):
        raise ValueError('Serialization profile mismatch')
    prev=spec['input']['storage']
    return dict(fast=proof['enabled'],storage=first.verify(prev),fallback=prev,identity=key)


def measure(mapping,profile):
    accepted=first.verify(profile)
    spec=dict(protocol=RULE,input=dict(models=mapping,storage=profile),
              code=w.pipeline._implementation('t4_tech_binary','t4_tech_store','t4_wide_run'))
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial:
        checks={}
        w.emit('serialize_trial',attempt=trial.attempt)
        for group,key in mapping.items():
            root=run.locations(key,'XLK')[0]
            series=storage.read(root/'complete.json')
            label,receipt=series['folds'][-1]
            if (label!='terminal' or series['design']!=key or series['sector']!='XLK'
                or storage.file_hash(root/label/'manifest.json')!=receipt):
                raise ValueError('Invalid model')
            raw=run.read_model(root/label)
            file=BytesIO()
            Packed.dump(raw,file,compress=('zlib',2),protocol=5)
            file.seek(0)
            same=first.data(raw)==first.data(joblib.load(file))
            del file
            if same:
                before=first.bench(raw,first.Packed if group in accepted else joblib)
                after=first.bench(raw,Packed)
                passed=(after['size']<=before['size']*1.10 and after['wall']<=.85*before['wall']
                        and after['cpu']<=before['cpu'])
            else:
                before=after=None
                passed=False
            checks[group]=dict(model=receipt,identical=same,before=before,after=after,passed=passed)
            w.emit('serialize',group=group,**checks[group])
            w.guard(meter)
            del raw
        proof=dict(spec=spec,tests=checks,enabled=[k for k,v in checks.items() if v['passed']])
        key=storage.digest(proof)
        def publish(root):
            storage.write(root/'profile.json',proof)
            w.seal(root,key,trial=trial.attempt)
        created=storage.publish(first.location(key),publish)
        chosen=verify(key)
        trial.result=dict(profile=key,new_fits=0,new_bytes=storage.tree_bytes(first.location(key)) if created else 0,
                          enabled=chosen,resources=w.guard(meter))
        w.emit('serialize_proof',attempt=trial.attempt,**trial.result)
