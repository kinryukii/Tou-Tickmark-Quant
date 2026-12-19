"""Compact lossless envelope around the same joblib payload for large T4 estimators."""
from contextlib import contextmanager
from io import BytesIO
from statistics import median
from time import perf_counter,process_time
import hashlib
import joblib
import pyarrow as pa
from . import study,storage,t4_wide as w,t4_wide_run as run
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

LEVEL=4
CODEC=pa.Codec('zstd',compression_level=LEVEL)
RULE=dict(target='T4',stage='training storage benchmark',cutoff_exclusive=w.END,algorithm='joblib-5 zstd',
          level=LEVEL,version=joblib.__version__,arrow=pa.__version__,classifier='engineering measurements only',
          test='one-thread median of five after warmup, serialize+load same local object. No fitting or outcomes.',
          accept='exact decompressed bytes, at least 10 percent smaller OR 10 percent less CPU with no growth, no more than 5 percent extra CPU')


def data(model):
    buffer=BytesIO()
    joblib.dump(model,buffer,compress=0,protocol=5)
    return buffer.getvalue()


def unwrap(size,digest,payload):
    if not 0<size<=512*2**20:
        raise ValueError('Incorrect T4 model length')
    raw=CODEC.decompress(payload,size)
    if hashlib.sha256(raw).digest()!=digest:
        raise ValueError('Corrupted compressed T4 estimator')
    return joblib.load(pa.BufferReader(raw))


class Payload:
    def __init__(self,x):
        raw=data(x)
        self.args=(len(raw),hashlib.sha256(raw).digest(),CODEC.compress(raw).to_pybytes())

    def __reduce__(self):
        return unwrap,self.args


class Packed:
    load=staticmethod(joblib.load)

    @staticmethod
    def dump(model,path,*,protocol,compress):
        if protocol!=5 or compress!=('zlib',2):
            raise ValueError('Original joblib protocol changed')
        return joblib.dump(Payload(model),path,compress=0,protocol=protocol)


@contextmanager
def enable(groups,phase):
    if phase in groups:
        with temporary(run,'joblib',Packed):
            yield
    else:
        yield


def bench(x,impl):
    t=[]
    for i in range(6):
        f=BytesIO()
        start,cpu=perf_counter(),process_time()
        impl.dump(x,f,compress=('zlib',2),protocol=5)
        length=f.tell()
        f.seek(0)
        y=joblib.load(f)
        if type(y) is not type(x):
            raise ValueError('Changed model type')
        del y,f
        if i:
            t.append((perf_counter()-start,process_time()-cpu))
    return dict(size=length,wall=median(s[0] for s in t),cpu=median(s[1] for s in t))


def location(key):
    return w.path('training','profiles','open30',key)


def verify(key):
    w.verify(location(key),key)
    proof=storage.read(location(key)/'profile.json')
    spec=proof['spec']
    if (storage.digest(proof)!=key or storage.digest(spec['protocol'])!=storage.digest(RULE)
        or spec['code']!=w.pipeline._implementation(*spec['code'])):
        raise ValueError('Storage benchmark no longer valid')
    return proof['enabled']


def measure(mapping):
    spec=dict(protocol=RULE,input=mapping,code=w.pipeline._implementation('t4_tech_store','t4_wide_run'))
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial:
        tests={}
        for group,key in mapping.items():
            root=run.locations(key,'XLK')[0]
            series=storage.read(root/'complete.json')
            label,receipt=series['folds'][-1]
            if (label!='terminal' or series['design']!=key or series['sector']!='XLK'
                or storage.file_hash(root/label/'manifest.json')!=receipt):
                raise ValueError('Invalid training evidence')
            x=run.read_model(root/label)
            before=bench(x,joblib)
            after=bench(x,Packed)
            raw=data(x)
            n,h,p=Payload(x).args
            if hashlib.sha256(raw).digest()!=h or raw!=CODEC.decompress(p,n).to_pybytes():
                raise ValueError('Non-lossless model envelope')
            CPU=(after['cpu']/before['cpu'] if before['cpu'] else after['wall']/before['wall'])
            ratio=after['size']/before['size']
            ok=(ratio<=.9 or (CPU<=.9 and ratio<=1)) and CPU<=1.05
            tests[group]=dict(sha=h.hex(),model=receipt,before=before,after=after,passed=ok)
            w.emit('storage_measure',group=group,**tests[group])
            w.guard(meter)
            del raw,x,p
        proof=dict(spec=spec,tests=tests,enabled=[k for k,v in tests.items() if v['passed']])
        key=storage.digest(proof)
        def publish(root):
            storage.write(root/'profile.json',proof)
            w.seal(root,key,trial=trial.attempt)
        created=storage.publish(location(key),publish)
        active=verify(key)
        trial.result=dict(profile=key,new_fits=0,new_bytes=storage.tree_bytes(location(key)) if created else 0,
                          enabled=active,resources=w.guard(meter))
        w.emit('storage_proof',attempt=trial.attempt,**trial.result)
