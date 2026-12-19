"""Compact the exact learned array buffers separately from the estimator graph."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib,pickle,struct
import joblib,numpy as np
from . import t4_tech_store as base,t4_wide_run as run
from .t4_research_ten_hooks import temporary

PHASES=('forest','denseforest','window')
PURPOSE='Blockwise, reversible typed buffer packing for rolling models. Keep the estimator, every numeric bit and restored prediction unchanged.'
MAXIMUM=512*2**20
BLOCK=512*1024
HEAD=struct.Struct('<III')


@lru_cache(maxsize=8)
def triangle(size):
    return np.triu_indices(size)


def parts(x):
    packets=[]
    kinds={}
    total=0
    def receive(buffer):
        nonlocal total
        view=memoryview(buffer)
        raw=buffer.raw()
        width=view.itemsize
        if width not in (4,8,56,64):
            width=1
        n=len(raw)
        total+=n
        if total>MAXIMUM:
            raise ValueError('Unexpected size')
        dim=0
        if (width==8 and view.ndim==2 and 20<=view.shape[0]<=300 and view.shape[0]==view.shape[1]):
            size=view.shape[0]
            matrix=np.frombuffer(raw,'<u8').reshape(size,size)
            if np.array_equal(matrix,matrix.T):
                dim=size
                raw=memoryview(matrix[triangle(size)]).cast('B')
        packets.append((width,len(raw),dim))
        kinds.setdefault(width,[]).append(raw)
    obj=pickle.dumps(x,protocol=5,buffer_callback=receive)
    return obj,packets,kinds


def transform(block,width):
    plain=b''.join(block)
    if width==1:
        return plain
    return np.frombuffer(plain,np.uint8).reshape(-1,width).T.copy(order='C')


def chunks(buffers):
    batch=[]
    size=0
    for raw in buffers:
        if len(raw)+size>BLOCK and size:
            yield batch
            batch=[]
            size=0
        batch.append(raw)
        size+=len(raw)
    if size:
        yield batch


def encode(model):
    obj,packets,kinds=parts(model)
    header=HEAD.pack(len(obj),len(packets),len(kinds))+obj+b''.join(HEAD.pack(*t) for t in packets)
    checksum=hashlib.sha256(header)
    groups=[]
    for width,buffers in kinds.items():
        values=[]
        for piece in chunks(buffers):
            raw=transform(piece,width)
            n=memoryview(raw).nbytes
            checksum.update(raw)
            values.append((n,base.CODEC.compress(raw).to_pybytes()))
        groups.append((width,values))
    return len(header),base.CODEC.compress(header).to_pybytes(),groups,checksum.digest()


def decode(n,meta,groups,digest):
    if not 0<n<MAXIMUM:
        raise ValueError('Invalid model descriptor')
    header=base.CODEC.decompress(meta,n)
    size,count,nb=HEAD.unpack_from(header)
    if len(header)!=HEAD.size+size+count*HEAD.size or len(groups)!=nb:
        raise ValueError('Invalid buffer count')
    checksum=hashlib.sha256(header)
    budget=MAXIMUM
    content={}
    for width,blocks in groups:
        if width in content or width not in (1,4,8,56,64):
            raise ValueError('Bad model array kind')
        whole=sum(k for k,_ in blocks)
        if not 0<=whole<=budget or whole%width:
            raise ValueError('Out of bounds')
        budget-=whole
        raw=bytearray(whole)
        pos=0
        for k,data in blocks:
            if k<=0 or k%width or k>whole-pos:
                raise ValueError('Bad block')
            src=base.CODEC.decompress(data,k)
            checksum.update(src)
            np.frombuffer(raw,'u1',k,pos).reshape(-1,width)[:]=np.frombuffer(src,'u1').reshape(width,-1).T
            pos+=k
        content[width]=memoryview(raw)
    if checksum.digest()!=digest:
        raise ValueError('Changed model bytes')
    views=[]
    for width,length,dim in HEAD.iter_unpack(header.slice(HEAD.size+size)):
        arr=content[width]
        if length>len(arr) or length%width:
            raise ValueError('Bad array extent')
        buf=arr[:length]
        content[width]=arr[length:]
        if dim:
            if width!=8 or dim>300 or length!=4*dim*(dim+1):
                raise ValueError('Bad triangular matrix')
            i,j=triangle(dim)
            m=np.empty((dim,dim),'<u8')
            m[i,j]=m[j,i]=np.frombuffer(buf,'<u8')
            buf=memoryview(m).cast('B')
        views.append(buf)
    if any(len(x) for x in content.values()):
        raise ValueError('Incomplete model')
    # Loading is limited to project files already hash-checked by run.read_model.
    return pickle.loads(header.slice(HEAD.size,size),buffers=views)


class Payload:
    def __init__(self,x):
        self.state=encode(x)

    def __reduce__(self):
        return decode,self.state


class Packed:
    load=staticmethod(joblib.load)

    @staticmethod
    def dump(x,path,*,protocol,compress):
        if protocol!=5 or compress!=('zlib',2):
            raise ValueError('Original model contract changed')
        return joblib.dump(Payload(x),path,compress=0,protocol=5)


@contextmanager
def enabled(use):
    if use:
        with temporary(run,'joblib',Packed):
            yield
    else:
        yield


def canonical(model):
    """Original Joblib representation after zeroing only unnamed structured padding.

    The installed tree reader can allocate arbitrary padding on consecutive reads
    of an unchanged input. Every actual field, float sign and order is included.
    """
    from joblib.numpy_pickle import NumpyArrayWrapper
    old=NumpyArrayWrapper.write_array
    def stable(self,a,*args,**kw):
        if a.dtype.names:
            b=np.zeros(a.shape,a.dtype,order='F' if a.flags.f_contiguous else 'C')
            for name in a.dtype.names:
                b[name]=a[name]
            a=b
        return old(self,a,*args,**kw)
    with temporary(NumpyArrayWrapper,'write_array',stable):
        return hashlib.sha256(base.data(model)).hexdigest()


def retained(impl,model):
    from io import BytesIO
    f=BytesIO()
    impl.dump(model,f,compress=('zlib',2),protocol=5)
    size=f.tell()
    f.seek(0)
    check=joblib.load(f)
    return size,canonical(check)


def audit(keys,subject,method):
    from threadpoolctl import threadpool_limits
    from . import study,t4_tech_compute as compute,t4_tech_r26 as current,t4_wide as w
    from .resources import JobMeter
    meter=JobMeter()
    with threadpool_limits(limits=1),compute.source(keys,subject,method,meter) as (template,engine,meta,outputs):
        spec=compute.design(template,subject,method,compute.components([26],method),True,keys)
        spec['protocol']=dict(compute.RULE,stage='lossless T4 model buffer audit on the fixed opening fold',
           proof='Compare all serialized estimator fields after reference and proposed writes and reads. Ignore only unnamed padding in structured dtypes.',
           resources='Record storage sizes and canonical digest only. The separate full-fold comparison determines eligibility.')
        with study.track(w.scope(),'fit',spec) as trial:
            x=run.read_model(engine.training/engine.name,meta)
            if not meta['models'] or x is None:
                raise ValueError('Need nonempty model')
            before,first=retained(run.joblib,x)
            after,last=retained(current.Packed,x)
            if first!=last:
                raise ValueError('Restored model state differs')
            trial.result=dict(models=meta['models'],canonical=first,original=before,candidate=after,
                              resources=w.guard(meter),new_fits=0,new_bytes=0)
            w.emit('model_proof',attempt=trial.attempt,subject=subject,method=method,original=before,
                   candidate=after,models=meta['models'],canonical=first)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    p.add_argument('method',choices=PHASES)
    a=p.parse_args()
    audit(a.keys,a.subject,a.method)
