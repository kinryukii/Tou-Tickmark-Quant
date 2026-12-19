"""One-pass compression of exact three-scenario costs across strategies, streaming by date."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_scoring as scoring,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def lib():
    f=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    u=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS, ALIGNED')
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS, ALIGNED')
    f.t4_store.argtypes=[ct.c_void_p,i,i,i,u]
    f.t4_store.restype=i
    f.t4_unpack.argtypes=[u,i,i,i,i,i,d]
    f.t4_unpack.restype=i
    return f

class Costs:
    def __init__(self,k,n):
        if not 1<=k<=64 or not 0<=n<=2000000:
            raise ValueError('Unexpected slate')
        self.k,self.n=k,n
        self.cursor=0
        self.blocks=[]
        self.decoded=None
        self.fn=lib()

    def __setitem__(self,key,values):
        m=key[2].stop-self.cursor
        if (key[:2]!=(slice(None),slice(None)) or key[2].start!=self.cursor
            or key[2].step is not None or key[2].stop>self.n or not 1<=m<=65536
            or values.dtype!=np.float64 or values.shape!=(self.k,3,m)):
            raise ValueError('Unexpected cost strip')
        raw=values.transpose(2,0,1)
        step=10 if raw.strides==(self.k*240,240,80) and raw.flags.aligned else 1
        if step==1:
            raw=np.require(raw,requirements=['C','A'])
        buffer=np.empty(m*(2+3*self.k),dtype='u8')
        n=self.fn.t4_store(raw.ctypes.data,m,self.k,step,buffer)
        if not 5*m<=n<=len(buffer):
            raise ValueError('Unexpected output size')
        buffer.resize(n,refcheck=False)
        self.blocks.append((m,buffer))
        self.cursor+=m

    def __getitem__(self,key):
        if (self.cursor!=self.n or key[0]!=slice(None) or key[2]!=slice(None) or key[1] not in range(3)):
            raise ValueError('Incomplete costs or unexpected read')
        if self.decoded is None:
            out=np.empty((self.k,3,self.n),'d')
            pos=0
            for m,data in self.blocks:
                if self.fn.t4_unpack(data,len(data),m,self.k,self.n,pos,out):
                    raise ValueError('Corrupt cost strip')
                pos+=m
            if pos!=self.n:
                raise ValueError('Missing cost rows')
            self.decoded=out
            self.blocks.clear()
        return self.decoded[key]

class Compact(scoring.Panel):
    def __init__(self,calendar,day,k,fast):
        super().__init__(calendar,day,k,fast)
        if k<=64 and self.values.nbytes>=4*2**20:
            self.values=Costs(k,len(day))

    def finish(self,proof,meter):
        result=super().finish(proof,meter)
        del self.table,self.values
        return result

def test():
    binary(True)
    rng=np.random.default_rng(1741)
    for k in (1,2,3,7,13,30,64):
        for n in (0,1,5,896):
            for step in (1,2,10):
                a=rng.normal(size=(n,k,3,step))[...,0]
                a[::3,1:]=a[::3,:1]
                a[1::5,2:]=a[1::5,1:2]
                a[::4,:,2]=np.nan
                a[::5,::2,0]=-0.
                a[::5,1::2,0]=0.
                b=Costs(k,n)
                for j in range(0,n,140):
                    sl=slice(j,min(j+140,n))
                    b[:,:,sl]=a[sl].transpose(1,2,0)
                for z in (0,2,1):
                    if b[:,z,:].T.tobytes()!=a[:,:,z].tobytes():
                        raise ValueError('Different cost bits')
    print('252 exact order, striding, tie, signed zero and NaN checks passed')
if __name__=='__main__':
    test()
