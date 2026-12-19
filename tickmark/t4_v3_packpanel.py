"""Storage only. Preserve all three exact paired cost columns for date-weighted tail estimates."""
import numpy as np
import pyarrow as pa
from . import t4_v3_scoring as scoring

class Costs:
    """Append one full-date strip at a time. Replay a single stress column on demand."""
    def __init__(self,k,n):
        self.k=k
        self.n=n
        self.cursor=0
        self.codec=pa.Codec('lz4_raw')
        self.entries=[[],[],[]]
        self.packed=0

    def __setitem__(self,key,values):
        if (key[:2]!=(slice(None),slice(None)) or type(key[2]) is not slice
            or key[2].start!=self.cursor or key[2].step is not None or key[2].stop>self.n
            or values.dtype!=np.float64 or values.shape!=(self.k,3,key[2].stop-self.cursor)):
            raise ValueError('Unexpected ordering of cost data')
        m=values.shape[2]
        for z,dst in enumerate(self.entries):
            a=np.ascontiguousarray(values[:,z].T)
            block=self.codec.compress(memoryview(a).cast('B'))
            if len(block)>=a.nbytes:
                block=a.tobytes()
            else:
                # Detach the small result from the worst-case capacity of the codec.
                block=block.to_pybytes()
            self.packed+=len(block)
            dst.append((m,block))
        self.cursor+=m

    def __getitem__(self,key):
        if (self.cursor!=self.n or key[0]!=slice(None) or key[2]!=slice(None) or key[1] not in range(3)):
            raise ValueError('Incomplete costs or unexpected read')
        result=np.empty((self.n,self.k),'d')
        pos=0
        for m,chunk in self.entries[key[1]]:
            size=m*self.k*8
            data=chunk if len(chunk)==size else self.codec.decompress(chunk,size)
            result[pos:pos+m]=np.frombuffer(data,'d').reshape(m,self.k)
            pos+=m
        if pos!=self.n:
            raise ValueError('Unfinished cost archive')
        return result.T

class Compact(scoring.Panel):
    """No change to date weights, comparisons, resampling, denominator or tail algorithm."""
    def __init__(self,calendar,day,k,fast):
        super().__init__(calendar,day,k,fast)
        if self.values.nbytes>=4*2**20:
            self.values=Costs(k,len(day))

    def finish(self,proof,meter):
        result=super().finish(proof,meter)
        del self.table,self.values
        return result
