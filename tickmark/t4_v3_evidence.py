"""Read the frozen minute tape and capacity history for evaluating already-issued decisions."""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from . import t4_v3_features as f

@dataclass
class Evidence:
    day:np.ndarray
    ids:np.ndarray
    width:np.ndarray
    raw:np.ndarray
    info:np.ndarray
    schedule:np.ndarray

class Windows:
    """Forecast inputs and benchmark ETF controls have no role in retrospective execution accounting."""
    def __init__(self,common):
        self.common=common
        self.months=OrderedDict()

    def month(self,j):
        if j in self.months:
            self.months.move_to_end(j)
            return self.months[j]
        with np.load(self.common.checked(j,'windows'),allow_pickle=False) as z:
            values=z['vols'],z['previous']
        self.months[j]=values
        while len(self.months)>2:
            self.months.popitem(last=False)
        return values

    def block(self,bk,ids):
        ids=np.asarray(ids,dtype='i8')
        n=len(ids)
        if not n or n>160 or self.common is not bk.common:
            raise ValueError('Wrong execution proof request')
        width=bk.meta['width'][ids]
        info=np.empty((n,len(f.SIZES),355,5),'f')
        schedule=np.empty(info.shape[:3],'i2')
        for j,ix,pos in bk.parts(ids):
            vol,prev=self.month(j)
            info[ix],schedule[ix]=f.compact.history(vol,prev[pos],f.SIZES,width[ix])
        return Evidence(bk.meta['day'][ids],ids,width,bk.raw(ids),info,schedule)
