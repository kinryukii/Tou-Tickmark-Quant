"""Extract channels once per bar in the union of the actual admitted 30-minute windows."""
from contextlib import contextmanager
import numpy as np
from . import t4_wide_candidates as suite
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
GOAL='Replace overlapping 30-bar price ratios and volume transforms by one transform per covered asset-minute, then gather the original unaltered window order. Never fill gaps between disjoint windows.'

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('R2 candidate input only')
    base=suite.channels
    counts=dict(minutes=0,unique=0,fallback=0)
    def channels(raw,anchors,i,j,side):
        if (len(i)<128 or len(raw)>128 or raw.shape[1:]!=(390,5)
            or raw.dtype!=np.float64 or i.ndim!=1 or j.shape!=i.shape):
            counts['fallback']+=1
            return base(raw,anchors,i,j,side)
        start=anchors[i,j].astype(np.int32)
        if np.any(start<0) or np.any(start>360):
            return base(raw,anchors,i,j,side)
        # Equal start times have equal ends, including multiple quantities per side.
        last=np.zeros((len(raw),390),dtype=np.int16)
        last[i,start]=start+30
        np.maximum.accumulate(last,axis=1,out=last)
        mask=last>np.arange(390,dtype=np.int16)
        data=raw[mask]
        n=len(data)
        values=np.empty((n,3),dtype='f')
        values[:,0]=(1-2*side)*(data[:,3]/data[:,0]-1)
        values[:,1]=data[:,1]/data[:,2]-1
        values[:,2]=np.log1p(data[:,4])
        if not np.isfinite(values).all():
            raise ValueError('Bad sequence support')
        table=np.empty((*mask.shape,3),dtype='f')
        table[mask]=values
        windows=np.lib.stride_tricks.sliding_window_view(table,30,axis=1).swapaxes(2,3)
        counts['minutes']+=30*len(i)
        counts['unique']+=n
        return windows[i,start]
    with temporary(suite,'channels',channels):
        yield counts
