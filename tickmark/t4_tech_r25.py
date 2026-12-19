"""Use one bounded, shared column-major view inside each sampled ExtraTrees shard."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import numpy as np
from . import t4_research_fast_fit as fast,t4_tech_r20 as kernel,storage
from .t4_research_ten_hooks import temporary

PHASES=('forest',)
PURPOSE='Build a single shard-local column buffer for consecutive identical target masks and route it directly to the verified finite ExtraTree kernel.'
KERNEL='85099a968d990537bed1572fdced3183aa815d052ea43c0fe86b62dcd6d6595a'


class Columns:
    """Only x[finite_mask] is used by the reference chunk fitter. Never cache the response."""
    def __init__(self,x,counts):
        self.source=x
        self.cache=None
        self.key=None
        self.counts=counts

    def __getitem__(self,mask):
        x=self.source
        if not isinstance(mask,np.ndarray) or mask.dtype!=np.bool_ or mask.shape!=(len(x),):
            return x[mask]
        key=np.packbits(mask).tobytes()
        if self.key==key:
            self.counts['reused']+=1
            return self.cache
        self.cache=self.key=None
        if mask.all():
            out=np.asfortranarray(x)
        else:
            rows=np.flatnonzero(mask)
            out=np.empty((len(rows),x.shape[1]),x.dtype,order='F')
            # Selected indices are always in range. No speculative extra output for error handling.
            np.take(x,rows,axis=0,out=out,mode='clip')
        self.counts['created']+=1
        self.cache,self.key=out,key
        return out


@contextmanager
def enabled(use,*,audit=False):
    if not use:
        yield
        return
    if storage.file_hash(Path(kernel.__file__))!=KERNEL:
        raise ValueError('Different finite tree implementation')
    old=fast._fit_chunk
    with kernel.enabled(True,audit=audit) as counts:
        counts.update(reused=0,created=0)
        @wraps(old)
        def fit(name,x,y,**kw):
            if (name=='extra_trees' and isinstance(x,np.ndarray) and x.dtype==np.float32 and x.ndim==2
                and 1<=len(x)<=65536 and x.shape[0]==y.shape[0] and kw.get('extra_jobs',1)==1):
                x=Columns(x,counts)
            return old(name,x,y,**kw)
        with temporary(fast,'_fit_chunk',fit):
            yield counts


def verify(keys,subject):
    from tempfile import TemporaryDirectory
    from threadpoolctl import threadpool_limits
    from . import study,t4_tech_compute as compute,t4_wide as w,t4_tech_runtime_fold as fold
    from .resources import JobMeter
    method='forest'
    meter=JobMeter()
    with threadpool_limits(limits=1),compute.source(keys,subject,method,meter) as (template,engine,meta,outputs):
        spec=compute.design(template,subject,method,compute.components([25],method),True,keys)
        spec['protocol']=dict(compute.RULE,stage='audit shared finite mask and reference tree states in sampled T4',
                proof='Every retained tree field and forecast array must match the installed reference. No fallback.')
        with (study.track(w.scope(),'fit',spec) as trial,enabled(True,audit=True) as stats,
              TemporaryDirectory(dir=w.path('training','progress'),prefix='.t4-column-audit-') as where):
            w.emit('tree_audit',attempt=trial.attempt,subject=subject,method=method)
            result=fold.perform(engine,meta,outputs,trial,where)
            if stats['fallback'] or not stats['created'] or stats['trees']<1 or stats['nodes']<stats['trees']:
                raise ValueError('Incomplete tree checks')
            trial.result=dict(result,audit=stats)
            w.emit('tree_proof',attempt=trial.attempt,measure=False,rows=result['rows'],
                   values=result['proof']['values'],proof=result['proof']['hash'],**stats)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    a=p.parse_args()
    verify(a.keys,a.subject)
