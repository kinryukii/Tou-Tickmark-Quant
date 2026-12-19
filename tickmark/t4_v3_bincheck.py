"""Reuse a weighted bin mapper only within one pair of V3 day residual fits."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from time import process_time,perf_counter
from importlib.metadata import version
import numpy as np
from . import (t4_v3_learning as learn,t4_v3_features as f,t4_v3_crosscheck as cc,
               t4_v3_factorcheck as audit,t4_v3 as v,t4_wide as w,t4_tech_bins as bins)
from .t4_research_ten_hooks import temporary
ROUND=19
FREE=1550
MODULES=['t4_v3_crosscheck','t4_tech_bins',*cc.MODULES]
LOCAL=ContextVar('t4v3_weighted_bins',default=None)

@contextmanager
def sharing(active):
    log=dict(reused=0,original=0)
    if not active:
        yield log
        return
    if version('scikit-learn')!='1.9.0':
        raise ValueError('Different histogram implementation')
    prior=learn.nonlinear
    constructor=learn.HistGradientBoostingRegressor
    def make(**kwargs):
        tree=constructor(**kwargs)
        memo=LOCAL.get()
        if memo is None:
            return tree
        native=tree._bin_data
        def shared(values,sample_weight,is_training_data):
            if (not is_training_data or sample_weight is None or tree._preprocessor is not None or
               tree.is_categorical_ is not None or tree.early_stopping):
                raise ValueError('Unexpected weighted histogram request')
            mapper=tree._bin_mapper
            identity=(bins.fingerprint(values),bins.fingerprint(sample_weight),mapper.random_state,
                      mapper.subsample,mapper.n_bins,mapper.is_categorical is None)
            if not memo:
                data=native(values,sample_weight,is_training_data)
                memo.update(key=identity,mapper=deepcopy(mapper),data=data.copy(order='F'))
                log['original']+=1
                return data
            if memo['key']!=identity:
                raise ValueError('Do not share bins with changed sample weights or columns')
            log['reused']+=1
            tree._bin_mapper=deepcopy(memo['mapper'])
            return memo['data'].copy(order='F')
        tree._bin_data=shared
        return tree
    def scoped(z,y,w):
        token=LOCAL.set({})
        try:
            trained=prior(z,y,w)
            for pair in trained:
                del pair[1]._bin_data
            return trained
        finally:
            LOCAL.reset(token)
    # Install once outside the bounded cohort pool. Mutable state is scoped to one call, even across threads.
    with temporary(learn,'HistGradientBoostingRegressor',make),temporary(learn,'nonlinear',scoped):
        yield log

def design():
    return dict(label=cc.LABEL,day=cc.DAY,length=160,forward=4,inputs=f.inputs(),params=learn.CFG,
        hypothesis='Reuse the weighted 96-column bin mapping for identical matured trading days and weights only. Verify both directions on training and later days; do not share a tree or labels.')

def worker(fast):
    from . import t4_v3_history as hist,t4_v3_bank as bank,t4_v3_factor as kernel
    m=v.JobMeter()
    shared=bank.Shared()
    bk=bank.Bank(shared,cc.LABEL)
    src=f.Source(shared,f.inputs())
    h=hist.History(bk)
    h.start=h.at=cc.DAY-160
    ids=bk.history(cc.DAY,160)
    h.ingest(audit.batches(src,bk,ids,160),cc.DAY-160,cc.DAY)
    indices,days,w0,mean,daily=h.table()
    baseline=kernel.linear(h.g,np.arange(f.M))
    y=mean[:,-2:]-(baseline[0]+mean[:,:f.M]@baseline[1:learn.SHIFT])
    z=np.ascontiguousarray(daily[:,learn.DAILY],dtype='f')
    forward=src.block(bk,bk.dates(cc.DAY,cc.DAY+4))
    test=np.ascontiguousarray(forward.daily[:,learn.DAILY],dtype='f')
    digest=sha256()
    audit.bench.fingerprint(digest,indices,days,w0,z,y)
    with sharing(fast) as count:
        p=process_time()
        t=perf_counter()
        models=learn.nonlinear(z,y,w0)
        wall=perf_counter()-t
        cpu=process_time()-p
    if fast and (count['original']!=1 or count['reused']!=1):
        raise ValueError('Binning not shared once')
    for pair in models:
        for model in pair:
            audit.bench.fingerprint(digest,model.predict(z),model.predict(test))
        for thresholds in pair[1]._bin_mapper.bin_thresholds_:
            audit.bench.fingerprint(digest,thresholds)
    state=w.guard(m)
    return dict(fast=fast,rows=len(indices),fits=6,digest=digest.hexdigest(),elapsed=wall,cpu=cpu,**count,
                peak=state['job_peak_commit_bytes'],rss=state['process_peak_working_set_bytes'],
                read=state['io_read_bytes'],written=state['io_write_bytes'])
