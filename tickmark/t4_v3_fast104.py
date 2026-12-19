"""Enlarge inference-only TCN blocks while leaving partial minibatches and training untouched."""
from contextlib import contextmanager
from functools import wraps
from . import t4_candidate_sequence as seq
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
GOAL='Run groups of eight full 256-row inference batches through the same four temporal convolutions. Leave partial batches, training batches, model parameters and lag-ridge arithmetic unchanged.'

@contextmanager
def enable(k):
    import torch
    if k not in PHASES or torch.__version__.split('+')[0]!='2.13.0' or seq._BATCH!=256:
        raise ValueError('Check CPU prediction configuration')
    original=seq._SequenceRegressor.predict
    counts=dict(joined=0,rows=0)
    def blocks(n):
        full=n//seq._BATCH*seq._BATCH
        for i in range(0,full,8*seq._BATCH):
            end=min(i+8*seq._BATCH,full)
            if end-i>seq._BATCH:
                counts['joined']+=1
                counts['rows']+=end-i
            yield slice(i,end)
        if full<n:
            yield slice(full,n)
    @wraps(original)
    def predict(self,S,X=None):
        if self.network is not None and 2*seq._BATCH<=len(S)<=8192:
            with temporary(seq,'_blocks',blocks):
                return original(self,S,X)
        return original(self,S,X)
    with temporary(seq._SequenceRegressor,'predict',predict):
        yield counts
