"""Preserve short-session and missing-window semantics on both minute scorers."""
from contextlib import contextmanager
from functools import wraps
from . import t4_tech_runtime as rt,storage
from .t4_research_ten_hooks import temporary

PHASES=('intraday','pilot15')
GOAL='Build the existing 14-column real-time view directly at scoring, omitting the temporary 26-column matrix. Leave training rows, historical columns, readiness clock and schedule untouched.'

@contextmanager
def enable(k):
    if k not in PHASES or storage.file_hash(rt.__file__)!='aa4d59a3fc2fd5fbc0befd34e9b8c01e53080b83ea060079ae6a2fa91f551f74':
        raise ValueError('Unexpected compact feature contract')
    counts=dict(rows=0)
    predict=rt.two.predict
    def compact(a,n,side):
        x=rt.realtime(a,n,side)
        counts['rows']+=len(x)*n
        return x
    @wraps(predict)
    def score(*args,**kwargs):
        with temporary(rt.two,'b',rt.Proxy(rt.two.b,fixed=compact,realtime=lambda x:x)):
            return predict(*args,**kwargs)
    with temporary(rt.two,'predict',score):
        yield counts
