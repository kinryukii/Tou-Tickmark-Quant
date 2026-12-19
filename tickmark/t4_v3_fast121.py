"""Reuse the symmetric solver and the exact pruning screen for window policies."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from . import t4_tech_geometry as paired,t4_tech_r21 as direct
from .t4_research_ten_hooks import temporary

GOAL='Reuse a single symmetric decomposition of each window Gram subset for its inverse and pruning screen. Preserve all masks, cutoff tolerances, response-specific choices and ridge fits.'
PHASES=('window',)
SOURCES=('6a0316b0bed93fd11f65ed494045027a46b5901770b0a1a1fe301b3997100320','ad52e2f69606dbe677c527d15e549d14feaa130e36e2f4acd09c495a95a3e493')

@contextmanager
def enable(k):
    if k not in PHASES or tuple(sha256(Path(m.__file__).read_bytes()).hexdigest()
                                for m in (paired,direct))!=SOURCES:
        raise ValueError('Recheck window solver sources')
    counter=dict(single=0,groups=0)
    def counted(e,u):
        counter['single' if e.ndim==1 else 'groups']+=1
        return direct.inverse(e,u)
    with paired.enabled(True),direct.enabled(True),temporary(paired,'inverse',counted):
        yield counter
