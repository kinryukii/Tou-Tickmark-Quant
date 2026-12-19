"""Share feature statistics only when the four regression targets use identical rows."""
from contextlib import contextmanager
import numpy as np
from . import t4_research_models as tab
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
PURPOSE='Group finite targets by their exact within-batch masks. Accumulate the feature Gram once per mask, keeping outcome vectors and ridge solves separate.'


def _update(terms,mapped,outcomes):
    groups={}
    for head,target in enumerate(outcomes.T):
        mask=np.isfinite(target)
        if mask.any():
            groups.setdefault(mask.tobytes(),(mask,[]))[1].append(head)
    for keep,heads in groups.values():
        x=mapped if mapped.flags.c_contiguous and keep.all() else mapped[keep]
        total=x.sum(axis=0)
        gram=x.T @ x
        for head in heads:
            state=terms[head]
            y=outcomes[:,head][keep]
            state.n+=len(x)
            state.total+=total
            state.squares+=gram
            state.outcome+=y.sum()
            state.cross+=x.T @ y
        del x


def ridge(batches,mapping=None,alpha=tab.RIDGE_ALPHA):
    mapping=mapping or tab._Features('ridge')
    terms=None
    for x,y,_ in tab._batches(batches):
        mapped=mapping(x)
        if terms is None:
            terms=[tab._Moments.empty(mapped.shape[1]) for _ in tab.TARGETS]
        _update(terms,mapped,y)
        del mapped
    tab._required(tab.TARGETS,[term.n for term in terms] if terms else [0]*len(tab.TARGETS))
    return tab._Ridge(mapping,tuple(term.ridge(alpha) for term in terms))


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    with temporary(tab,'_ridge',ridge):
        yield
