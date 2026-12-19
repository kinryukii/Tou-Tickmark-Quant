"""Reuse the identical first-pass controls of the five smooth models."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from . import t4_wide_four as four,t4_research_models as model
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='For the first stage only, all five methods use the same capacity labels in one fit_round. Reuse the fixed ridge inside the mixed model and the raw means and scales among STR, ablation and GAM. No reuse across sides, folds or second-stage waits.'
SOURCES=('d07dbb4d37ff029c957cbf8c7feb91e5339ba0a69c8a876e50b4054b4f466de8','0247afd1c718f8392e7037c4a706ba872800fc50cfb92ac9dcfc87a9ca5098bc')

@contextmanager
def enable(k):
    if k not in PHASES or tuple(sha256(Path(m.__file__).read_bytes()).hexdigest()
                              for m in (four,model))!=SOURCES:
        raise ValueError('Check capacity label and scale definitions')
    counts=dict(fixed=0,scaled=0,other=0)
    train=four.fit_round
    ridge=model._ridge
    smooth=model._smooth_fit
    def run(engine,ids,side,earlier,models,heads):
        r=engine.rule
        if earlier is not None or r['paired'] or r['sequence'] or tuple(r['families'])!=four.SMOOTH:
            counts['other']+=1
            return train(engine,ids,side,earlier,models,heads)
        # The pinned first-pass code chooses wait=capacity and alive=True for every
        # arm on the same immutable x, i, j, path, and asset arrays.
        plain=None
        scale=None
        def fixed(batches,mapping=None,alpha=model.RIDGE_ALPHA):
            nonlocal plain
            if mapping is not None or alpha!=model.RIDGE_ALPHA:
                return ridge(batches,mapping,alpha)
            if plain is None:
                plain=ridge(batches)
                return plain
            counts['fixed']+=1
            return deepcopy(plain)
        def standardized(name,batches):
            nonlocal scale
            if scale is None:
                out=smooth(name,batches)
                scale=(out.mapping.mean,out.mapping.scale)
                return out
            counts['scaled']+=1
            mapping=model._Features(name,scale[0].copy(),scale[1].copy())
            return ridge(batches,mapping,model.GAM_ALPHA if name=='gam' else model.STR_ALPHA)
        with temporary(model,'_ridge',fixed),temporary(model,'_smooth_fit',standardized):
            return train(engine,ids,side,earlier,models,heads)
    with temporary(four,'fit_round',run):
        yield counts
