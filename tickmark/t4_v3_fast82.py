"""Share completed MARS inverse and spectrum within a single training level."""
from contextlib import contextmanager
from . import t4_tech_geometry as geo, t4_timing_models as tm
from .t4_research_ten_hooks import temporary
import numpy as np

GOAL='Reuse the full inverse and saved eigensystem for byte-identical 2D Gram blocks under the same maturity boundary. No cross-fold, response or pruning state.'
PHASES=('backward',)

@contextmanager
def enable(k):
    if k not in PHASES or np.__version__!='2.4.4':
        raise ValueError('Unexpected MARS implementation')
    cache={}
    counts=dict(miss=0,hit=0,local=0,skipped=0)
    old=geo.Geometry.inverse
    def inverse(self,order):
        key=tuple(order)
        result=self._inverses.get(key)
        if result is not None:
            counts['local']+=1
            return result
        if not 0<len(key)<=17 or self.gram.dtype!=np.float64:
            counts['skipped']+=1
            return old(self,order)
        cols=np.asarray(order,dtype=np.intp)
        matrix=self.gram[cols[:,None],cols]
        # Always square float64, hence length determines shape. Preserve signed zeros.
        signature=matrix.tobytes()
        pair=cache.get(signature)
        if pair is None:
            counts['miss']+=1
            eig=geo.np.linalg.eigh(matrix)
            result=geo.inverse(*eig)
            if len(cache)<1400:
                cache[signature]=(result,eig)
        else:
            counts['hit']+=1
            result,eig=pair
        if len(key)>2:
            self.spectral[key]=eig
        self._inverses[key]=result
        return result
    base=tm._fit_level
    def fit(*args,**kwargs):
        cache.clear()
        try:
            with temporary(geo.Geometry,'inverse',inverse):
                return base(*args,**kwargs)
        finally:
            cache.clear()
    with temporary(tm,'_fit_level',fit):
        yield counts
