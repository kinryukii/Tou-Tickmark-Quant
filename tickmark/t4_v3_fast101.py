"""Cache only the current frozen intraday model call inside candidate blends."""
from contextlib import contextmanager
from functools import wraps
from sklearn.ensemble import HistGradientBoostingRegressor
from . import t4_candidate_run as runner
from .t4_research_ten_hooks import temporary

GOAL='Evaluate the same immutable intraday teacher once per exact input block, share its predictions between the two STR blends only, and drop them before advancing the clock.'
PHASES=('candidates',)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Expected the R2 candidate suite')
    counts=dict(rows=0,requests=0,fallback=0)
    original=runner.model_scores
    @wraps(original)
    def score(bundle,X,S,assets,frozen_gbdt):
        if type(frozen_gbdt) is not HistGradientBoostingRegressor:
            counts['fallback']+=1
            return original(bundle,X,S,assets,frozen_gbdt)
        class Once:
            def predict(self,data):
                if data is not X:
                    return frozen_gbdt.predict(data)
                if self.values is not None:
                    counts['rows']+=len(data)
                    counts['requests']+=1
                else:
                    self.values=frozen_gbdt.predict(data)
                return self.values
        target=Once()
        target.values=None
        return original(bundle,X,S,assets,target)
    with temporary(runner,'model_scores',score):
        yield counts
