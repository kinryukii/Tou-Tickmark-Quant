"""Reproduce only the two 34-input estimators with optimization warnings for the technology cohorts."""
import numpy as np

from . import (storage,t3_long_runner as runner,t3_long_compare as paired,t3_long_inputs as li,
               t3_long_bank as bank,t3_long_targets as target,t3_long_wide as wide,
               t3_long_iterations as retry,t3_long_numerics as num)

FIELDS=retry.UNITS
BASE=tuple(dict.fromkeys((__file__,paired.__file__,*wide.CODE,*retry.More.DEPENDENCIES)))


def source(layout,b,module):
    k,_,r=runner.design(layout,b,module)
    return paired.source(k,r)


def signature(item):
    return dict(fit=item[0],manifest=storage.digest(item[2]))


class Replay:
    NAME='leaf34-reproduction'
    DEPENDENCIES=BASE
    HEAVY=False

    def __init__(self,layout,b):
        self.original=source(layout,b,wide.Full('themes'))
        self.names=sorted(self.original[2]['groups'])
        if len(self.names)!=36 or sum(n.startswith('fund_') for n in self.names)!=27:
            raise ValueError('Incomplete leaf fit inventory')
        self.SPEC=dict(target='T3',design=li.NAME+'-'+self.NAME,cutoff_exclusive=li.END,
            input=signature(self.original),params=retry.PARAMS,cohorts=self.names,support=target.CHOICE,
            purpose='diagnostic replica. Recover omitted pre-terminal weights. Also reproduce terminal parameters',
            constraints='identical leaf34 predictors and targets. No parameter choice. Never substitute prior scores',
            minimum_class=num.structure.SPEC['minimum_class'],views=wide.RULE)

    def include(self,name):
        return name in self.names

    @staticmethod
    def fit(g,start,origin,test,terminal):
        p=target.prepare(wide.enriched(g),start,origin,test)
        out=target.Block(p,FIELDS)
        for kind,keys in num.FIELDS.items():
            relative=kind=='mlp'
            mask=p.rel if relative else p.own
            if not mask.any():
                continue
            x=p.x[mask]
            y=p.y[mask,5] if relative else p.y[mask,:3].argmax(axis=1)
            if not relative and min(np.bincount(y,minlength=3))<num.structure.SPEC['minimum_class']:
                for k in keys:
                    out.status[k][p.valid]=3
                continue
            w=bank.date_weights(p.day[mask])
            sc=num.rank.StandardScaler().fit(x,sample_weight=w)
            num.check_scale(sc)
            cls=num.rank.MLPRegressor if relative else num.structure.LogisticRegression
            model=cls(**retry.PARAMS[kind]).fit(sc.transform(x),y,sample_weight=w)
            out.fits+=1
            out.model[kind]=(sc,model)
            p.stats['count_'+kind]=int(np.max(model.n_iter_))
            if len(p.z):
                z=sc.transform(p.z)
                pred=model.predict(z)[:,None] if relative else model.predict_proba(z)
                if not np.isfinite(pred).all():
                    raise ValueError('Nonfinite replica')
                for k,v in zip(keys,pred.T,strict=True):
                    out.put(k,v)
        return out.result()


class Extended(retry.More):
    NAME='leaf34-iterations'
    DEPENDENCIES=BASE

    def __init__(self,layout,b):
        replay=Replay(layout,b)
        v=source(layout,b,replay)
        self.names=replay.names
        self.inputs={k:v for k in num.FIELDS}
        self.cache={}
        self.SPEC=dict(target='T3',design=li.NAME+'-'+self.NAME,cutoff_exclusive=li.END,
             original=signature(replay.original),replica=signature(v),params=retry.PARAMS,multiplier=retry.FACTOR,
             cohorts=self.names,views=wide.RULE,support=target.CHOICE,
             purpose='post-exposure sensitivity for the 34-column leaf only. No signal used by the prior study',
             adjustment='same frozen scaling, data, settings and seed. Only n_iter_ >= max_iter, no further changes')

    def include(self,name):
        return name in self.names

    def fit(self,g,start,origin,test,terminal):
        return super().fit(wide.enriched(g),start,origin,test,terminal)


def run(layout,b,*,verify=False):
    for cls in (Replay,Extended):
        runner.run(layout,b,cls(layout,b),verify=verify)
