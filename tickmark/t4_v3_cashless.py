"""Joint chronological update for T4.1. Coefficients and risk are frozen before any forward label."""
import numpy as np
from . import (t4_v3_surface as surface,t4_v3_pool as pool,t4_v3_upper as upper,
               t4_v3_costpaths as cost,t4_v3_offer as model)

class History:
    def __init__(self,first):
        self.pool=pool.Pool()
        self.at=first
        self.tail=upper.Ring()
    def fit(self):
        params,ready=self.pool.fit()
        return dict(asof=self.at,model=params,ready=ready,**self.tail.prior(self.at))

    def feed(self,src,bk,b,oof,trained,*,save=True):
        record=None
        # Materialize the pre-approval forecast before reading the current T4.2 decision.
        if b.day.min()<self.at:
            raise ValueError('Forecast would read a later model')
        if trained is not None:
            if trained['asof']!=self.at or oof is None:
                raise ValueError('Missing locked OOF source')
            record=surface.encode(*model.components(b),trained['model'])
            predicted=surface.project(surface.decode(record),b.width)
        elif oof is not None:
            raise ValueError('Warm-up cannot use a learned outcome')
        targets=list(cost.observed(src,bk,b,oof))
        if trained is not None:
            self.tail.add(b,upper.residual(predicted,targets))
        self.pool.ingest(b,targets)
        return record if save else None

    def advance(self,bk,stop,batches,trained,*,save=True):
        ids=bk.history(stop,stop-self.at)
        cursor=0
        pieces=[]
        for src,b,oof in batches(ids):
            rows=slice(cursor,cursor+len(b.ids))
            if not np.array_equal(b.ids,ids[rows]) or b.day.max()>=stop:
                raise ValueError('Forward mismatch')
            r=self.feed(src,bk,b,oof,trained,save=save)
            if r is not None:
                pieces.append(r)
            cursor=rows.stop
        if cursor!=len(ids):
            raise ValueError('Missing pre-approval rows')
        self.at=self.pool.until=stop
        if not save or trained is None:
            return
        out={k:bk.meta[k][ids] if bk.n else np.empty(0,'i4') for k in ('row','day','width','rank')}
        out.update({k:trained[k] for k in ('ready','q95','valid','days')})
        if not pieces:
            record=surface.encode(np.empty((0,model.BASE)),np.empty((0,model.K,model.P-model.BASE)),trained['model'])
            out.update(record)
        else:
            out.update(slopes=pieces[0]['slopes'],
                       offset=np.concatenate([r['offset'] for r in pieces]),
                       size_inputs=np.concatenate([r['size_inputs'] for r in pieces]))
        return out

def prediction(record,sl=slice(None)):
    terms=surface.project(surface.decode(record,sl),record['width'][sl])
    risk=terms[...,0]+record['q95']
    return terms,risk
