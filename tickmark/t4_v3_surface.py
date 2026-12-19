"""Factored pre-approval predictions and coherent execution term identities."""
from decimal import Decimal
import numpy as np
from . import t4_v3 as v,t4_wide as w,t4_v3_pool as pool,t4_v3_offer as model,t4_v3_costpaths as cost

WIDTH=int(np.prod(pool.DIMS))*model.H
PARTS=(*pool.DIMS,model.H)
UNQ=np.asarray([np.flatnonzero(model.SIZE==i)[0] for i in range(len(v.SHARES))])

def encode(shared,order,coef):
    # One common contribution per security-day and one small matrix per origin.
    if coef.shape!=(*pool.DIMS,model.P,model.H):
        raise ValueError('Bad heads')
    weights=np.ascontiguousarray(np.moveaxis(coef,-2,0)).reshape(model.P,WIDTH)
    h=shared@weights[:model.BASE]
    return dict(offset=h,slopes=weights[model.BASE:].copy(),size_inputs=order[:,UNQ,:5].astype('f'))

def decode(record,sl=slice(None)):
    # Only the exact per-size inputs, the fixed public plan and the as-of coefficients are used.
    d=record['offset'][sl]
    r=record['slopes']
    levels=record['size_inputs'][sl]
    if (levels.shape!=(len(d),8,5) or r.shape!=(model.P-model.BASE,WIDTH)
            or d.shape!=(len(d),WIDTH)):
        raise ValueError('Bad pre-approval surface')
    q=(levels.astype('d').reshape(-1,5)@r[:5]).reshape(len(d),8,WIDTH)
    q+=d[:,None,:]
    z=np.take(q,model.SIZE,axis=1)
    z+=model.CONFIG@r[5:]
    return z.reshape(len(d),model.K,*PARTS)

def dense(shared,order,coef):
    g=model.dense(shared,order)
    w=np.ascontiguousarray(np.moveaxis(coef,-2,0)).reshape(model.P,WIDTH)
    return (g@w).reshape(len(shared),model.K,*PARTS)

def project(x,width):
    """Enforce full <= expected fill <= full + partial and an exact expected cost identity."""
    if x.shape!=(len(width),model.K,*PARTS):
        raise ValueError('Incorrect pre-approval dimensions')
    values=np.empty((*x.shape[:-1],10))
    # HEADS=(fill, minutes, shortfall, slippage, fee, zero, partial, full, opportunity)
    p=np.maximum(x[...,5:8],0.)
    total=p.sum(axis=-1,keepdims=True)
    if (total<=0.).any():
        raise ValueError('No finite probability mass')
    p/=total
    zero,partial,full=np.moveaxis(p,-1,0)
    values[...,7:]=p
    np.clip(x[...,0],full,np.minimum(1.,full+partial),out=values[...,1])
    np.clip(x[...,1],0.,width[:,None,None,None,None]-1,out=values[...,2])
    values[...,3]=x[...,2]
    values[...,4:6]=np.maximum(x[...,3:5],0.)
    values[...,6]=x[...,8]
    values[...,0]=values[...,3:7].sum(axis=-1)
    return values

def term(values,side,shares,when,adverse=None):
    """Numeric research adapter. Compatible with t4_routing.estimate without ledger mutation."""
    if side not in w.SIDES or type(shares)!=int or shares not in v.SHARES or len(values)!=10:
        raise ValueError('Out of scope')
    if not np.isfinite(values).all():
        return None
    def num(x):
        return Decimal(str(float(x))).quantize(Decimal('0.000000000001'))
    full=max(Decimal(0),min(Decimal(1),num(values[9])))
    partial=max(Decimal(0),min(Decimal(1)-full,num(values[8])))
    prob=full+partial
    fill=max(full,min(prob,num(values[1])))
    return dict(available_at=when,side=side,minimum=shares,maximum=shares,
        fill_probability=str(prob),fill_fraction=str(fill),zero=str(Decimal(1)-prob),
        partial=str(partial),full=str(full),total_cost_bps=str(num(values[0])),
        adverse_q95_bps=str(num(adverse)) if adverse is not None and np.isfinite(adverse) else None,
        delay_minutes=str(num(values[2])),shortfall_bps=str(num(values[3])),slippage_bps=str(num(values[4])),
        fee_bps=str(num(values[5])),opportunity_bps=str(num(values[6])))
