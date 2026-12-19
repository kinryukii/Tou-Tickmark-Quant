"""Shared T4 projected terms. One immutable path per stock day, never per estimator."""
from collections import Counter, defaultdict, deque
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from time import perf_counter
import json
import math

import numpy as np
import pyarrow.parquet as pq

from . import (account,storage,study,t4_intraday_data as orders,t4_research_replay as replay,
               t4_research_sequence as sequences,t4_samples as ten,t4_windowed_data as local,
               t4_sector_data as sector,t4_wide as w,t4_wide_bars as archive)
from .layout import safe_child
from .resources import JobMeter

WIDTH=324
CODE=('t4_wide_pack','t4_samples','t4_intraday_data','t4_research_replay','t4_windowed_data',
      't4_research_sequence','t4_sector_data','account','minutes','labels')
TERMS=dict(width=WIDTH,fields=sector.FEATURES,sessions=[210,390],execution='shared T4 ledger proxy',
    lag=2,history='preceding 20 trading sessions, same asset, feed and session length, local complete windows only',
    marks='last published mark at initial plan time and verified last close; late missing prefix handled by shared replay',
    outcomes='normal and stress cost bps, known fill fraction, proof; known fraction negated as -1-f if incomplete',
    legacy='every 30 min, exact 10-share 5 minute immediate and 10 minute later; SAME feed prior full RTH if no raw daily',
    ready='same day label publication < next session, store conservative last close plus one minute',
    precision='float64 paths, float32 original design, int16 clock, one 30 bar anchor per minute')
CLOCK=orders.STEP


@lru_cache(maxsize=25)
def session_times(opened,n):
    return tuple(opened+i*CLOCK for i in range(n+2))


class TapeRows:
    """Only materialize the handful of bars used by mark and exceptional ledger calls."""
    def __init__(self,key,times,raw):
        self.key,self.times,self.raw=key,times,raw

    def __len__(self):
        return len(self.raw)

    def __getitem__(self,k):
        if isinstance(k,slice):
            return tuple(self[i] for i in range(*k.indices(len(self))))
        o,h,l,c,v=self.raw[k]
        if not np.isfinite(v):
            return None
        return dict(asset=self.key,session=self.times[0].date().isoformat(),status='zero' if v==0 else 'observed',
                    start_at=self.times[k].isoformat(),end_at=self.times[k+1],published_at=self.times[k+2],
                    open=float(o),high=float(h),low=float(l),close=float(c),volume=int(v))


def indexed(key,opened,closed,raw):
    n=(closed-opened)//CLOCK
    if raw.shape!=(n,5) or closed.date()!=opened.date() or closed.isoformat()>=w.END or n not in (210,390):
        raise ValueError('Unregistered minute session')
    times=session_times(opened,n)
    ok=np.isfinite(raw[:,4])
    seen=np.full(n+1,-1,dtype=np.int32)
    seen[2:]=np.maximum.accumulate(np.where(ok[:-1],np.arange(n-1),-1))
    rows=TapeRows(key,times,raw)
    index=ten._SessionMinutes(key,opened,closed,rows,seen)
    known=tuple(t if v else None for v,t in zip(ok,times[2:],strict=True))
    ohlc=raw[:,:4]
    zero=raw[:,4]==0
    if zero.any():
        ohlc=ohlc.copy()
        ohlc[zero]=ohlc[zero,3:4]
    profile=orders._Profile(known,np.where(ok,np.arange(n)+2.,np.nan),ohlc,raw[:,4])
    return index,profile


def legacy(plans,prior):
    """Vectorized 10-share comparison. Re-mark both paths at their common review-specific endpoint."""
    target=np.full((12,len(ten.FEATURES)+4),np.nan)
    plan=plans[0]
    index=plan._minutes
    prof=plan._profile_data
    n=len(index.rows)
    clocks=np.arange(30,n-14,30)
    if not len(clocks):
        return target
    # A minute starting k-2 is the last bar published by decision k.
    ref=prof.ohlc[clocks-2,3]
    terminal=prof.ohlc[clocks+14,3]
    valid=np.isfinite(ref)&np.isfinite(terminal)
    if prior is not None:
        ok=np.ones(len(clocks),dtype=bool)
        ok &= clocks>=31
        for x in (5,15,30):
            inside=np.maximum(0,clocks-x-1)[:,None]+np.arange(x)
            ok &= np.isfinite(prof.volume[inside]).all(axis=1)
        slots=clocks[ok]
        features=target[slots//30-1].copy()
        features[:,:2]=prior
        for j,x in enumerate((5,15,30)):
            inside=slots[:,None]-x-1+np.arange(x)
            bar=prof.ohlc[inside]
            tot=prof.volume[inside].sum(axis=1)
            features[:,2+3*j]=bar[:,-1,3]/bar[:,0,0]-1
            features[:,3+3*j]=bar[:,:,1].max(axis=1)/bar[:,:,2].min(axis=1)-1
            features[:,4+3*j]=np.log1p(tot)
        features[:,11:15]=np.column_stack((slots,np.ones(len(slots)),np.full(len(slots),math.log1p(10)),10/(1+tot)))
        target[slots//30-1]=features
    idx=np.flatnonzero(valid)
    if not len(idx):
        return target
    starts=clocks[idx]
    pair=np.column_stack([starts,starts+10])
    windows=pair[:,:,None]+np.arange(5)
    good=np.isfinite(prof.volume[windows]).all(axis=(1,2))
    idx,starts,pair,windows=idx[good],starts[good],pair[good],windows[good]
    if not len(idx):
        return target
    expensive=prof.ohlc[windows,0].max(axis=(1,2))>=1.999999999*ref[idx]
    # The portfolio is linear below the nonbinding-cash limit. For extreme jumps use the scalar oracle.
    for k in idx[expensive]:
        rows=ten.sample_pair(asset=plan.asset,decision_at=index.opened+int(clocks[k])*CLOCK,
                  session_open=index.opened,session_close=index.closed,prior_daily=None,minutes=index,
                  quantity=10,participation=.01,fee_bps=1,window_minutes=5,slippage_bps=5,
                  availability_for_missing_features=False)
        target[clocks[k]//30-1,-4:]=[rows[0]['y'],rows[1]['y'],rows[0]['now_fill_fraction'],rows[0]['wait_fill_fraction']]
    idx,pair=idx[~expensive],pair[~expensive]
    if len(idx):
        reference=account.positive(float(ref[idx].max()))
        for side in (0,1):
            alt=replace(plans[side],first_at=index.opened,schedule=np.arange(n),maturity=index.closed+CLOCK,
                        reference=reference,terminal=reference,_cache={})
            value=alt.outcomes(pair.ravel()-1).reshape(-1,2,3)
            benefit=value[:,0,0]-value[:,1,0]
            fill=value[:,:,1]
            scale=float(reference)/ref[idx]
            mark=(terminal[idx]-float(reference))/ref[idx]*1e4
            target[clocks[idx]//30-1,15+side]=benefit*scale+(1-2*side)*(fill[:,0]-fill[:,1])*mark
            target[clocks[idx]//30-1,17:]=fill
    return target


def encode(plan,idx,stress):
    values=replay.paths(plan,idx,stress=stress)
    return np.column_stack((values[:,0],np.where(values[:,2]==1,values[:,1],-1-values[:,1])))


def project(asset,day,calendar,tape,past,prior,trade,*,audit=False):
    opened,closed=map(datetime.fromisoformat,calendar[:2])
    index,profile=indexed(asset,opened,closed,tape)
    plans=orders._plans(asset,day,opened,closed,index,past,w.SHARES,w.EXECUTION,w.END,
                  first_minute=60,profile=profile,trade_eligible=trade,window_features=local._Features)
    if len(plans)!=4 or plans[0].day!=day or (closed+CLOCK).date().isoformat()!=day:
        raise ValueError('Plan ordering or maturity drift')
    template=plans[0]
    idx=np.arange(len(template.schedule))
    h=np.stack([sector._features(p)[:,[3,4,5,15,25]] for p in plans[::2]])
    a=sequences.sequence_projection(template)[1].astype(np.int16)
    output=np.empty((2,2,2,len(idx),2))
    for j,p in enumerate(plans):
        if p.maturity is not None and p.maturity>closed+CLOCK:
            raise ValueError('Unexpected late label')
        for z in (0,1):
            output[j//2,j%2,z]=encode(p,idx,bool(z))
    leg=legacy(plans,prior)
    if audit:
        parity(index,template,plans,leg,prior,output)
    value=dict(live=template.realtime[:,5:].astype('f'),history=h,
               schedule=np.stack([p.schedule for p in plans[::2]]).astype(np.int16),
               anchor=a,paths=output,legacy=leg,prices=np.asarray([float(template.reference or np.nan),
               float(template.terminal or np.nan)]))
    return value,local._Features.capture(profile,5)


def parity(index,template,plans,leg,prior,output):
    raw=ten.prepare_minutes(asset=template.asset,session_open=index.opened,session_close=index.closed,
                            minutes=(r for r in index.rows[:] if r))
    original=orders._profile(raw)
    np.testing.assert_array_equal(index.latest_known,raw.latest_known)
    np.testing.assert_allclose(original.ohlc,template._profile_data.ohlc,equal_nan=True)
    np.testing.assert_allclose(original.price_known,template._profile_data.price_known,equal_nan=True)
    for j,p in enumerate(plans):
        for k in (0,10,len(p.schedule)-1):
            for stress in (0,1):
                receipt=replay.settle(p,k,stress=bool(stress))
                cost,v=output[j//2,j%2,stress,k]
                np.testing.assert_allclose(cost,receipt['cost_bps'] if receipt['cost_bps'] is not None else np.nan,atol=1e-9)
                if bool(v>=0)!=receipt['fill_complete_evidence']:
                    raise ValueError('Fill evidence mismatch')
    daily=None
    if prior is not None:
        daily=dict(asset=template.asset,session=(index.opened-1440*CLOCK).date().isoformat(),published_at=index.opened.isoformat(),
                   open=1,close=1+prior[0],volume=round(math.expm1(prior[1])))
    for j in range(1,(len(raw.rows)-14)//30+1):
        clock=raw.opened+j*30*CLOCK
        r=ten.sample_pair(asset=template.asset,decision_at=clock,session_open=raw.opened,
                    session_close=raw.closed,prior_daily=daily,minutes=raw,quantity=10,
                    participation=.01,fee_bps=1,window_minutes=5,slippage_bps=5,availability_for_missing_features=False)
        if r[0]['features'] is not None:
            np.testing.assert_allclose(leg[j-1,:15],r[0]['features'],atol=1.e-11)
        elif np.isfinite(leg[j-1,:15]).all():
            raise ValueError('Wrong legacy clock support')
        np.testing.assert_allclose(leg[j-1,15:17],[x['y'] if x['y'] is not None else np.nan for x in r],atol=2e-8)
