"""Daily, prior-only inputs for trading ETF instruments, independent of membership of the stock portfolios."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from contextlib import closing
import gc,json,sqlite3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import (storage,study,t2_tech_inputs as feeds,t2_tech_features as features,
               t4_tech_clock as clock,t4_tech_inputs as inputs,t4_tech_prior as prior,
               t4_tech_universe as groups,t4_wide_daily as daily,t4_wide as w)
from .resources import JobMeter
from .t4_sector import single_writer
from tools import t4_tech_market as delivery

PLAN=dict(groups.PLAN,stage='27 distinct ETFs, prior-only daily features, no member label or rank',
      symbol_rule='one instrument during each declared historical strategy segment. No current-day close or completeness gate.',
      role='ETF trades are separate research plans. Rank 1 is a non-filtering sentinel. Ignore position of names in equity holdings.',
      prior='T2 frozen T3 enhanced feature producer shifted one session, same-segment only. No unverified volume scale in legacy input.',
      legacy='use only a preceding complete same-vendor Finnhub regular session for legacy input, never mix vendors',
      clock=clock.POLICY,features=w.DAILY)
CODE=('t4_tech_etf_history','t4_tech_universe','t2_tech_inputs','t2_tech_features',
      't3_direction_features','t4_tech_clock','t4_tech_prior','t4_wide_daily')


def link(attempt):
    source=w.scope()/'research_trials.sqlite3'
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
        item=db.execute("""SELECT d.id,json_extract(d.spec,'$.binding') FROM designs d JOIN attempts a ON a.design_id=d.id
                    WHERE a.id=? AND a.status='completed' AND d.stage='fit'
                      AND json_extract(d.spec,'$.protocol.target')='T2'""",(attempt,)).fetchone()
    if item is None:
        raise ValueError('Missing T2 reference')
    return item[0],json.loads(item[1])


def config(binding,attempt):
    parent,upstream=inputs.verify(binding)
    identity,old=link(attempt)
    market,key=delivery.contract()
    if (upstream['protocol'].get('opening')!=clock.POLICY or tuple(features.PLUS)!=tuple(w.DAILY)
        or old['cutoff']!=w.END or set(old['routing'][k]['symbol'] for k in old['routing'])!=set(market['input']['spans'])
        or {x for names in upstream['input']['funds'].values() for x in names}!=set(market['input']['spans'])):
        raise ValueError('Incorrect T2 daily binding')
    _,base=prior.source(upstream['input']['reference_binding'])
    if max(base['calendar'])>=w.END:
        raise ValueError('Unbounded T4 calendar')
    spec=dict(protocol=PLAN,input=dict(binding=binding,source=attempt,t2=identity,record=storage.digest(old),
             market=key,calendar=storage.digest(base['calendar']),spans=market['input']['spans']),
             code=w.pipeline._implementation(*CODE))
    return spec,storage.digest(spec),base['calendar'],old


def segment(spans,day):
    for k,(first,last) in enumerate(spans):
        if first<=day<=last:
            return k
    return None


def previous_view(panel,enhanced,spans,i,j,opened):
    day=panel['sessions'][i]
    group=segment(spans,day)
    if group is None:
        return None
    if not i or segment(spans,panel['sessions'][i-1])!=group:
        return group,None,None,'new_segment'
    prior_at=panel['decision_at'][i-1]
    if prior_at[:10]>=day or prior_at>=opened:
        raise ValueError('ETF input not available at open')
    x=enhanced[i,j]
    if x.shape!=(len(w.DAILY),):
        raise ValueError('ETF data schema changed')
    if not np.isfinite(x).all():
        return group,prior_at,None,'missing_or_discontinuous_input'
    if not np.isfinite(panel['adjusted_close'][i-1,j]):
        raise ValueError('ETF daily source changed')
    return group,prior_at,x.tolist(),''


def build(tmp,key,spec,calendar,original,meter):
    binding,(primary,folders,meta)=feeds.preflight(w.LAYOUT,w.pipeline.CONFIG,original['snapshot'],
                                                 original['t3']['members']['id'],w.EARLY)
    if storage.digest(binding)!=storage.digest(original):
        raise ValueError('T2 immutable daily source mismatch')
    w.guard(meter)
    panel=feeds._panel(w.LAYOUT,primary,binding)
    feeds._clocks(w.LAYOUT,primary,panel,meta)
    if max(panel['sessions'])>=w.END or set(calendar)-set(panel['sessions']):
        raise ValueError('Calendar mismatch or unbounded prior')
    w.emit('fund_inputs',peak=w.guard(meter)['process_peak_working_set_bytes']//2**20,dates=len(calendar))
    enhanced=features.extract(panel)['enhanced']
    w.guard(meter)
    spans=spec['input']['spans']
    symbols=sorted(spans)
    indices={s:panel['symbols'].index(s) for s in symbols}
    counts=defaultdict(Counter)
    buf=[]
    with pq.ParquetWriter(tmp/'prior.parquet',daily.SCHEMA,compression='zstd') as writer:
        for d,cal in sorted(calendar.items()):
            i=panel['positions'][d]
            if panel['sessions'][i]!=d:
                raise ValueError('Daily panel shifted')
            for s in symbols:
                result=previous_view(panel,enhanced,spans[s],i,indices[s],cal[0])
                if result is None:
                    continue
                seg,prior_at,x,reason=result
                counts[s].update(plans=1,prior34=int(x is not None))
                if reason:
                    counts[s][reason]+=1
                buf.append(dict(day=d,asset=s,quarter='segment-'+str(seg),sector='etf_'+s,rank=1,
                       published=cal[0],prior_at=prior_at,legacy=None,reason=reason,basis='prior_close_asof_xlk',
                       supplement=False,x34=x))
            if len(buf)>=2048:
                writer.write_table(pa.Table.from_pylist(buf,schema=daily.SCHEMA))
                buf.clear()
        if buf:
            writer.write_table(pa.Table.from_pylist(buf,schema=daily.SCHEMA))
    if set(counts)!=set(symbols):
        raise ValueError('Some ETFs have no historical inputs')
    storage.write(tmp/'spec.json',spec)
    w.seal(tmp,key,calendar=calendar,counts=counts,symbols=symbols,market=spec['input']['market'])


def source(key):
    path=w.path('training','daily',key)
    info=w.verify(path,key)
    spec=storage.read(path/'spec.json')
    if (storage.digest(spec)!=key or spec['code']!=w.pipeline._implementation(*CODE)
        or storage.digest(info['calendar'])!=spec['input']['calendar'] or max(info['calendar'])>=w.END
        or delivery.contract()[1]!=info['market']):
        raise ValueError('Stale ETF prior')
    return path,info,spec


def execute(binding,attempt):
    spec,key,calendar,original=config(binding,attempt)
    dest=w.path('training','daily',key)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(w.path('training','locks',key,'daily')):
        w.emit('etf_day_start',attempt=trial.attempt,key=key)
        made=storage.publish(dest,lambda t:build(t,key,spec,calendar,original,meter))
        gc.collect()
        _,info,_=source(key)
        counts=Counter()
        for row in info['counts'].values():
            counts.update(row)
        trial.result=dict(daily=key,coverage=counts,funds=len(info['counts']),new_fits=0,
               new_bytes=storage.tree_bytes(dest) if made else 0,resources=w.guard(meter))
        w.emit('etf_day_end',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('t2_attempt',type=int)
    args=p.parse_args()
    execute(args.binding,args.t2_attempt)
