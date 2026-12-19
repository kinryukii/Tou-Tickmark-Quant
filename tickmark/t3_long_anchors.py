"""Mature-only five-day ETF forecasters shared by stock models on the same historical grid."""
import json
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_own_two_stage as own,t3_long_inputs as li,t3_long_members as members,
               t3_long_bank as bank,t3_long_runner as runner,t3_deep as deep,t3_early_market as early,
               t3_long_baseline as baseline,t3_peer_groups as peers,t3_sector_plan as plan,
               t3_long_read as check)
from .layout import market_data_directory,safe_child
from .resources import JobMeter

NAME='benchmark-stage'
HEAVY=False
SPEC=dict(own.PROTOCOL,design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,
     universe='six active sector benchmarks or nine theme anchors, no paused members',
     outcome='stock own return equals relative forecast plus market anchor forecast once',
     timing='ETF and SPY outcomes strictly mature before origin, context before every decision',
     use='all eligible historical decisions, absent predictions never filled with a different ETF',
     selection='forecast all arms, choice on earlier stock OOF in the linked calibration trial',
     versions=runner.VERSIONS,period=plan.BLOCK)


def spy_paths(layout):
    paths=(('session',('session','adj_open','adj_close'),safe_child(
                market_data_directory(layout.data,'etf_daily'),'tiingo-adj-open-close','SPY.parquet')),
           ('ex_date',('ex_date','cash_per_share_usd','split_factor'),safe_child(
                market_data_directory(layout.data,'etf_actions'),'tiingo-eod','SPY.parquet')))
    if any(not p.is_file() or own._bounds(p,clock)[1]>=li.END for clock,_,p in paths):
        raise ValueError('No bounded SPY history')
    return paths


def design(layout,b,ek,scope):
    if scope=='sector':
        _,meta=deep.panels(layout,b,ek)
        inventory=meta['id']
    elif scope=='themes':
        _,m=members.verified(layout,b)
        _,meta=li.verified(layout,b)
        inventory=storage.digest(m)
    else:
        raise ValueError('Unknown benchmark universe')
    paths=spy_paths(layout)
    spec=dict(protocol=dict(SPEC,universe=scope),panel=inventory,input=storage.digest(b),
        spy=[[k,c,storage.file_hash(p)] for k,c,p in paths],
        code=[storage.file_hash(f) for f in (__file__,own.__file__,runner.__file__,deep.__file__,check.__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={z:li.path(layout,z,NAME,scope,key) for z in ('training','results')}
    return key,spec,roots,meta


class Windows:
    def __init__(self,meta):
        self.meta=meta
        self.starts=baseline.grid(meta['calendar'])
        self.days=sorted(meta['calendar'])
        self.clocks=[meta['calendar'][d] for d in self.days]
    origin=bank.Bank.origin
    windows=bank.Bank.windows


def load_history(layout,b,ek,scope,d):
    live,_=li.market(layout,b)
    paths=spy_paths(layout)
    def broad(loaded):
        spy=own._spy_prices(paths,loaded[2],li.END)
        return own._peer_panel(loaded,plan.PRIMARY,spy)
    if scope=='sector':
        split=d.meta['first_native']
        full=broad(live)
        earlier,_=early.load(layout,b,early.bind(layout,b,ek))
        old=broad(earlier)
        series={s:sorted([v for v in old[s] if v[1][:10]<split]+[v for v in full[s] if v[1][:10]>=split])
                 for s in full}
        sessions={**{k:v for k,v in earlier[2].items() if k<split},
                   **{k:v for k,v in live[2].items() if k>=split}}
    else:
        f,_=members.verified(layout,b)
        refs=storage.read(safe_child(f,'funds.json'))
        series={}
        for name,symbol in peers.ANCHORS.items():
            positions=refs[name]
            seq=[]
            for date,clock in zip(d.days,d.clocks,strict=True):
                val=positions[date]
                if val['fund_return'] is None:
                    continue
                if not clock<val['published_at']<li.END:
                    raise ValueError('Premature fund target')
                seq.append((own._clock(val['published_at']),own._clock(clock),val['fund_return']))
            series[symbol]=sorted(seq)
        sessions=live[2]
        series.update(own._peer_panel(live,(),own._spy_prices(paths,sessions,li.END)))
    for seq in series.values():
        if len({v[1] for v in seq})!=len(seq) or not all(t<u<li.END and np.isfinite(y) for u,t,y in seq):
            raise ValueError('Incorrect benchmark target dates')
    return series,sessions


def make_group(scope,d,series,sessions):
    keys=[name for name in series if name!='SPY']
    calendar=sorted(sessions)
    index={v:i for i,v in enumerate(calendar)}
    n=len(keys)
    times=np.repeat(np.array(d.clocks,object),n)
    positions=np.repeat(np.arange(len(d.days)),n)
    assets=np.tile(np.array(keys,dtype=object),len(d.days))
    entry,end=[],[]
    for day,stamp in zip(d.days,d.clocks,strict=True):
        i=index[day]
        if not stamp==sessions[day][2] or i+5>=len(calendar):
            raise ValueError('Mismatched anchor clock')
        entry.extend([sessions[calendar[i+1]][0]]*n)
        end.extend([sessions[calendar[i+5]][1]]*n)
    context,market=own._group_features(series,[*d.clocks,bank.CUTOFF])
    ids=np.array(['T3_fund|'+a+'|'+t for a,t in zip(assets,times,strict=True)],dtype=object)
    if not (len(set(ids))==len(ids) and np.all(times<np.asarray(entry,object)) and
            np.all(np.asarray(entry,object)<np.asarray(end,object)) and max(end)<li.END):
        raise ValueError('Unusable anchor horizon')
    return SimpleNamespace(name=scope,target='fund_return',ids=ids,day=positions,asset=assets,
        decision=times,entry=np.array(entry,dtype=object),end=np.array(end,dtype=object),
        trade=np.ones(len(times),bool),shadow=np.zeros(len(times),bool),history=series,
        context=context,market=market,keys=keys)


def fit(g,start,origin,test,terminal):
    limit=own._clock(origin)
    model,n=own._fit_peer(g.history,g.context,limit)
    spy,m=own._fit_peer(g.history,g.context,limit,g.market)
    last=max((u for k,seq in g.history.items() for u,t,y in seq if u<limit and (k,t) in g.context),default='')
    score={k:np.full(len(test),np.nan) for k in own.ROUNDS}
    for j,i in enumerate(test):
        d=g.decision[i]
        entry=g.context.get((g.asset[i],d))
        if entry is None:
            continue
        x,simple=entry
        for method,p in zip(own.ROUNDS[:3],simple,strict=True):
            score[method][j]=p
        if model is not None:
            score[own.ROUNDS[3]][j]=model.predict(x[None,:]*100)[0]
        if spy is not None and d in g.market:
            z=np.concatenate((x,g.market[d]))
            score[own.ROUNDS[4]][j]=spy.predict(z[None,:]*100)[0]
    return dict(pred=score,status={k:np.where(np.isfinite(v),0,2).astype(np.uint8) for k,v in score.items()},
          units={k:'fund_return' for k in score},fits=int(model is not None)+int(spy is not None),
          model=dict(ridge=model,spy=spy,assets=g.keys,
              terminal_state={s:g.context.get((s,origin)) for s in g.keys} if terminal else {},
              spy_state=g.market.get(origin) if terminal else None),
          stats=dict(peer=dict(rows=n,with_spy=m,last=last)))


def run(layout,b,ek,scope,*,verify=False):
    meter=JobMeter()
    key,spec,roots,meta=design(layout,b,ek,scope)
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Invalid anchor registration')
        d=Windows(meta)
        series,sessions=load_history(layout,b,ek,scope,d)
        g=make_group(scope,d,series,sessions)
        print('benchmark histories',scope,{k:len(v) for k,v in series.items()},flush=True)
        before=deep.sizes(roots)
        records={}
        added=0
        mod=SimpleNamespace(fit=fit,HEAVY=False)
        for j,start in enumerate([d.starts[-1],*d.starts[:-1],len(d.days)]):
            r=runner.checkpoint(d,g,mod,start,key,roots,verify=verify)
            added+=r.pop('created')
            seconds=r.pop('elapsed_s')
            if not j and not verify and not (roots['training']/'probe'/'budget.json').is_file():
                if not r['fits']:
                    raise ValueError('No trained benchmark')
                deep.register_probe(roots,r['tag'],seconds,g.name+'/'+r['tag'],scope,meter,len(d.windows()),len(g.ids))
            records[start]=r
        folds=[records[s] for s in d.windows()]
        value=dict(fit=key,group=scope,target=g.target,folds=folds,assets=g.keys,
            observations={k:len(v) for k,v in series.items()},history_hash=storage.digest(series),
            rows=len(g.ids),eligible=len(g.ids),total_fits=sum(v['fits'] for v in folds),last_support=folds[-1]['fits'])
        f=roots['training']/scope/'summary'
        if not verify:
            storage.publish(f,lambda tmp:storage.write(tmp/'fit.json',value))
        check.checked_group(roots,key,scope,expected=storage.digest(value))
        after=deep.sizes(roots)
        trial.result=dict(fit=key,summary=storage.digest(value),scope=scope,new_fits=added,
            total_fits=value['total_fits'],terminal=value['last_support'],new_bytes=sum(after.values())-sum(before.values()),
            resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


def predictions(layout,b,ek,scope):
    key,_,roots,meta=design(layout,b,ek,scope)
    receipt=check.checked_group(roots,key,scope)
    out={}
    d=Windows(meta)
    names=receipt['assets']
    for start,rec in zip(d.windows(),receipt['folds'],strict=True):
        tag=rec['tag']
        dest=roots['training']/scope/tag
        folder=roots['results']/scope/tag
        r=runner.read_checkpoint(dest,folder,key,d.origin(start),tag,scope)
        if (rec['receipt']!=storage.file_hash(dest/'receipt.json') or rec['oof']!=r['oof']
            or r['stats']['peer']['last']>=d.origin(start)):
            raise ValueError('Changed benchmark link')
        if not rec['oof']:
            continue
        t=pq.read_table(folder/'oof.parquet',columns=['asset','decision_at','available_at','end_at',*own.ROUNDS],
                                  use_threads=False)
        if t.schema.metadata[b'fit']!=key.encode():
            raise ValueError('Inconsistent benchmark')
        wanted={(a,v) for a in names for v in d.clocks[start:start+plan.BLOCK]}
        for row in t.to_pylist():
            k=row['asset'],row['decision_at']
            if k not in wanted or not k[1]<row['available_at']<row['end_at']<li.END:
                raise ValueError('Unaligned benchmark stock dates')
            wanted.remove(k)
            out[k]=(row['available_at'],row['end_at'],tuple(row[k] for k in own.ROUNDS))
        if wanted:
            raise ValueError('Missing anchor decisions')
    return key,storage.digest(receipt),out
