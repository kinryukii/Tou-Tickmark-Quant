"""Extend the 13F vote, market-residual and ETF context of the earlier T3 mechanism trials."""
from collections import Counter
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (data,storage,study,methods,t3_long_inputs as li,t3_early_market as early,
               t3_deep as deep,t3_next_tech as tech,t3_next_risk_fusion as risk,
               t3_peer_inputs as market,t3_peer_groups as policy,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter

NAME='mechanism-context'
FIELDS=('next_residual20','next_vote_delta','next_exposure','next_peers','next_trend')
RULES=dict(li.PLAN,design=NAME,stage='historical market inputs for the earlier mechanism comparisons, zero fits',
       technology=tech.PARAMS,lag='returns through the completed previous session, never through the decision day',
       sector='original technology, communication and financial histories only',
       votes='same CUSIP, consecutive verified rosters, start only after all corresponding disclosures',
       reference='base eight plus six available path variables paired with known flags; original masked supplements',
       signal='source session reconstructed from known signal age, no future confirmations',
       fields=FIELDS,proxy='use original total-return-adjusted Tiingo ETF quote ratios in exposure and residual inputs only; unchanged stock and ETF action boundaries on targets')
SCHEMA=pa.schema([('sample_id',pa.string()),('benchmark',pa.string()),('clock',pa.string())]+
          [(k,pa.list_(pa.float64()) if k=='next_exposure' else pa.float64()) for k in FIELDS])


def tech_files(layout):
    e=market.etf
    inputs=e._source_plan(layout.data,li.END,('SPY','XLK'),returns_only=True)
    calendar={p.relative_to(layout.data).as_posix():e._stat(p) for p in e.t1_history._cal_files(layout.data,li.END)}
    files=e._tech_plan(layout.data,li.END,inputs,calendar)['files']
    return {name:files[name] for name in tech.technology.ETFS}


def design(layout,b,ek):
    dirs,meta=deep.panels(layout,b,ek)
    spec=dict(protocol=RULES,panels=meta['id'],inputs=storage.digest(b),etfs=tech_files(layout),
            votes=tech.votes.inventory(layout.data,li.END),residual=tech.residual.inventory(layout.data,li.END),
            code=[storage.file_hash(v) for v in (__file__,tech.__file__,tech.votes.__file__,
                      tech.residual.__file__,market.etf.__file__,policy.__file__,early.__file__,risk.__file__)])
    return spec,dirs,meta


def folder(layout,spec):
    return li.path(layout,'training',NAME,storage.digest(spec))


def votes(layout,spec):
    # Earlier quarters are linked by the same full published rank and ballot controls.
    v=tech.votes
    current,receipt=v.load(layout.data,li.END,expected_inventory=spec['votes'])
    base=early.source
    src=safe_child(layout.data,v.INDEX)
    index=dict(base.prefix_rows(src,(*v.INDEX_FIELDS,*v.CHECKPOINTS),end_quarter=v.FIRST_QUARTER))
    parts=[]
    changes=dict(current.changes)
    past={}
    coverage={}
    sources,_=base.load_rosters(layout.data,li.END)
    for q,start,end,published,ranks,sha in sources:
        if q>v.FIRST_QUARTER:
            break
        meta=index[q]
        if (meta['manager_count']!='19' or meta['filing_regime']!='structured_XML' or
            max(end,published)>=li.END or published>start):
            raise ValueError('Incompatible vote regime '+q)
        part=dict(quarter=q,start=meta['first_session'],last=meta['last_session'],public_date=meta['public_date'])
        f=safe_child(layout.data,'13F名单',meta['public_date'][:4],q+'.csv')
        if storage.file_hash(f)!=sha or start[:10]!=part['start']:
            raise ValueError('Missing vote receipt '+q)
        universe,counts=base.roster_votes(v._native_rows(f,part),meta)
        if ranks!=universe:
            raise ValueError('Vote and price roster conflict')
        now={a:counts[n] for a,n in ranks.items()}
        prior=past.get(v._previous(q),{})
        changes[q]={a:now[a]-prior[a] for a in now.keys()&prior.keys()}
        coverage[q]=dict(confirmed=len(now),changes=len(changes[q]),sha=sha)
        past[q]=now
        if q<v.FIRST_QUARTER:
            parts.append(part)
    return v.VoteChanges([*parts,*current.parts],changes),dict(current=receipt['id'],earlier=coverage)


def state(prices,series,day,clock):
    if clock!=prices.sessions[day][2] or not day<=clock<li.END:
        raise ValueError('Wrong historical state date')
    paths=policy.sectors.paths
    i=prices.index[day]
    days=prices.days
    def broad(width):
        if i<=width:
            return None
        x=[paths._maybe_bar(prices,policy.PARENT,d,clock) for d in days[i-width-1:i]]
        if not all(r is not None for r in x) or len({r['tri_segment'] for r in x})!=1:
            return None
        return paths._gain(x[0],x[-1])
    def bars(name,width):
        return policy.fund_gain(series[name],days,i-1-width,i-1)
    ret=tuple([broad(1),*[bars(name,1) for name in tech.technology.ETFS]])
    twenty=broad(20)
    versus=tuple(paths._difference(bars(name,20),twenty) for name in tech.technology.ETFS)
    return ret,versus


class FeaturePrices:
    """The inherited stock label panel may use an as-traded peer. Residuals require raw adjusted ETF quotes."""
    def __init__(self,prices,layout,spec):
        self.stock=prices
        self.sessions=prices.sessions
        self.days=prices.days
        self.index=prices.index
        self.adjusted=early.history.PricePanel(prices.sessions)
        for sector in tech.SECTORS:
            path,expected=spec['residual']['sector_quotes'][sector]
            src=safe_child(layout.data,path)
            h=hashlib.sha256()
            for batch in early.history._parquet(src,'session',['session','adj_open','adj_close'],li.END):
                h.update(batch.serialize())
                for r in batch.to_pylist():
                    day=str(r['session'])[:10]
                    self.adjusted.put(sector,day,r['adj_open'],r['adj_close'],0.,0.,1.,3)
            if h.hexdigest()!=expected:
                raise ValueError('Unexpected adjusted peer source')
        self.adjusted.finish()

    def get(self,key,default=None):
        return (self.adjusted if key[0] in tech.SECTORS else self.stock).get(key,default)


def layer(f,writer,loaded,series,spy,vote,calendar,counter,layout,spec):
    prices=FeaturePrices(loaded[-1],layout,spec)
    states={d:state(prices,series,d,c) for d,c in calendar.items() if d in prices.index and prices.sessions[d][2]==c}
    audit={'feature_rows':Counter(),'residual_missing':Counter()}
    context=tech.Context(prices,tech.t3_challenger._member_items(loaded),spy,vote,states,audit)
    for batch in pq.ParquetFile(f/'panel.parquet').iter_batches(batch_size=4096,columns=[
           'decision_at','benchmark','asset','rank','sample_id','enhanced','feature_at'],use_threads=False):
        rows=[]
        for r in batch.to_pylist():
            if r['benchmark'] not in tech.SECTORS or r['enhanced'] is None:
                continue
            clock=r['decision_at']
            if not (r['feature_at']<=clock<li.END and clock[:10] in states):
                raise ValueError('Late or missing context features')
            r['base_features']=r['enhanced'][:8]
            extra=tech.enrich(r,context)
            rows.append(dict(sample_id=r['sample_id'],benchmark=r['benchmark'],clock=clock,
                                **{k:extra.get(k) for k in FIELDS}))
            counter[r['benchmark']]+=1
        if rows:
            writer.write_table(pa.Table.from_pylist(rows,schema=SCHEMA))
    return audit


def verified(layout,spec):
    f=folder(layout,spec)
    m=storage.read(safe_child(f,'manifest.json'))
    if m['id']!=storage.digest(spec) or m['sha256']!=storage.file_hash(safe_child(f,'features.parquet')):
        raise ValueError('Wrong technology source')
    return f,m


def run(layout,b,ek,verify=False):
    meter=JobMeter()
    spec,dirs,meta=design(layout,b,ek)
    f=folder(layout,spec)
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        def create(tmp):
            spy,receipt=tech.residual.load_market(layout.data,li.END,expected_inventory=spec['residual'])
            vote,observed=votes(layout,spec)
            series={k:dict(market.etf._tech_rows(layout.data,v,{})) for k,v in spec['etfs'].items()}
            counts=Counter()
            audits=[]
            print('historical context',len(spy),{k:(min(v),max(v)) for k,v in series.items()},len(vote.parts),flush=True)
            file=tmp/'features.parquet'
            with pq.ParquetWriter(file,SCHEMA,compression='zstd') as writer:
                for i,src in enumerate(dirs):
                    loaded,_=(early.load(layout,b,early.bind(layout,b,ek)) if not i else li.market(layout,b))
                    audits.append(layer(src,writer,loaded,series,spy,vote,meta['calendar'],counts,layout,spec))
                    print('market layer',i,counts,audits[-1]['feature_rows'],round(meter.snapshot()['elapsed_s']),flush=True)
                    del loaded
            storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),panels=meta['id'],counts=counts,
                          spy=receipt['delivery_id'],votes=observed,audits=audits,sha256=storage.file_hash(file)))
        created=not verify and storage.publish(f,create)
        _,m=verified(layout,spec)
        trial.result=dict(fit=trial.key,input=m['id'],summary=storage.digest(m),rows=m['counts'],
                 new_fits=0,new_bytes=storage.tree_bytes(f) if created else 0,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


def raw(g,d,i):
    if not g.ok['enhanced'][i] or not g.fit[i] or g.shadow[i]:
        raise ValueError('Unqualified historical stock')
    e=dict(zip(plan.ENHANCED,map(float,g.x['enhanced'][i]),strict=True))
    x=[e[k] for k in plan.BASE]
    def optional(k):
        return e[k] if e[k+'_present'] else None
    day=g.day[i]
    age=optional('signal_age_sessions')
    direction=optional('signal_direction')
    event=None
    if age is not None and direction in (-1,1) and float(age).is_integer() and 0<=age<=day:
        event=dict(signal_age_sessions=age,signal_direction=direction,signal_at=d.clocks[day-int(age)])
        for k in ('change','relative_change'):
            v=optional('signal_realized_'+k)
            event['signal_realized_'+k]=v
            event['signal_directional_realized_'+k]=direction*v if v is not None else None
    stamp=g.decision[i]
    ranks={'relative_10':optional('relative_strength_10'),'relative_20':optional('relative_strength_20')}
    def known(v,t):
        if not np.isfinite(v):
            return None,None,None
        if not stamp<g.end[i]<=t<li.END:
            raise ValueError('Wrong five-day maturity')
        return float(v),t,methods._utc(t)
    own,a,am=known(g.own[i],g.own_mature[i])
    y,b,bm=known(g.y[i],g.mature[i])
    return dict(asset=g.asset[i],sample_id=g.ids[i],rank=int(g.rank[i]),benchmark=g.parent,industry=g.parent,
        decision_at=stamp,available_at=g.entry[i],end_at=g.end[i],feature_at=stamp,trade_eligible=bool(g.trade[i]),
        base_features=tuple(x),features_available_at=stamp,enhanced_features=tuple(map(float,g.x['enhanced'][i])),
        enhanced_features_available_at=stamp,signal_event=event,rank_predictions=ranks,own_return=own,
        own_label_available_at=a,_own_maturity=am,y=y,label_available_at=b,_relative_maturity=bm,
        missing_reason='',_index=int(i))


def rows(g,d,folder=None):
    fields={}
    if g.name in tech.SECTORS:
        table=pq.read_table(folder/'features.parquet',filters=[('benchmark','=',g.name)],use_threads=False)
        fields={r['sample_id']:r for r in table.to_pylist()}
        if len(fields)!=len(table):
            raise ValueError('Duplicate historical context')
    out={}
    for i in np.flatnonzero(g.fit & g.ok['enhanced']):
        r=raw(g,d,i)
        if g.name in tech.SECTORS:
            p=fields.pop(g.ids[i])
            if (p['clock'],p['benchmark'])!=(r['decision_at'],g.name):
                raise ValueError('Unaligned mechanism')
            r.update({k:p[k] for k in FIELDS if p[k] is not None})
        if g.name=='XLK':
            r['_tech']=risk._features(r)
        out[int(i)]=r
    if fields:
        raise ValueError('Lost historical contexts')
    return out
