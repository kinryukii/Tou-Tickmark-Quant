"""Immutable bindings and point-in-time inputs for T2 V2, retaining the V1 support and calendar."""
from contextlib import closing
import gzip
import json
import re
import sqlite3
import numpy as np
from . import (storage,t1_market,t1_market_data,t2_tech_aligned as v1,t2_tech_shared as shared)
from .layout import safe_child
from .t2_tech_aligned import f,fit,src

MARKET=('trend_20','downside_rms_20')
MKT=tuple(s+'_'+k for s in t1_market.SYMBOLS for k in MARKET)
CORE=(*f.BASE,'relative_20','parent_5','parent_20','vs_sibling_5','vs_sibling_20',
      'sibling_available','same_theme_positive_20','theme_vs_xlk_20','turnover_vs_theme',
      *MKT,'state_available','relative20_times_spy_trend','relative20_times_qqq_downside')
COLUMNS=dict(base=f.BASE,lag=f.LAGS,path=f.PLUS[:26],peer=f.BASE+f.PLUS[26:],all34=f.PLUS,
             core=CORE,sector=CORE[:17],rank=CORE,rank9=CORE)
T1_RULE='SPY, QQQ prior daily trends and downside RMS, latest published at decision, at most one session older'
RULES=dict(columns=COLUMNS,market=T1_RULE,theme='point-in-time finite siblings only; zero plus availability if alone',
           turnover='own change in traded dollar volume vs theme; not an ETF creations or flows series',
           support='V1 complete 60-session input, same eligibility at each twenty-session origin, prior 252 mature dates',
           outcome='next open to session five close, mature at sixth decision strictly before origin',
           ranks='midrank of future excess over eligible funds per day; omit training dates with any missing label',
           anchor='distinct direct rank on nine T3 benchmark ETFs, each theme counts once')


def binding(project,config,run):
    if not re.fullmatch('[0-9a-f]{64}',run):
        raise ValueError('A complete V1 technology fit identity is required')
    db=project.path('training','development','research_trials.sqlite3')
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as con:
        row=con.execute("""SELECT d.spec,a.result FROM designs d JOIN attempts a ON a.design_id=d.id
              WHERE d.id=? AND d.stage='fit' AND a.status='completed'
              AND json_extract(d.spec,'$.protocol.target')='T2'
              AND json_extract(d.spec,'$.protocol.variant')=? ORDER BY a.id DESC LIMIT 1""",
              (run,v1.VARIANT)).fetchone()
        if not row:
            raise ValueError('No completed registered reference fit')
        spec,receipt=map(json.loads,row)
        b=spec['binding']
        args=(config,b['snapshot'],b['t3']['members']['id'],b['t3']['historical-input']['id'])
        current,_,_=v1.identity(project,args)
        t=safe_child(v1.scope(project,'training',run),'index')
        seen=storage.read(safe_child(t,'manifest.json'))
        if (storage.digest(dict(stage='fit',spec=current))!=run or storage.digest(spec)!=storage.digest(current)
             or receipt['index_sha256']!=storage.digest(seen) or not receipt['reload_verified']
             or b['cutoff']!=src.CUT or len(b['routing'])!=36):
            raise ValueError('Diverged V1 data, implementation or index')
        state=t1_market_data.preflight(project,config,b['snapshot'])
        if not state['ready'] or state['cutoff']!=src.CUT:
            raise ValueError('No matched T1 market input')
        market=storage.digest(dict(protocol=t1_market.DESIGN,delivery_id=state['delivery_id'],
                             cutoff=state['cutoff'],implementation=t1_market._implementation(),numpy=np.__version__))
        row=con.execute("""SELECT d.spec FROM attempts a JOIN designs d ON a.design_id=d.id
                WHERE a.status='completed' AND d.stage='fit' AND json_extract(d.spec,'$.protocol.target')='T1'
                AND json_extract(CASE WHEN json_valid(a.result) THEN a.result ELSE '{}' END,'$.run')=?
                ORDER BY a.id DESC LIMIT 1""",(market,)).fetchone()
        if not row or storage.digest(json.loads(row[0]))!=market:
            raise ValueError('No matching T1 receipt')
    meta=storage.read(project.path('analysis','development','t1',t1_market.VARIANT,market,'manifest.json'))
    if meta['run']!=market:
        raise ValueError('Wrong T1 release')
    return dict(reference=run,reference_manifest=receipt['index_sha256'],snapshot=b['snapshot'],
                t3=b['t3'],routes=b['routing'],market=market,states=meta['states_sha256']),spec,args


def market_input(project,b,panel):
    path=project.path('results','development','t1',t1_market.VARIANT,b['market'],'markets.jsonl.gz')
    if storage.file_hash(path)!=b['states']:
        raise ValueError('Changed T1 states')
    series={s:{} for s in t1_market.SYMBOLS}
    with gzip.open(path,'rb') as stream:
        for line in stream:
            z=json.loads(line)
            d,clock=z['session'],z['decision_at']
            buf=series[z['asset']]
            if d in buf or d!=clock[:10] or clock>=src.CUT:
                raise ValueError('Unregistered market date')
            buf[d]=(clock,tuple(z['market'][k] for k in MARKET))
    return align_markets(series,panel['sessions'],panel['decision_at'])


def align_markets(series,days,clocks):
    out=np.full((len(days),len(MKT)),np.nan)
    used=np.full(len(days),-1,dtype=int)
    for i,clock in enumerate(clocks):
        for j in range(i,max(-1,i-2),-1):
            points=[series[s].get(days[j]) for s in t1_market.SYMBOLS]
            if all(p and p[0]<=clock and all(x is not None and np.isfinite(x) for x in p[1]) for p in points):
                out[i]=[q for p in points for q in p[1]]
                used[i]=i-j
                break
    return out,used


def contextual(base,lag,rel20,ok,theme,mkt):
    """Compute theme-relative inputs using the observable cross-section, before reading outcomes."""
    n,k=ok.shape
    others=np.zeros((n,k,5))
    for g in np.unique(theme):
        ids=np.flatnonzero(theme==g)
        valid=ok[:,ids]
        count=valid.sum(1,keepdims=True)
        rest=count-valid
        def peer(values):
            z=np.where(valid,values[:,ids],0.)
            mean=(z.sum(1,keepdims=True)-z)/np.maximum(rest,1)
            return np.where(rest>0,z-mean,0.)
        others[:,ids,0]=peer(base[:,:,1])
        others[:,ids,1]=peer(rel20)
        others[:,ids,2]=rest>0
        others[:,ids,3]=((rel20[:,ids]>0)&valid).sum(1,keepdims=True)/np.maximum(count,1)
        others[:,ids,4]=np.where(valid,rel20[:,ids],0.).sum(1,keepdims=True)/np.maximum(count,1)
    turnover=np.zeros((n,k))
    for g in np.unique(theme):
        ids=np.flatnonzero(theme==g)
        vals=np.where(ok[:,ids],base[:,ids,6],0.)
        turnover[:,ids]=vals-vals.sum(1,keepdims=True)/np.maximum(ok[:,ids].sum(1,keepdims=True),1)
    m=np.broadcast_to(mkt[:,None,:],(n,k,mkt.shape[1]))
    visible=np.isfinite(m).all(2)
    m=np.where(visible[:,:,None],m,0.)
    x=np.dstack([base,rel20,lag[:,:,6:8],others,turnover,m,visible,rel20*m[:,:,0],rel20*m[:,:,3]])
    x[~ok]=np.nan
    return x


def ranks(values,universe):
    """Only train on entire, observable-at-origin universes with all outcomes subsequently mature."""
    support=universe & (universe.sum(axis=1)>=3)[:,None]
    complete=~(universe&~np.isfinite(values)).any(axis=1)
    return shared.percentile(values,support&complete[:,None]),support


def assemble(panel,bank,y,route,mkt,used):
    days=panel['sessions']
    syms=panel['symbols'][1:]
    names=sorted({v['theme'] for v in route.values()})
    theme=np.array([names.index(route['fund_'+s]['theme']) for s in syms])
    anchor=np.array([s==route['fund_'+s]['anchor'] for s in syms])
    if int(anchor.sum())!=len(names) or len(set(theme[anchor]))!=len(names):
        raise ValueError('One anchor required per theme')
    starts=fit.fold_grid(panel)
    A=bank['enhanced'][:,1:]
    B=A[:,:,:len(f.BASE)]
    ok=np.isfinite(A).all(2)
    z=np.concatenate((bank['lag'][:,1:],np.broadcast_to(bank['lag'][:,0:1],bank['lag'][:,1:].shape)),axis=2)
    z[~ok]=np.nan
    core=contextual(B,z,A[:,:,f.PLUS.index('relative_strength_20')],ok,theme,mkt)
    outcomes=np.stack((y[:,1:],y[:,1:]-y[:,:1]),axis=2)
    valid=ok & np.isfinite(outcomes).all(2)
    cumulative=np.vstack([np.zeros(len(syms),dtype=int),np.cumsum(valid,axis=0)])
    eligible=np.zeros_like(ok)
    for start in starts:
        view=slice(start,start+f.plan.BLOCK)
        eligible[view]=ok[view] & (cumulative[max(0,start-f.MATURITY)]>=fit.MIN['etf'])
    rank,u=ranks(outcomes[:,:,1],eligible)
    rank9,u9=ranks(outcomes[:,:,1],eligible&anchor)
    xs=dict(base=B,lag=z,path=A[:,:,:26],peer=np.dstack((B,A[:,:,26:])),all34=A,core=core,
            sector=core[:,:,:17],rank=shared.percentile(core,u),rank9=shared.percentile(core,u9))
    for k,v in xs.items():
        wanted=dict(rank=u,rank9=u9).get(k,ok)
        if v.shape[-1]!=len(COLUMNS[k]) or not np.array_equal(np.isfinite(v).all(2),wanted):
            raise ValueError('View layout or support differs: '+k)
    return dict(days=days,symbols=syms,theme=theme,anchor=anchor,theme_names=names,
                starts=starts,ok=ok,eligible=eligible,rank_ok=u,rank9_ok=u9,valid=valid,
                x=xs,y=outcomes,rank=rank,rank9=rank9,used=used,
                panel={k:panel[k] for k in ('sessions','decision_at','opened','closed')})


def load(project,b,spec,args):
    index,checksum=v1.check(project,spec,b['reference'])
    if checksum!=b['reference_manifest']:
        raise ValueError('V1 reference changed')
    binding,(primary,_,meta)=src.preflight(project,*args)
    if storage.digest(binding)!=storage.digest(spec['binding']):
        raise ValueError('Preflight changed during registration')
    panel=src._panel(project,primary,binding)
    src._clocks(project,primary,panel,meta)
    if (fit.fold_grid(panel)!=index['folds'] or panel['audit']['input_sha256']!=index['data_hashes']):
        raise ValueError('Different input hashes or time folds')
    bank=f.extract(panel)
    y=f.outcomes(panel)
    for j,s in enumerate(panel['symbols'][1:],1):
        views=f.etf_views(bank,j)
        key='etf_'+s
        artifact=v1.scope(project,'training',b['reference'])
        expected=storage.read(safe_child(artifact,key,'manifest.json'))['identity']['training_inputs']
        if fit.checksum(fit.targets(panel,y,j),*[views[k] for k in sorted(views)])!=expected:
            raise ValueError('Changed V1 labels or features: '+s)
    out=assemble(panel,bank,y,b['routes'],*market_input(project,b,panel))
    for j,s in enumerate(out['symbols']):
        if int(out['eligible'][:,j].sum())!=index['units']['etf_'+s]['views']['enhanced34']['predictions']['n']:
            raise ValueError('Prediction availability differs: '+s)
    return out
