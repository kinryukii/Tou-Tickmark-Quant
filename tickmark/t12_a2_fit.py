"""Development-only A2 fits for the market, US sectors and technology ETFs."""
from collections import Counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view
from . import storage, t2_tech_fit as fit, t2_tech_shared as shared, t6_a2_data as a2
from .layout import safe_child

BLOCK, GAP, MIN = fit.f.plan.BLOCK, fit.f.MATURITY, fit.MIN['etf']
REG = shared.GRID[1]
MODES = dict(market='individual', sector='pool', tech='hier')
DESIGN = dict(variant='t12_a2_32_v1', columns=a2.A2, scale_120=True,
              information='121 same-source adjusted closes and volumes through i-1; no fills',
              targets=dict(market='own 5d = excess over zero USD cash', sector='5d minus SPY',
                           tech='5d minus XLK'), unit='USD simple total returns before costs',
              entry='open i+1', exit='close i+5', maturity_offset=GAP, strict_before_fold=True,
              methods=MODES, market_alpha=fit.model.ALPHA, market_preprocessing='StandardScaler',
              shared_lambda=REG, shared_clip=shared.CLIP, shrink=shared.SHRINK,
              weighting=shared.WEIGHT_POLICY, minimum=MIN, block=BLOCK,
              origin=fit.f.plan.OUTER, cutoff_exclusive=fit.f.inputs.CUT,
              primary='paired market MAE vs published mean; daily sector IC vs RS20 and tech IC vs hier',
              secondary='sector MAE vs zero, tech MAE vs hier, 9 anchors separately; equal dates',
              inference='20-session paired blocks, exploratory only, no promotion or selection',
              evidence='exposed development, historical bar proxy', execution=False, formal=False)


def features(panel, columns):
    """Require an intact ETF mandate and volume source through the previous session."""
    if (len(a2.A2),BLOCK,GAP,MIN) != (32,20,6,252):
        raise ValueError('Changed A2 or forward fold contract')
    n = len(panel['sessions'])
    x = np.full((n,len(columns),32),np.nan)
    reasons = np.full(x.shape[:2], 'history_short', dtype='U32')
    if n <= 121:
        return x,reasons
    for j,k in enumerate(columns):
        c,v,src = [sliding_window_view(panel[key][:-1,k],121)
                   for key in ('adjusted_close','volume','volume_source')]
        complete = np.isfinite(c).all(1) & (c > 0).all(1)
        same = (src[:,0] > 0) & (src == src[:,:1]).all(1)
        liquid = np.isfinite(v).all(1) & (v >= 0).all(1) & (v[:,-20:].sum(1) > 0)
        why = reasons[121:,j]
        why[:] = np.select([~complete,~same,~liquid],
                           ['missing_price','volume_source_or_segment_break','invalid_volume'],default='')
        ids = np.flatnonzero(why == '')
        for start in range(0,len(ids),1500):
            use = ids[start:start+1500]
            x[use+121,j] = a2.legacy(c[use],v[use],scale=True)
    if not np.array_equal(reasons == '',np.isfinite(x).all(2)):
        raise ValueError('Invalid A2 features')
    return x,reasons


def build(panel,kind,routes=None):
    days,syms = panel['sessions'],panel['symbols']
    parent = 'XLK' if kind == 'tech' else 'SPY'
    fit.model._check(days,syms,panel['returns'],panel['adjusted_open'],panel['adjusted_close'],
                     DESIGN['cutoff_exclusive'],parent)
    if syms[0] != parent or any(t[:10] != d or t >= DESIGN['cutoff_exclusive']
                                for d,t in zip(days,panel['decision_at'],strict=True)):
        raise ValueError('Wrong parent or decision clock')
    own = fit.f.outcomes(panel)
    if kind == 'market':
        cols = [syms.index(s) for s in ('SPY','QQQ')]
        y = own[:,cols]
    else:
        cols = [j for j,s in enumerate(syms) if s not in (parent,'QQQ')]
        y = own[:,cols] - own[:,:1]
    symbols = [syms[i] for i in cols]
    theme = np.zeros(len(cols),dtype=int)
    anchor = np.zeros(len(cols),dtype=bool)
    if kind == 'tech':
        names = sorted(set(routes['fund_'+s]['theme'] for s in symbols))
        theme = np.array([names.index(routes['fund_'+s]['theme']) for s in symbols])
        anchor = np.array([routes['fund_'+s]['anchor'] == s for s in symbols])
        if sorted(theme[anchor]) != list(range(len(names))):
            raise ValueError('Expected a distinct ETF anchor per theme')
    x,reasons = features(panel,cols)
    return dict(kind=kind,days=list(days),symbols=symbols,theme=theme,anchor=anchor,
                x=x,y=y,reasons=reasons,starts=fit.fold_grid(panel),
                clocks={k:panel[k] for k in ('sessions','decision_at','opened','closed')})


def forward(p,saved=None,monitor=None):
    """Build or replay without refitting. All cuts use the strict prior maturity rule."""
    x,y,starts = p['x'],p['y'],p['starts']
    n,k = y.shape
    good = np.isfinite(x).all(2)
    valid = good & np.isfinite(y)
    out = np.full_like(y,np.nan)
    weights = {}
    counts = valid.sum(0)
    if p['kind'] == 'market':
        for j,symbol in enumerate(p['symbols']):
            # Both registered T1 outputs have identical targets under zero-interest USD cash.
            pair = np.column_stack((y[:,j],y[:,j]))
            if saved is None:
                rec,pred = fit.fit_view(x[:,j],pair,starts,MIN)
            else:
                rec = saved[symbol]
                pred,_ = fit.replay(x[:,j],pair,starts,MIN,rec)
            np.testing.assert_allclose(pred[:,0],pred[:,1],atol=2e-12,rtol=2e-12)
            weights[symbol],out[:,j] = rec,pred[:,0]
        return weights,out,sum(map(len,weights.values())),counts
    history = np.vstack([np.zeros(k,dtype=int),np.cumsum(valid,axis=0)])
    records,means,scales,coefs = [],[],[],[]
    mode = MODES[p['kind']]
    for s in [*starts,n]:
        stop = max(0,s-GAP)
        rows,ids = np.nonzero(good[s:s+BLOCK] & (history[stop] >= MIN))
        if s < n and not len(rows):
            continue
        day,funds = np.nonzero(valid[:stop])
        if len(np.unique(day)) < MIN:
            continue
        if int(day[-1])+GAP >= s:
            raise ValueError('Immature training label')
        rec = [s,len(day),int(day[-1])+GAP,*history[stop].tolist()]
        if saved is None:
            model = shared.ridge_models(x[day,funds],y[day,funds,None],day,funds,p['theme'],
                                        [('a2',mode,REG)])['a2']
        else:
            i = len(records)
            if not np.array_equal(saved['records'][i],rec):
                raise ValueError('Changed training fold')
            model = {name:saved[name][i] for name in ('mean','scale','coef')}
        if not all(np.isfinite(a).all() for a in model.values()) or min(model['scale']) <= 0:
            raise ValueError('Invalid fitted coefficients')
        records.append(rec)
        means.append(model['mean'])
        scales.append(model['scale'])
        coefs.append(model['coef'])
        if s < n:
            out[s+rows,ids] = shared.predict(model,x[s+rows,ids],ids)[:,0]
        else:
            probe = shared.predict(model,x[day[-1:],funds[-1:]],funds[-1:])
            if not np.isfinite(probe).all():
                raise ValueError('Invalid terminal model')
        if monitor and len(records)%50 == 0:
            monitor()
    weights = dict(records=np.asarray(records),mean=np.asarray(means),scale=np.asarray(scales),
                   coef=np.asarray(coefs))
    if saved is not None and any(saved[key].shape != a.shape for key,a in weights.items()):
        raise ValueError('Saved model shape mismatch')
    return weights,out,len(records),counts


def coverage(p,pred,counts):
    info = {}
    for j,sym in enumerate(p['symbols']):
        avail = np.isfinite(pred[:,j])
        y = np.isfinite(p['y'][:,j])
        valid = p['reasons'][:,j] == ''
        info[sym] = dict(calendar=len(y),eligible=int(valid.sum()),terminal_train=int(counts[j]),
                         predictions=fit.bounds(p['days'],avail),scored=fit.bounds(p['days'],avail & y),
                         label_unavailable=int((avail & ~y).sum()),warmup=int((valid & ~avail).sum()),
                         rejected=dict(Counter(p['reasons'][~valid,j].tolist())))
    return info


def publish(p,run,t,r,monitor,verify=False):
    """Publish one recoverable panel. OOF contains no labels or post-event flags."""
    ident = dict(run=run,symbols=p['symbols'],theme=p['theme'].tolist(),starts=p['starts'],
                 panel_hash=fit.checksum(p['x'],p['y']),clock_hash=storage.digest(p['clocks']))
    def train(path):
        w,live,fits,counts = forward(p,monitor=monitor)
        if fits == 0 or min(counts) < MIN:
            raise ValueError('Missing terminal model support')
        if p['kind'] == 'market' and any(int(a[-1,0]) != len(live) for a in w.values()):
            raise ValueError('Missing T1 terminal weights')
        np.savez_compressed(path/fit.WEIGHTS,**w)
        _,pred,_,_ = forward(p,w)
        np.testing.assert_allclose(pred,live,rtol=2e-12,atol=2e-12,equal_nan=True)
        return dict(fits=fits,terminal_train=counts.tolist(),digest=fit.checksum(pred))
    if verify and (not t.is_dir() or not r.is_dir()):
        raise ValueError('No fitted release for this run')
    info,tb = fit.publish(t,ident,[fit.WEIGHTS],train)
    with np.load(safe_child(t,fit.WEIGHTS),allow_pickle=False) as z:
        _,pred,fits,counts = forward(p,{k:z[k] for k in z.files})
    if info['result'] != dict(fits=fits,terminal_train=counts.tolist(),digest=fit.checksum(pred)):
        raise ValueError('Replayed model predictions changed')
    desc = coverage(p,pred,counts)
    def write(dest):
        cols = fit.stamps(p['clocks'],p['kind'],'',p['starts'])
        i,j = np.indices(pred.shape).reshape(2,-1)
        data = {k:np.asarray(v,dtype=object)[i].tolist() for k,v in cols.items()
                if k not in ('target_etf','sample_id')}
        symbols = np.asarray(p['symbols'])[j]
        data.update(target_etf=symbols.tolist(),sample_id=[s+'@'+d for s,d in zip(symbols,data['session'])],
                    forecast=pa.array(pred[i,j],from_pandas=True),
                    missing_reason=np.where((p['reasons']=='') & ~np.isfinite(pred),
                                            'insufficient_mature_dates',p['reasons']).ravel().tolist())
        fit.table(dest/fit.OOF,data)
        return desc
    result,rb = fit.publish(r,dict(run=run,weights=storage.digest(info)),[fit.OOF],write)
    if result['result'] != desc:
        raise ValueError('Coverage mismatch')
    table = pq.read_table(safe_child(r,fit.OOF),columns=['forecast','missing_reason','session','target_etf'],
                          use_threads=False)
    a = table['forecast'].to_numpy().reshape(pred.shape)
    if (not np.array_equal(a,pred,equal_nan=True) or
        not np.array_equal(table['session'].to_numpy(),np.repeat(p['days'],len(p['symbols']))) or
        not np.array_equal(table['target_etf'].to_numpy(),np.tile(p['symbols'],len(p['days']))) or
        not np.array_equal(table['missing_reason'].to_numpy()=='',np.isfinite(pred).ravel())):
        raise ValueError('Published OOF does not reproduce')
    p.update(pred=pred,coverage=desc)
    return dict(weights=storage.digest(info),forecasts=storage.digest(result),fits=fits,
                rows=int(np.isfinite(pred).sum()),reload_verified=True),dict(
                fits=fits if tb else 0,training=tb,results=rb)
