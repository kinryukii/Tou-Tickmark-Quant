"""Previous-close ETF features, paired development labels and group-conditioned projections."""
from collections import Counter
import numpy as np

from . import (data, storage, t2_etf_models as model, t3_direction_features as paths,
               t3_sector_inputs as indicators, t3_sector_plan as plan, t3_peer_groups as groups,
               t2_tech_inputs as inputs)
from .layout import safe_child

LAGS = tuple(name+'_'+k for name in ('self','xlk') for k in model.DESIGN['features'])
BASE, PLUS, LONG = plan.BASE, plan.ENHANCED, plan.ADAPTED
MEMBER = tuple('mean_'+k for k in inputs.PEER)
VIEWS = dict(lag8=LAGS, lag8_matched=LAGS, base8=BASE, enhanced34=PLUS,
             adapted32=LONG, enhanced34_long=PLUS)
CONTEXT = dict(members14=MEMBER, anchor34=PLUS, combined48=PLUS+MEMBER)
H = model.HORIZON
MATURITY = H+1
MISSING = 'missing_or_discontinuous_input'


def _prices(panel):
    days = panel['sessions']
    symbols = panel['symbols']
    prices = {}
    for j,s in enumerate(symbols):
        first = None
        for i,d in enumerate(days):
            op,cl = float(panel['adjusted_open'][i,j]),float(panel['adjusted_close'][i,j])
            if not (op>0 and cl>0):
                first=None
                continue
            if first is None or not np.isfinite(panel['returns'][i,j]):
                first=d
            prices[s,d]=({'tri_open':op,'tri_close':cl,'tri_segment':first,'tri_segment_start':first,
                          'close':float(panel['raw_close'][i,j]),'volume':float(panel['volume'][i,j]),
                          'published_at':panel['decision_at'][i]},)
    return prices


def extract(panel):
    """Run T3's original feature producers at close i, then publish at decision i+1."""
    days,symbols=panel['sessions'],panel['symbols']
    model._check(days,symbols,panel['returns'],panel['adjusted_open'],panel['adjusted_close'],
                 inputs.CUT,inputs.PARENT)
    if symbols[0]!=inputs.PARENT or any(t[:10]!=d or t>=inputs.CUT
        for d,t in zip(days,panel['decision_at'],strict=True)):
        raise ValueError('Bad parent or ETF clock')
    if len(PLUS)!=34 or len(LONG)!=32 or len(MEMBER)!=14 or len(BASE)!=8:
        raise ValueError('Feature contract changed')
    grid={d:(None,None,t) for d,t in zip(days,panel['decision_at'],strict=True)}
    prices=_prices(panel)
    shape=(len(days),len(symbols))
    enhanced=np.full((*shape,len(PLUS)),np.nan)
    adapted=np.full((*shape,len(LONG)),np.nan)
    reason=Counter()
    def candidates():
        for i,d in enumerate(days[:-1]):
            clock=panel['decision_at'][i]
            for j,s in enumerate(symbols[1:],1):
                if (s,d) not in prices:
                    continue
                row=prices[s,d][0]
                feat=None
                try:
                    values,_,_=data._features(prices,s,inputs.PARENT,days,i,clock)
                    if np.isfinite(values).all():
                        feat=values
                except LookupError as exc:
                    reason[str(exc).split(':')[0].split('/')[0][:68]]+=1
                if i>=120 and row['tri_segment_start']<=days[i-120]:
                    view=slice(i-120,i+1)
                    v=panel['volume'][view,j]
                    dv=v*panel['raw_close'][view,j]
                    src=panel['volume_source'][view,j]
                    if src[0] and (src==src[0]).all() and np.isfinite(dv).all():
                        z=indicators.indicators(panel['adjusted_close'][view,j],v,dv)
                        if all(k in z for k in LONG):
                            adapted[i+1,j]=[z[k] for k in LONG]
                # The 60-session base window excludes signal and slope history before a break.
                yield dict(asset=s, benchmark=inputs.PARENT, decision_at=clock,
                           features_available_at=clock if feat else None,features=feat,
                           missing_reason='' if feat else MISSING, output_i=i+1, output_j=j)
    for z in paths._context_rows(candidates(),prices,grid,inputs.CUT):
        if z['enhanced_features'] is not None:
            i,j=z['output_i'],z['output_j']
            if z['enhanced_features_available_at']>=panel['decision_at'][i]:
                raise ValueError('ETF contemporaneous input')
            enhanced[i,j]=z['enhanced_features']
    return dict(enhanced=enhanced,adapted=adapted,lag=model._lag_features(panel['returns'],2),
                missing=dict(reason))


def _masked(x,ok):
    output=x.copy()
    output[~ok]=np.nan
    return output


def etf_views(bank,j):
    lag=np.column_stack((bank['lag'][:,j],bank['lag'][:,0]))
    x=bank['enhanced'][:,j]
    a=bank['adapted'][:,j]
    complete=np.isfinite(x).all(axis=1)
    both=complete & np.isfinite(a).all(axis=1)
    if not np.isfinite(lag[complete]).all():
        raise ValueError('ETF lag control missing on matched support')
    return dict(lag8=lag,lag8_matched=_masked(lag,complete),base8=x[:,:len(BASE)],enhanced34=x,
                adapted32=_masked(a,both),enhanced34_long=_masked(x,both))


def group_views(bank,j,member):
    x=bank['enhanced'][:,j]
    ok=np.isfinite(x).all(axis=1) & np.isfinite(member).all(axis=1)
    return dict(members14=_masked(member,ok),anchor34=_masked(x,ok),
                combined48=_masked(np.column_stack((x,member)),ok))


def outcomes(panel):
    """All tradable opens and closes in one segment. No forecasts selected using labels."""
    days=panel['sessions']
    op,close=panel['adjusted_open'],panel['adjusted_close']
    raw=panel['returns']
    y=model._target(raw,op,close)
    y[-MATURITY:]=np.nan
    # A segment break at the entry is allowed by the T3 endpoint definition. Score it separately
    # for anchor parity, never train across an ETF mandate change or a missing transition.
    for i in range(len(days)-MATURITY):
        if not panel['decision_at'][i]<panel['opened'][i+1]<=panel['closed'][i+H]<panel['decision_at'][i+MATURITY]<inputs.CUT:
            raise ValueError('Out-of-bounds market label')
    y[~np.isfinite(raw)]=np.nan
    return y


def check_t3(panel,folder,manifest,y):
    f=safe_child(folder,'funds.json')
    if storage.file_hash(f)!=manifest['hashes'][f.name]:
        raise ValueError('Unverified T3 anchor labels')
    actual=storage.read(f)
    if set(actual)!=set(groups.ANCHORS):
        raise ValueError('Unknown T3 theme')
    summary={}
    for group,s in groups.ANCHORS.items():
        counts=Counter()
        j=panel['symbols'].index(s)
        for d,z in actual[group].items():
            i=panel['positions'][d]
            if z['fund_return'] is None:
                counts['t3_unavailable']+=1
                continue
            if (i+MATURITY>=len(y) or z['published_at']!=panel['decision_at'][i+MATURITY]
                    or not z['published_at']<inputs.CUT):
                raise ValueError('Anchor maturity differs from T3')
            value=panel['adjusted_close'][i+H,j]/panel['adjusted_open'][i+1,j]-1
            if not np.isclose(value,z['fund_return'],rtol=0,atol=1e-11):
                raise ValueError('T3 label arithmetic changed')
            if np.isfinite(y[i,j]):
                if abs(y[i,j]-value)>1e-11:
                    raise ValueError('Different T2 target')
                counts['matched']+=1
            else:
                counts['transition_excluded']+=1
        if not counts['matched']:
            raise ValueError('No shared targets for '+s)
        summary[s]=dict(counts)
    return summary
