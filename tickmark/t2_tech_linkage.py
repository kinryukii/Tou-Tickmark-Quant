"""Apply the frozen T2 dynamic-universe kernel to XLK residuals. Never change T3's frozen code."""
from collections import Counter,defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import t2_dcc as kernel, t2_etf_models as model, t2_tech_inputs as src

LOOKBACK=60
FILES=('correlation.parquet','realized.parquet')
METHODS=('sample',*kernel.METHODS)
DESIGN=dict(kernel.DESIGN,reference=src.PARENT,window=LOOKBACK,variant='technology_variable_universe',
            methods=METHODS,representation='upper triangle incl diagonal, order as in symbols')


def compare(panel,emit,score):
    names=tuple(panel['symbols'])
    days=panel['sessions']
    if (names[0]!=src.PARENT or panel['reference']!=src.PARENT or 'SPY' in names or
        any(t[:10]!=d or t>=src.CUT for t,d in zip(panel['decision_at'],days,strict=True))):
        raise ValueError('Expected XLK first, technology ETFs only')
    raw,_,_=model._check(days,names,panel['returns'],None,None,src.CUT,src.PARENT)
    # The legacy variable-width API reserves the literal "SPY" for column zero. Treat this as
    # an opaque slot identifier, not a tradable symbol. The data matrix is unchanged. Both
    # the rolling fit and the independent future check below explicitly use XLK column zero.
    slots=('SPY',*range(1,len(names)))
    wire=dict(sessions=days,decision_at=panel['decision_at'],symbols=slots,returns=raw)
    complete=model._roll_missing(raw,LOOKBACK)
    state={}
    full=Counter()
    total=Counter()
    years=defaultdict(Counter)
    offsets=defaultdict(Counter)
    stats=Counter()
    covered=set()
    def stream():
        for i,d in enumerate(days):
            rel,errors=model._relationship(raw,i,slots,0,LOOKBACK,kernel.HORIZON,2,complete)
            state.update(i=i,rel=rel,errors=errors)
            yield dict(session=d,decision_at=panel['decision_at'][i],relationship=rel)
    def forecast(row):
        rel=state['rel']
        syms=[names[k] for k in row['symbols']]
        if (src.PARENT in syms or len(syms)!=len(set(syms)) or
                row['symbols']!=rel['symbols'] or row['session']!=days[state['i']]):
            raise ValueError('Residual pair order mismatch')
        covered.update(syms)
        stats['forecasts']+=1
        stats['all_funds']+=int(len(syms)==len(names)-1)
        emit(dict(session=row['session'],decision_at=row['decision_at'],reference=src.PARENT,
                  symbols=syms,market_beta=rel['market_beta'],stable_updates=row['stable_updates'],
                  sample=rel['residual_sample_corr'],**row['packed_correlation']))
    def evaluate(row):
        d=row['session']
        actual=state['errors']
        errors=row['mean_pairwise_corr_mse']
        if (not actual or actual['common_corr_pairs']!=row['pairs'] or
                abs(actual['ledoit_wolf_corr_mse']-errors['ledoit_wolf'])>1e-10 or
                d!=days[state['i']] or row['realized_through']>=src.CUT):
            raise ValueError('Inconsistent XLK residual scores')
        losses=dict(errors,sample=actual['sample_corr_mse'])
        for group in [total,years[d[:4]],offsets[state['i']%kernel.HORIZON]]:
            kernel._track(group,losses,row['pairs'],d)
        if len(state['rel']['symbols'])==len(names)-1:
            kernel._track(full,losses,row['pairs'],d)
        score(dict(session=d,realized_through=row['realized_through'],pairs=row['pairs'],**losses))
    outcome=kernel.evaluate(wire,stream(),cutoff=src.CUT,forecast_sink=forecast,evaluation_sink=evaluate)
    def summarize(c):
        return kernel._summary(c,METHODS,session_range=True)
    if total['dates']!=outcome['common_support']['dates'] or stats['forecasts']!=outcome['coverage'].get(
            'challenger_forecast_dates',0):
        raise ValueError('Correlation coverage mismatch')
    return dict(reference=src.PARENT,coverage=outcome['coverage'],forecast_counts=dict(stats),
                symbols=sorted(covered),common=summarize(total),full=summarize(full),
                years={k:summarize(v) for k,v in years.items()},
                offsets={str(i):summarize(offsets[i]) for i in range(kernel.HORIZON)})


def save(dest,panel):
    """Bound memory even on the longest history. Forecast and future measurements stay separate."""
    forecasts=[]
    realized=[]
    schema=pa.schema([('session',pa.string()),('decision_at',pa.string()),('reference',pa.string()),
                      ('symbols',pa.list_(pa.string())),('market_beta',pa.list_(pa.float64())),
                      ('stable_updates',pa.int32()),*((k,pa.list_(pa.float64())) for k in METHODS)])
    with pq.ParquetWriter(dest/FILES[0],schema,compression='zstd',use_dictionary=False) as sink:
        def flush():
            if forecasts:
                sink.write_table(pa.Table.from_pylist(forecasts,schema=schema))
                forecasts.clear()
        def take(row):
            forecasts.append(row)
            if len(forecasts)>=128:
                flush()
        summary=compare(panel,take,realized.append)
        flush()
    if not realized or set(summary['symbols'])!=set(panel['symbols'][1:]):
        raise ValueError('Incomplete technology correlation universe')
    pq.write_table(pa.Table.from_pylist(realized),dest/FILES[1],compression='zstd')
    return summary
