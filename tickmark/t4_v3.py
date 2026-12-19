"""T4 V3 development-only registry and immutable inputs. No account or test runner."""
from pathlib import Path
from importlib.metadata import version
from contextlib import contextmanager
import os
import shutil
from . import storage, study, t4_wide as w, t4_tech_clock as clock
from .layout import safe_child, market_data_directory
from .resources import JobMeter

NAME = 'execution-open30-v3'
RELEASE = 'a725cc93e54890d937ef6b703649e6e75b20ef06e7937c78e469f5e149c53e18'
MANIFEST = '5bdd5dce2d00bf6689a98dfae3dccc0921c2391cbdfd33b4ac55fedbf3f284a7'
ROOT = safe_child(w.LAYOUT.data, 'T4')
MARKET = safe_child(ROOT, 'market-features-open30-v1', RELEASE)
SHARES = (1, 3, 5, 10, 20, 30, 100, 1000)
SUPPLEMENT = (2, 4, 6, 9, 15)
STUDY = dict(target='T4', design=NAME, cutoff_exclusive=w.END, opening=clock.POLICY,
    scope='revised and exposed development only; no account, trading or independent evidence',
    exposure='2013-08-16 through last admitted 2025 session. Retain stricter segment and availability restrictions.',
    purpose='T4.2 stop now vs wait; T4.1 pre-approval cost forecasts for all shadow candidates',
    calendar='exchange sessions; no same-day history in pre-fit. Observations known by decision, end price for labels only',
    stock='published 13F 1..200 as of open+29; 1..150 evaluation. XLK intersection for themes only. Unknown stays unclassified.',
    instruments='27 ETF histories with segment resets. Supplement chosen for PSI, SMH, SOXX, XSD by registered source at first decision. Original kept separate.',
    individual='separate buy and sell per permanent identifier. At least 10 dates and 20 plans, else capacity fallback',
    approval='Each released child starts at most once. T7 controls parent and new release. No overlapping working shares or T6 interference.',
    evidence='bar proxy. Never interpret missing proof as a zero fill. Unfilled shares marked at common close. No forward fill.',
    sizes=SHARES, child_extra=SUPPLEMENT, primary=10, sides=w.SIDES,
    scenarios=[dict(w.EXECUTION,delay_minutes=1), w.STRESS,dict(w.STRESS, fee_bps=2., slippage_bps=20.)],
    baselines=['immediate','wait10','deadline','capacity','legacy','adaptive34','equal split','fixed interval'],
    batches=['single','near halves','near thirds','50/30/20','20/30/50','conditional released after settlement or expiry'],
    principal='directional advantage, positive means start now. Entire parent weighted fills, fees, slippage and residual opportunity counted once',
    feature_sets=['F0 minute','F1 base8','F2 peer16','F3 path26','F4 enhanced34','F5 close32 and adapted32',
                  'F6 enhanced34 + 27','F7 local12','F8 local16','F9 local24','F10 local32',
                  'F11 availability','F12 extended minute','F13 confirmed order state'],
    daily_extra='returns 3/10/40/120, price MA 10/20/50/120 and three crosses, rv 5/10/60, upside/downside 20, highs lows MDD 20/60, volume 20/60 and two ratios, turnover20',
    minute_extra='lagged VWAP proxy and range position, open move, returns 1/3/10, acceleration, volatility and volume, relative to sector, SPY, QQQ and theme',
    state='original, released, filled, working, remaining, remaining fraction, confirmed VWAP, elapsed since fill, deadline, wait cost',
    selection='inner forward only: standardized ridge, elastic net, tree importance, blocked permutation, omission and stability. Fit masks with owner.',
    sizing='shared size conditional models. Actual predictions for each size. No proxying 10 shares to other sizes.',
    extensions=dict(ridge=[1.,10.],elastic_net=dict(alpha=.01,l1_ratio=.5),trees=dict(n_estimators=32,max_depth=5),
         hist=dict(max_iter=40,max_leaf_nodes=15,learning_rate=.08,early_stopping=False),
         seed=1741,decay_half_life=252,windows=['expanding',252,504,756,'exponential'],
         cost='fixed then prior T4.2 OOF. full/partial/zero, fill, net bps, adverse q95, wait, fees/slippage, opportunity; calibration Brier and MAE',
         stopping='prior-only forward cross-fit. first nonnegative or common deadline. Missing scores counted explicitly'),
    weights='equal .5 pairwise mixtures, otherwise only previous matured inner OOF evidence. Report common and full denominators.',
    assessment=dict(min_plans=200,min_dates=60,paired='date equal vs immediate / wait10 under both scenarios',
         bps=1.,max_fill_loss=.005,tail=.05,blocks=[5,10,20],primary_block=10,resamples=2000,
         simultaneous='centered synchronized date-block maximum statistic over competitors, 95%, seed 1741',
         grades='S adjusted+stable; A point; B positive misses; C conditional; D no improvement; N insufficient'),
    optimizations=['shared input projection','reuse across sizes','incremental child windows','shared matrices and fits','RAM-bounded parallelism'],
    comparison='before and after isolated timed workers, >=2 repetitions each; verify same rows, labels, costs, predictions and actions before promotion',
    limits=dict(physical_reserve=w.MIN_FREE,disk_reserve=w.RESERVE,default_commit=3*2**30),
    independent_test=False,account_backtest=False)

def path(domain,*names):
    return w.LAYOUT.path(domain,'development','t4',NAME,*names)

def checked(root,part,sha):
    file=safe_child(root,*Path(part).parts)
    if storage.file_hash(file)!=sha:
        raise ValueError('Wrong V3 input '+str(part))
    return file

def release():
    m=storage.read(checked(MARKET,'manifest.json',MANIFEST))
    if (m['id']!=RELEASE or m['scope']!='development' or m['cutoff']!=w.END or m['formal_test']
            or m['execution_labels'] or m['training_results'] or not m['sources_verified']):
        raise ValueError('Invalid market release')
    s=storage.read(checked(MARKET,'schema.json',m['files']['schema.json']))
    if tuple(s['daily_feature_order'])!=w.DAILY or s['calendar_last']>=w.END:
        raise ValueError('Changed features')
    return m,s

def inputs():
    m,s=release()
    p=safe_child(ROOT,'stock-minute-index-v1','index.json')
    index=storage.read(p)
    if index['cutoff']!=w.END:
        raise ValueError('Changed minute cutoff')
    daily=safe_child(market_data_directory(w.LAYOUT.data,'tech_etf_daily'),'source.json')
    d=storage.read(daily)
    if d['development_end_exclusive']!=w.END or d['scope']!='development_source_archive':
        raise ValueError('Wrong ETF cutoff')
    spans={x['symbol']:[(a['start'],a['end']) for a in x['segments']] for x in d['files']}
    if any(not a<=b<w.END for source in spans.values() for a,b in source) or sorted(spans)!=s['stock_fund_bits']:
        raise ValueError('Wrong ETF strategy periods')
    return dict(market=RELEASE,manifest=MANIFEST,index=index,stock_daily=[w.EARLY,w.RECENT],
                etf_daily=storage.file_hash(daily),spans=spans,etf_archives=sorted(
                p.name for p in safe_child(ROOT,'etf-ohlcv-open30-v1').glob('?'*64)),
                themes=s['stock_theme_bits'],funds=s['stock_fund_bits'],sectors=w.SECTORS)

def freeze():
    from . import (t4_tech_time_rules as rules,t4_wide_run as run,t4_tech_universe as group,
                   t4_tech_stock as stock,t4_wide_final as final)
    from tools.t4_wide_batch import TABLE
    with rules.activate():
        families={f:run.family_module(TABLE[f][0]).protocol(f) for f in group.FAMILIES}
        if len(families)!=15 or sum(len(f['arms']) for f in families.values())!=116:
            raise ValueError('Changed compatibility matrix')
        spec=dict(protocol=dict(STUDY,stage='preregister V3 before access',families=families,
             stock_model=stock.protocol(stock.GROUP),terminal=final.RULE),input=inputs(),
             environment={k:version(k) for k in ('numpy','scikit-learn','pyarrow','joblib','torch')},
             code=w.pipeline._implementation('t4_v3','t4_tech_clock','t4_tech_time_rules','t4_wide_run','t4_wide_bank'))
    with study.track(w.scope(),'fit',spec) as t:
        dst=path('training','plan.json')
        if dst.exists() and storage.digest(storage.read(dst))!=storage.digest(spec):
            raise ValueError('Different plan already frozen')
        if not dst.exists():
            storage.atomic_write(dst,spec)
        t.result=dict(id=t.key,new_fits=0,plan=str(dst),attempt=t.attempt,groups=74,families=15,arms=116)
        w.emit('v3_preregistered',**t.result)

def plan():
    spec=storage.read(path('training','plan.json'))
    if (storage.digest(spec['input'])!=storage.digest(inputs()) or
        any(storage.digest(spec['protocol'][k])!=storage.digest(v) for k,v in STUDY.items())):
        raise ValueError('Changed V3 identity')
    return spec

def register(stage,modules=(),**kwargs):
    spec=plan()
    return dict(protocol=dict(target='T4',design=NAME,stage=stage,cutoff_exclusive=w.END,**kwargs),
                plan=storage.digest(spec),environment=spec['environment'],code=w.pipeline._implementation('t4_v3',*modules))

if __name__=='__main__':
    freeze()
