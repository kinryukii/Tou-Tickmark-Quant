"""One registered, historical T4 research scope. No broker, account or formal-test path."""
from collections import Counter
from contextlib import closing
from importlib.metadata import version
import json
import shutil
import sqlite3

from . import data, pipeline, storage, study, t3_direction_features as features, t3_history
from .layout import safe_child

NAME = 'industry-wide-v1'
END = data.HARD_STOP
LAYOUT = pipeline.LAYOUT
SECTORS = tuple(t3_history.ETFS)
DAILY = tuple(features.ENHANCED_FEATURES)
SHARES = (10, 1000)
SIDES = ('buy','sell')
EARLY = '41efbef96c121b18e32b0b13c56d479ee9008473408f8fbe69e08adda94779b7'
RECENT = 'f06faa03495111184d8039e64cb16695375dc25ac4da69ef7d4ea06f25e4c1ff'
PREVIOUS = (15,104,108,114,121,127,132,163)
EXECUTION = dict(quantity=10,window_minutes=5,fee_bps=1.,slippage_bps=5.,participation=.01,fixed_delay_minutes=10)
STRESS = dict(delay_minutes=2,fee_bps=1.,slippage_bps=10.,participation=.005)
MIN_FREE = 512 * 1024**2
RESERVE = 20 * 1024**3
PROTOCOL = dict(target='T4', design=NAME, cutoff_exclusive=END, independent_test=False,
    evidence='exposed development only, historical bar proxy with unverified first-publication vintages',
    purpose='recover disclosed history and refit all T4 families separately by as-of industry and side',
    interval='earliest verified 13F roster through last available December 2025 session only',
    training='rank 1..200; no pooling or unknown-sector substitution in local fits',
    score='rank 1..150; entire plan denominator, paired evidence and missingness',
    membership='conservative PIT roster and published unique ETF sector at first decision',
    columns=DAILY, clock='previous confirmed session close+5, same sector; minute starts +120s',
    missing='never backfill prices from the future; flag missing daily views and use intraday controls',
    time='chronological forward folds; strict maturity before origin; prior only scaling, selection and teachers',
    orders=dict(shares=SHARES,sides=SIDES,first_minute=60,deadline='close minus 7 minutes',
                execution=EXECUTION,normal_delay=1,stress=STRESS,terminal='session close'),
    baseline=['immediate','wait_10m','deadline','capacity','retrained legacy ten-minute','retrained 108'],
    trials=PREVIOUS, families=['legacy shallow GBR 30min grid','historical vs live information R1/R2',
        'ridge','hist_gbdt','equal','gam','str','str_ablation','mixed_ridge','extra_trees',
        'quantile and historical tails','sequence_linear','tcn','paired paths and delta',
        'mars with and without sector deviations','live information backward stopping with price and volume ablations',
        'expanding and rolling, cost and dual gates, capacity counterfactual','local window stopping and 5 rounds',
        '8/34 and local selection on prior folds'],
    selection='predeclared branches; weights fixed 0.5 for equal fusion; no selection using future scores',
    assessment='day equal paired cost savings vs immediate and 10min, joint fill, stress, years, block uncertainty',
    threshold=dict(saving_bps=1.,max_fill_loss=.005), reserve=RESERVE, min_physical=MIN_FREE)
if len(DAILY)!=34 or END!='2026-01-01' or pipeline.CUTOFF!=END:
    raise ValueError('Wrong development scope or daily contract')


def path(domain,*parts,scope='development'):
    return LAYOUT.path(domain,scope,'t4',NAME,*parts)


def scope():
    return LAYOUT.scope('training','development')


def emit(event,**values):
    print(json.dumps(dict(event=event,**values),ensure_ascii=True,allow_nan=False,default=str),flush=True)


def guard(meter, limit=3*1024**3):
    state=meter.snapshot()
    if state.get('job_peak_commit_bytes',limit+1)>limit or state['system_available_physical_bytes']<MIN_FREE:
        raise MemoryError(str(state))
    if shutil.disk_usage(scope()).free<RESERVE:
        raise OSError('Development disk reserve')
    return state


def historical():
    source=safe_child(scope(),'research_trials.sqlite3')
    prior={}
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=45)) as db:
        for i in (*PREVIOUS,370,392):
            row=db.execute("""SELECT d.id,d.spec FROM designs d JOIN attempts a ON a.design_id=d.id
                               WHERE a.id=? AND d.stage='fit' AND a.status='completed'""",(i,)).fetchone()
            if not row:
                raise ValueError('Missing pre-existing registration '+str(i))
            ident,raw=row
            spec=json.loads(raw)
            if storage.digest(dict(stage='fit',spec=spec))!=ident:
                raise ValueError('Registration identity mismatch')
            proto=spec['protocol']
            if i in PREVIOUS:
                if proto.get('target',proto.get('catalog',{}).get('target'))!='T4':
                    raise ValueError('Incorrect prior study')
                prior[str(i)]=ident
            elif i==370:
                recent=spec['input']
            else:
                early=spec
    if (storage.digest(recent)!=RECENT or storage.digest(early)!=EARLY or early['source']!=RECENT
            or early['protocol']['cutoff_exclusive']!=END or recent['source']['cutoff']!=END):
        raise ValueError('Unrecognized historical source')
    return prior,recent,early


def register(phase,upstream,modules,**options):
    return dict(protocol=dict(PROTOCOL,stage=phase,**options),input=upstream,
                environment={k:version(k) for k in ('numpy','scikit-learn','pyarrow','joblib')},
                code=pipeline._implementation('t4_wide',*modules))


def verify(folder, identity, *,all_files=True):
    meta=storage.read(safe_child(folder,'manifest.json'))
    if meta['id']!=identity or meta['cutoff']!=END:
        raise ValueError('Changed study identity at '+str(folder))
    if all_files:
        for name,digest in meta['files'].items():
            if storage.file_hash(safe_child(folder,name))!=digest:
                raise ValueError('Changed dependency '+name)
    return meta


def seal(folder,identity,**values):
    hashes={f.name:storage.file_hash(f) for f in sorted(folder.iterdir()) if f.is_file() and f.name!='manifest.json'}
    storage.write(folder/'manifest.json',dict(id=identity,cutoff=END,files=hashes,**values))


def publish(spec,part,build,meter):
    folder=path('training',part,storage.digest(spec))
    with study.track(scope(),'fit',spec) as trial:
        emit('registered',attempt=trial.attempt,phase=part,design=trial.key,folder=folder.name)
        made=storage.publish(folder,lambda tmp:build(tmp,folder.name))
        meta=verify(folder,folder.name)
        trial.result=dict(fit=trial.key,input=folder.name,new_fits=0,
            new_bytes=storage.tree_bytes(folder) if made else 0,coverage=meta.get('coverage'),
            resources=meter.snapshot())
        emit('complete',**trial.result)
    return folder,meta
