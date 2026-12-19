"""Development-only T3 long-window inputs. No formal-data or account reader."""
import json
import re
from . import (data, pipeline, storage, study, t3_cash_study as base,
               t3_core_coverage as coverage, t3_peer_inputs as funds,
               t3_peer_groups as peers, t3_sector_plan as sectors, t3_sector_inputs as sector_data)
from .layout import safe_child
from .resources import JobMeter
from tools import t3_action_links as cash, t3_core_evidence as intervals

NAME = 'long-industry-v1'
END = data.HARD_STOP
PLAN = dict(target='T3', design=NAME, cutoff_exclusive=END,
    scope='exploratory, exposed historical proxies only; no formal test, production, orders or sizing',
    start='earliest disclosed complete top 200 in delivered development history',
    fold='expanding by 20 sessions aligned to original first outer; include earlier supported years; final at cutoff',
    minimum=sectors.MINIMUM, rank=[sectors.direction.TRAIN_RANK,sectors.direction.TRADE_RANK],
    domains=sectors.ACTIVE, short_only=sectors.SHORT, anchors=peers.ANCHORS,
    grouped='original disclosed parent plus each individual disclosed fund and theme union; same theme anchor',
    evidence='time-bounded verified additional names scored out of fit and outside official group metrics',
    sample='no future filter for scoring, matured labels strictly before origin for training',
    targets='next open to fifth close own and relative, prior day peer state, fund mature following decision',
    families=['en','ridge','tree','parts','huber','hist','hinge','extra','mlp','pairwise','lambda',
              'pls','krr','mixed','slope','gam','logit','quantile','knn','qrf','rff','emos','downside',
              'own two stage','equal blend','learned past OOF blend','intraday en+tree and residual tree'],
    base=sectors.BASE, enhanced=sectors.ENHANCED, adapted=sectors.ADAPTED, extra=sectors.EXTRA,
    peer=peers.STOCK+peers.CONTEXT, comparisons=['sector controls','feature match','RS20','peer ablation',
              'original XLK','prior OOF only calibration','same origin intraday'],
    fixed=sectors.PARAMS, evaluation='date weighted paired; see separate preregistration before evaluation')


def digest_key(key):
    if not isinstance(key,str) or not re.fullmatch('[0-9a-f]{64}',key):
        raise ValueError('Invalid delivery digest')
    return key


def binding(layout, supplement, evidence):
    c=storage.read(safe_child(layout.data,'T3',cash.NAME,digest_key(supplement),'manifest.json'))
    i=storage.read(safe_child(layout.data,'T3',intervals.NAME,digest_key(evidence),'manifest.json'))
    b=c['binding']
    if (pipeline.CUTOFF!=END or storage.digest(b)!=supplement or
            storage.digest(i['binding'])!=evidence or i['id']!=evidence or
            i['binding']['source']['reference']!=supplement or i['strict_admission'] is not False or
            c['strict_admission'] is not False):
        raise ValueError('Inconsistent input references')
    return dict(comparison_AB=base.COMPARISON,source=base.source(layout,b['original']), cash=supplement, evidence=evidence,
        anchors=funds.technology(layout.data), version=i['binding']['source']['version'],
        readers=[storage.file_hash(v.__file__) for v in
                 (cash, intervals, coverage, funds, peers, sectors, sector_data, base)],
        implementation=storage.file_hash(__file__))


def market(layout, b):
    key=b['cash']
    c=storage.read(safe_child(layout.data,'T3',cash.NAME,key,'manifest.json'))['binding']
    old,receipt,_=coverage.market(layout,b['source'])
    _,added=cash.verified(layout,key,c)
    if old[0]['version']!=c['base'] or b['source']['cash']!=c['original']:
        raise ValueError('Base market mismatch')
    updated=cash.bound_overlay(old,added)
    if updated[0]['version']!=b['version'] or updated[1]!=END or max(updated[2])>=END:
        raise ValueError('Market did not match historical evidence')
    return updated,dict(receipt, delivery_id=b['version'], supplement=key, extra_actions=len(added))


def evidence_rows(layout,b,calendar):
    path=safe_child(layout.data,'T3',intervals.NAME,b['evidence'])
    m=storage.read(safe_child(path,'manifest.json'))
    f=safe_child(path,'intervals.json')
    if (storage.digest(m['binding'])!=b['evidence'] or m['sha256']!=storage.file_hash(f)
            or storage.digest(m['binding']['rule'])!=storage.digest(intervals.RULE)):
        raise ValueError('Changed interval delivery')
    rows=storage.read(f)
    if storage.digest(rows)!=m['binding']['intervals']:
        raise ValueError('Invalid intervals')
    intervals.verify_intervals(rows,len(calendar))
    days=sorted(calendar)
    valid={}
    for ticker,periods in rows.items():
        for p in periods:
            e=p['evidence']
            i,j=p['first_session'],p['last_session']
            if (days[i]!=p['first'] or days[j]!=p['last'] or p['asof']!=calendar[days[i]]
                    or p['through']!=calendar[days[j]]):
                raise ValueError('Interval misalignment')
            if (e['original_status']=='unclassified' and e['sector_family']==peers.PARENT
                    and e['grade'] in ('paired','paired_and_schedule','schedule')):
                for day in days[i:j+1]:
                    k=(day,e['asset'])
                    if k in valid:
                        raise ValueError('Duplicate supplementary name')
                    valid[k]=e
    return valid


def scope(layout):
    return layout.scope('training','development')


def path(layout,domain,*parts):
    return layout.path(domain,'development','t3',NAME,*parts)


def panel(layout,b):
    return path(layout,'training','daily-input',storage.digest(b))


def verified(layout,b):
    folder=panel(layout,b)
    meta=sector_data.verified(folder,b)
    if meta['version']!=b['version'] or meta['daily']['supplement']!=b['cash']:
        raise ValueError('Stale daily inputs')
    return folder,meta


def record(trial):
    print('registered',trial.key,trial.attempt,trial.classification,flush=True)


def prepare(layout,b):
    spec=dict(protocol=dict(PLAN,stage='projection only, zero estimators'),input=b)
    meter=JobMeter()
    folder=panel(layout,b)
    with study.track(scope(layout),'fit',spec) as trial:
        record(trial)
        def build(tmp):
            loaded,receipt=market(layout,b)
            print('market verified',receipt['extra_actions'],meter.snapshot(),flush=True)
            sector_data.assemble(b,tmp,loaded,receipt)
            evidence_rows(layout,b,storage.read(tmp/'manifest.json')['calendar'])
        created=storage.publish(folder,build)
        _,meta=verified(layout,b)
        days=sorted(meta['calendar'])
        trial.result=dict(fit=trial.key,input=storage.digest(b),sha256=meta['sha256'],
                          dates=[days[0],days[-1],len(days)],new_fits=0,
                          new_bytes=storage.tree_bytes(folder) if created else 0, resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
