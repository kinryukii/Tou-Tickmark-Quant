"""Exploratory, separate price-scale sensitivity on previously rejected openings only."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from decimal import Decimal as D
import gzip
import math
from statistics import median

import numpy as np
import pyarrow.parquet as pq

from . import t5_v4_expand as ex, t5_v4_anchors as anc, t5_v4_inputs as inputs, storage, pipeline
from .layout import safe_child
from .resources import JobMeter

MAIN = '71675b13aa242b1a4894d96399821a7d59f3db041d5f5496447fc47e37a9d3f6'
CHECK = '1efd8ebdd9062f04f4cfbac3f2892be5a31810db7a0c828aea276a591c43325d'
ASSET_SCOPE_SHA256 = "6974d2fd753513da0113b384f6858689ef52c2231dc85878766ddfd124ea2dc4"


def evidence(project, refs, independent):
    for x in ex.extra.records(project,ex.NEW):
        if x['cusip'] in independent:
            yield x['cusip'],str(x['session'])[:10],x['evidence'],x['volume']
    for rel,sha in refs:
        if not rel.endswith('/receipt.json'):
            continue
        f = safe_child(project.data,*rel.split('/'))
        if storage.file_hash(f)!=sha:
            raise ValueError('Changed receipt')
        w=storage.read(f)
        if not w['protocol']['supply_only'] or w['formal_admission'] or w['m4_execution_admission']:
            raise ValueError('Unexpected archive')
        proof=w['hashes']['prices.parquet']
        file=safe_child(f.parent,'prices.parquet')
        anc._bounded(file,'date',proof)
        for b in pq.ParquetFile(file).iter_batches(columns=['cusip','date','volume'],use_threads=False):
            for r in b.to_pylist():
                a=r['cusip']
                if a in independent:
                    yield a,str(r['date'])[:10],proof,r['volume']


def lagged_factor(history, j):
    usable=[x for x in history if 0<j-x[0]<=63][-20:]
    if len(usable)<20 or len({x[1] for x in usable})!=1:
        return None
    ratios=[x[2] for x in usable]
    if min(ratios)<0.10 or max(ratios)>1.05 or not .20<=median(ratios)<=.75:
        return None
    return usable[0][1] if 2<=usable[0][1]<=100 else None


def rescale(original, raw_open, factor):
    if not factor or not raw_open:
        return None
    chunk,bad,source,features=original
    if not inputs.open_matches(chunk[0],bad[0],raw_open/factor):
        return None
    converted=chunk.copy()
    converted[:,:4]*=factor
    # Do not scale or infer shares. This version retains reported share
    # counts as a research proxy and makes no capacity claim.
    feat={at:(r,v*factor if v is not None else None,reason) for at,(r,v,reason) in features.items()}
    return converted,bad,storage.digest([source,'exploratory_multiply_price_only',factor]),feat


def augment(sessions,prices,raw,sources,vol,tape,needed,used):
    candidates={d:(rec[0][0],rec[2],*rec[0][2:]) for d,rec in prices.items()
                if rec and rec[1]=='vendor_split_adjusted' and d in raw and raw[d][0] and not rec[0][3]}
    sync=[v for v in sources if v[1]['source']=='syncster']
    original=inputs.minute_tape(pipeline.LAYOUT.data,sessions,candidates,sync,set(candidates),used,Counter())
    hist,proof,changes=[],{},{}
    for j,d in enumerate(sorted(sessions)):
        if d not in original:
            continue
        op,cl,cash,split,tag,ref=raw[d]
        if split!=1 or cash:
            continue
        factor=lagged_factor(hist,j)
        if d in needed and d not in tape:
            alternative=rescale(original[d],op,factor)
            if alternative:
                tape[d]=alternative
                changes[d]=dict(factor=factor,minute=original[d][2],anchor=ref,
                                preceding=[z[3] for z in hist[-20:]])
        # Only subsequent sessions see the close or daily volume checks.
        bars,bad,digest,_=original[d]
        total=vol.get((d,ref))
        if (not total or not cl or bad.any() or not np.isfinite(bars).all()
                or min(bars[:,4])<=0 or bars[0,0]<=0):
            continue
        k=round(op/bars[0,0])
        if k<1 or k>100 or abs(k*bars[0,0]/op-1)>.005 or abs(k*bars[-1,3]/cl-1)>.005:
            continue
        ratio=float(bars[:,4].sum()/total)
        hist.append((j,k,ratio,d))
        proof[d]=dict(factor=k,reported_ratio=ratio,minute=digest,anchor=ref)
    return changes,{d:proof[d] for x in changes.values() for d in x['preceding']}


def publish(folder,key,project,src,env,tasks,scope,assets):
    parent,sessions,succ,t2=env
    dates=sorted(sessions)
    ix={d:i for i,d in enumerate(dates)}
    clocks,nxt=defaultdict(list),{}
    for day,at,end,gap in ex.base.clock_pairs(sessions,succ):
        clocks[day].append((at,end,gap))
        nxt[at]=None if gap else end
    following=dict(zip(nxt,list(nxt)[1:]))
    settlement=ex.base.settlement_clocks(sessions)
    bookenv=dates,ix,sessions,settlement
    counts,groups,used=Counter(),defaultdict(Counter),{}
    reviewenv=(parent,dates,ix,sessions,clocks,settlement,t2,counts)
    vol=defaultdict(dict)
    for a,d,s,n in evidence(project,scope['archives'],assets):
        vol[a][d,s]=n
    current,book=None,None
    scale={}
    with ExitStack() as files:
        writers={name:files.enter_context(gzip.GzipFile(filename=str(folder/(name+'.jsonl.gz')),mode='wb',
                    compresslevel=2,mtime=0)) for name in ex.NAMES}
        def emit(name,row):
            nonlocal current,book
            if name=='holdings' and not row['reason']:
                if row['entry_session'] not in changes:
                    raise ValueError('Unverified scale')
                row['scale_evidence']=changes[row['entry_session']]
                book=ex.account.Account(parent['starting_cash'])
                for e in row['events']:
                    book.apply(e)
                groups[a]['held']+=1
            elif name=='reviews':
                current=row
                ex.renew(row,t3.lookup(datetime.fromisoformat(row['at']),a,row['sector']))
            elif name=='labels':
                if row['sample']!=current['sample']:
                    raise ValueError('Missing review')
                at=datetime.fromisoformat(row['at'])
                z=ex.hz.supplementary(current,row,book,bookenv,tape,px,following.get(at),nxt[at])
                writers['horizons'].write(storage.encode(z)+b'\n')
                if row.get('five_ready'):
                    groups[a]['ready']+=1
                    counts['ready.'+current['phase']]+=1
                    if not at.isoformat()<row['terminal']<=row['available_at']<ex.STOP:
                        raise ValueError('Immature outcome')
            writers[name].write(storage.encode(row)+b'\n')
        for a,noms,prices,raw,sources,scores in tasks:
            if a not in assets:
                continue
            source=safe_child(src,'assets',a)
            rec=storage.read(source/'receipt.json')
            if (storage.digest(rec)!=storage.read(src/'manifest.json')['assets'][a] or
                    storage.file_hash(source/'holdings.jsonl.gz')!=rec['files']['holdings.jsonl.gz']):
                raise ValueError('Changed original cohort')
            rejected={x['entry_session']:x['holding'] for x in ex.hz._read(source,'holdings')
                      if x['reason']=='no_matched_open'}
            needed={d for day in rejected for d in dates[ix[day]-1:ix[day]+8]}
            px,route,tape,daily=anc.project_asset(project.data,sessions,prices,raw,sources,a,needed,used,counts)
            changes,prior=augment(sessions,prices,raw,sources,vol[a],tape,needed,used)
            scale[a]=dict(converted=changes,proof=prior,route={d:route[d] for d in needed if d in route},
                          minute={d:tape[d][2] for d in needed if d in tape})
            t3=ex.refresh.Panel(scores)
            for nom in noms:
                if nom[1] not in rejected or nom[1] not in changes:
                    continue
                if rejected[nom[1]]!=storage.digest([parent['t3_plan'],'candidate',a,nom[0],nom[2]]):
                    raise ValueError('Not a previously rejected opening')
                groups[a]['attempted']+=1
                ex.base._cohort(reviewenv,a,nom,px,tape,daily,key,emit)
    storage.write(folder/'evidence.json',dict(files=used,evidence=scale))
    files={f.name:storage.file_hash(f) for f in folder.iterdir()}
    storage.write(folder/'manifest.json',dict(protocol=key,counts=counts,groups=groups,files=files,
                  parent=MAIN,training_started=False,formal_test=False,sensitivity_only=True))


def run(project, assets):
    assets = tuple(assets)
    if storage.digest(assets) != ASSET_SCOPE_SHA256:
        raise ValueError("Provide the frozen T5 sensitivity cohort in its original order")
    meter=JobMeter()
    parent,spec,key,_=ex.register(project)
    if key!=MAIN:
        raise ValueError('Wrong main release')
    audit=storage.read(project.path('results','development','t5','preparation',key,'verification',CHECK,'audit.json'))
    if audit['protocol']!=key or audit['formal_test'] or audit['fit']:
        raise ValueError('Missing historical audit')
    src=safe_child(project.data,'T5','reconstruction',MAIN,'v4')
    protocol=dict(parent=MAIN,main_sha=storage.file_hash(src/'manifest.json'),cutoff=ex.STOP,scope='development',
        stage='t5-v4-exploratory-prior-scale',assets=list(assets),fit=False,formal_test=False,
        code=storage.file_hash(__file__),purpose='Post-coverage exploration only. Do not merge into direct cohort.',
        rule='Only no_matched_open. Last 20 complete prior same-asset sessions in 63 days require same integer '
             'price multiplier between 2 and 100, each open and close at most 0.5 percent from direct USD archive. '
             'Reported RTH/daily share volume in [0.10,1.05], median [0.20,0.75]. Current open match only. '
             'No changes to volume or participation. All other requirements as in parent.')
    uid=storage.digest(protocol)
    dest=project.path('training','development','t5','protocols',uid)
    storage.publish(dest,lambda tmp:storage.write(tmp/'protocol.json',protocol))
    if storage.digest(storage.read(dest/'protocol.json'))!=uid:
        raise ValueError('Wrong scale protocol')
    folder=safe_child(project.data,'T5','reconstruction',uid,'v4')
    print('sensitivity',uid,flush=True)
    def create(tmp):
        env,args,_=ex._prepare(project,parent,spec)
        publish(tmp,uid,project,src,env,args,spec,assets)
    storage.publish(folder,create)
    res=storage.read(folder/'manifest.json')
    if res['protocol']!=uid or any(storage.file_hash(safe_child(folder,k))!=v for k,v in res['files'].items()):
        raise ValueError('Scale release changed')
    verified,assets,holds,seen=0,set(),set(),set()
    for x,y,z in zip(*(ex.hz._read(folder,k) for k in ('reviews','labels','horizons')),strict=True):
        if x['sample']!=y['sample'] or x['sample']!=z['sample'] or x['sample'] in seen:
            raise ValueError('Scale sample mismatch')
        seen.add(x['sample'])
        if not y.get('five_ready'):
            continue
        nav=D(y['nav_at_review'])
        a=y['actions']
        cash,held=D(a[0]['nav']),D(a[-1]['nav'])
        if x['feature_gaps'] or x['stock_oof'] is None or len(a)!=5 or D(y['pair_usd'])!=held-cash:
            raise ValueError('Missing economic anchors')
        for q in a:
            m=(D(q['nav'])-cash)*10000/nav
            if (D(q['x_bp'])!=m or D(q['g_bp'])!=(D(q['nav'])-held)*10000/nav or
                    D(q['d_bp2'])!=min(m,D(0))**2 or sum((D(b['quantity']) for b in (q['first'],q['later']) if b),D(0))!=D(x['H'])):
                raise ValueError('Inconsistent action')
        assets.add(x['asset'])
        holds.add(x['holding'])
        verified+=1
    if verified!=res['counts'].get('five_ready',0) or len(seen)!=res['counts'].get('reviews',0):
        raise ValueError('Missing scale rows')
    path=project.path('results','development','t5','preparation',uid)
    stamp=dict(res,checked=verified,ready_assets=len(assets),ready_holdings=len(holds))
    storage.publish(path,lambda tmp:storage.write(tmp/'coverage.json',dict(stamp,resources=meter.snapshot())))
    check=storage.read(path/'coverage.json')
    check.pop('resources')
    if check!=stamp:
        raise ValueError('Unverified sensitivity')
    print(storage.encode(dict(groups=res['groups'],ready=verified,positions=len(holds))).decode())


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', action='append', required=True,
                        help='Repeat for each authorized security in the frozen cohort, in order')
    run(pipeline.LAYOUT, parser.parse_args().asset)
