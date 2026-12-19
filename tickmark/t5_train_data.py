"""Read-only T5 development projection. No features derived from future tradability."""
from datetime import datetime,timedelta
from pathlib import Path
import time
import numpy as np
from . import storage,study,pipeline,t5_train_plan as plan
from .layout import safe_child
from .t5_v4_horizons import _read

PROJECT=pipeline.LAYOUT
TR=PROJECT.scope('training','development')
RES=PROJECT.scope('results','development')
AN=PROJECT.scope('analysis','development')
PROTO=plan.specification()
CUTOFF=plan.STOP
def check(value,message):
    if not value:
        raise ValueError(message)

def code(*names):
    return {n:storage.file_hash(Path(__file__).with_name(n+'.py')) for n in names}

def spec(name,**details):
    return dict(protocol=PROTO,method=name,common=code('t5_train_plan','t5_train_data','storage','study'),**details)

def stamp(s):
    dt=datetime.fromisoformat(s)
    check(dt.tzinfo is not None and '2019-01-01'<=s<CUTOFF,'Out of development clock')
    return int(dt.timestamp())

def date(s):
    return int(s[:10].replace('-',''))

def validate():
    from . import t5_simple as simple
    q=safe_child(PROJECT.data,'T5','reconstruction',plan.SOURCE,'simple')
    protocol=storage.read(safe_child(TR,'t5','protocols',plan.SOURCE,'protocol.json'))
    check(storage.digest(protocol)==plan.SOURCE and protocol['scope']=='development' and not protocol['formal_test']
        and not protocol['fit'] and protocol['cutoff']==CUTOFF==pipeline.CONFIG['development_end_exclusive']
        and protocol['source']==storage.file_hash(simple.__file__),'Incorrect source contract')
    for name,v in protocol['modules'].items():
        check(code(name.split('.')[-1])[name.split('.')[-1]]==v,'Ledger dependency')
    src=storage.read(q/'manifest.json')
    folder=safe_child(RES,'t5','preparation',plan.SOURCE)
    coverage=storage.read(folder/'coverage.json')
    coverage.pop('resources')
    verify=storage.read(safe_child(folder,'verification',plan.VERIFY,'audit.json'))
    check(src==coverage and src['protocol']==plan.SOURCE==verify['protocol'] and not src['formal_test'] and
          not src['fit'] and verify['verifier']==plan.VERIFY and not verify['fit'] and not verify['formal_test'] and
          code('t5_simple_verify')['t5_simple_verify']==plan.VERIFY and src['last']<CUTOFF,'Input mismatch')
    return q,src

FIELDS=[('key','S64'),('day','i4'),('at','i8'),('asset','i2'),('sector','i2'),('hold','i4'),('phase','i1'),
        ('next_day','i4'),('due','i8'),('terminal','i8'),('available_at','i8'),('ready','?'),('short','?'),('flags','u2'),
        ('price','f8'),('H','f8'),('nav','f8'),('now','f8'),('later','f8'),('div','f8'),('X','f8',(len(plan.FEATURES),)),
        ('Y','f8',(5,)),('x','f8',(5,)),('g','f8',(5,)),('d','f8',(5,))]
FLAGS=['daily_open_proxy','current_mark_proxy','deferred_mark_proxy','indirect_scale','cash_right',
       'unclassified_cash_tax_proxy','settlement_unobserved','short_day_last_review']
def fields(r):
    # Independent before-action wealth. Single entry, no past sales or unsettled proceeds.
    info=r['market_sector']
    mark=r['mark']
    at=r['at']
    check(mark['known_at']<=at and info['available_at']<=at<info['end_at'] and
          r['H']==r['Q'] and not r['pending_orders'] and r['membership']['status']=='in','Unavailable account or signal')
    if r['age']>5:
        check(r['t3_current']['available_at']<=at<r['t3_current']['end_at'],'Expired T3')
    h=float(r['H'])
    p=float(mark['price'])
    cash=float(r['cash'])
    basis=float(r['basis'])
    realized=float(r['realized_ytd'])
    nav=cash+float(r['dividend_rights'])+p*h-.2*max(realized,0.)
    check(min(nav,h,p,basis)>0,'Portfolio invariant')
    # Use New York wall clock, never next-session data as a feature.
    hour=datetime.fromisoformat(at)
    wall=hour.astimezone(local)
    x=[*r['daily'],r['minute_return'],r['observed_window_minutes'],wall.hour*60+wall.minute,
       info['spy_prediction'],info['prediction'],r['stock_oof'],r['age'],5-r['age'],p*h/basis-1,
       p*h/nav,basis,cash,realized,mark['lag_from_end'],r['stock_source']=='renewal']
    return p,h,nav,x

from zoneinfo import ZoneInfo
local=ZoneInfo('America/New_York')

def _project(tmp,src,folder):
    n=src['counts']['complete_inputs']
    arr=np.zeros(n,dtype=FIELDS)
    for name in ['now','later','div','Y','x','g','d']:
        arr[name]=np.nan
    days=set()
    holds={}
    sectors={}
    assets=sorted(src['assets'])
    j=total=0
    for i,a in enumerate(assets):
        part=safe_child(folder,'assets',a)
        receipt=storage.read(part/'receipt.json')
        check(storage.digest(receipt)==src['assets'][a] and receipt['protocol']==plan.SOURCE and
              receipt['asset']==a and all(storage.file_hash(part/(field+'.jsonl.gz'))==receipt['files'][field+'.jsonl.gz']
                        for field in ('reviews','labels')),'Bad input shard')
        for r,y in zip(_read(part,'reviews'),_read(part,'labels'),strict=True):
            total+=1
            day=date(r['at'])
            days.add(day)
            check(r['asset']==a and r['sample']==y['sample'] and r['at']==y['at']<CUTOFF,'Unmatched review')
            if r['feature_gaps']:
                check(not y['ready'],'Unexpected usable label')
                continue
            row=arr[j]
            j+=1
            p,h,nav,x=fields(r)
            row['X']=x
            row['key'],row['day'],row['at'],row['asset']=r['sample'],day,stamp(r['at']),i
            row['sector']=sectors.setdefault(r['sector'],len(sectors))
            row['hold']=holds.setdefault(r['holding'],len(holds))
            row['phase']={'early':0,'due':1,'extension_probe':2,'no_schedule':3}[r['phase']]
            row['due']=stamp(r['fixed_exit']) if r['fixed_exit'] else 0
            row['price'],row['H'],row['nav']=p,h,nav
            row['next_day']=date(y['requested_at']) if y['requested_at'] else 0
            row['short']=y['rule']=='short_to_last'
            row['flags']=sum(1<<k for k,name in enumerate(FLAGS) if name in y['flags'])
            if not y['ready'] or row['short']:
                continue
            check(y['rule']=='H2' and y['at']<y['terminal']<=y['available_at']<CUTOFF and
                  abs(float(y['nav_at_review'])-nav)<1e-6,'Invalid wealth or horizon')
            row['ready']=True
            row['terminal'],row['available_at']=stamp(y['terminal']),stamp(y['available_at'])
            acts=y['actions']
            row['now'],row['later']=float(y['quote']['price']),float(y['deferred_quote']['price'])
            row['div']=(float(acts[-1]['dividend_net'])-float(acts[0]['dividend_net']))/h
            val=float(y['normalized'])
            row['Y'][:4]=val,float(y['pair_usd']),val<0,min(0,val)**2
            for k,b in enumerate(acts):
                check(b['percent']==25*k,'Wrong action')
                row['x'][k],row['g'][k],row['d'][k]=b['x_bp'],b['g_bp'],b['d_bp2']
    ok=arr['ready']
    check(total==src['counts']['reviews'] and j==n and np.sum(ok)==src['counts']['H2_ready'] and
          np.isfinite(arr['X']).all() and np.unique(arr['key']).size==n,'Incomplete projection')
    check(np.allclose(arr['d'][ok],np.minimum(0,arr['x'][ok])**2) and
          np.allclose(arr['g'][ok],arr['x'][ok]-arr['x'][ok,4:]) and
          np.allclose(arr['Y'][ok,1]*10000/arr['nav'][ok],arr['x'][ok,4]) and
          np.all(arr['day'][ok]<arr['next_day'][ok]),'Action mismatch')
    out=tmp/'panel.npy'
    np.save(out,arr[np.lexsort((arr['hold'],arr['at']))],allow_pickle=False)
    storage.write(tmp/'index.json',dict(source=plan.SOURCE,sha=storage.file_hash(out),days=sorted(days),
              inputs=n,ready=int(ok.sum()),assets=assets,sectors=sectors,flags=FLAGS,holds=holds))

def prepare():
    with study.track(TR,'fit',spec('projection',reader=code('t5_v4_horizons'))) as t:
        folder,src=validate()
        out=safe_child(RES,'t5','projections',t.key)
        made=storage.publish(out,lambda tmp:_project(tmp,src,folder))
        meta=storage.read(out/'index.json')
        check(meta['source']==plan.SOURCE and storage.file_hash(out/'panel.npy')==meta['sha'],'Projection integrity')
        t.result=dict(key=t.key,inputs=meta['inputs'],supervised=meta['ready'],created=made,sha=meta['sha'])
        print('PANEL',t.result,flush=True)
        return out

def load(folder):
    meta=storage.read(folder/'index.json')
    check(meta['source']==plan.SOURCE and storage.file_hash(folder/'panel.npy')==meta['sha'],'Wrong projection')
    arr=np.load(folder/'panel.npy',mmap_mode='r',allow_pickle=False)
    return arr,np.asarray(meta['days']),meta['sha']

if __name__=='__main__':
    from .resources import JobMeter
    m=JobMeter()
    prepare()
    print(m.snapshot())
