"""One on-demand rolling T4 progress snapshot, derived only from development receipts."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,sqlite3,shutil,json,os
from contextlib import closing
from collections import defaultdict
from tickmark import t4_v3 as v,storage,t4_wide as w,t4_v3_store as disk

def live(path):
    """Read an atomically replaced control file without blocking a concurrent Windows rename."""
    if os.name!='nt':
        return storage.read(path)
    import ctypes as ct
    from ctypes import wintypes as wt
    import msvcrt
    kernel=ct.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=[wt.LPCWSTR,wt.DWORD,wt.DWORD,ct.c_void_p,wt.DWORD,wt.DWORD,wt.HANDLE]
    create.restype=wt.HANDLE
    # GENERIC_READ and SHARE_READ | SHARE_WRITE | SHARE_DELETE, OPEN_EXISTING.
    handle=create(str(path),0x80000000,7,None,3,0,None)
    if handle==wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        descriptor=msvcrt.open_osfhandle(handle,os.O_BINARY|os.O_RDONLY)
    except BaseException:
        kernel.CloseHandle(wt.HANDLE(handle))
        raise
    with os.fdopen(descriptor,'r',encoding='utf-8') as f:
        return json.load(f)

def assessments():
    out={}
    for mode in ('batch','conditional','classic'):
        root=v.path('results','assessment',mode)
        manifests=sorted(root.glob('*/*/manifest.json' if mode=='classic' else '*/manifest.json'))
        out[mode]=dict(published=len(manifests))
        state=v.path('training','progress','review-'+mode+'.json')
        if state.is_file():
            info=live(state)
            out[mode]['last']={k:info.get(k) for k in ('attempt','stage','pid','label','done','total')}
    return out

def read_phase(path):
    label,phase=path.parent.parent.name,path.parent.name
    receipt=disk.complete(label,phase)
    if receipt:
        if receipt['label']!=label or receipt['group']!=phase or receipt['cutoff']!=w.END or not receipt['design']:
            raise ValueError('Mismatched completion record')
        return dict(label=label,phase=phase,sealed=True,origins=receipt['origins'],
                    fits=receipt['fits'],forward=receipt.get('rows',0),design=receipt['design'])
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=6)) as db:
        if not db.execute("SELECT count(*) FROM sqlite_master WHERE type='table' AND name='fit'").fetchone()[0]:
            return
        n,f,r,s=db.execute("""SELECT count(*),coalesce(sum(json_extract(item,'$.fits')),0),
          coalesce(sum(json_extract(item,'$.forward')),0),round(sum(json_extract(item,'$.seconds')),2) FROM fit""").fetchone()
        if n==0:
            return
        last,key=db.execute("SELECT name,json_extract(item,'$.key') FROM fit ORDER BY i DESC LIMIT 1").fetchone()
        return dict(label=label,phase=phase,sealed=False,origins=n,latest=last,fits=f,forward=r,seconds=s,design=key)

def roster(db,trial):
    row=db.execute("""select json_extract(d.spec,'$.protocol.cohorts'),json_extract(d.spec,'$.protocol.workers')
         from attempts a join designs d on d.id=a.design_id where a.id=?
         and json_extract(d.spec,'$.protocol.target')='T4'
         and json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
         and json_extract(d.spec,'$.protocol.design')=?
         and json_extract(d.spec,'$.protocol.stage')='finite V3 compatibility queue'""",
         (trial,w.END,v.NAME)).fetchone()
    if not row:raise ValueError('Cannot verify registered V3 roster')
    sizes=json.loads(row[0])
    if len(sizes)!=84 or 'per_security' not in sizes or not row[1]:
        raise ValueError('Review the active split before counting')
    return sizes,row[1]

def fit_support(records):
    stats={}
    for r in records:
        if not r['sealed']:
            continue
        g=stats.setdefault(r['phase'],dict(fitted=0,fits=0,zero={},empty=[]))
        if r['fits']>0:
            g['fits']+=r['fits']
            g['fitted']+=1
        elif r['forward']>0 or (r['phase']=='terminal' and r['origins']>0):
            g['zero'][r['label']]=r['design']
        else:
            g['empty'].append(r['label'])
    return stats

def coverage(records,sizes):
    groups=set(sizes)-{'per_security'}
    pending={}
    for phase in ('conditional','released','preapproval'):
        finished={r['label'] for r in records if r['phase']==phase and r['sealed']}
        if not finished<=groups:raise ValueError('Cohort outside declared roster')
        pending[phase]=dict(total=len(groups),sealed=len(finished),unsealed=sorted(groups-finished))
    return pending

def summary(stage,remaining):
    path=v.path('training','progress')
    q=live(path/'queue.json')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        sizes,_=roster(db,q['trial'])
    root=v.path('training','models')
    records=[]
    for folder in sorted(root.glob('*/*')):
        if folder.is_dir():
            item=read_phase(folder/'fits.db')
            if item:
                records.append(item)
    active=[x for x in records if not x['sealed']]
    groups=defaultdict(lambda:dict(sealed=0,open=0,fits=0,origins=0))
    for r in records:
        g=groups[r['phase']]
        g['sealed' if r['sealed'] else 'open']+=1
        g['fits']+=r['fits']
        g['origins']+=r['origins']
    perf=v.path('training','perf')
    from tickmark import t4_v3_rollout as installed
    decisions={}
    released={}
    for p in sorted(perf.glob('decision-*.json')):
        item=storage.read(p)
        phase=item['phase']
        if phase not in released:
            pointer=installed.published(phase)
            released[phase]=storage.read(pointer) if pointer.is_file() else {}
        active_pointer=released[phase].get(str(item['method']),{})
        decisions.setdefault(str(item['method']),{})[phase]=dict(
            published=(active_pointer.get('trial')==item['attempt'] and active_pointer.get('hash')==storage.digest(item)),
            accepted=item['accepted'],attempt=item['attempt'],wall_ratio=item['elapsed_ratio'],cpu_ratio=item['cpu_ratio'])
    for name in ('effective','verdict'):
        for p in sorted(perf.glob(name+'-*.json')):
            decisions[p.stem.partition('-')[2]]=storage.read(p)
    result=dict(at_utc=datetime.now(timezone.utc).isoformat(),scope='exposed T4 V3 development only; strictly before 2026-01-01, open+29, no account or formal test',
      plan=storage.digest(v.plan()),grid=storage.read(v.path('training','grid.json'))['id'],
      sources={n:storage.read(v.path('training',n+'.json')) for n in ('state','reference')},
      stage=stage,next_steps=remaining,prior_pause='pause-3621.json',queue=q,groups=dict(groups),open_chains=active,
      fits=sum(r['fits'] for r in records),origins=sum(r['origins'] for r in records),sealed=sum(r['sealed'] for r in records),
      coverage=coverage(records,sizes),fit_support=fit_support(records),decisions=decisions,assessment=assessments(),speed='Ten trials available per new area. Prefer fastest measured throughput within host RAM. Compare uniform support and actions. Report speed and ETA at handoff.',
      resume='Check queue.json and live workers first. Reopen only missing verified V3 chains. Keep committed folds and interrupted attempts. Use the unchanged training plan and only accepted optimization receipts.',
      location=str(v.path('training','progress','active.json')),free_bytes=shutil.disk_usage(root).free)
    storage.atomic_write(path/'active.json',result)
    w.emit('progress',**{k:result[k] for k in ('at_utc','sealed','fits','origins','location')},assessment={k:z['published'] for k,z in result['assessment'].items()},completed={k:z['sealed'] for k,z in result['coverage'].items()},queue=q['trial'],workers=q['active'],failures=q['failures'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('remaining')
    args=p.parse_args()
    summary(args.stage,args.remaining)
