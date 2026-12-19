"""Validate the registered V3 development evidence before reading any evaluation arrays."""
from collections import Counter
from contextlib import closing
import json,sqlite3
from . import (storage,study,t4_v3 as v,t4_wide as w,t4_v3_archived as historic,
               t4_v3_review as review,t4_v3_scoring as score,t4_v3_store as disk,
               t4_v3_pressure as pressure)
from tools import t4_v3_progress as progress

CODE=['t4_v3_catalog','t4_v3_archived','t4_v3_review','t4_v3_scoring','t4_v3_store']
CLASS='exploratory_development'
STAGES={'classic':'T4 historical methods development evidence',
    'conditional':'Frozen development-only T4 order evidence','batch':'Frozen development-only T4 order evidence'}

def units(labels):
    regular=sorted(set(labels)-{'per_security'})
    if len(regular)!=83 or len(labels)!=84 or 'per_security' not in labels:
        raise ValueError('Incomplete V3 roster')
    phases=sorted(set(historic.FAMILIES)-{'individual'})
    if len(phases)!=15 or 'terminal' in phases:
        raise ValueError('Changed family roster')
    for label in regular:
        for mode in review.GROUPS:
            yield mode,label,''
        for phase in phases:
            yield 'classic',label,phase
    yield 'classic','per_security','individual'

def registered_names(plan):
    plan=plan['protocol']
    out={}
    for phase in historic.FAMILIES:
        schema=plan['stock_model'] if phase=='individual' else plan['families'][phase]
        out['classic',phase]={str(q):list(schema['arms']) for q in w.SHARES}
    # Use the same plan-to-arm mapping as the assessment producer. The empty book
    # allocates no order rows and contains no estimates or performance measures.
    for mode in review.GROUPS:
        out[mode,'']=review.build_panels(mode,[int(w.END[:4])-1],[],False)[1]
    return out

def expected_files(mode,names):
    keep={'orders-'+q+'-'+s+'.npz' for q in names for s in w.SIDES}
    if mode=='batch':
        keep.add('forecast.npz')
    return keep

def folder(unit):
    mode,label,phase=unit
    return historic.path(label,phase) if mode=='classic' else review.path(mode,label)

def receipts(db,plan):
    # Projection is intentionally restricted to identifiers, releases and support.
    data=db.execute("""select a.id,d.id,d.classification,json_extract(d.spec,'$.protocol.stage'),
        json_extract(d.spec,'$.protocol.cohort'),json_extract(d.spec,'$.protocol.mode'),
        json_extract(d.spec,'$.protocol.family'),json_extract(d.spec,'$.fit_identity'),
        coalesce(json_extract(d.spec,'$.protocol.releases'),json_array(json_extract(d.spec,'$.protocol.release'))),
        json_extract(a.result,'$.mode'),json_extract(a.result,'$.cohort'),json_extract(a.result,'$.phase'),
        json_extract(a.result,'$.rows'),json_extract(a.result,'$.eligible'),json_extract(a.result,'$.days'),
        json_extract(a.result,'$.files'),json_extract(a.result,'$.digest'),json_extract(a.result,'$.key'),
        json_extract(a.result,'$.attempt')
        from attempts a join designs d on a.design_id=d.id
        where a.status='completed' and d.stage='evaluation' and json_extract(d.spec,'$.protocol.target')='T4'
        and json_extract(d.spec,'$.protocol.cutoff_exclusive')=? and json_extract(d.spec,'$.protocol.design')=?
        and json_extract(d.spec,'$.plan')=? and json_extract(d.spec,'$.protocol.stage') in (?,?)
        order by a.id""",(w.END,v.NAME,plan,STAGES['classic'],STAGES['batch']))
    found={}
    for i,key,category,stage,owner,method,family,fit,releases,mode,label,phase,n,m,t,files,digest,actual,attempt in data:
        if (category!=CLASS or owner!=label or key!=actual or i!=attempt
            or stage!=STAGES.get(mode) or (method or 'classic')!=mode or phase!=family
            or not 0<=t<=m<=n or not digest or not fit or not files):
            raise ValueError('Invalid order verification receipt '+str(i))
        unit=(mode,label,phase or '')
        link=dict(id=key,fit=fit,forward=n,eligible=m,date_count=t,files=files,digest=digest,
                  releases=json.loads(releases))
        if unit in found and found[unit][1]!=link:
            raise ValueError('Inconsistent duplicate assessment '+str(unit))
        found.setdefault(unit,(i,link))
    return found

def check(unit,ref,names,grid,full=True):
    mode,label,phase=unit
    groups=review.GROUPS[mode] if mode in review.GROUPS else [phase]
    parents=[disk.complete(label,k) for k in groups]
    if (not all(parents) or parents!=ref['releases'] or parents[0]['design']!=ref['fit']
        or parents[0]['rows']!=ref['forward']
        or any((p['cutoff'],p['label'],p['group'])!=(w.END,label,k) for p,k in zip(parents,groups,strict=True))):
        raise ValueError('Changed training dependency '+str(unit))
    source=folder(unit)
    if storage.file_hash(source/'manifest.json')!=ref['digest']:
        raise ValueError('Changed report receipt '+str(unit))
    h=w.verify(source,ref['id'],all_files=False)
    expect=dict(fit=ref['fit'],cohort=label,mode=mode,forward=ref['forward'],eligible=ref['eligible'],
        date_count=ref['date_count'],calendar=grid,names=names,sides=list(w.SIDES),classification=CLASS,
        flags=list(score.FLAGS),coordinates=list(score.paired.COORDS),thresholds=score.RULE,metrics=list(review.cost.METRICS))
    if phase:
        expect.update(family=phase,quantities=list(w.SHARES))
    else:
        expect.update(policies=list(review.cost.POLICIES),plans=review.paths.UNIQUE,aliases=review.paths.ORDER.tolist())
    if (len(h['files'])!=ref['files'] or set(h['files'])!=expected_files(mode,names)
        or any(storage.digest(h.get(k))!=storage.digest(val) for k,val in expect.items())):
        raise ValueError('Different assessment identities, support or thresholds '+str(unit))
    if full:
        w.verify(source,ref['id'])
    return h

def catalog(meter,*,require_all=True,full=True):
    spec=v.plan()
    root=v.path('training','progress')
    q=progress.live(root/'queue.json')
    state=storage.read(v.path('training','grid.json'))
    grid=state['id']
    if grid!=storage.digest(state['months']):
        raise ValueError('Changed time grid')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        roster,_=progress.roster(db,q['trial'])
        found=receipts(db,storage.digest(spec))
    expected=set(units(roster))
    if set(found)-expected:
        raise ValueError('Unexpected cohort or phase')
    if require_all and set(found)!=expected:
        raise ValueError(f'Whole family required, {len(found)}/{len(expected)} available')
    names=registered_names(spec)
    links=[]
    for j,unit in enumerate(sorted(found)):
        if j%25==0:
            pressure.headroom(meter,1080)
            w.guard(meter)
        trial,r=found[unit]
        check(unit,r,names[unit[0],unit[2]],grid,full)
        links.append((unit,trial,r['digest'],r['fit']))
    return links,Counter(k[0] for k in expected),grid

def audit(full=True):
    meter=v.JobMeter()
    pressure.headroom(meter,1450)
    spec=v.register('Verify committed V3 assessment identities before reduction',CODE,
        files=full,scope='Declared T4 development parents only. No scoring, fit changes, test or account.')
    spec.update(fit_identity=spec['plan'],protocol_id=storage.digest(spec['protocol']))
    with study.track(w.scope(),'evaluation',spec,weight=.5) as task:
        if task.classification!=CLASS:
            raise ValueError('Unexpected exposure')
        links,expected,grid=catalog(meter,require_all=False,full=full)
        counts=Counter(item[0][0] for item in links)
        task.result=dict(new_fits=0,verified=dict(counts),expected=dict(expected),coverage_complete=counts==expected,
            inputs=storage.digest(links),calendar=grid,files_checked=full,attempt=task.attempt)
        w.emit('verified_assessments',**task.result)

if __name__=='__main__':
    audit()
