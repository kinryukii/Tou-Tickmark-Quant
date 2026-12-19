"""Read-only time projections. No prices, returns, labels, scores or validation selections."""
from collections import defaultdict
from contextlib import closing
import json,sqlite3,time
from statistics import median

def bucket(label):
    if label.startswith('etf_'):return 'etf'
    if label.startswith('hold_'):return 'member'
    if label.startswith('XL'):return 'sector'
    return 'theme'
from tickmark import t4_wide as w,t4_v3 as v,storage,t4_v3_queue as queue

def recorded_name(group,name,sector,theme,scope):
    # The previous technology study labelled every theme XLK in by_sector.
    # The signed input projection, not a matching row count, identifies the theme.
    if theme is not None:
        if (name is None and group==sector=='XLK' and scope=='technology-open30-v1'
            and isinstance(theme,str) and theme):
            return theme
        return None
    return group if name==group else None

def reference(db,sql,details=None):
    d=defaultdict(dict)
    for i,k,secs,s,mem,name,sector,theme,scope in db.execute("""select a.id,json_extract(d.spec,'$.protocol.family'),round((julianday(a.ended)-julianday(a.started))*86400,1),json_extract(a.result,'$.by_sector'),json_extract(a.result,'$.resources.job_peak_commit_bytes'),
           json_extract(d.spec,'$.input.projection.name'),json_extract(d.spec,'$.input.projection.sector'),
           json_extract(d.spec,'$.input.projection.theme'),json_extract(d.spec,'$.input.projection.scope')"""+sql+""" and a.status='completed' and json_extract(d.spec,'$.protocol.opening.version')='technology-open30-v1' and json_extract(d.spec,'$.protocol.stage')='fit and emit precommitted T4 policy forecasts' and json_extract(d.spec,'$.input.scope')='full' and a.id<3600 order by a.id"""):
     if not s:continue
     sectors=json.loads(s)
     if len(sectors)!=1:continue
     key,z=next(iter(sectors.items()))
     key=recorded_name(key,name,sector,theme,scope)
     if not key:continue
     if not z.get('new_fits') or not z.get('forward_stock_days'):continue
     if (key,z['forward_stock_days']) in d[k]:raise ValueError('Ambiguous historical timing identity')
     d[k][(key,z['forward_stock_days'])]=(int(z['forward_stock_days']),float(secs),int(z['new_fits']),int(z.get('new_training_blocks',0)))
     if details is not None:
         details[k,key,z['forward_stock_days']]=(i,mem)
    return d

def fold_count(first,stop,warm,step):
    if not (0<=first<stop and warm>0 and step>0):
        raise ValueError('Invalid registered range')
    return len(range(first+warm,stop,step))+1

def clocks(db,sql):
    # Read the immutable input range of each actual compatibility design.
    # A group can start or stop far from the overall sample endpoints.
    return {key:(label,k,fold_count(first,end,warm,step)) for key,label,k,first,end,warm,step in db.execute("""
        select distinct d.id,json_extract(d.spec,'$.protocol.cohort'),json_extract(d.spec,'$.protocol.family'),
        json_extract(d.spec,'$.input.first'),json_extract(d.spec,'$.input.stop'),
        coalesce(json_extract(d.spec,'$.protocol.rule.first'),30),json_extract(d.spec,'$.protocol.rule.step')
        """+sql+""" and json_extract(d.spec,'$.protocol.design')=?
        and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
        and json_extract(d.spec,'$.protocol.family') not in ('terminal','individual')
        and json_extract(d.spec,'$.protocol.rule.step')>0 and json_extract(d.spec,'$.input.stop')>json_extract(d.spec,'$.input.first')""",(v.NAME,))}

def recent_clock(entries,k,total):
    # Months before admission can be empty or have fallback rows. Keep their cost
    # in elapsed time, but never extrapolate those milliseconds over active months.
    trained=[x[0] for x in entries if x[2] and x[0] and x[0]>0]
    if not trained:
        return None,None,0
    count=len(entries)
    if total<=count:
        raise ValueError('No outstanding clock')
    if k=='backward':
        rate=median(trained[-3:])
        pending=sum(rate*(1+max(0,i-count+2)/max(1,count)) for i in range(count,total))
    else:
        active=[x[0] for x in entries[-12:] if x[2] and x[0] and x[0]>0]
        if not active:
            return None,None,len(trained)
        rate=median(active)
        pending=(total-count)*rate
    return rate,pending,len(trained)

def bounds(hours,slots,backward=3,trees=3,sequence=2):
    if min(slots,backward,trees,sequence)<=0:
        raise ValueError('Empty computing pool')
    neural=sum(hours[k] for k in queue.NEURAL)
    resources=dict(pool=sum(hours.values())/slots,backward=hours['backward']/backward,
        trees=hours['denseforest']/trees,neural=neural/sequence,terminal=hours['terminal'])
    a=max(resources.values())
    return ({k:round(x,1) for k,x in resources.items()},
            [round(.82*a),round(1.55*a+hours['terminal'])])

def partial_seconds(rate,pending,trained,started,modified,now):
    # Count part of a long running fold only after this live attempt wrote a checkpoint.
    if not rate or pending is None or trained<3 or not started or modified<started or modified>=now:
        return 0.
    return min(now-modified,.9*min(rate,pending))

def reference_name(label):
    if label.startswith('etf_'):return label.rsplit('_',1)[0]
    return label

def calibrates(x,ref):
    return bool(x.get('done') and ref and x['rows']==ref[0] and ref[1]>20
                and x['fits']==ref[2] and x['origins']==ref[3])

def observe(root,ranges=None,live_start=None,references=None):
    status={}
    for p in root.glob('*/*'):
        if not p.is_dir(): continue
        k=p.name
        if k not in queue.PRIORITY: continue
        label=p.parent.name
        if (p/'complete.json').is_file():
            a=storage.read(p/'complete.json')
            if a['cutoff']!=w.END or a['label']!=label or a['group']!=k:
                raise ValueError('Different V3 release')
            status[label,k]=dict(done=True,work=1.,seconds=0.,origins=a['origins'],rows=a['rows'],
                                fits=a['fits'],design=a['design'])
            # Never open the fold ledger for a release that cannot contribute a
            # measured timing ratio. Terminal durations come from the registry.
            if references is not None:
                ref=references.get(k,{}).get((reference_name(label),a['rows']))
                if not calibrates(status[label,k],ref):continue
        path=p/'fits.db'
        if not path.is_file() or k=='terminal':continue
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
            if not db.execute("select 1 from sqlite_master where type='table' and name='fit'").fetchone():continue
            if (label,k) in status:
                status[label,k]['seconds']=sum(sec or 0 for sec, in db.execute(
                    "select json_extract(item,'$.seconds') from fit order by i"))
                continue
            entries=list(db.execute("""select json_extract(item,'$.seconds'),json_extract(item,'$.forward'),
                        json_extract(item,'$.fits'),json_extract(item,'$.terminal'),json_extract(item,'$.key') from fit order by i"""))
        if not entries:continue
        elapsed=sum(x[0] or 0 for x in entries)
        count=len(entries)
        if k in ('individual','terminal'):continue
        if ranges is None:
            if label.startswith('etf_'):continue
            total=fold_count(0,3113,30,252 if k=='backward' else 20)
        else:
            if entries[0][4] not in ranges:continue
            name,family,total=ranges[entries[0][4]]
            if name!=label or family!=k or any(row[4]!=entries[0][4] for row in entries):
                raise ValueError('Mixed compatibility clocks')
        if count>total:
            raise ValueError('More origins than the declared range')
        if count==total:continue
        rate,pending,trained=recent_clock(entries,k,total)
        partial=partial_seconds(rate,pending,trained,(live_start or {}).get(entries[0][4]),path.stat().st_mtime,time.time())
        work=(elapsed+partial)/(elapsed+pending) if elapsed and pending is not None else 0.
        if partial:
            pending-=partial
            elapsed+=partial
        status[label,k]=dict(done=False,work=work,trained=trained,
                  seconds=elapsed,origins=count,rows=sum(x[1] for x in entries),fits=sum(x[2] for x in entries),
                  remaining=pending,total=total,rate=rate)
    return status

def occupancy(records,present,now,seconds=3600):
    """Use completed attempt intervals plus the latest live owner of each current chain."""
    if not 0<seconds<=86400:
        raise ValueError('Invalid training clock')
    start=now-seconds
    eligible={}
    spans=defaultdict(list)
    for ident,label,k,begin,end in records:
        unit=label,k
        if not begin or begin>now or k not in queue.PRIORITY:
            continue
        if end is None:
            if unit in present and ident>eligible.get(unit,(-1,0))[0]:
                eligible[unit]=ident,begin
            continue
        if end>start and end>begin:
            spans[unit].append((max(start,begin),min(now,end)))
    for unit,(_,begin) in eligible.items():
        spans[unit].append((max(start,begin),now))
    loads=dict(slots=0.,backward=0.,trees=0.,sequence=0.)
    for (_,k),intervals in spans.items():
        last=start
        weight=0
        for left,right in sorted(intervals):
            weight+=max(0,right-max(last,left))
            last=max(last,right)
        loads['slots']+=weight/seconds
        if k=='backward':loads['backward']+=weight/seconds
        if k=='denseforest':loads['trees']+=weight/seconds
        if k in queue.NEURAL:loads['sequence']+=weight/seconds
    return {k:round(n,3) for k,n in loads.items()}

def recent_resource(hours,records,present,now):
    # Count only V3 compatibility training wall time. Benchmarks and assessments never
    # increase apparent training capacity. A rolling estimate is not used to launch work.
    seen=occupancy(records,present,now)
    if seen['slots']<1:
        return None
    # When a family restarts near a handoff, avoid treating minutes of startup as
    # a permanent single partial slot. Report both observed and modeled slots.
    n=seen['slots']
    limits=dict(slots=n,backward=min(n,max(1.,seen['backward'])),
        trees=min(n,max(1.,seen['trees'])),sequence=min(n,max(1.,seen['sequence'])))
    clock,band=bounds(hours,**limits)
    return dict(seconds=3600,observed=seen,pool=limits,hours_if_full=clock,estimated_wall_hours=band)

def work_partitions(prior,observed,total_hours):
    """A cost revision for one type of cohort must not count as completed work.

    Weights are calibrated with a single multiplier within each family and type.
    Measure their progress separately, then compare two readings at the same
    set of costs. These are timing observations only, never a training input.
    """
    parts={}
    scale=total_hours/(sum(prior.values()) or 1.)
    for label,weight in prior.items():
        if not weight:
            continue
        x=observed.get(label,{}).get('work',0.)
        if weight<0 or not 0<=x<=1:
            raise ValueError('Invalid group cost or progress')
        p=parts.setdefault(bucket(label),[0.,0.])
        p[0]+=weight
        p[1]+=weight*x
    return {b:[round(done/amount,7),round(amount*scale,6)] for b,(amount,done) in parts.items()}

def project(verbose=False):
    from tools.t4_v3_progress import live,roster
    q=live(v.path('training','progress','queue.json'))
    sql=""" from attempts a join designs d on d.id=a.design_id where json_extract(d.spec,'$.protocol.target')='T4'
            and json_extract(d.spec,'$.protocol.cutoff_exclusive')='2026-01-01' """
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        sizes,slots=roster(db,q['trial'])
        old=reference(db,sql)
        ranges=clocks(db,sql)
        current=dict(db.execute("""select d.id,round((julianday(a.ended)-julianday(a.started))*86400,2) """+
             sql+""" and a.status='completed' and a.id>3600 and json_extract(d.spec,'$.protocol.design')=?
                and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
                and json_extract(a.result,'$.new_fits')>0 and json_extract(a.result,'$.complete')=1""",(v.NAME,)))
        live_start=dict(db.execute("""select d.id,max(cast(strftime('%s',a.started) as integer)) """+sql+"""
                and a.status='started' and json_extract(d.spec,'$.protocol.design')=?
                and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
                group by d.id""",(v.NAME,)))
        now=int(time.time())
        measured=list(db.execute("""select a.id,json_extract(d.spec,'$.protocol.cohort'),
                 json_extract(d.spec,'$.protocol.family'),cast(strftime('%s',a.started) as integer),
                 cast(strftime('%s',a.ended) as integer) """+sql+"""
              and json_extract(d.spec,'$.protocol.design')=?
              and json_extract(d.spec,'$.protocol.stage')='V3 compatibility forward training'
              and (a.status='started' or (a.status='completed'
                   and cast(strftime('%s',a.ended) as integer)>?))""",(v.NAME,now-3600)))
    status=observe(v.path('training','models'),ranges,live_start,old)
    hours,totals,done={},0,0
    drivers={}
    sectors=sum(n for label,n in sizes.items() if label!='per_security')
    for k in queue.PRIORITY:
        group={l:r for (l,j),r in status.items() if j==k}
        labels=[label for label in sizes if (label=='per_security')==(k=='individual')]
        n=sum(x['done'] for x in group.values())
        if k=='terminal':
            # Use observed cost per admitted security-day. This phase is restricted to one slot.
            series=[(sizes[l],current[a['design']]) for l,a in group.items() if a['done'] and a['design'] in current and sizes[l]>0]
            unit=sum(y for _,y in series)/max(1,sum(x for x,_ in series)) if series else .022
            full=sectors*unit+len(labels)*4.
            prior={l:unit*sizes[l]+4. for l in labels}
            ratio=1.;real=len(series)
        else:
            sample=old[k]
            # With partial prior coverage use an aggregate exposure adjustment for the missing cohort sizes.
            full=sum(t for rows,t,fits,logs in sample.values())*max(1.,sum(sizes[l] for l in labels)/max(1,sum(x[0] for x in sample.values())))
            prior={}
            ratios=defaultdict(list)
            for l in labels:
                alias=reference_name(l)
                h=group.get(l,{})
                ref=sample.get((alias,h.get('rows') if h.get('done') else sizes[l]))
                if not ref:
                    choices=[u for (nm,count),u in sample.items() if nm==alias and abs(count-sizes[l])<=max(180,.04*sizes[l])]
                    ref=min(choices,key=lambda u:abs(u[0]-sizes[l])) if choices else None
                if ref:
                    prior[l]=ref[1]
                    if calibrates(h,ref) and h['seconds']>0:
                        ratios[bucket(l)].append(h['seconds']/ref[1])
                    elif k in queue.LARGE and h.get('trained',0)>=(8 if k=='backward' else 40) and h.get('remaining') is not None and not h.get('done') and h['total']==ref[3] and ref[1]>3000:
                        ratios[bucket(l)].append((h['seconds']+h['remaining'])/ref[1])
                else:
                    prior[l]=full*(sizes[l]+500)**.82/sum((sizes[z]+500)**.82 for z in labels)
            real=sum(map(len,ratios.values()))
            # Never transfer a sector gain blindly to ETFs, constituents and themes.
            denom=sum(prior.values()) or 1.
            for l in prior:
                r=ratios.get(bucket(l))
                scale=max(.2,min(2.25,median(r))) if r else 1.
                prior[l]*=scale
            ratio=sum(prior.values())/denom
        den=sum(prior.values()) or 1.
        fraction=sum(prior[l]*a['work'] for l,a in group.items())/den
        hours[k]=max(0.,full*ratio*(1.-fraction)/3600)
        totals+=full*ratio
        done+=full*ratio*fraction
        drivers[k]=dict(remaining_h=round(hours[k],2),finished=n,total=len(labels),weight=round(fraction,4),
                        scale=round(ratio,3),samples=real,
                        partitions=work_partitions(prior,group,full*ratio/3600))
        if verbose:
            print(k,n,len(labels),round(fraction*100,2),'%',round(hours[k],2),'h',round(ratio,3),real)
    resources,band=bounds(hours,slots)
    active=[k for (_,k),x in status.items() if not x['done']]
    parallel=dict(slots=max(slots,len(active)),backward=max(3,active.count('backward')),
        trees=max(3,active.count('denseforest')),sequence=max(2,sum(k in queue.NEURAL for k in active)))
    live_resources,live_band=bounds(hours,**parallel)
    recent=recent_resource(hours,measured,{lk for lk,r in status.items() if not r['done']},now)
    # Oversubscription, overlapping tails, temperature, small cohorts and late queue serialization are uncertain.
    # Planning band, not an interval inferred from independent benchmark trials.
    return dict(queue=q['trial'],recent=recent,progress=round(100*done/totals,2),worker_hours=round(sum(hours.values()),1),
                hours_if_full=resources,estimated_wall_hours=band,
                sustained=dict(pool=parallel,hours_if_full=live_resources,estimated_wall_hours=live_band),
                details=drivers,active=[(l,k,x['origins'],x['total'],round(x['remaining']/60,1) if x['remaining'] is not None else None) for (l,k),x in status.items() if not x['done']])

if __name__=='__main__':
    result=project(True)
    result.pop('details')
    print(result)
