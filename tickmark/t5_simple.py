"""T5: price-only, small-account USD training supply. Never a broker execution claim."""
from collections import Counter,defaultdict
from typing import NamedTuple
from datetime import datetime,timedelta
from decimal import Decimal as D
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import argparse
import gzip
import time

from . import pipeline,storage,t5_v4_expand as ex,t5_v4_horizons as hz
from . import t5_simple_ledger as sim,t5_simple_pool as membership,t5_simple_sector as sector
from .layout import safe_child
from .resources import JobMeter

SCOPE='d61865051fc0e03c33e8ac7780a35263b48117cf374197216d1488798fff41ef'
PARENT=membership.PARENT
STOP=ex.STOP
NAMES=('holdings','reviews','labels','audit')
DIRECT=ex.TAGS
FIVE=timedelta(minutes=5)


EVENT_CLOCK = 't5-simple-event-asof-v2'


def _event_clock(event, close):
    """The resulting classification, including a negative check, has its own clock."""
    dates = [datetime.fromisoformat(event[k]) for k in ('known_at', 'available_at')
             if event and event.get(k)]
    if any(t.utcoffset() is None for t in dates):
        raise ValueError('Unzoned action evidence')
    # An absent daily proof is only established after the session has completed.
    return max(dates) if dates else close + FIVE


class _Day(NamedTuple):
    book: object
    block: str
    eligibility: dict
    mature: datetime
    prior: object

    def visible(self, at):
        # Carry the last observable snapshot until new evidence is available.
        # Never let the future outcome, including an unresolved check, gate features.
        if at < self.mature:
            return self.prior.visible(at) if self.prior else None
        return self.book


def ledgers(asset,days,book,opener,pool,px,events):
    """Keep economic outcomes for labels separate from the observable inventory."""
    history={}
    state=book
    block=''
    paid=set()
    rights={}
    prior=None
    for i,day in enumerate(days):
        clock,close=opener[day]
        eligibility=pool.lookup(clock,asset)
        if eligibility['status']!='in':
            return history,dict(at=clock.isoformat(),reason='pool_'+eligibility['status'],membership=eligibility)
        ev=events.get((asset,day))
        missing=ex.base._missing(px,day)
        evidence=_event_clock(ev,close) if ev or missing else clock
        if not i:
            # A pre-existing ex-date right never belongs to today's buyer.
            prior=_Day(book,'',eligibility,clock+sim.VISIBLE,None)
            if missing and (not ev or ev['status'] not in ('neutral','cash')):
                block='unresolved_opening_action'
        else:
            state=ex.base.t5_replay._fork(state)
            if missing and not ev:
                block=block or missing
            if ev:
                if ev['status']=='unresolved':
                    block=block or ev['reason']
                elif ev.get('category')=='special_cash':
                    block=block or 'special_distribution_needs_tax_class'
                elif not block:
                    sim.apply_day(state,asset,day,ev)
                    if ev['status']=='cash':
                        rights[day]=ev
        for right,ev in rights.items():
            stamp=ev.get('pay_at')
            if right not in paid and stamp and datetime.fromisoformat(stamp)<=clock:
                state.apply(dict(type='dividend_pay',id='pay-'+right,right_id='right-'+right))
                paid.add(right)
        prior=_Day(None if block else state,block,eligibility,max(clock,prior.mature,evidence),prior)
        history[day]=prior
    return history,None


def paired(snapshot,at,end,exits,opener):
    if not end or end<=at:
        return dict(reason='no_future_clock')
    day=str(end.date())
    if day not in snapshot:
        return dict(reason='pool_end_before_target')
    if snapshot[day].block:
        return dict(reason=snapshot[day].block)
    w0,wh=exits.get(at),exits.get(end)
    if not w0 or not wh:
        return dict(reason='missing_current_price' if not w0 else 'missing_exit_price')
    mature=max(end+sim.VISIBLE,opener[day][1]+FIVE,snapshot[day].mature)
    if str(mature.date())>=STOP:
        return dict(reason='immature')
    return dict(terminal=(end+sim.MIN).isoformat(),available_at=mature.isoformat(),
                pair_usd=wh['nav']-w0['nav'],nav_exit=wh['nav'])


def _ready_price(at,tape,sessions,asset):
    mark,ret,quote=sim.point(tape,sessions,asset,at)
    day=str(at.date())
    op=sessions[day][0]
    i=(at-op)//sim.MIN
    length=None
    if mark:
        j=(datetime.fromisoformat(mark['bar'])-op)//sim.MIN
        if i==30 and j>=1:
            bars,bad=tape[day][:2]
            if not bad[0] and bars[0,0]>0:
                ret=float(bars[j,3]/bars[0,0]-1)
        if ret is not None:
            length=j-max(0,i-31)+1
    return mark,ret,length,quote


def _review_label(asset,at,end,clock_gap,snapshots,points,exits,settle,sessions,events,route):
    day=str(at.date())
    if clock_gap=='no_next_session_in_delivery':
        return dict(reason='development_end')
    if end is None or not at<end or str(end.date())>=STOP:
        return dict(reason='no_horizon')
    target=str(end.date())
    if target not in snapshots:
        return dict(reason='pool_end_before_target')
    current=snapshots[day]
    if current.block or snapshots[target].block:
        return dict(reason=current.block or snapshots[target].block)
    if not exits.get(at) or not exits.get(end):
        return dict(reason='missing_current_price' if not exits.get(at) else 'missing_exit_price')
    info=max(sessions[target][1]+FIVE,snapshots[target].mature)
    ev=events.get((asset,target))
    if str(info.date())>=STOP:
        return dict(reason='immature')
    # Do not normalize a historical outcome with a NAV unavailable at review.
    book=current.book
    visible=current.visible(at)
    mark=points[at][0] if visible is not None and (
            visible is book or (visible.positions==book.positions and visible.basis==book.basis
            and visible.cash==book.cash and visible.dividends==book.dividends)) else None
    row=sim.evaluate(book,asset,at,end,exits[at],exits[end],points[at][3],points[end][3],
                     mark,settle,ev,info)
    if ev:
        row['event']=ev
    row.update(endpoint_sources=[route[d][0] for d in (day,target)])
    return row


def historical_support(task,calendar,clear):
    """Use independent USD history only where an interval and a matching permanent identity exist."""
    a,_,rows,raw,_,_=task
    derived={}
    history={}
    for day,(op,close,cash,split,tag,sha) in raw.items():
        if day not in calendar or not op or cash or split!=1:
            continue
        obs=((a,'Tiingo EOD','as_traded'),close,1.) if close else None
        history[day]=(None,op,obs,'',True)
        if not rows.get(day) or rows[day][1]!='source_ohlcv_basis_unconfirmed':
            continue
        q=rows[day][0][0]
        bounds=clear.get((q,a,a))
        if not bounds or not bounds[0]<=day<=bounds[1]:
            continue
        prior=rows[day][3]
        rows[day]=((q,op,obs,'',True),'as_traded',op,sha)
        derived[day]=(tag,sha,prior)
    return derived,history


def _cohort(task,env,market,nom):
    a,counts,write,oldpos,oldlab,transitions,keys=task
    parent,sessions,dates,ix,clocks,following,settle,t2,pool,events,key=env
    px,route,tape,daily,t3,points=market
    ori,day,group,score=nom
    start=sessions[day][0]
    hid=storage.digest([parent['t3_plan'],'candidate',a,ori,group])
    old=oldpos[hid]
    initial=parent['starting_cash']
    prior=px.get(ori[:10])
    raw=px.get(day)
    allowed=pool.lookup(start,a)
    if ex.base.t5_replay._time(ori)>=start:
        raise ValueError('Entry before nomination')
    item=dict(asset=a,sector=group,holding=hid,entry_session=day,nomination_at=ori,nomination_score=score,
              previous_entry_reason=old,entry_membership=allowed,execution='price_only')
    def skip(reason):
        counts['entry_gap.'+reason]+=1
        write('holdings',dict(item,reason=reason))
        return reason
    if allowed['status']!='in':
        return skip('pool_'+allowed['status'])
    if not raw or not raw[1]:
        return skip('no_verified_open')
    if not prior or not prior[2]:
        return skip('no_verified_prior')
    if raw[3]:
        ev=events.get((a,day))
        # A new position entered on the ex-date has no right to that day's dividend.
        if (_event_clock(ev,sessions[day][1])<=start
                and (not ev or ev['status'] not in ('neutral','cash'))):
            return skip('unresolved_opening_action')
    if day in tape:
        opening=float(tape[day][0][0,0])
        evidence=tape[day][2]
        gate='opening_minute'
    elif route[day][0] in DIRECT:
        opening=raw[1]
        evidence=route[day][1]
        gate='daily_open_proxy'
    else:
        return skip('no_open_price_evidence')
    book=sim.enter(a,start,initial,prior[2][1],opening)
    if book is None:
        return skip('buy_limit_or_cash')
    idx=ix[day]
    horizon=dates[idx:idx+8]
    due=clocks[horizon[4]][-1][0] if len(horizon)>4 else None
    item.update(reason='',entry_price_source=gate,origin_sources=[route[d][0] for d in (ori[:10],day)],
                opening_evidence=evidence,events=book.events,known_at=(start+sim.VISIBLE).isoformat(),
                shares=book.positions[a],basis=book.basis[a],cash=book.cash,
                fixed_exit=due.isoformat() if due else None)
    write('holdings',item)
    counts['holdings']+=1
    counts['entry.'+gate]+=1
    counts['entry_changed']+=int(bool(old))
    snapshots,cut=ledgers(a,horizon,book,sessions,pool,px,events)
    if cut and cut['at'][:10] in horizon[:7]:
        counts['stopped.'+cut['reason']]+=1
        write('audit',dict(holding=hid,event='stop',**cut))
    exits={}
    for day1,day_state in snapshots.items():
        daybook=day_state.book
        for at,_,_ in clocks[day1]:
            if at not in points:
                points[at]=_ready_price(at,tape,sessions,a)
            exits[at]=sim.liquidation(daybook,a,at,points[at][3],settle)
    for age,d in enumerate(horizon[:7],1):
        if d not in snapshots:
            break
        eligibility=snapshots[d].eligibility
        for at,end,clock_gap in clocks[d]:
            original=end
            short=clock_gap=='next_review_outside_session'
            if short:
                end=clocks[str(end.date())][-1][0]
            phase='no_schedule' if not due else 'early' if at<due else 'due' if at==due else 'extension_probe'
            sm=storage.digest([hid,at.isoformat()])
            before=oldlab.pop(sm,None)
            t2row=t2.lookup(at,group)
            if t2row and not t2row['available_at']<=at.isoformat()<t2row['end_at']:
                raise ValueError('Inadmissible industry forecast')
            mark,ret,length,quote=points[at]
            reasons=[]
            live=snapshots[d].visible(at)
            if live is None:
                reasons.append('state_unverified')
            if d not in daily:
                reasons.append('no_daily_history')
            if not mark:
                reasons.append('no_published_mark')
            if ret is None:
                reasons.append('no_intraday_return')
            if not t2row:
                reasons.append('no_sector_signal')
            if age>5:
                reasons.append('T3_seed_expired')
            qty=live.positions[a] if live else None
            inp=dict(sample=sm,holding=hid,at=at.isoformat(),asset=a,sector=group,
                     phase=phase,age=age,membership=eligibility,mark=mark,minute_return=ret,
                     observed_window_minutes=length,daily=daily.get(d),feature_gaps=reasons,
                     market_sector=t2row,t3_origin=ori,t3_at_entry=score,
                     H=qty,Q=qty,basis=live.basis[a] if live else None,cash=live.cash if live else None,
                     realized_ytd=live.realized_by_year.get(at.year,D(0)) if live else None,
                     dividend_rights=sum(live.dividends.values(),D(0)) if live else None,
                     pending_orders=0,fixed_exit=item['fixed_exit'])
            ex.renew(inp,t3.lookup(at,a,group))
            write('reviews',inp)
            counts['reviews']+=1
            counts['complete_inputs']+=int(not reasons)
            counts['t2_missing']+=int(not t2row)
            if t2row and t2row['run_id']==t2.audit['supplement_run']:
                counts['t2_patched']+=1
            counts['reviews.'+phase]+=1
            for r in reasons:
                counts['input_gap.'+r]+=1
            outcome=_review_label(a,at,end,clock_gap,snapshots,points,exits,settle,sessions,events,route)
            ok=outcome.get('pair_usd') is not None
            ready=bool(not reasons and outcome.get('five'))
            if ok:
                counts['paired']+=1
                counts['five_economic']+=int(outcome['five'])
            else:
                counts['label_gap.'+outcome['reason']]+=1
            if short:
                counts['short_clock']+=1
                counts['short_paired']+=int(ok)
                counts['short_ready']+=int(ready)
            if ready:
                if not short:
                    counts['H2_ready']+=1
                    keys['dates'].add(d)
                    keys['holds'].add(hid)
                    counts['ready.'+phase]+=1
                    counts['sector.'+group]+=1
                    if due and (due==at or due>=end):
                        counts['ready_fixed']+=1
                counts['all_ready']+=1
            flags=['capacity_ignored','price_only']
            if gate=='daily_open_proxy':
                flags.append(gate)
            for q,tag in ((quote,'current'),(points.get(end,(None,)*4)[3],'deferred')):
                if q and q['source']=='prior_mark_proxy':
                    flags.append(tag+'_mark_proxy')
            if end and str(end.date()) not in settle:
                flags.append('settlement_unobserved')
            if short:
                flags.append('short_day_last_review')
            if ok and any(t not in DIRECT for t in item['origin_sources']+outcome['endpoint_sources']):
                flags.append('indirect_scale')
            affected=[e for e in horizon[:age+1] if (a,e) in events and e in snapshots]
            for session in affected:
                event=events[a,session]
                if session!=day and event['status']=='cash':
                    flags.append('cash_right' if event['category']=='regular_cash' else 'unclassified_cash_tax_proxy')
            if ready and not short and len(flags)==2:
                counts['direct_ready']+=1
            for name in set(flags):
                if ready and not short:
                    counts['ready_flag.'+name]+=1
            out=dict(outcome,sample=sm,holding=hid,at=at.isoformat(),previous=before or 'new_entry',
                     rule='short_to_last' if short else 'H2',ready=ready,
                     requested_at=original.isoformat() if original else None,flags=sorted(set(flags)))
            for name,terminal in (('H1',following.get(at)),('H3',due)):
                item2=paired(snapshots,at,terminal,exits,sessions)
                if 'pair_usd' in item2:
                    item2['entry_price']=quote
                    item2['exit_price']=points[terminal][3]
                    if not reasons:
                        counts[name+'_ready']+=1
                out[name]=item2
            write('labels',out)
            groupout=('short_ready' if short else 'H2_ready') if ready else (
                'pair_missing_input' if ok else outcome['reason'])
            transitions[before or 'new_entry'][groupout]+=1
    return 'pool_end' if cut else ''

def _old(project,a,digest):
    path=safe_child(project.data,'T5','reconstruction',PARENT,'v4','assets',a)
    rec=storage.read(path/'receipt.json')
    if (rec['protocol']!=PARENT or storage.digest(rec)!=digest or
            any(storage.file_hash(path/n)!=rec['files'][n] for n in ('holdings.jsonl.gz','labels.jsonl.gz'))):
        raise ValueError('Wrong baseline partition')
    pos={row['holding']:row['reason'] for row in hz._read(path,'holdings')}
    labels={}
    for row in hz._read(path,'labels'):
        reason=row.get('reason') or ('ready' if row.get('five_ready') else 'paired_without_inputs')
        labels[row['sample']]=reason
    if len(labels)!=rec['counts'].get('reviews',0):
        raise ValueError('Duplicate baseline key')
    return pos,labels


def _init(env):
    global CTX
    CTX=env


def _build(tmp,task,pilot=False):
    start=time.monotonic()
    env,refs,clear=CTX
    parent,sessions,dates,ix,clocks,following,settle,t2,pool,events,key=env
    a,noms,rows,raw,sources,scores=task
    oldpos,oldlab=_old(pipeline.LAYOUT,a,refs[a])
    total=len(oldlab)
    counts,used,groups=Counter(),{},defaultdict(Counter)
    keys=defaultdict(set)
    if len(oldpos)!=len(noms):
        raise ValueError('Nomination universe changed')
    needed=set()
    for origin,day,_,_ in noms:
        needed.add(origin[:10])
        needed.update(dates[ix[day]:ix[day]+8])
    derived,independent=historical_support(task,sessions,clear)
    px,route,tape,daily=ex.anchors.project_asset(pipeline.LAYOUT.data,sessions,rows,raw,sources,a,needed,used,counts)
    if derived:
        route.update(derived)
        history=ex.inputs.completed_features(dates,independent)
        for d in derived:
            if d in history:
                daily[d]=history[d]
        for origin,session,_,_ in noms:
            d=origin[:10]
            if session in derived and d in independent and (d not in px or not px[d][2]):
                px[d]=independent[d]
                route[d]=(raw[d][4],raw[d][5])
    t3=ex.refresh.Panel(scores)
    points={}
    def write(name,row):
        if tmp:
            streams[name].write(storage.encode(row)+b'\n')
    with ExitStack() as stack:
        streams={}
        if tmp:
            for n in NAMES:
                streams[n]=stack.enter_context(gzip.GzipFile(filename=str(tmp/(n+'.jsonl.gz')),mode='wb',
                                                     compresslevel=2,mtime=0))
        status={}
        for nom in noms:
            counts['nominations']+=1
            reason=_cohort((a,counts,write,oldpos,oldlab,groups,keys),env,
                           (px,route,tape,daily,t3,points),nom)
            status[storage.digest([parent['t3_plan'],'candidate',a,nom[0],nom[2]])]=reason
            if pilot and counts['holdings']>=4:
                break
        if not pilot:
            for hid,why in oldpos.items():
                if not why and status[hid] and status[hid]!='pool_end':
                    counts['prior_entry_dropped.'+status[hid]]+=1
            path=safe_child(pipeline.LAYOUT.data,'T5','reconstruction',PARENT,'v4','assets',a)
            if oldlab:
                for row in hz._read(path,'labels'):
                    if row['sample'] not in oldlab:
                        continue
                    reason=status[row['holding']]
                    if not reason:
                        raise ValueError('Prior review missing without a reason')
                    prior=oldlab.pop(row['sample'])
                    groups[prior]['omitted.'+reason]+=1
                    write('audit',dict(sample=row['sample'],holding=row['holding'],at=row['at'],
                                       event='omitted',reason=reason,previous=prior))
            if oldlab or total!=sum(sum(x.values()) for k,x in groups.items() if k!='new_entry'):
                raise ValueError('Baseline coverage lost')
    result=dict(protocol=key,asset=a,counts=dict(counts),transitions=dict(groups),
                days=sorted(keys['dates']),ready_holdings=len(keys['holds']),elapsed=round(time.monotonic()-start,2))
    if tmp:
        storage.write(tmp/'sources.json',dict(used=used,route={d:route[d] for d in needed if d in route},
                      minutes={d:tape[d][2] for d in needed if d in tape}))
        result['files']={f.name:storage.file_hash(f) for f in tmp.iterdir()}
        storage.write(tmp/'receipt.json',result)
    return result


def _publish(task):
    key=CTX[0][-1]
    folder=safe_child(pipeline.LAYOUT.data,'T5','reconstruction',key,'simple','assets',task[0])
    storage.publish(folder,lambda tmp:_build(tmp,task))
    r=storage.read(folder/'receipt.json')
    if (r['protocol']!=key or r['asset']!=task[0] or set(r['files'])!={n+'.jsonl.gz' for n in NAMES}|{'sources.json'}
            or any(storage.file_hash(safe_child(folder,f))!=sha for f,sha in r['files'].items())):
        raise ValueError('Invalid small-account shard')
    return r


BOUNDARY='1dd9a9cdce1c6d2e2779b643104bee80b146dd7d3ba202ee95fb6d6641fb4ec5'
ISSUER='ee2323acab208fdba9a53a3294e50d0f27fb61d3443842a27bf1ab8b6205082c'


def verified_events(project,event_key):
    from . import t5_simple_events as actions
    evidence=actions.load(project,event_key)
    protocol=storage.read(project.path('training','development','t5','protocols',ISSUER,'protocol.json'))
    if (storage.digest(protocol)!=ISSUER or protocol['parent']!=event_key or protocol['audit']!=SCOPE or
            protocol['cutoff']!=STOP or protocol['scope']!='development' or protocol['formal_test'] or protocol['fit']):
        raise ValueError('Incorrect manual review scope')
    rows=storage.read(safe_child(project.data,'T5','reconstruction',ISSUER,'events','issuer.json'))
    if storage.digest(rows)!=protocol['rows']:
        raise ValueError('Changed issuer corroboration')
    for x in rows:
        row=evidence[x['asset'],x['session']]
        if (row['status']!='unresolved' or row['evidence']!=x['prior'] or row['ticker']!=x['ticker'] or
                x['currency']!='USD' or not x['declared']<x['session']<x['record_date']<x['pay_at']<STOP):
            raise ValueError('Unmatched dividend event')
        row.update(x,evidence=storage.digest(x))
    boundary=storage.read(project.path('training','development','t5','protocols',BOUNDARY,'protocol.json'))
    rows=storage.read(safe_child(project.data,'T5','reconstruction',BOUNDARY,'events','boundary.json'))
    if (storage.digest(boundary)!=BOUNDARY or boundary['parent']!=PARENT or boundary['review']!=SCOPE or
            boundary['cutoff']!=STOP or boundary['events']!=event_key or boundary['scope']!='development' or
            boundary['fit'] or boundary['formal_test'] or storage.digest(rows)!=boundary['rows'] or
            storage.file_hash(actions.__file__)!=boundary['source']):
        raise ValueError('Changed disclosure-boundary evidence')
    for row in rows:
        pair=row['asset'],row['session']
        if (pair in evidence or row['status']!='neutral' or row['pool']!='in' or
                row['amount']!='0' or row['ratio']!='1' or not row['session']<row['available_at']<STOP or
                storage.digest({k:v for k,v in row.items() if k!='evidence'})!=row['evidence']):
            raise ValueError('Invalid supplementary action review')
        evidence[pair]=row
    return evidence


def register(project,event_key):
    from . import t5_simple_events as actions
    scope=storage.read(project.path('training','development','t5','protocols',SCOPE,'protocol.json'))
    if (storage.digest(scope)!=SCOPE or scope['parent']!=PARENT or scope['cutoff']!=STOP or
            scope['scope']!='development' or scope['formal_test'] or scope['fit']):
        raise ValueError('Unregistered scope')
    parent,spec,orig,_=ex.register(project)
    path=safe_child(project.data,'T5','reconstruction',PARENT,'v4','manifest.json')
    if orig!=PARENT or storage.file_hash(path)!=scope['parent_manifest']:
        raise ValueError('Baseline changed')
    baseline=storage.read(path)
    event_rows=verified_events(project,event_key)
    code={m.__name__:storage.file_hash(m.__file__) for m in (actions,sim,sector,membership,sim.account)}
    config=dict(parent=PARENT,scope='development',cutoff=STOP,audit=SCOPE,target='T5',stage='V4-small-account',
                event_clock=EVENT_CLOCK,source=storage.file_hash(__file__),modules=code,event_key=event_key,issuer=ISSUER,boundary=BOUNDARY,
                events=storage.digest([[a,d,y] for (a,d),y in sorted(event_rows.items())]),
                t2=sector.binding(project,parent['t12_plan'],parent['sector_run']),pool=membership.binding(project),
                fit=False,formal_test=False,execution_admission=False,terms=sim.TERMS,
                execution='Price only, no participation limit or volume feature. No market-order intent or fill guarantee. Prior raw close x 1.10 buy limit and one-quarter sleeve retained. Use archived matched opening minute, otherwise independent USD opening proxy. At review use archived minute open or last published same-session close within 30 minutes. No price invention.',
                early='For unconfirmed daily units require a separate Tiingo USD raw archive with no cash or split in a verified neutral interval, same permanent identity and eligible 13F membership. Prior completed returns only.',
                calendar='New York regular session, +30 minute grid. H2 same next-session local time; separate last valid review on a shorter day; no next-session read after development. Preserve H1/H3 contrasts.',
                state='Stop at first effective pool exit including any interval crossing. One funded entry, USD cost incl fee. Annual positive net realized gain times .20. Cash rights pre-open only for overnight shares, ordinary .10 simulation; separate unidentified category proxy, exclude special/unresolved. Sales remain receivable until settlement.',
                features='No volume needed. Latest visible mark, intraday endpoints with observed elapsed minutes (first review shorter prefix), prior daily, original T3 then valid extension score and causal T2 supplement. Pending rights are not features.',
                evaluation='Keep prior failure reason for each identity. Compare coverage, never select by profit.')
    key=storage.digest(config)
    dest=project.path('training','development','t5','protocols',key)
    storage.publish(dest,lambda tmp:storage.write(tmp/'protocol.json',config))
    if storage.digest(storage.read(dest/'protocol.json'))!=key:
        raise ValueError('Changed simple protocol')
    return key,config,parent,spec,baseline,event_rows


def environment(project,key,config,parent,spec,baseline,events):
    (p,sessions,succ,_),args,counts=ex._prepare(project,parent,spec)
    t2=sector.load(project,p['t12_plan'],p['sector_run'],expected=config['t2'])
    pool=membership.load(project,expected=config['pool'])
    dates=sorted(sessions)
    ix={d:j for j,d in enumerate(dates)}
    clocks=defaultdict(list)
    grid=[]
    for day,at,end,gap in ex.base.clock_pairs(sessions,succ):
        clocks[day].append((at,end,gap))
        grid.append(at)
    env=(parent,sessions,dates,ix,clocks,dict(zip(grid,grid[1:])),ex.base.settlement_clocks(sessions),
           t2,pool,events,key)
    source=ex.inputs.protocol(project.data,'historical-daily',parent['daily'])
    clear=ex.anchors.hist._coverage(project.data,source,source['parts'])
    return (env,baseline['assets'],clear),args,counts


def run(project,event_key,workers=1,pilot=False):
    meter=JobMeter()
    key,config,parent,spec,baseline,events=register(project,event_key)
    print('registered',key,flush=True)
    ctx,args,counts=environment(project,key,config,parent,spec,baseline,events)
    _init(ctx)
    if pilot:
        for task in args:
            if not any(a==task[0] for (a,d) in events):
                continue
            pilot_result=_build(None,task,True)
            if pilot_result['counts'].get('holdings'):
                print('pilot',pilot_result['asset'],pilot_result['counts'],meter.snapshot(),flush=True)
                return
        raise ValueError('No verified pilot')
    assets,dates,transitions={},set(),defaultdict(Counter)
    with ExitStack() as stack:
        if workers==1:
            results=(_publish(x) for x in args)
        else:
            pool=stack.enter_context(ProcessPoolExecutor(max_workers=workers,initializer=_init,initargs=(ctx,)))
            jobs=[pool.submit(_publish,x) for x in args]
            results=(f.result() for f in jobs)
        for rec in results:
            info=rec['counts']
            counts.update(info)
            counts['assets_held']+=int(info.get('holdings',0)>0)
            counts['assets_ready']+=int(info.get('H2_ready',0)>0)
            counts['ready_holdings']+=rec['ready_holdings']
            dates.update(rec['days'])
            assets[rec['asset']]=storage.digest(rec)
            for reason,row in rec['transitions'].items():
                transitions[reason].update(row)
            if len(assets)%12==0:
                print('checked',len(assets),counts['reviews'],counts['H2_ready'],flush=True)
    old=baseline['counts']
    if (set(assets)!=set(baseline['assets']) or counts['positive_nominations']!=old['positive_nominations']
            or counts['nominations']+counts['outside_t5_calendar']!=counts['positive_nominations']
            or counts['nominations']!=counts['holdings']+sum(v for k,v in counts.items() if k.startswith('entry_gap.'))
            or counts['reviews']!=counts['paired']+sum(v for k,v in counts.items() if k.startswith('label_gap.'))
            or counts['H2_ready']+counts['short_ready']!=counts['all_ready']
            or counts['H2_ready']!=sum(v['H2_ready'] for v in transitions.values())
            or sum(sum(z.values()) for k,z in transitions.items() if k!='new_entry')!=old['reviews']):
        raise ValueError('Incomplete review delivery')
    for k,n in old.items():
        if k.startswith('label_gap.') and sum(transitions[k.split('.',1)[1]].values())!=n:
            raise ValueError('Original label reason mismatch')
    result=dict(protocol=key,parent=PARENT,event_clock=EVENT_CLOCK,counts=counts,transitions=transitions,first=min(dates),last=max(dates),
                ready_dates=len(dates),assets=assets,t2=ctx[0][7].audit,fit=False,formal_test=False,
                historical_proxy=True,execution_admission=False)
    dst=safe_child(project.data,'T5','reconstruction',key,'simple','manifest.json')
    if not dst.exists():
        storage.atomic_write(dst,result)
    if storage.digest(storage.read(dst))!=storage.digest(result):
        raise ValueError('Manifest mismatch')
    target=project.path('results','development','t5','preparation',key)
    storage.publish(target,lambda tmp:storage.write(tmp/'coverage.json',dict(result,resources=meter.snapshot())))
    released=storage.read(target/'coverage.json')
    resources=released.pop('resources')
    if storage.digest(released)!=storage.digest(result):
        raise ValueError('Receipts disagree')
    print(storage.encode(dict(key=key,counts=counts,resources=resources)).decode())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events',required=True)
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    run(pipeline.LAYOUT,args.events,args.workers,args.pilot)
