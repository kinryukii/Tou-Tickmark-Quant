"""Bounded T4 intraday projections for the funds as instruments. The equity holdings are separate views."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from contextlib import closing
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import gc,json,sqlite3
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (storage,study,t4_tech_etf_history as history,t4_tech_blocks as blocks,t4_tech_views as view,
               t4_tech_clock as clock,t4_tech_project as project,t4_tech_sources as source,
               t4_wide as w,t4_wide_bars as bars,t4_wide_frames as frames)
from .resources import JobMeter
from .t4_sector import single_writer
from .t4_research_ten_hooks import temporary
from tools import t4_tech_market as market,t4_tech_recover as fill

CODE=('t4_tech_etf_path','t4_tech_etf_history',*view.CODE,'t4_wide_frames','t4_wide_pack','t4_wide_bars')
ASSET='instruments'
POLICY=dict(history.PLAN,stage='same-order T4 path reconstruction on each instrument',instrument='ETF',
       source_rule='same regular-session, exact timestamp bars. Select the single best already-published source at +29 by count then the original fixed vendor priority.',
       daily_rule='unfiltered rank=1 sentinel, no 13F requirement on the funds. No prior changes or volume transfers across documented strategy breaks.',
       short_sessions='original 210 and 390 minute grids, terminal deadline end-7',
       exclusions='missing, invalid or unbounded minutes excluded explicitly, without replacement from another symbol or later date.')


def excluded(attempt,key):
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        result=db.execute("""SELECT a.result FROM attempts a JOIN designs d ON a.design_id=d.id
               WHERE a.id=? AND a.status='completed' AND json_extract(d.spec,'$.input.id')=?
               AND json_extract(d.spec,'$.protocol.target')='T4'""",(attempt,key)).fetchone()
    if not result:
        raise ValueError('Missing boundary audit')
    proof=json.loads(result[0])['records'][fill.LAST]
    if proof['status']!='Counter()' or proof['excluded'].get('outside_or_mixed',0)<1:
        raise ValueError('Do not exclude a physically admitted month')
    return dict(inspection=attempt,excluded=proof['excluded'],month=fill.LAST)


def prepare(daily,attempt,only=None):
    directory,info,day_spec=history.source(daily)
    base,original,_,recovery=fill.contract()
    if original!=info['market']:
        raise ValueError('Wrong market release')
    calendar=info['calendar']
    missing=market.gaps(base,original,calendar)
    months=sorted({d[:7] for d in calendar})
    if only:
        if only not in months:
            raise ValueError('No such pilot session')
        months=[only]
    receipts=[]
    sources=defaultdict(list)
    def add(key,kind,name,names):
        p=market.destination(key,kind,name)
        if key==original:
            v=market.verify(base,key,kind,name,names)
        elif key==recovery and kind=='months':
            v=fill.verified(base,key,name,names,full=False)
        else:
            raise ValueError('No such ETF delivery')
        receipts.append((key,kind,name,storage.file_hash(p/'manifest.json')))
        for s,f in v['observed'].items():
            months_seen={d[:7] for d in f['dates']}
            if not months_seen.intersection(months):
                continue
            vendor='syncster' if kind=='symbols' else 'finnhub_archive'
            for m in sorted(months_seen.intersection(months)):
                sources[m].append((s,p/(s+'.parquet'),f['sha'],bars.VENDORS.index(vendor)))
    for s in info['symbols']:
        add(original,'symbols',s,[s])
    rejected=None
    for m in months:
        if m not in missing:
            continue
        if market.destination(original,'months',m).is_dir():
            add(original,'months',m,missing[m])
        elif market.destination(recovery,'months',m).is_dir():
            add(recovery,'months',m,missing[m])
        elif m==fill.LAST:
            rejected=excluded(attempt,original)
        else:
            raise ValueError('Incomplete pre-cutoff ETF month '+m)
    upstream=dict(daily=daily,binding=day_spec['input']['binding'],calendar=storage.digest(calendar),
                 base=original,recovery=recovery,commitments=receipts,excluded=rejected,months=months)
    spec=dict(protocol=dict(POLICY,pilot=only),input=upstream,code=w.pipeline._implementation(*CODE))
    return spec,storage.digest(spec),directory,info,sources


@lru_cache(maxsize=5000)
def checked(file,sha,signature):
    if sha!=storage.file_hash(file) or view.signature(file)!=signature:
        raise ValueError('Physical fund file changed')
    reader=pq.ParquetFile(file)
    col=reader.schema.names.index('session')
    groups=[]
    for j in range(reader.num_row_groups):
        g=reader.metadata.row_group(j)
        st=g.column(col).statistics
        if not st or not st.has_min_max or st.num_values!=g.num_rows or not market.remote.EARLY<=st.min<=st.max<w.END:
            raise ValueError('Unproven symbol interval')
        groups.append((st.min,st.max))
    return groups


def read_file(file,source_hash,month,symbol):
    sig=view.signature(file)
    windows=checked(file,source_hash,sig)
    use=[j for j,(a,d) in enumerate(windows) if a[:7]<=month<=d[:7]]
    if not use:
        raise ValueError('Missing month partition')
    data=pq.ParquetFile(file).read_row_groups(use,columns=['asset','session','ts',*bars.BARS],use_threads=False)
    start=month+'-01'
    end=fill.NEXT(month)
    data=data.filter(pc.and_(pc.greater_equal(data['session'],start),pc.less(data['session'],end)))
    if (not len(data) or view.signature(file)!=sig or set(pc.unique(data['asset']).to_pylist())!={symbol}
        or not pc.all(pc.equal(data['session'],pc.strftime(data['ts'],format='%Y-%m-%d'))).as_py()):
        raise ValueError('Unmatched market timestamp or ETF')
    times=pc.cast(pc.cast(data['ts'],pa.timestamp('us',tz='UTC')),pa.int64()).to_numpy()
    if (np.diff(times)<0).any():
        raise ValueError('Unordered public symbol minutes')
    return times,np.column_stack([data[c].to_numpy() for c in bars.BARS])


def project_day(times,values,opened,closed,audit):
    a,d=map(datetime.fromisoformat,(opened,closed))
    length=int((d-a).total_seconds()//60)
    clock.width(length)
    op=int(a.timestamp())*1000000
    first,last=np.searchsorted(times,(op,int(d.timestamp())*1000000))
    if last<=first:
        return None
    delta=times[first:last]-op
    exact=delta%60000000==0
    audit['off_grid']+=int((~exact).sum())
    return bars.clean(values[first:last][exact],delta[exact]//60000000,length,audit)


def read_month(rows,entries,calendar,month,audit):
    lookup=defaultdict(list)
    for rid,v in rows.items():
        if v['day'][:7]!=month:
            raise ValueError('Mismatched ETF month')
        lookup[v['asset']].append((rid,v['day']))
    best={}
    for s,file,sha,vendor in entries:
        if s not in lookup:
            continue
        times,price=read_file(file,sha,month,s)
        for rid,d in lookup[s]:
            a=project_day(times,price,*calendar[d][:2],audit)
            quality=source.classify(a) if a is not None else None
            if quality is None:
                continue
            priority=(*quality,-vendor)
            if rid in best:
                audit['same_session_alternative']+=1
                if priority<=best[rid][0]:
                    continue
            first=int(np.flatnonzero(np.isfinite(a[:,4]))[0])
            best[rid]=(priority,dict(row=rid,vendor=vendor,first=first,tape=a.astype('<f8',copy=False).tobytes()))
    for rid in sorted(best,key=lambda r:(rows[r]['day'],rows[r]['asset'])):
        v=best[rid][1]
        audit[bars.VENDORS[v['vendor']]]+=1
        yield v


class History(frames.History):
    def __init__(self,calendar):
        super().__init__(calendar)
        self.segment={}

    def accept(self,info,vendor,tape,*,warm=False,audit=False):
        sym=info['asset']
        segment=info['quarter']
        if self.segment.get(sym)!=segment:
            for table in (self.records,self.last):
                for k in [key for key in table if key[0]==sym]:
                    del table[k]
            self.segment[sym]=segment
        return super().accept(info,vendor,tape,warm=warm,audit=audit)


def requests(directory,months):
    names={}
    current=None
    offset=0
    for batch in pq.ParquetFile(directory/'prior.parquet').iter_batches(batch_size=2048,use_threads=False):
        days=batch['day'].to_pylist()
        for i,day in enumerate(days):
            m=day[:7]
            if current!=m:
                if current in months:
                    yield current,names
                names={}
                current=m
            if m not in months:
                continue
            z={name:batch[name][i].as_py() for name in batch.schema.names}
            if z['rank']!=1 or z['sector']!=view.ETF+z['asset']:
                raise ValueError('ETF rank sentinel changed')
            names[offset+i]=dict(z,sector=ASSET,original_sector=z['sector'],groups=np.uint16(0),funds=np.uint64(0))
        offset+=len(batch)
    if current in months:
        yield current,names


def month(dest,key,m,timeline,entries,names,warm_from=None):
    audit=Counter()
    def archive(tape,source_id,ready,label,selected):
        if label!=m:
            raise ValueError('Incorrect month')
        return read_month(selected,entries,timeline.calendar,label,audit)
    with (temporary(project,'archive',archive),temporary(project,'PARENT',ASSET),
          temporary(project,'np',blocks.Writer(names)),
          temporary(project.pack.orders,'_plans',project.adjusted_plans(project.pack.orders._plans))):
        project.project_month(dest,storage.digest([key,m]),m,timeline,None,None,None,names,warm_from=warm_from)
    return audit


def index(dest,key,spec,metadata,commits):
    calendar=metadata['calendar']
    months=spec['input']['months']
    frames0=[]
    total=Counter()
    for j,m in enumerate(months):
        directory=w.path('training','projections',key,m)
        info=w.verify(directory,storage.digest([key,m]))
        if (info['month']!=m or info['clock']!=clock.POLICY or
            storage.file_hash(directory/'manifest.json')!=commits[m]):
            raise ValueError('Month substitution')
        total.update(info['coverage'])
        n=info['coverage'].get('days',0)
        if not n:
            continue
        with np.load(directory/'index.npz',allow_pickle=False) as f:
            a=np.zeros(n,view.SCHEMA)
            for k in ('day','row','rank'):
                a[k]=f[k]
            a['has_daily']=np.isfinite(f['daily']).all(axis=1)
            a['sector']=f['original_sector']
            a['which'],a['month'],a['pos']=2,j,np.arange(n)
            if (not np.array_equal(np.char.add(view.ETF,f['asset']),a['sector']) or np.any(a['rank']!=1)
                or np.any(a['day']<0) or np.any(a['day']>=len(calendar))):
                raise ValueError('Confused instrument and member universe')
            frames0.append(a)
    x=np.concatenate(frames0)
    if (np.any(np.diff(x['day'])<0) or np.any(np.diff(x['row'])<=0) or
        sum(v['plans'] for v in metadata['counts'].values())!=total['roster'] or
        len(x)!=total['days'] or len(x)+total['absent']+total['not_at_first']!=total['roster']):
        raise ValueError('Fund order coverage mismatch')
    reference=SimpleNamespace(days=sorted(calendar),months=months,symbols=metadata['symbols'])
    count=view.coverage(x,[view.ETF+s for s in metadata['symbols']],reference)
    if sum(v['days'] for v in count.values())!=len(x):
        raise ValueError('Unregistered ETF')
    np.save(dest/'order.npy',x,allow_pickle=False)
    storage.write(dest/'spec.json',spec)
    w.seal(dest,key,coverage=count,total=total,symbols=metadata['symbols'],rows=len(x),months=commits,clock=clock.POLICY)


def reference(key):
    folder=view.index_location(key)
    support=w.verify(folder,key)
    spec=storage.read(folder/'spec.json')
    data=spec['input']
    reject=data['excluded']
    check,actual,directory,info,entries=prepare(data['daily'],reject['inspection'] if reject else None)
    if (actual!=key or storage.digest(spec)!=key or support['clock']!=clock.POLICY or
        set(support['months'])!=set(data['months']) or spec['protocol']['pilot']):
        raise ValueError('Missing historical ETF projection')
    ref=SimpleNamespace(tape_key=key,tape=dict(daily=directory.name),
         days=tuple(sorted(info['calendar'])),calendar=info['calendar'],months=data['months'],
         prior=(directory,info),first_minute=clock.FIRST,hashes=support['months'],symbols=info['symbols'],
         projections=[None,None,key],commits_by_grid=[None,None,support['months']],
         read_etf=lambda m,rows:read_month(rows,entries[m],info['calendar'],m,Counter()))
    return ref,support,data['binding']


def execute(daily,proof,only=None):
    spec,key,directory,info,entries=prepare(daily,proof,only)
    meter=JobMeter()
    months=spec['input']['months']
    root=view.index_location(key)
    path=lambda m:w.path('training','projections',key,m)
    with study.track(w.scope(),'fit',spec) as trial,single_writer(w.path('training','locks',key,'project')):
        w.emit('fund_project',attempt=trial.attempt,key=key,pilot=only,months=len(months))
        timeline=History(info['calendar'])
        if only:
            with TemporaryDirectory(dir=w.path('training','progress'),prefix='.fund-check-') as t:
                m,names=next(requests(directory,{only}))
                audit=month(Path(t),key,m,timeline,entries[m],names)
                p=w.verify(Path(t),storage.digest([key,m]))
                if p['coverage']['days']<1 or not p['coverage']['audits']:
                    raise ValueError('Empty verification month')
                trial.result=dict(new_fits=0,new_bytes=0,checks=audit,coverage=p['coverage'],
                                  resources=w.guard(meter),month=m)
                w.emit('instrument_check',attempt=trial.attempt,**trial.result)
            return
        pending=[m for m in months if not path(m).is_dir()]
        new=0
        if pending:
            dates=sorted(info['calendar'])
            first=next(i for i,d in enumerate(dates) if d[:7]==pending[0])
            cut=dates[max(0,first-20)]
            needed={d[:7] for d in dates if cut<=d and d[:7]<=pending[-1]}
            for i,(m,names) in enumerate(requests(directory,needed)):
                w.guard(meter)
                if m not in pending:
                    month(None,key,m,timeline,entries[m],names,cut)
                    continue
                if not storage.publish(path(m),lambda target:month(target,key,m,timeline,entries[m],names)):
                    raise ValueError('Duplicate ETF month')
                new+=storage.tree_bytes(path(m))
                if i%10==0:
                    gc.collect()
                    w.emit('instrument_progress',month=m,done=i+1,added=new,seconds=round(w.guard(meter)['elapsed_s']))
        commits={m:storage.file_hash(path(m)/'manifest.json') for m in months}
        if storage.publish(root,lambda tmp:index(tmp,key,spec,info,commits)):
            new+=storage.tree_bytes(root)
        receipt=w.verify(root,key)
        if receipt['months']!=commits:
            raise ValueError('Projection receipts changed')
        trial.result=dict(index=key,coverage=receipt['coverage'],total=receipt['total'],new_fits=0,
                          new_bytes=new,resources=w.guard(meter))
        w.emit('instrument_end',attempt=trial.attempt,index=key,added=new,coverage=receipt['total'])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('daily')
    p.add_argument('proof',type=int)
    p.add_argument('--pilot')
    a=p.parse_args()
    execute(a.daily,a.proof,a.pilot)
