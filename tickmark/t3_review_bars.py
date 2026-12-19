"""One intraday projection for historical sector and fine-industry development fits."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from datetime import datetime,timedelta
import hashlib
import json
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (data,labels,storage,study,t3_deep as deep,t3_early_market as early,
               t3_long_inputs as li,t3_history_minutes as hm,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter
from tools import t3_fund_minutes as funds,t3_fund_blocks as blocks

NAME='review-bars'
SLOTS=tuple(range(30,390,30))
NAMES=('path_since_open','previous_session_relative_cumulative_reported_volume','excess_path')
RULES=dict(li.PLAN,design=NAME,stage='observed minutes and review entry anchors only',
   source=hm.RULE,volume='sum of valid observed minute volumes from the same RTH open to strictly before review',
   coverage='carry coverage and lag, no fill of absent minutes. Exclude duplicated or invalid prints',
   instruments='previous close candidates and their ETF anchors, keep prior session for volume',
   first=funds.EARLY,filenames='physical UTC and session row-group bounds on all inputs before data or hash',
   priority='shared vendor order, then file ordinal; supplemental syncster precedes public monthly overlap',
   supplemental='published ETF receipts with verified origin and content only',
   alignment='all share volume and prices from the same vendor and same instrument, no venue splicing')
SCHEMA=pa.schema([('asset',pa.string()),('day',pa.string()),('slot',pa.int16()),('feed',pa.int8()),
         ('choice',pa.int32()),('path',pa.float64()),('last',pa.float64()),('cum',pa.float64()),
         ('observed',pa.int16()),('lag',pa.int16()),('entry',pa.float64())])


class Day(hm._Day):
    """Reuse timestamp and executable-open rules. The one additional series is accumulated RTH shares."""
    def __init__(self,duration):
        super().__init__(duration)
        self.shares=np.zeros(duration)

    def add(self,offset,op,close,volume):
        invalid,conflicts=super().add(offset,op,close,volume)
        valid=(np.isfinite(op)&np.isfinite(close)&np.isfinite(volume)&(op>0)&(close>0)&
               (volume>=0)&(volume==np.floor(volume)))
        self.shares[offset[valid]]=volume[valid]
        self.shares[self.conflicted]=0
        return invalid,conflicts

    def values(self,asset,day,source,choice,opened):
        total=self.shares.cumsum()
        observed=(self.seen & ~self.conflicted).cumsum()
        for a,d,k,s,priority,_,path,last,stamp,entry in self.emit(source,asset,day,opened,choice):
            age=k-int((labels.timestamp(stamp)-opened).total_seconds()//60)
            if age<0 or age>=k:
                raise ValueError('Non-causal minute')
            yield (a,d,k,priority,choice,path,last,float(total[k-1]),int(observed[k-1]),age,entry)


def physical(f,*,stream=None):
    p=pq.ParquetFile(f if stream is None else stream)
    schema=p.schema_arrow
    key=next((k for k in ('holding_cusip','cusip','asset') if k in schema.names),None)
    if (not key or not {'session','ts','open','close','volume'}<=set(schema.names)
         or getattr(schema.field('ts').type,'tz',None)!='UTC'
         or key!='asset' and 'source' not in schema.names
         or key=='holding_cusip' and 'traded_cusip' not in schema.names):
        raise ValueError('Unbounded historical columns '+f.name)
    bounds=[]
    for i in range(p.num_row_groups):
        rg=p.metadata.row_group(i)
        if not rg.num_rows:
            continue
        for k in ('ts','session'):
            st=rg.column(p.schema.names.index(k)).statistics
            if not st or not st.has_min_max or st.num_values!=rg.num_rows:
                raise ValueError('Unverified minute time statistics '+f.name)
            lo,hi=(str(v)[:10] for v in (st.min,st.max))
            if not early.LOWER<=lo<=hi<li.END:
                raise ValueError('Refused post-cutoff or unrelated partition')
            bounds.append((lo,hi))
    return (min(x[0] for x in bounds),max(x[1] for x in bounds),key) if bounds else (None,None,key)


def archive(layout):
    base={r[0]:r for r in hm.inventory(layout.data,li.END)}
    root=safe_child(layout.data,'历史扩展')
    for q in sorted(root.iterdir()):
        if not re.fullmatch('201[3-9]Q[1-4]',q.name) or not '2013Q2'<=q.name<='2019Q3':
            continue
        for sub in ((),('独立来源补充',)):
            for f in sorted(safe_child(root,q.name,'美股分钟线',*sub).glob('*.parquet')):
                f=safe_child(root,*f.relative_to(root).parts)
                if not re.fullmatch(r'201[3-9]-(0[1-9]|1[0-2])',f.stem) or not '2013-08'<=f.stem<='2019-11' or f in base:
                    continue
                lo,hi,key=physical(f)
                if lo and hi>=funds.EARLY:
                    stat=f.stat()
                    base[f]=(f,None,lo,hi,key,None,stat.st_size,stat.st_mtime_ns)
    if any('moomoo' in str(f).lower() or r[3]>=li.END for f,r in base.items()):
        raise ValueError('Outside the study')
    return [base[f] for f in sorted(base, key=lambda p: (hm.history.is_supplement(p), p))]


def extra(layout,mode):
    records=[]
    def append(p,s,feed,m):
        lo,hi,key=physical(p)
        if key!='asset' or m['first']!=lo or m['last']!=hi or not funds.EARLY<=lo<=hi<li.END:
            raise ValueError('Supplemental bounds mismatch')
        st=p.stat()
        records.append((p,s,lo,hi,feed,m['sha256'],st.st_size,st.st_mtime_ns))
    base=funds.folder(layout,'syncster',storage.digest(funds.origin_spec(layout)))
    for s in funds.FUNDS:
        path=safe_child(base,s)
        if (s in plan.ACTIVE)==(mode=='sector') and path.is_dir():
            m=storage.read(safe_child(path,'manifest.json'))
            if (m['symbol']!=s or m['kind']!='syncster' or m['cutoff']!=li.END or
                m['url']!=funds.original(layout).replace('/X/XLK.parquet','/'+s[0]+'/'+s+'.parquet')):
                raise ValueError('Wrong fund')
            append(safe_child(path,'bars.parquet'),s,'syncster',m)
    jobs=blocks.early_plan() if mode=='sector' else blocks.gap_plan(layout)
    missing=[]
    for month,symbols in jobs.items():
        spec=blocks.spec(layout,month,symbols)
        dest=blocks.destination(layout,spec)
        if not dest.exists():
            missing.append(month)
            continue
        m=storage.read(safe_child(dest,'manifest.json'))
        if m['key']!=storage.digest(spec) or storage.digest(m['spec'])!=m['key'] or not set(m['observed'])<=set(symbols):
            raise ValueError('Fund delivery identifier mismatch')
        for s,v in sorted(m['observed'].items()):
            append(safe_child(dest,s+'.parquet'),s,'finnhub_archive',v)
    if missing:
        raise ValueError('Missing public archives '+str(missing[:4]))
    return records


def spec_for(layout,b,ek,part):
    if part not in ('shared','sector','themes'):
        raise ValueError('No such projection')
    dirs,meta=deep.panels(layout,b,ek)
    files=archive(layout) if part=='shared' else extra(layout,part)
    spec=dict(protocol=RULES,part=part,panels=meta['id'],inventory=hm.version(layout.data,files),
              code=[storage.file_hash(m) for m in (__file__,hm.__file__,hm.history.__file__,
                       funds.__file__,blocks.__file__,early.__file__)])
    return spec,files,dirs,meta


def folder(layout,spec):
    return li.path(layout,'training',NAME,spec['part'],storage.digest(spec))


def windows(dirs,meta):
    wanted=defaultdict(set)
    schedule={}
    for f in dirs:
        for batch in pq.ParquetFile(f/'panel.parquet').iter_batches(
                columns=['asset','decision_at','available_at','benchmark'],use_threads=False):
            for r in batch.to_pylist():
                d,e=r['decision_at'][:10],r['available_at'][:10]
                if not funds.EARLY<=d<e<li.END or r['benchmark'] not in plan.ACTIVE:
                    raise ValueError('Outside eligible panel')
                wanted[d].add(r['asset'])
                wanted[e].add(r['asset'])
                if schedule.setdefault(e,r['available_at'])!=r['available_at']:
                    raise ValueError('Contradictory entry time')
    hours={}
    for day in sorted(wanted):
        opened=labels.timestamp(data._stamp(early.source.local_time(day,9,30)))
        close=labels.timestamp(meta['calendar'][day])-timedelta(minutes=5) if day in meta['calendar'] else None
        if close is None:
            # Final review date may be an early close. Derive from the immutable exchange calendar below.
            continue
        duration=int((close-opened).total_seconds()//60)
        if duration not in (210,390) or day in schedule and opened!=labels.timestamp(schedule[day]):
            raise ValueError('Inconsistent session hours')
        hours[day]=(opened,duration)
    return hours,wanted,schedule


def universe(layout,dirs,meta):
    hours,wanted,schedule=windows(dirs,meta)
    missing=set(wanted)-set(hours)
    if missing:
        _,manifest=early.history._manifest(layout.data,li.END)
        for name,digest in manifest['calendar']:
            if not any(name.split('/')[-1].startswith(d[:4]+'-') for d in missing):
                continue
            p=safe_child(layout.data,name)
            if storage.file_hash(p)!=digest:
                raise ValueError('Unverified calendar')
            for row in early.identity.readcsv(p):
                d=row['session']
                if d not in missing:
                    continue
                op,cl=map(labels.timestamp,(row['open_at'],row['close_at']))
                n=int((cl-op).total_seconds()//60)
                if n not in (210,390) or op!=labels.timestamp(schedule[d]):
                    raise ValueError('Wrong final date')
                hours[d]=op,n
    if set(wanted)!=set(hours):
        raise ValueError('Missing reviewed exchange session')
    for d in wanted:
        wanted[d].update(funds.FUNDS)
    return hours,wanted

def groups(stream,days,by_day,hours,key,hint,source,audit,*,supplement=False):
    reader=pq.ParquetFile(stream)
    fields=[key,'session','ts','open','close','volume']
    if not source:
        fields.append('source')
    if key=='holding_cusip':
        fields.append('traded_cusip')
    values={}
    keep=set().union(*(by_day[d] for d in days))
    names=pa.array([hint] if hint else sorted(keep))
    for b in reader.iter_batches(batch_size=16384,columns=fields,use_threads=False):
        day=pc.cast(b['session'],pa.string())
        asset=pc.cast(b[key],pa.string())
        cond=pc.and_(pc.is_in(day,value_set=pa.array(days)),pc.is_in(asset,value_set=names))
        if not source:
            cond=pc.and_(cond,pc.is_in(pc.cast(b['source'],pa.string()),value_set=pa.array(
                                            hm.source_labels(supplement))))
        if key=='holding_cusip':
            cond=pc.and_(cond,pc.equal(asset,pc.cast(b['traded_cusip'],pa.string())))
        b=b.filter(cond)
        if not len(b):
            continue
        def codes(col):
            vec=pc.dictionary_encode(pc.cast(b[col],pa.string()))
            return vec.indices.to_numpy().astype(np.int64),vec.dictionary.to_pylist()
        a,names0=codes(key)
        d,dates=codes('session')
        if source:
            s,feed=0,[source]
        else:
            s,feed=codes('source')
        grouped=(a*len(dates)+d)*len(feed)+s
        order=np.argsort(grouped,kind='stable')
        ts=pc.cast(pc.cast(b['ts'],pa.timestamp('us',tz='UTC')),pa.int64()).to_numpy()
        open_,close,vol=(pc.cast(b[k],pa.float64()).to_numpy(zero_copy_only=False)
                          for k in ('open','close','volume'))
        for ix in np.split(order,np.flatnonzero(np.diff(grouped[order]))+1):
            q,z=divmod(int(grouped[ix[0]]),len(feed))
            i,j=divmod(q,len(dates))
            asset,day=names0[i],dates[j]
            if asset not in by_day[day]:
                continue
            vendor=hm.history.SOURCE_ALIAS.get(feed[z],feed[z])
            if vendor not in hm.SOURCES:
                raise ValueError('Unapproved minute source')
            op,n=hours[day]
            delta=ts[ix]-int(op.timestamp())*1_000_000
            use=(delta>=0)&(delta<n*60_000_000)
            if not use.any():
                continue
            ix,delta=ix[use],delta[use]
            if (delta%60_000_000).any():
                raise ValueError('Minute off grid')
            at=(asset,day,vendor)
            if at not in values:
                values[at]=Day(n)
            bad,conflicts=values[at].add(delta//60_000_000,open_[ix],close[ix],vol[ix])
            audit['reviewed_rth_bars']+=len(ix)
            audit['invalid']+=int(bad)
            audit['duplicate']+=int(conflicts)
    return values


def project(tmp,layout,spec,files,dirs,meta,meter):
    hours,by_day=universe(layout,dirs,meta)
    calendar=sorted(hours)
    counts=Counter()
    signature=hashlib.sha256()
    buffer=[]
    def flush():
        if buffer:
            frame=pa.Table.from_arrays([pa.array(col,type=t.type) for col,t in
                          zip(zip(*buffer,strict=True),SCHEMA,strict=True)],schema=SCHEMA)
            writer.write_table(frame)
            buffer.clear()
    path=tmp/'reviews.parquet'
    with pq.ParquetWriter(path,SCHEMA,compression='zstd') as writer:
        for fid,(p,hint,lo,hi,code,expected,size,stamp) in enumerate(files):
            sub=calendar[bisect_left(calendar,lo):bisect_right(calendar,hi)]
            if hint:
                sub=[d for d in sub if hint in by_day[d]]
            if not sub:
                continue
            src=None if spec['part']=='shared' else code
            with open(p,'rb',opener=hm.history._open_version) as stream:
                sig=hm.history._stat_signature(stream)
                first,last,key=physical(p,stream=stream)
                if (key!=('asset' if src else code) or not lo<=first<=last<=hi or
                        sig[2]!=size or p.stat().st_mtime_ns!=stamp):
                    raise ValueError('Changed minute metadata '+p.name)
                stream.seek(0)
                sha=hashlib.file_digest(stream,'sha256').hexdigest()
                if expected and sha!=expected:
                    raise ValueError('Inconsistent historical digest')
                signature.update(storage.encode([fid,sha]))
                stream.seek(0)
                is_extra = hm.history.is_supplement(p)
                if is_extra and not expected:
                    raise ValueError('Historical minute supplement requires a supplier receipt')
                result=groups(stream,sub,by_day,hours,key,hint,src,counts,supplement=is_extra)
                if sig!=hm.history._stat_signature(stream):
                    raise ValueError('Source replaced')
            counts['files']+=1
            for (asset,day,vendor),state in sorted(result.items()):
                for r in state.values(asset,day,vendor,fid,hours[day][0]):
                    buffer.append(r)
                    counts['rows']+=1
                    counts[vendor]+=1
                    counts['complete_window']+=int(r[8]==r[2])
                    counts['entry']+=int(r[-1] is not None)
                    if len(buffer)>=32768:
                        flush()
            del result
            if counts['files'] in (1,25,150) or counts['files']%400==0:
                print('projection',counts['files'],counts['rows'],round(meter.snapshot()['elapsed_s']),flush=True)
        flush()
    if not counts['rows']:
        raise ValueError('Empty projection')
    storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),panels=meta['id'],
         spec=spec,calendar={d:n for d,(_,n) in hours.items()},source=signature.hexdigest(),
         sha256=storage.file_hash(path),source_files=len(files),counts=counts))


def verified(layout,spec):
    f=folder(layout,spec)
    m=storage.read(safe_child(f,'manifest.json'))
    q=safe_child(f,'reviews.parquet')
    if (storage.digest(spec)!=m['id'] or storage.digest(m['spec'])!=m['id'] or
       m['sha256']!=storage.file_hash(q) or m['counts']['rows']!=pq.ParquetFile(q).metadata.num_rows
       or not funds.EARLY<=min(m['calendar'])<=max(m['calendar'])<li.END):
        raise ValueError('Changed projection')
    return f,m


def run(layout,b,ek,part,*,verify=False):
    meter=JobMeter()
    spec,files,dirs,meta=spec_for(layout,b,ek,part)
    f=folder(layout,spec)
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        added=not verify and storage.publish(f,lambda tmp:project(tmp,layout,spec,files,dirs,meta,meter))
        _,m=verified(layout,spec)
        trial.result=dict(fit=trial.key,id=m['id'],source=m['source'],sha=m['sha256'],counts=m['counts'],
                   new_fits=0,new_bytes=storage.tree_bytes(f) if added else 0,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
