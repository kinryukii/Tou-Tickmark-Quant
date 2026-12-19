"""Date-bounded T4 replay tapes for the registered, disclosed industry study."""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
import re
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (storage,study,t1_history_minutes as feed,t4_wide as w,t4_wide_daily as daily)
from .layout import safe_child
from .resources import JobMeter
from tools import t4_replay_delivery as original

VENDORS=(*feed.SOURCES,'alpaca_archive','tiingo_24x5')
BARS=('open','high','low','close','volume')
RULE=dict(selection='best valid minute count visible by minute 30; first subsequent published quote if empty; fixed vendor priority',
          aliases=feed.SOURCE_ALIAS,vendors=VENDORS,
          identity='exact holding/quarter/session; refuse mismatched traded CUSIP; do not join vendors',
          evidence='historical archived proxies only; supplemental receipts required; no full-day quality routing',
          gap='no interpolation, duplicates missing, zero volume separately marked, invalid bars unavailable',
          blank='unclassified members retained in prior universe only; all classified days have an explicit tape or gap',
          selection_clock='the 30-minute first legacy decision, 60-minute first all-day decision, bar start + 120s')
COLUMNS=pa.schema([('row',pa.int32()),('vendor',pa.int8()),('source_id',pa.int32()),
    ('n',pa.int16()),('first',pa.int16()),('tape',pa.binary())])


def enumerate_files(root):
    for path in feed._files(root,w.END):
        if path.name!='last30.parquet':
            yield path,None,False
    for q in sorted(safe_child(root,'历史扩展').iterdir()):
        if not re.fullmatch('201[3-8]Q[1-4]',q.name) or not '2013Q2'<=q.name<='2018Q4':
            continue
        for more in ((),('独立来源补充',)):
            for p in sorted(safe_child(root,'历史扩展',q.name,'美股分钟线',*more).glob('*.parquet')):
                if re.fullmatch('201[3-8]-(0[1-9]|1[0-2])',p.stem) and p.stem>='2013-08':
                    yield p,None,False
    for m in sorted(safe_child(root,feed.SUPPLEMENT_ROOT).glob('开发期分钟补数-*/补数验收.json')):
        m=safe_child(root,*m.relative_to(root).parts)
        receipt=storage.read(m)
        limit=receipt.get('exclusive_market_session_cutoff',receipt.get('exclusive_observation_cutoff'))
        if not limit or limit>w.END or not receipt.get('delivery_id'):
            raise ValueError('Unbounded supplemental minute receipt')
        for asset in receipt['outputs']:
            name=asset['path'].replace('\\','/')
            if not re.fullmatch('year=202[1-5]/(新增|整场|日内)一分钟行情[.]parquet',name):
                continue
            if asset['rows']<1 or not re.fullmatch('[a-f0-9]{64}',asset['sha256']):
                raise ValueError('Invalid minute commitment')
            yield safe_child(m.parent,*name.split('/')),asset['sha256'],True


def stamp(p):
    stat=p.stat()
    return [stat.st_size,stat.st_mtime_ns,stat.st_ino]


def bounds(reader):
    if not reader.metadata.num_rows:
        return None
    names=set(reader.schema.names)
    key='holding_cusip' if 'holding_cusip' in names else 'cusip'
    if not set((key,*BARS,'ts','session','source','quarter'))<=names:
        return None
    if key=='holding_cusip' and 'traded_cusip' not in names:
        return None
    lo,hi=original.file_bounds(reader)
    if not '2013-01-01'<=lo<=hi<w.END:
        raise ValueError('Refused out-of-bounds minute archive')
    return [lo,hi,key]


def inventory(meter):
    entries=[]
    root=w.LAYOUT.data
    seen=set()
    skipped=Counter()
    for p,digest,added in enumerate_files(root):
        p=safe_child(root,*p.relative_to(root).parts)
        if p in seen:
            raise ValueError('Duplicate archive member')
        seen.add(p)
        rel=p.relative_to(root).as_posix()
        if 'moomoo' in rel.lower():
            raise ValueError('Unadmitted source')
        sig=stamp(p)
        reader=pq.ParquetFile(p)
        z=bounds(reader)
        if z is None:
            skipped['incomplete_schema_or_empty']+=1
            continue
        lo,hi,key=z
        if p.parent.name.startswith('year=') and not lo[:4]==hi[:4]==p.parent.name[5:]:
            # Several full-session addenda retain the package's fixed year=2025 directory.
            # Accept only when both clocks, receipt interval, exact payload name and hash agree.
            proof=storage.read(safe_child(p.parent.parent,'补数验收.json')) if added else {}
            if not (added and digest and proof.get('first_session','z')<=lo<=hi<=proof.get('last_session','')<w.END):
                raise ValueError('Unreconciled partition '+rel)
            skipped['directory_year_reconciled_with_receipt']+=1
        hint=p.stem if key=='cusip' and re.fullmatch('[A-Z0-9*@#]{9}',p.stem) else None
        sha=storage.file_hash(p)
        if (digest and digest!=sha) or sig!=stamp(p):
            raise ValueError('Changed tape '+rel)
        entries.append([rel,lo,hi,key,hint,sha,sig,added])
        if len(entries)%2000==0:
            w.emit('inventory',files=len(entries),resources=w.guard(meter))
    return entries,skipped


def classify(b):
    # The eligibility score is measurable before every decision. At 30 only offsets 0..28 are known.
    valid=np.isfinite(b[:,4])
    where=np.flatnonzero(valid)
    if not len(where):
        return None
    count=int(np.count_nonzero(valid[:29]))
    return count,0 if count else -int(where[0])


def clean(values,offsets,n,audit):
    valid=np.isfinite(values).all(axis=1)&(values[:,:4]>0).all(axis=1)
    o,h,l,c,v=values.T
    valid&=(v>=0)&(v==np.floor(v))&(v<2**52)&(l<=np.minimum(o,c))&(h>=np.maximum(o,c))
    count=np.bincount(offsets,minlength=n)
    valid&=count[offsets]==1
    audit['invalid_or_duplicate_minutes']+=int(len(valid)-valid.sum())
    out=np.full((n,5),np.nan)
    out[offsets[valid]]=values[valid]
    return out


def _values(col):
    x=pc.dictionary_encode(pc.cast(col,pa.string()))
    if x.null_count:
        raise ValueError('Missing minute key')
    return x.indices.to_numpy().astype(np.int64),x.dictionary.to_pylist()


def load_source(fid,entry,dates,allowed,hours,months,output,audit):
    rel,lo,hi,key,hint,sha,sig,added=entry
    if hint and hint not in months:
        return
    p=safe_child(w.LAYOUT.data,*rel.split('/'))
    if stamp(p)!=sig:
        raise ValueError('Archive changed after inventory')
    pf=pq.ParquetFile(p)
    if bounds(pf)!=[lo,hi,key]:
        raise ValueError('Changed timestamp commitment')
    groups=[]
    j=pf.schema.names.index('session')
    for i in range(pf.num_row_groups):
        s=pf.metadata.row_group(i).column(j).statistics
        if dates[0]<=str(s.max)[:10] and str(s.min)[:10]<=dates[-1]:
            groups.append(i)
    names=[key,'session','source','ts','quarter',*BARS]
    if key=='holding_cusip':
        names.append('traded_cusip')
    buckets=defaultdict(list)
    wanted=pa.array(sorted(months))
    for batch in pf.iter_batches(row_groups=groups,batch_size=65536,columns=names,use_threads=False):
        d=pc.cast(batch['session'],pa.string())
        a=pc.cast(batch[key],pa.string())
        use=pc.and_(pc.is_in(d,value_set=pa.array(dates)),pc.is_in(a,value_set=wanted))
        if key=='holding_cusip':
            same=pc.equal(a,pc.cast(batch['traded_cusip'],pa.string()))
            audit['other_security_minutes']+=int(pc.sum(pc.and_(use,pc.invert(same))).as_py() or 0)
            use=pc.and_(use,same)
        b=batch.filter(use)
        if not len(b):
            continue
        a,assets=_values(b[key])
        d,days=_values(b['session'])
        s,sources=_values(b['source'])
        q,quarters=_values(b['quarter'])
        code=((a*len(days)+d)*len(sources)+s)*len(quarters)+q
        order=np.argsort(code,kind='stable')
        tv=pc.cast(pc.cast(b['ts'],pa.timestamp('us',tz='UTC'),safe=True),pa.int64()).to_numpy()
        vals=np.column_stack([pc.cast(b[k],pa.float64()).to_numpy(zero_copy_only=False) for k in BARS])
        for ix in np.split(order,np.flatnonzero(np.diff(code[order]))+1):
            idx=ix[0]
            day,asset,quarter=days[d[idx]],assets[a[idx]],quarters[q[idx]]
            rec=allowed.get((day,asset))
            if not rec or rec[1]!=quarter:
                audit['outside_current_roster_minutes']+=len(ix)
                continue
            vendor=feed.SOURCE_ALIAS.get(sources[s[idx]],sources[s[idx]])
            if vendor not in VENDORS:
                audit['excluded.'+vendor]+=len(ix)
                continue
            op,n=hours[day]
            delta=tv[ix]-op
            valid=(delta>=0)&(delta<n*60_000_000)&(delta%60_000_000==0)
            audit['off_grid_minutes']+=int(len(valid)-valid.sum())
            if not valid.any():
                continue
            buckets[rec[0],VENDORS.index(vendor),n].append((vals[ix[valid]],delta[valid]//60_000_000))
    if stamp(p)!=sig:
        raise ValueError('Source changed during projected read')
    for (row,vid,n),v in buckets.items():
        prices,offset=map(np.concatenate,zip(*v))
        tape=clean(prices,offset,n,audit)
        quality=classify(tape)
        if quality is None:
            continue
        order=(*quality,-vid,-int(added),-fid)
        if row not in output or order>output[row][0]:
            output[row]=(order,vid,fid,tape)
        audit['candidate_source_days']+=1


def daily_index(folder):
    # Global row ordinals address the registered PIT panel. No duplicate stock features or training labels.
    index=defaultdict(dict)
    i=0
    for b in pq.ParquetFile(folder/'prior.parquet').iter_batches(
            columns=['day','asset','quarter','sector'],batch_size=8192,use_threads=False):
        for d,a,q,s in zip(*(b[k].to_pylist() for k in b.schema.names),strict=True):
            if d>=w.END:
                raise ValueError('Bad projection date')
            if s in w.SECTORS:
                m=d[:7]
                if (d,a) in index[m]:
                    raise ValueError('Nonunique day')
                index[m][d,a]=(i,q,s)
            i+=1
    return index


def build_month(tmp,key,month,entries,roster,calendar):
    started=perf_counter()
    dates=sorted(d for d in calendar if d[:7]==month)
    hours={}
    for d in dates:
        op,closed=map(datetime.fromisoformat,calendar[d][:2])
        hours[d]=(int(op.timestamp())*1_000_000,int((closed-op).total_seconds()//60))
    symbols={a for d,a in roster}
    output={}
    audit=Counter()
    for i,e in enumerate(entries if symbols else ()):
        if e[1]<=dates[-1] and e[2]>=dates[0]:
            load_source(i,e,dates,roster,hours,symbols,output,audit)
    rows=[]
    bysect=defaultdict(Counter)
    for (d,a),(idx,q,s) in sorted(roster.items()):
        bysect[s]['candidates']+=1
        if idx not in output:
            bysect[s]['absent']+=1
            continue
        _,v,f,tape=output.pop(idx)
        valid=np.flatnonzero(np.isfinite(tape[:,4]))
        row=dict(row=idx,vendor=v,source_id=f,n=len(valid),first=int(valid[0]),tape=tape.astype('<f8',copy=False).tobytes())
        rows.append(row)
        bysect[s]['archived']+=1
        bysect[s]['full']+=int(len(valid)==len(tape))
        bysect[s]['positive']+=int((tape[:,4]>0).sum())
        audit['source.'+VENDORS[v]]+=1
        audit['available_by60']+=int(valid[0]<59)
        audit['supplement']+=int(entries[f][7])
        audit['old_scope_feed']+=int(VENDORS[v]=='finnhub_archive' and '2020-02-19'<=d<='2025-11-14' and not entries[f][7])
        audit['admitted_minutes']+=len(valid)
    if output:
        raise ValueError('Orphan tape')
    pq.write_table(pa.Table.from_pylist(rows,schema=COLUMNS),tmp/'bars.parquet',compression='zstd',
                   row_group_size=256,use_dictionary=False,compression_level=2)
    audit.update(classified=len(roster),archived=len(rows),absent=len(roster)-len(rows))
    w.seal(tmp,key,month=month,sectors=bysect,coverage=audit,seconds=round(perf_counter()-started,3))


def commitment():
    sig=[]
    for p,digest,extra in enumerate_files(w.LAYOUT.data):
        checked=safe_child(w.LAYOUT.data,*p.relative_to(w.LAYOUT.data).parts)
        sig.append([p.relative_to(w.LAYOUT.data).as_posix(),stamp(checked),digest,extra])
    return storage.digest(sig)


def receipt_spec(day_id,archive):
    return w.register('bounded minute tape projection only, no estimates',dict(day=day_id,archive=archive),
                      ('t4_wide_bars','t1_history_minutes'),tape=RULE,reader=storage.file_hash(original.__file__))


def verified(folder):
    m=w.verify(folder,folder.name)
    if storage.digest(receipt_spec(m['daily'],m['archive']))!=folder.name:
        raise ValueError('Tape version mismatch')
    return m


def compatible_history(spec,key):
    """Only the zero-member branch changed. Keep previously sealed nonempty months in place."""
    import sqlite3
    from contextlib import closing
    p=safe_child(w.scope(),'research_trials.sqlite3')
    with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as db:
        r=db.execute("select d.spec from designs d join attempts a on d.id=a.design_id where a.id=431 and a.status='failed'").fetchone()
    if not r:
        return key
    old=json.loads(r[0])
    k=storage.digest(old)
    if k!='dbe2968bcae0e34768eef10141274e8a95455fdc248785839d86a8d817e6fc8e':
        return key
    if old['code']['t4_wide_bars']!='fb76fb9ae7551046d83d414edc9ce9e62f09961ffd3b8ba3c048f4d200925fca':
        return key
    old['code']['t4_wide_bars']=spec['code']['t4_wide_bars']
    return k if storage.digest(old)==key else key


def main():
    meter=JobMeter()
    prior,meta=daily.source()
    snapshot=commitment()
    spec=receipt_spec(prior.name,snapshot)
    key=storage.digest(spec)
    folder=w.path('training','tapes',key)
    with study.track(w.scope(),'fit',spec) as trial:
        w.emit('registered',attempt=trial.attempt,design=trial.key,day=prior.name,tapes=key)
        inc=0
        if not folder.is_dir():
            inherited=compatible_history(spec,key)
            idx=w.path('training','inventory',inherited)
            def freeze(tmp):
                entries,skipped=inventory(meter)
                if commitment()!=snapshot:
                    raise ValueError('Archive changed during inventory')
                storage.write(tmp/'files.json',entries)
                w.seal(tmp,inherited,n=len(entries),skipped=skipped)
            if storage.publish(idx,freeze):
                inc+=storage.tree_bytes(idx)
            w.verify(idx,inherited)
            entries=storage.read(idx/'files.json')
            w.emit('bound',files=len(entries),resources=w.guard(meter))
            members=daily_index(prior)
            total=Counter()
            by_sector=defaultdict(Counter)
            by_year=defaultdict(Counter)
            blocks={}
            owners={}
            for j,month in enumerate(sorted(set(d[:7] for d in meta['calendar']))):
                prior_block=w.path('training','blocks',inherited,month)
                owner=inherited if members[month] and prior_block.is_dir() else key
                owners[month]=owner
                target=w.path('training','blocks',owner,month)
                k=storage.digest([owner,month])
                created=storage.publish(target,lambda tmp:build_month(tmp,k,month,entries,members[month],meta['calendar']))
                if created:
                    inc+=storage.tree_bytes(target)
                m=w.verify(target,k)
                blocks[month]=storage.file_hash(target/'manifest.json')
                total.update(m['coverage'])
                by_year[month[:4]].update(m['coverage'])
                for sector,v in m['sectors'].items():
                    by_sector[sector].update(v)
                resources=w.guard(meter)
                if j%12==0 or j==1:
                    w.emit('month',month=month,days=total['archived'],seconds=round(resources['elapsed_s'],2),
                           peak=resources['job_peak_commit_bytes'],new_bytes=inc)
            if commitment()!=snapshot or total['classified']!=meta['coverage']['classified']:
                raise ValueError('Changed roster or archive')
            if storage.publish(folder,lambda tmp:w.seal(tmp,key,coverage=total,daily=prior.name,archive=snapshot,
                               inventory=storage.file_hash(idx/'files.json'),inventory_owner=inherited,owners=owners,months=blocks,sectors=by_sector,years=by_year)):
                inc+=storage.tree_bytes(folder)
        out=verified(folder)
        trial.result=dict(fit=trial.key,tapes=key,coverage=out['coverage'],new_fits=0,new_bytes=inc,resources=meter.snapshot())
        w.emit('complete',**trial.result)


if __name__=='__main__':
    main()
