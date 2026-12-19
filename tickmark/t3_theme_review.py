"""Frozen theme replay adapter. Extend only the fund inventory with date-bounded December bars."""
import gc
import json

import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_long_inputs as li,t3_deep as deep,t3_review_bars as bars,
               t3_review_join as join,t3_review_replay as review,t3_long_members as members,
               t3_long_bank as bank)
from .layout import safe_child
from .resources import JobMeter
from tools import t3_fund_december as dec,t3_fund_partitions as partitions

BATCHES=tuple(partitions.PARTS)

SCOPE='themes'
CODE=(__file__,dec.__file__,partitions.__file__,bars.__file__,join.__file__,review.__file__,bank.__file__,
      review.base.__file__,review.runner.__file__,review.models.__file__,review.plan.__file__,
      deep.__file__,review.policy.__file__)
RULE=dict(bars.RULES,source=partitions.RULE,stage='theme fund days with dated final replacement, no modification of shared stock or sector inputs')


def inventory(layout,b,ek,batch):
    base,files,dirs,meta=bars.spec_for(layout,b,ek,SCOPE)
    loaded,admission=partitions.verified(layout,batch)
    files=[r for r in files if r[1] in partitions.PARTS[batch]]
    if set(r[1] for r in files)!=set(partitions.PARTS[batch]):
        raise ValueError('Missing earlier fund archive')
    extra={}
    for symbol,(f,m) in loaded.items():
        if any(a==symbol and not (end<m['first'] or start>m['last']) for p,a,start,end,*_ in files):
            raise ValueError('Overlapping supplemental archive')
        st=f.stat()
        files.append((f,symbol,m['first'],m['last'],'tiingo_consolidated',m['sha256'],st.st_size,st.st_mtime_ns))
        extra[symbol]=storage.digest(m)
    spec=dict(base,protocol=RULE,original=storage.digest(base),final=extra,admission=admission,
         inventory=bars.hm.version(layout.data,files),engine=storage.file_hash(__file__))
    return spec,files,dirs,meta


def clocks(layout,b,ek,batch):
    spec,_,_,meta=inventory(layout,b,ek,batch)
    f,m=bars.verified(layout,spec)
    ds=dict(protocol=join.RULES,part=SCOPE,bars=m['id'],source=m['sha256'],input=meta['id'],
             implementations=[storage.file_hash(k) for k in (join.__file__,__file__)])
    return ds,f,m,meta


def prepare(layout,b,ek,*,verify=False,batch=None):
    if batch is None:
        return [prepare(layout,b,ek,verify=verify,batch=v) for v in BATCHES]
    meter=JobMeter()
    spec,files,dirs,meta=inventory(layout,b,ek,batch)
    dest=bars.folder(layout,spec)
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        new=not verify and storage.publish(dest,lambda f:bars.project(f,layout,spec,files,dirs,meta,meter))
        _,m=bars.verified(layout,spec)
        if spec['final'] and not m['counts'].get('tiingo_consolidated'):
            raise ValueError('Missing dated replacement')
        trial.result=dict(id=m['id'],hash=m['sha256'],counts=m['counts'],new_fits=0,
            new_bytes=storage.tree_bytes(dest) if new else 0,resources=meter.snapshot())
        print('fund bars',m['counts'],flush=True)
    spec,f,m,meta=clocks(layout,b,ek,batch)
    dest=join.folder(layout,spec)
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        def build(tmp):
            stats={}
            for slot in bars.SLOTS:
                table,stats[slot]=join.process(f,slot,sorted(set(m['calendar'])|set(meta['calendar'])),True)
                pq.write_table(table,tmp/f'r{slot}.parquet',compression='zstd')
            storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),part=SCOPE,spec=spec,stats=stats,
               calendar=m['calendar'],eligible={},files={p.name:storage.file_hash(p) for p in tmp.iterdir()}))
        new=not verify and storage.publish(dest,build)
        _,m=join.verified(layout,spec)
        trial.result=dict(id=m['id'],summary=storage.digest(m),new_fits=0,
                new_bytes=storage.tree_bytes(dest) if new else 0,resources=meter.snapshot())
        print('fund clocks',m['stats']['30'],flush=True)
        return trial.result


def design(layout,b,ek,scope=SCOPE,*,batch):
    if scope!=SCOPE:
        raise ValueError('This delivery is for theme benchmarks only')
    common,_,_,_,meta=join.design(layout,b,ek,'shared')
    extra,_,_,_=clocks(layout,b,ek,batch)
    clock={k:join.verified(layout,v) for k,v in (('shared',common),(SCOPE,extra))}
    if (clock['shared'][1]['calendar']!=clock[SCOPE][1]['calendar'] or
        common['input']!=extra['input'] or common['input']!=meta['id']):
        raise ValueError('Different session calendar or panel')
    _,membership=members.verified(layout,b)
    mapping=membership['mapping']
    names=sorted([n for n,v in mapping.items() if dec.policy.ANCHORS[v] in partitions.PARTS[batch]],
                 key=lambda n:(n!='ai_and_robotics',n.startswith('fund_'),n))
    if not names:
        raise ValueError('Empty fund partition')
    parents={k:storage.digest(v) for k,(_,v) in clock.items()}
    parents['membership']=storage.digest(membership)
    spec=dict(protocol=dict(review.PROTOCOL,universe=SCOPE,batch=batch,groups=names,slots=bars.SLOTS,funds=RULE),
        inputs=parents,panel=meta['id'],implementations=[storage.file_hash(f) for f in CODE])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={p:li.path(layout,p,review.NAME,SCOPE,key) for p in ('training','results')}
    return key,spec,roots,clock


def run(layout,b,ek,*,verify=False,subset=None,batch=None):
    if batch is None:
        if subset is not None:
            raise ValueError('Choose an archive before a subset')
        return [run(layout,b,ek,verify=verify,batch=v) for v in BATCHES]
    meter=JobMeter()
    key,spec,roots,clock=design(layout,b,ek,batch=batch)
    names=spec['protocol']['groups']
    if subset is not None and (not subset or not set(subset)<=set(names) or len(subset)!=len(set(subset))):
        raise ValueError('Invalid theme execution subset')
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Mismatched run identity')
        before=deep.sizes(roots)
        flags=review.ranks(clock)
        d=bank.Bank(layout,b)
        job=(key,roots,meter,len(names)*len(bars.SLOTS)*len(d.windows()))
        all_stats={}
        new=0
        for name in names:
            if subset and name not in subset:
                continue
            raw=d.group(name)
            mask=review.select_flags(flags,raw)
            for slot in bars.SLOTS:
                site=review.base.site(name,slot)
                n,r=review.group_run(d,raw,clock,mask,slot,SCOPE,job,verify)
                all_stats[site]=r
                new+=n
                if not verify and slot in (30,180,360):
                    print(site,r['complete'],r['baseline']['final'],r['correction']['final'],
                           new,round(meter.snapshot()['elapsed_s']),flush=True)
            del mask,raw
            gc.collect()
        if not subset:
            result=dict(fit=key,scope=SCOPE,groups=all_stats,dependencies=spec['inputs'])
            dest=roots['training']/'summary'
            if not verify:
                storage.publish(dest,lambda tmp:storage.write(tmp/'fit.json',result))
            if storage.digest(storage.read(safe_child(dest,'fit.json')))!=storage.digest(result):
                raise ValueError('Changed theme review summary')
        trial.result=dict(fit=key,sites=len(all_stats),summary=storage.digest(all_stats),new_fits=new,
            total=sum(v['baseline']['fits']+v['correction']['fits'] for v in all_stats.values()),
            terminal=sum(v['baseline']['final']+v['correction']['final'] for v in all_stats.values()),
            matched=sum(v['complete'] for v in all_stats.values()),
            new_bytes=sum(deep.sizes(roots).values())-sum(before.values()),resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
