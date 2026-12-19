"""Continuous T3 sector proxy projection using the two existing membership and stock sources."""
import gc
import json
from itertools import zip_longest

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (storage,study,t3_history as history,t3_deep as deep,t3_early_market as early,
               t3_long_inputs as li,t3_sector_inputs as inputs,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter
from tools import t3_sector_history as supplier

NAME='continuous-sectors'
BLOCKS=('early','current')
FIELDS=('sample_id','asset','benchmark','decision_at','available_at','end_at','rank','trade_eligible',
        'own_return','own_label_available_at')
RULES=dict(supplier.POLICY,design=li.NAME+'-'+NAME,stage='projection only, zero estimators',
    fixed=FIELDS,control='two original input slices, same membership, calendar, stocks and release dates',
    action='raw open, close and effective-date cash/share split using the standard historical PricePanel',
    clocks='closed historical session known at the scheduled decision; same five-session maturity check',
    scope='exposed industry development only; no independent validation or trading')


class SectorHistory:
    """Select a single raw ETF series for the entire source. Never backfill a break from adjusted prices."""
    def __init__(self,prices,series):
        self.prices=prices
        self.days,self.index,self.sessions=prices.days,prices.index,prices.sessions
        self.legacy=getattr(prices,'legacy',prices)
        self.raw=history.PricePanel(prices.sessions)
        if set(series)!=set(plan.ACTIVE) or max(self.days)>=li.END:
            raise ValueError('Invalid industry history or cutoff')
        for s,quotes in series.items():
            first,last=min(quotes),max(quotes)
            dates=[day for day in self.days if max(supplier.START,first)<=day<=last]
            if not dates or last!=supplier.LAST or self.days[-1]>last:
                raise ValueError('Missing raw benchmark endpoint')
            for day in dates:
                if day not in quotes:
                    raise ValueError('Gap inside admitted sector history')
                self.raw.put(s,day,*quotes[day],2)
        self.raw.finish()
        for s,quotes in series.items():
            first=max(min(quotes),self.days[0])
            for day in self.days:
                if day<first:
                    continue
                r=self.raw.get((s,day))
                if not r or r[0]['tri_segment_start']!=first:
                    raise ValueError('Broken raw segment '+s+' '+day)

    def get(self,key,default=None):
        source=self.raw if key[0] in plan.ACTIVE else self.prices
        return source.get(key,default)


def binding(layout,b,ek,part):
    if part not in BLOCKS:
        raise ValueError('Invalid historical partition')
    sources,meta=deep.panels(layout,b,ek)
    refs={}
    for s in plan.ACTIVE:
        spec=supplier.request(layout.data,s)
        src=safe_child(supplier.folder(layout.data,spec),'manifest.json')
        refs[s]=[storage.digest(spec),storage.file_hash(src)]
    fold=BLOCKS.index(part)
    return dict(protocol=RULES,part=part,comparison_AB='same_fold_en8_tree8',prior=meta['source'],
        parent=storage.file_hash(safe_child(sources[fold],'manifest.json')),evidence=ek,
        benchmark=refs,source=storage.digest(b),
        code=[storage.file_hash(m.__file__) for m in (supplier,history,early,li,inputs,inputs.paths,plan,deep)]
          +[storage.file_hash(__file__)])


def folder(layout,spec):
    return li.path(layout,'training',NAME,'input',spec['part'],storage.digest(spec))


def audit(before,after):
    """Stream pairs in the same published sample order. Never rewrite prior observations or forecasts."""
    projected=[*FIELDS,'enhanced','adapted','extra','y','rs20']
    def batches(f):
        p=pq.ParquetFile(safe_child(f,'panel.parquet'))
        ix=p.schema.names.index('end_at')
        for i in range(p.num_row_groups):
            stats=p.metadata.row_group(i).column(ix).statistics
            if not stats or not stats.has_min_max or str(stats.max)[:10]>=li.END:
                raise ValueError('Unbounded label batch')
        yield from p.iter_batches(columns=projected,batch_size=4096,use_threads=False)
    checked=paired=extra=0
    peak=0.
    for a,b in zip_longest(batches(before),batches(after)):
        if a is None or b is None or len(a)!=len(b) or any(not a[k].equals(b[k]) for k in FIELDS):
            raise ValueError('Stock data, session, ranking, roster or label clock changed')
        for k in ('enhanced','adapted','extra','y','rs20'):
            if pc.any(pc.and_(pc.is_valid(a[k]),pc.is_null(b[k]))).as_py():
                raise ValueError('Lost prior support in '+k)
        ok=pc.is_valid(a['y'])
        if pc.any(ok).as_py():
            x,y=(pc.filter(t['y'],ok).to_numpy() for t in (a,b))
            if not np.isfinite(x-y).all():
                raise ValueError('Unverifiable prior targets')
            peak=max(peak,float(np.max(np.abs(x-y))))
            paired+=len(x)
        extra+=a['y'].null_count-b['y'].null_count
        checked+=len(a)
    if not checked or not np.isfinite(peak) or peak>2e-4:
        raise ValueError('Unexplained change to a previously comparable target')
    return dict(protected_rows=checked,paired_y=paired,additional_labels=extra,max_prior_delta_bp=peak*1e4)


def checked(layout,b,ek,part):
    spec=binding(layout,b,ek,part)
    dest=folder(layout,spec)
    doc=inputs.verified(dest,spec)
    snapshot=storage.read(safe_child(dest,'reconciliation.json'))
    if (snapshot['panel']!=doc['sha256'] or snapshot['source']!=doc['id']
        or doc['version']!=storage.digest([doc['daily']['original_version'],doc['id']])
        or doc['daily']['prior']!=spec['parent'] or snapshot['audit']['protected_rows']!=
           sum(doc['counts'].get(s,{}).get('candidate',0) for s in plan.ACTIVE)):
        raise ValueError('Unbound new market evidence')
    return dest,doc,snapshot


def run(layout,b,ek,part,*,verify=False):
    spec=binding(layout,b,ek,part)
    dest=folder(layout,spec)
    meter=JobMeter()
    sources,meta=deep.panels(layout,b,ek)
    before=sources[BLOCKS.index(part)]
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        series,receipts={},{}
        for s in plan.ACTIVE:
            series[s],receipts[s]=supplier.read(layout.data,s)
        def build(tmp):
            if part=='early':
                loaded,_=early.load(layout,b,early.bind(layout,b,ek))
            else:
                loaded,_=li.market(layout,b)
            v,limit,sessions,members,prices=loaded
            if v['version']!=meta['source']['delivery'][BLOCKS.index(part)] or limit!=li.END:
                raise ValueError('Changed original stock input')
            updated=SectorHistory(prices,series)
            ver=storage.digest([v['version'],storage.digest(spec)])
            receipt=dict(original_version=v['version'],cutoff=li.END,strict_admission=False,prior=spec['parent'],
                         sector_history=receipts,version=ver)
            print('market',part,len(sessions),meter.snapshot(),flush=True)
            inputs.assemble(spec,tmp,(dict(v,version=ver),limit,sessions,members,updated),receipt)
            doc=inputs.verified(tmp,spec)
            proof=audit(before,tmp)
            if doc['calendar']!=storage.read(safe_child(before,'manifest.json'))['calendar']:
                raise ValueError('Calendar changed')
            storage.write(tmp/'reconciliation.json',dict(panel=doc['sha256'],source=doc['id'],audit=proof))
        changed=not verify and storage.publish(dest,build)
        gc.collect()
        _,doc,proof=checked(layout,b,ek,part)
        if (storage.digest(receipts)!=storage.digest(doc['daily']['sector_history'])
            or not changed and audit(before,dest)!=proof['audit']):
            raise ValueError('Reconciliation mismatch')
        trial.result=dict(id=doc['id'],part=part,dates=len(doc['calendar']),audit=proof['audit'],
            new_fits=0,new_bytes=storage.tree_bytes(dest) if changed else 0,
            mature={s:[doc['counts'].get(s,{}).get(k,0) for k in
                       ('candidate','base34_mature','adapted32_mature','custom_mature')] for s in plan.ACTIVE},
            resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


def panels(layout,b,ek):
    _,meta=deep.panels(layout,b,ek)
    first,last=[checked(layout,b,ek,p) for p in BLOCKS]
    a,c=first[1],last[1]
    if (set(a['calendar'])&set(c['calendar']) or {**a['calendar'],**c['calendar']}!=meta['calendar']
            or storage.digest(a['daily']['sector_history'])!=storage.digest(c['daily']['sector_history'])):
        raise ValueError('Inconsistent industry inputs')
    src=dict(parent=meta['id'],early=a['id'],current=c['id'],sha=[a['sha256'],c['sha256']],
             versions=[a['version'],c['version']],proofs=[storage.digest(item[2]) for item in (first,last)])
    return (first[0],last[0]),dict(meta,id=storage.digest(src),version=storage.digest(src['versions']),
                                   sha256=storage.digest(src['sha']),source=src)
