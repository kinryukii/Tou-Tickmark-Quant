"""Read-only, as-of T2 view keyed by a frozen T3 group. No trading or selection policy."""
import re
import pyarrow.parquet as pq
from . import storage, t2_tech_aligned as job
from .layout import safe_child


def _rows(root,index,run,key,views):
    info=index['units'][key]
    folder=safe_child(root,key)
    saved=job.fit.verify(folder,dict(run=run,key=key,weights=info['training']),[job.fit.OOF])
    if storage.digest(saved)!=info['results']:
        raise ValueError('Unverified T2 prediction dependency')
    fields=['session','decision_at','target_etf','execution_start','end_at','fold_start']
    for view in views:
        fields.extend(view+'_'+head for head in (*job.fit.TARGETS,'reason'))
    source=pq.ParquetFile(safe_child(folder,job.fit.OOF))
    for block in source.iter_batches(batch_size=1024,columns=fields,use_threads=False):
        for row in block.to_pylist():
            if (row['target_etf']!=info['symbol'] or row['session']!=row['decision_at'][:10]
                    or row['decision_at']>=job.src.CUT):
                raise ValueError('Unexpected T2 as-of identity')
            yield row


def iter_state(project,run,group):
    """Return own ETF, T3 anchor and conditional estimates separately on the common clock."""
    if not re.fullmatch('[0-9a-f]{64}',run):
        raise ValueError('Full aligned T2 run identity required')
    meta=safe_child(job.scope(project,'training',run),'index')
    job.fit.verify(meta,dict(run=run),['index.json'])
    index=storage.read(safe_child(meta,'index.json'))
    if storage.digest(dict(stage='fit',spec=index['spec']))!=run:
        raise ValueError('Unverified T2 design')
    binding=index['spec']['binding']
    if group not in binding['routing'] or binding['cutoff']!=job.src.CUT:
        raise ValueError('Unknown T3 group or invalid cutoff')
    route=binding['routing'][group]
    symbol,anchor=route['symbol'],route['anchor']
    if (index['units']['group_'+group]['symbol']!=anchor or
            any(index['units']['etf_'+s]['symbol']!=s for s in {symbol,anchor})):
        raise ValueError('Changed T3 target mapping')
    root=job.scope(project,'results',run)
    keys=list(dict.fromkeys(['etf_'+symbol,'etf_'+anchor,'group_'+group]))
    streams=[_rows(root,index,run,k,job.f.CONTEXT if k.startswith('group_') else job.f.VIEWS)
             for k in keys]
    first,last,expected=index['shared_calendar']
    previous=''
    seen=0
    for batch in zip(*streams,strict=True):
        row=batch[0]
        d=row['session']
        if d<=previous or any(any(z[k]!=row[k] for k in ('decision_at','execution_start','end_at','fold_start'))
                              for z in batch[1:]):
            raise ValueError('ETF and T3 group clocks differ')
        previous=d
        if not first<=d<=last:
            continue
        seen+=1
        yield dict(group=group,theme=route['theme'],session=d,decision_at=row['decision_at'],
                   own=row,anchor=batch[-2],context=batch[-1])
    if seen!=expected:
        raise ValueError('Incomplete T3 common calendar')
