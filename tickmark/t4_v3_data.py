"""One read of a pre-cutoff monthly release for all selectors and order sizes."""
from collections import Counter,defaultdict
from datetime import date
from functools import lru_cache
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import storage, t4_v3 as v, t4_wide as w
from .layout import safe_child

FOLD=(2830,2850)
W=355
SHORT=175

class Market:
    def __init__(self):
        self.plan=v.plan()
        self.manifest,self.schema=v.release()
        self.months=tuple(self.manifest['source_months'])
        self.calendar=storage.read(v.checked(v.MARKET,'calendar.json',self.manifest['files']['calendar.json']))
        self.days=tuple(sorted(self.calendar))
        if max(self.days)>=w.END or self.months!=tuple(sorted({d[:7] for d in self.days})):
            raise ValueError('Unbounded V3 trading calendar')
        self.time={d:i for i,d in enumerate(self.days)}
        self.spans=self.plan['input']['spans']
        self.supp=set(self.schema['supplementary_symbols'])

    def table(self,month,part,columns=None):
        if month not in self.months or month>=w.END[:7]:
            raise ValueError('Month outside V3')
        name=part+'/'+month+'.parquet'
        path=v.checked(v.MARKET,name,self.manifest['files'][name])
        table=pq.ParquetFile(path)
        if table.schema.names!=[f[0] for f in self.schema['fields'][part]]:
            raise ValueError('Delivery schema drift')
        j=table.schema.names.index('session') if 'session' in table.schema.names else None
        if j is not None:
            for i in range(table.num_row_groups):
                s=table.metadata.row_group(i).column(j).statistics
                if not s or not s.has_min_max or s.null_count or not str(s.min)[:7]==str(s.max)[:7]==month:
                    raise ValueError('Undated or mixed partition')
        return table.read(columns=columns,use_threads=False)

    def roster(self,month):
        q=self.table(month,'security_days')
        m=self.table(month,'source_map')
        keys=q['sample_id'].to_numpy()
        if np.any(np.diff(keys)!=1):
            raise ValueError('Non-contiguous monthly map')
        src=m['source_set'].to_numpy()
        pos=m['sample_id'].to_numpy()-keys[0]
        if np.any((pos<0)|(pos>=len(q))):
            raise ValueError('Unknown sample')
        names=q['asset'].to_numpy()
        extra=np.isin(names[pos],list(self.supp))
        use=(src!='etf_27') | ~extra
        if np.any((src=='etf_4_supplement')&~extra):
            raise ValueError('Wrong ETF supplement')
        selected=np.flatnonzero(use)
        ix=pos[use]
        days=np.array([d.isoformat() for d in q['session'].to_pylist()])
        if not np.array_equal(np.array(self.days)[m['calendar_index'].to_numpy()],days[pos]):
            raise ValueError('Calendar index changed')
        order=np.lexsort((names[ix],days[ix]))
        ix=ix[order]
        selected=selected[order]
        if len(set(zip(days[ix],names[ix])))!=len(ix):
            raise ValueError('A security-day was counted twice')
        fund=q['instrument'].to_numpy()[ix]=='ETF'
        if not np.array_equal(fund,np.isin(src[selected],['etf_27','etf_4_supplement'])):
            raise ValueError('Invalid security role')
        segment=np.full(len(ix),-1,dtype=np.int8)
        for i in np.flatnonzero(fund):
            a,d=names[ix[i]],days[ix[i]]
            parts=[j for j,(lo,hi) in enumerate(self.spans[a]) if lo<=d<=hi]
            if len(parts)!=1:
                raise ValueError('Unknown ETF strategy')
            segment[i]=parts[0]
        width=q['valid_minutes'].to_numpy()
        if not np.isin(width,[SHORT,W]).all():
            raise ValueError('Unknown decision length')
        offsets=np.r_[0,width.cumsum()]
        r=q.take(pa.array(ix))
        ans={k:r[k].to_numpy() for k in r.column_names if k not in w.DAILY}
        ans.update(day=m['calendar_index'].to_numpy()[selected].astype('i2'),date=days[ix],segment=segment,
                   row=m['source_row'].to_numpy()[selected],fund=fund,source=src[selected],pos=ix,
                   daily=np.column_stack([r[k].to_numpy() for k in w.DAILY]),
                   offset=offsets[ix],total=offsets[-1],all_keys=keys)
        if not np.array_equal(ans['has_all_34'],np.isfinite(ans['daily']).all(axis=1)):
            raise ValueError('Daily masks changed')
        return ans

    def fields(self,month,r,block,chosen=None):
        rows=np.arange(len(r['day'])) if chosen is None else chosen
        if block=='minutes':
            names=self.schema['intraday_features']
            table=self.table(month,block,['sample_id','minute_from_open','anchor_30m','prior_5m_count',
                                          'prior_5m_zero_volume',*names])
            n=r['valid_minutes'][rows]
            if len(table)!=r['total']:
                raise ValueError('Missing decision slots')
            where=r['offset'][rows,None]+np.arange(W)
            valid=np.arange(W)<n[:,None]
            take=where[valid]
            if not (np.array_equal(table['sample_id'].to_numpy()[take],np.repeat(r['sample_id'][rows],n))
                    and np.array_equal(table['minute_from_open'].to_numpy()[take],np.nonzero(valid)[1]+29)):
                raise ValueError('Misaligned minute slots')
            x=np.full((len(rows),W,len(names)),np.nan,'f')
            where[~valid]=0
            for j,k in enumerate(names):
                x[:,:,j]=table[k].to_numpy()[where]
            x[~valid]=np.nan
            anchor=np.where(valid,table['anchor_30m'].to_numpy()[where],-1).astype('i2')
            if (np.any(anchor[:,:2]>=0) or np.isfinite(x[:,:2,6:]).any() or
                (anchor>np.arange(W)[None,:]-2).any(where=anchor>=0)):
                raise ValueError('Unreleased thirty-minute bar')
            return dict(live=x,anchor=anchor,prior_count=np.where(valid,table['prior_5m_count'].to_numpy()[where],0),
                        zero=np.where(valid,table['prior_5m_zero_volume'].to_numpy()[where],False))
        if block=='half_hour':
            t=self.table(month,block)
            idx=np.searchsorted(r['all_keys'],t['sample_id'].to_numpy())
            j=t['minute_from_open'].to_numpy()//30-1
            if (np.any(j<0) or np.any(j>=12) or not np.array_equal(r['all_keys'][idx],t['sample_id'].to_numpy())):
                raise ValueError('Unmatched legacy marks')
            a=np.full((len(r['all_keys']),12,13),np.nan)
            for z,k in enumerate(self.schema['half_hour_features']):
                a[idx,j,z]=t[k].to_numpy()
            return a[r['pos'][rows]]
        if block=='close_marks':
            t=self.table(month,block)
            if not np.array_equal(r['all_keys'],t['sample_id'].to_numpy()):
                raise ValueError('Unmatched last mark')
            return t['session_close'].to_numpy()[r['pos'][rows]]
        raise ValueError('Unknown market projection')
