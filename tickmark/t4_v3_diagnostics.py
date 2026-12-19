"""Per-date diagnostics for T4.1. Keep intensity by order and accuracy by decision date separate."""
import numpy as np
from . import t4_v3_calibration as cal,t4_v3_upper as upper,t4_v3_batch as batch,t4_v3 as v

NAMES=(*('forecast.'+name for name in batch.METRICS),*('truth.'+name for name in batch.METRICS),
       *('mae.'+name for name in batch.METRICS),'brier','risk_covered','risk_mean_excess_bp')
TERMS=upper.SHAPE

def divide(x,y):
    return np.divide(x,y,out=np.full(np.broadcast_shapes(np.shape(x),np.shape(y)),np.nan),where=y>0)

def summarize(raw):
    if raw.shape[-1]!=cal.M or np.any(~np.isfinite(raw)):
        raise ValueError('Invalid diagnostic day')
    pairs=raw[...,20:30]
    if (np.any(pairs>raw[...,:10]) or np.any(pairs>raw[...,10:20]) or
        np.any(raw[...,63]>raw[...,62]) or np.any(raw[...,64]>raw[...,63])):
        raise ValueError('Unpaired calibration outcomes')
    support=np.concatenate((pairs,pairs,pairs,raw[...,60:61],raw[...,63:64],raw[...,63:64]),axis=-1)
    values=np.concatenate((raw[...,30:60],raw[...,61:62],raw[...,64:66]),axis=-1)
    return divide(values,support)

class Report:
    def __init__(self,years):
        self.years=np.asarray(years,dtype='i4')
        if self.years.ndim!=1 or not len(years) or self.years.max()>=int(v.w.END[:4]):
            raise ValueError('Unknown development date')
        self.totals=np.zeros((*TERMS,cal.M))
        self.means=np.zeros((*TERMS,len(NAMES)))
        self.dates=np.zeros_like(self.means,dtype='i4')
        self.n=0
        self.last=-1
        self.primary=np.flatnonzero(upper.model.paths.PARENTS==v.STUDY['primary'])
        self.annual={}
    def add(self,days,count,raw):
        if not len(days):return
        if (raw.shape!=(len(days),*TERMS,cal.M) or days[0]<=self.last or (days[1:]<=days[:-1]).any()
            or not (count>0).all() or count.shape!=days.shape or days[-1]>=len(self.years)):
            raise ValueError('Overlapping diagnostic dates or wrong shape')
        self.last=days[-1]
        self.n+=int(count.sum())
        if np.any(raw[...,:20]>count[:,None,None,None,None,None]):
            raise ValueError('Too many pre-approval orders')
        mean=summarize(raw)
        self.totals+=raw.sum(axis=0)
        self.means+=np.nansum(mean,axis=0)
        self.dates+=np.isfinite(mean).sum(axis=0).astype('i4')
        for y in np.unique(self.years[days]):
            use=self.years[days]==y
            q=mean[use][:,self.primary]
            if y not in self.annual:
                self.annual[y]=[np.zeros_like(q[0]),np.zeros_like(q[0],dtype='i4'),0]
            row=self.annual[y]
            row[0]+=np.nansum(q,axis=0)
            row[1]+=np.isfinite(q).sum(axis=0).astype('i4')
            row[2]+=int(count[use].sum())
    def close(self):
        years=np.asarray(sorted(self.annual),dtype='i4')
        yearly=np.empty((len(years),len(self.primary),*TERMS[1:],len(NAMES)))
        valid=np.empty_like(yearly,dtype='i4')
        rows=np.empty(len(years),dtype='i4')
        for j,y in enumerate(years):
            z,n,rows[j]=self.annual[y]
            yearly[j]=divide(z,n)
            valid[j]=n
        if rows.sum()!=self.n:
            raise ValueError('Lost orders by year')
        return dict(raw=self.totals,days=self.dates,date_means=divide(self.means,self.dates),
                    order_means=summarize(self.totals),years=years,yearly_10=yearly,yearly_days_10=valid,
                    yearly_rows=rows,primary=self.primary,terms=np.asarray(NAMES),counts=np.asarray(cal.NAMES))
