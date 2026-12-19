"""Full integer-deadline induction with a bounded sector-local, transposed working file."""
from tempfile import TemporaryFile
import numpy as np
from . import (t4_timing_models as tm,t4_wide as w,t4_wide_bank as b,t4_wide_two as two,
               t4_sector_models as solvers)

DEPENDENCIES=('t4_timing_models','t4_sector_models','t4_sector_data','t4_wide_two')
ROLLING=('a_mars_rolling','b_mars_rolling')
# Each record is one aligned remaining minute for one stock date and four original orders.
RECORD=np.dtype([('h','f4',(2,5)),('v','f4',(9,)),('schedule','i2',(2,)),
                 ('now','f8',(4,2)),('capacity','f8',(4,2))])
SPACING={'backward':252,'backward2y':504,'backward3y':756}


def protocol(group):
    return dict(arms=tm.ARMS+ROLLING,step=SPACING[group],first=30,source=132,states=tm.MODEL_SPEC,
        reference="expanding. Every prior admitted order, every integer state. No cross-industry averages.",
        control="most recent 30 exchange sessions, same renewal dates, clock and live MARS",
        fit_clock="fixed exchange-session step, new expanding fit after last historical close",
        paired=solvers.MODEL_SPEC,weight="one per eligible paired head and remaining minute",
        missing="earlier information layer or current capacity action, retry when information returns",
        storage="anonymous temporary working file in training, append mature rows only, keep committed models",
        peak_limit_bytes=3*1024**3)


def transpose(a):
    n=len(a['day'])
    width=int(a['width'][0])
    if np.any(a['width']!=width):
        raise ValueError('Unaligned session deadline')
    p=a['paths'][:,:,:,0,:width].reshape(n*4,width,2).copy()
    p[:,:,1][p[:,:,1]<0]=np.nan
    eligible=np.isfinite(p).sum(axis=1)>=2
    sched=a['schedule'][:,:,:width]
    waits=b.grid(sched.reshape(-1,width),np.full(2*n,width-1))
    later=p[np.arange(len(p))[:,None],np.repeat(waits,2,axis=0)]
    output=np.empty((width,n),RECORD)
    output['h']=a['history'][:,:,:width].transpose(2,0,1,3)[::-1]
    output['v']=a['live'][:,:width].swapaxes(0,1)[::-1]
    output['schedule']=sched.transpose(2,0,1)[::-1]
    output['now']=p.transpose(1,0,2)[::-1].reshape(width,n,4,2)
    output['capacity']=later.transpose(1,0,2)[::-1].reshape(width,n,4,2)
    return output,eligible


class History:
    def __init__(self,folder):
        self.file=TemporaryFile(dir=folder,prefix='.backward-',mode='w+b')
        self.segments=[]
        self.support=[]
        self.widths=[]
        self.count=0

    def append(self,a):
        if not np.array_equal(a['idx'],self.count+np.arange(len(a['day']))):
            raise ValueError('Out of order in backward history')
        records,heads=transpose(a)
        width,n=records.shape
        mark=self.file.seek(0,2)
        self.file.write(memoryview(records).cast('B'))
        self.segments.append((self.count,self.count+n,width,mark))
        self.support.append(heads)
        self.widths.append(a['width'])
        self.count+=n

    def add(self,bk,ids,guard):
        if not len(ids):
            return
        if ids[-1]+1<self.count or ids[0]!=0:
            raise ValueError('Expanding history cannot shrink')
        ix=ids[self.count:]
        cuts=np.r_[0,np.flatnonzero(np.diff(bk.meta['width'][ix]))+1,len(ix)]
        for first,last in zip(cuts[:-1],cuts[1:]):
            for j in range(first,last,384):
                guard()
                part=ix[j:min(j+384,last)]
                self.append(bk.load(part,stress=0))
        self.file.flush()

    def read(self,r,start):
        blocks=[(lo,hi,mark) for lo,hi,width,mark in self.segments if r<width and hi>start]
        total=sum(hi-max(start,lo) for lo,hi,_ in blocks)
        values=np.empty(total,RECORD)
        done=0
        for lo,hi,mark in blocks:
            begin=max(start,lo)
            self.file.seek(mark+(r*(hi-lo)+begin-lo)*RECORD.itemsize)
            n=hi-begin
            count=self.file.readinto(values[done:done+n])
            if count!=n*RECORD.itemsize:
                raise OSError('Incomplete mapped T4 minute')
            done+=n
        return values


def matrix(records,minute,remaining):
    # Reuse the registered order feature encoding and restore absolute clocks.
    part=dict(day=minute,width=np.full(len(records),remaining+1,np.int32),
              history=records['h'][:,:,None,:],live=records['v'][:,None,:])
    buys=b.fixed(part,1,0).reshape(-1,26)
    buys[:,1]=np.repeat(60+minute,2)
    x=np.repeat(buys,2,axis=0)
    x[1::2,6:15:3]*=-1
    return x


def induction(history,start,primary,guard):
    arms=tm._PRIMARY if primary else tm._ARMS
    own=np.asarray([arm.wait=='own' for arm in arms])
    eligible=np.concatenate(history.support)[4*start:]
    keep=eligible.any(axis=1)
    lengths=np.concatenate(history.widths)[start:].astype(np.int32)
    current=history.read(0,start)
    continuation=np.repeat(current['now'].reshape(-1,1,2),len(arms),axis=1)
    seen=np.zeros_like(continuation,bool)
    levels=[]
    candidate=np.zeros((len(arms),2),np.int64)
    used=np.zeros_like(candidate)
    for r in range(1,int(max(lengths))):
        if r==1 or r%15==0:
            guard()
        stocks=lengths>r
        orders=np.repeat(stocks,4)
        valid=keep[orders]
        positions=np.flatnonzero(orders & keep)
        if not len(positions):
            levels.append(None)
            continue
        rec=history.read(r,start)
        clocks=lengths[stocks]-1-r
        minute=np.repeat(clocks,4)[valid]
        x=matrix(rec,clocks,r)[valid]
        side=(positions%2).astype(np.int8)
        scheduled=np.repeat(rec['schedule'].reshape(-1),2)[valid]
        now=rec['now'].reshape(-1,2)[valid]
        later=continuation[positions]
        later[:,~own,:]=rec['capacity'].reshape(-1,2)[valid,None,:]
        labels=(later-now[:,None,:])*np.array([1,-1])
        ready,paired,available=tm._fit_masks(x,arms,np.isfinite(now),labels)
        candidate+=available
        used+=paired.sum(axis=0)
        level=tm._fit_level(x,labels,paired,side,arms)
        levels.append(level)
        go,_=tm._decisions(x,side,scheduled,minute,level,arms,ready,own_wait_only=True)
        i,j=np.where(go)
        continuation[positions[i],j]=now[i]
        seen[positions]|=paired
        del x,labels,later,paired,rec
    count=seen.sum(axis=0)
    return dict(levels=tuple(levels),primary_only=primary,
        eligible=dict(training_plan_count=len(eligible),possibly_pairable_any_head=int(keep.sum()),
                      possibly_pairable_by_head=eligible.sum(axis=0).tolist()),
        coverage={arm.name:dict(available_now=candidate[i].tolist(),paired_used=used[i].tolist(),
                     distinct_fit_orders=count[i].tolist()) for i,arm in enumerate(arms)})


def train(engine):
    bk=engine.bk
    ids=bk.history(engine.origin)
    recent=bk.history(engine.origin,30)
    if not len(ids):
        return (None,None),dict(orders=0),0
    if 'history' not in engine.cache:
        engine.cache['history']=History(engine.training)
    archive=engine.cache['history']
    archive.add(bk,ids,engine.guard)
    primary=induction(archive,0,False,engine.guard)
    control=None
    if len(recent):
        control=primary if len(recent)==len(ids) else induction(archive,int(recent[0]),True,engine.guard)
    models=[primary] if control is primary or control is None else [primary,control]
    count=sum(head is not None for item in models for level in item['levels'] if level
              for direction in level for model in direction for head in model)
    if engine.origin==bk.stop:
        archive.file.close()
    return (primary,control),dict(expanding=tm.fit_receipt(primary),rolling=tm.fit_receipt(control) if control else None,
            heads=count,fresh=len(recent),days=len(ids)),count


def predict(engine,models,details,out):
    bk=engine.bk
    primary,control=models
    reasons={'model_trigger':0,'deadline_attempt':1,'capacity_fallback':2,'clock_fallback':5}
    fall=np.zeros_like(out.start,dtype=np.int16)
    for n in (b.WIDTH,b.SHORT):
        parts=np.flatnonzero(bk.meta['width'][out.rows]==n)
        for lo in range(0,len(parts),448):
            idx=parts[lo:lo+448]
            rows=out.rows[idx]
            a=bk.load(rows,fields=two.FEATURES)
            sched=np.repeat(a['schedule'][:,:,:n].reshape(-1,n),2,axis=0)
            x=np.stack([b.fixed(a,n,side) for side in (0,1)],axis=1).reshape(-1,n,26)
            block=dict(x=x.reshape(-1,26),schedule=sched,side=np.tile([0,1],2*len(idx)))
            actions=tm.actions(block,primary) if primary else {}
            others=actions if control is primary else (tm.actions(block,control) if control else {})
            for j,name in enumerate(engine.arms):
                seq=others.get(name[:-8]) if name.endswith('_rolling') else actions.get(name)
                if seq is None:
                    out.start[idx,:,:,j]=sched[:,0].reshape(-1,2,2)
                    out.reason[idx,:,:,j]=3
                else:
                    out.start[idx,:,:,j]=np.asarray([v['start'] for v in seq]).reshape(-1,2,2)
                    out.reason[idx,:,:,j]=np.asarray([reasons[v['reason']] for v in seq]).reshape(-1,2,2)
                    fall[idx,:,:,j]=np.asarray([v['fallback_minutes'] for v in seq]).reshape(-1,2,2)
            engine.guard()
    out.extra['fallback_minutes']=fall
