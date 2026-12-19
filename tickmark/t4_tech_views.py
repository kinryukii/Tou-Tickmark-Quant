"""Read the original XLK and losslessly compressed industry paths through one order-preserving bank."""
from argparse import ArgumentParser
from collections import OrderedDict
from datetime import datetime,timedelta
from types import SimpleNamespace
from contextlib import contextmanager
import numpy as np
import pyarrow as pa

from . import (storage,study,t4_tech_clock as clock,t4_tech_open_bank as opened,
               t4_tech_scope as local,t4_tech_inputs as inputs,t4_tech_project as project,
               t4_tech_universe as universe,t4_tech_blocks as blocks,t4_tech_time_rules as rules,
               t4_wide as w,t4_wide_bank as b,t4_wide_book as book,t4_wide_daily as daily,
               t4_wide_frames as frames)
from .resources import JobMeter
from .t4_sector import single_writer
from .t4_research_ten_hooks import temporary

SECTORS=tuple(w.SECTORS)
P=universe.P
HOLD='hold_'
ETF='etf_'
ALL='per_security'
SCHEMA=np.dtype([('row','i4'),('day','i2'),('rank','i2'),('has_daily','?'),('sector','U10'),
                ('which','i1'),('month','i2'),('pos','i4'),('groups','u2'),('funds','u8')])
CODE=('t4_tech_views','t4_tech_blocks','t4_tech_universe','t4_tech_scope','t4_tech_open_bank',
      't4_tech_time_rules','t4_tech_clock','t4_tech_project','t4_tech_sources','t4_wide_bank')
BUDGET=40*2**20


def stock_setup(binding,grid):
    m,old=inputs.verify(binding)
    prior,src=opened.reference(m['parent'])
    _,g=frames.source(grid)
    data=g['configuration']['input']
    if (storage.digest(g['configuration'])!=grid or g['clock']!=clock.POLICY or
        data['parent']!=binding or data['daily']!=prior.prior[0].name or
        data['tape']!=m['tape'] or sorted(g['months'])!=prior.months or
        data['calendar']!=storage.digest(prior.calendar) or
        g['configuration']['code']!=w.pipeline._implementation(*g['configuration']['code'])):
        raise ValueError('Different reference for non-parent stocks')
    group=universe.root(data['roster'],'membership')
    r=w.verify(group,data['roster'])
    if storage.file_hash(group/'manifest.json')!=data['commitment']:
        raise ValueError('Changed N-PORT routing')
    receipt=w.verify(opened.sources.location(data['source'],'ready'),data['source'])
    if storage.digest(receipt['months'])!=data['month_inputs'] or storage.digest(receipt['source'])!=data['source']:
        raise ValueError('Changed physical month routing')
    spec=dict(protocol=dict(universe.PLAN,stage='lossless, effective-date order index',
          ordering='by exchange day, immutable prior row. Membership is independently dated for every row.',
          overlay='All eligible equity constituents as of +29 including cross-industry and unclassified holdings.',
          assigned='No pooling for fitting. The single constant group code in a fund model is local to that model.'),
          input=dict(parent=m['parent'],additional=grid,roster=data['roster'],binding=binding,daily=data['daily'],
              tape=data['tape'],sources=[prior.sources,data['source']],symbols=r['universe'],
              manifests=[storage.digest(prior.hashes),storage.digest(g['months'])]),code=w.pipeline._implementation(*CODE))
    base=SimpleNamespace(**{**vars(prior),'projections':[m['parent'],grid],'commits_by_grid':[prior.hashes,g['months']],
           'raw_sources':[(prior.sources,prior.ready),(data['source'],receipt)],'symbols':r['universe'],
           'hashes':spec['input']['manifests'],'tape_key':data['tape']})
    return spec,storage.digest(spec),base,group


def shard(ref,which,j,verify=False):
    m=ref.months[j]
    key=ref.projections[which]
    folder=w.path('training','projections',key,m)
    if storage.file_hash(folder/'manifest.json')!=ref.commits_by_grid[which][m]:
        raise ValueError('Changed input month')
    meta=w.verify(folder,storage.digest([key,m]),all_files=verify)
    if meta['clock']!=clock.POLICY or meta['month']!=m:
        raise ValueError('Different first release')
    return folder,meta


def group_mask(x,name,symbols):
    if name==ALL:
        return np.ones(len(x),bool)
    if name.startswith(HOLD):
        return (x['funds']&(1<<symbols.index(name[len(HOLD):])))!=0
    if name not in SECTORS and not (name.startswith(ETF) and name[len(ETF):] in symbols):
        raise ValueError('Unregistered view')
    return x['sector']==name


def align(idx,table):
    positions=np.searchsorted(table['row'],idx['row'])
    if (not len(idx) or np.any(positions>=len(table)) or not np.array_equal(table['row'][positions],idx['row'])
        or np.any(np.diff(idx['row'])<=0) or np.any(np.diff(idx['day'])<0) or
        np.any((idx['rank']<1)|(idx['rank']>200))):
        raise ValueError('Lost portfolio linkage')
    for col in ('groups','funds'):
        known=table[col][positions]
        rest=idx['which']==1
        if not np.array_equal(idx[col][rest],known[rest]):
            raise ValueError('Changed ETF membership')
        idx[col]=known


def coverage(index,names,ref):
    start=next(i for i,d in enumerate(ref.days) if d[:7]>=ref.months[0])+b.FIRST
    count={}
    for name in names:
        t=index[group_mask(index,name,ref.symbols)]
        eligible=t[(t['day']>=start)&(t['rank']<=150)]
        count[name]=dict(days=len(t),score=len(eligible),plans=4*len(eligible),
             prior34=int(eligible['has_daily'].sum()),sessions=len(np.unique(eligible['day'])),
             outside_xlk=int((eligible['sector']!=P).sum()),no_parent=int((eligible['sector']=='unknown').sum()))
    return count


def create_index(folder,spec,key,ref,root,meter):
    pieces=[]
    for which in (0,1):
        for j,m in enumerate(ref.months):
            directory,commit=shard(ref,which,j,True)
            n=commit['coverage'].get('days',0)
            if not n:
                continue
            file='index.npz' if which else P+'.npz'
            with np.load(directory/file,allow_pickle=False) as raw:
                x=np.zeros(n,SCHEMA)
                for k in ('row','day','rank'):
                    x[k]=raw[k]
                x['which'],x['month'],x['pos']=which,j,np.arange(n)
                x['has_daily']=np.isfinite(raw['daily']).all(axis=1)
                if which:
                    x['sector']=raw['original_sector']
                    x['groups'],x['funds']=raw['groups'],raw['funds']
                    if set(x['sector'])-set(SECTORS)-{'unknown'} or np.any(x['sector']==P):
                        raise ValueError('Unexpected original sector')
                else:
                    x['sector']=P
                if ref.days[int(x['day'].min())][:7]!=m or ref.days[int(x['day'].max())][:7]!=m:
                    raise ValueError('Mismatched index month')
                pieces.append(x)
            if j%20==0:
                w.guard(meter)
    idx=np.concatenate(pieces)
    idx=idx[np.argsort(idx['row'])]
    table=np.load(root/'routing.npy',mmap_mode='r',allow_pickle=False)
    align(idx,table)
    if any(np.count_nonzero(idx['which']==i)!=r['coverage']['eligible_at_decision']
           for i,(_,r) in enumerate(ref.raw_sources)):
        raise ValueError('Lost stock-days in T4 view')
    names=[*SECTORS,*(HOLD+s for s in ref.symbols),ALL]
    np.save(folder/'order.npy',idx,allow_pickle=False)
    storage.write(folder/'spec.json',spec)
    w.seal(folder,key,coverage=coverage(idx,names,ref),symbols=ref.symbols,rows=len(idx))


def index_location(key):
    return universe.root(key,'index')


def complete_calendar(binding,grid):
    """Close only genuine no-roster months. Reuse each already sealed nonempty projection."""
    if w.path('training','inputs',grid).is_dir():
        return
    spec,actual,folder,meta,tape,ready=blocks.configuration(binding)
    if actual!=grid:
        raise ValueError('Cannot complete an unrelated version')
    absent={m for m in ready['months'] if not w.path('training','projections',grid,m).is_dir()}
    source=spec['input']['source']
    for m in absent:
        path=opened.sources.location(source,m)
        if storage.file_hash(path/'manifest.json')!=ready['months'][m]:
            raise ValueError('Unverified month')
        receipt=w.verify(path,storage.digest([source,m]))
        if receipt['coverage']['roster']!=0 or receipt['coverage'].get('eligible_at_decision',0)!=0:
            raise ValueError('An unprocessed month contains orders. Finish the normal grid: '+m)
    original=blocks.daily_batches
    def include_empty(path,routing,needed):
        pending=sorted(absent.intersection(needed))
        for m,names in original(path,routing,needed):
            while pending and pending[0]<m:
                yield pending.pop(0),{}
            if pending and pending[0]==m:
                pending.pop(0)
                if names:
                    raise ValueError('Empty roster conflicts with dated daily inputs')
            yield m,names
        for m in pending:
            yield m,{}
    revision=dict(protocol=dict(universe.PLAN,stage='include explicitly empty calendar months in existing block export'),
             input=dict(grid=grid,months=sorted(absent),evidence={m:ready['months'][m] for m in absent}),
             code=w.pipeline._implementation('t4_tech_views','t4_tech_blocks','t4_tech_sources'))
    with study.track(w.scope(),'fit',revision) as trial,temporary(blocks,'daily_batches',include_empty):
        blocks.export(binding)
        trial.result=dict(new_fits=0,new_bytes=0,accounting='sizes reported by the admitted original grid stage',
                          included=sorted(absent))


def build(binding,grid):
    complete_calendar(binding,grid)
    spec,key,ref,root=stock_setup(binding,grid)
    dest=index_location(key)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(universe.root(key,'index-lock')):
        w.emit('index_start',attempt=trial.attempt,index=key)
        made=storage.publish(dest,lambda tmp:create_index(tmp,spec,key,ref,root,meter))
        r=w.verify(dest,key)
        trial.result=dict(index=key,coverage=r['coverage'],new_fits=0,
            new_bytes=storage.tree_bytes(dest) if made else 0,resources=w.guard(meter))
        w.emit('index_end',attempt=trial.attempt,index=key,eligible=r['rows'],added=trial.result['new_bytes'],
               coverage={k:[v['score'],v['prior34']] for k,v in r['coverage'].items()})


def stock_reference(key):
    dest=index_location(key)
    r=w.verify(dest,key)
    saved=storage.read(dest/'spec.json')
    spec,actual,base,_=stock_setup(saved['input']['binding'],saved['input']['additional'])
    if key!=actual or storage.digest(saved)!=key:
        raise ValueError('Stale T4 index')
    return base,r,spec['input']['binding']


def path_subset(x,side,stress):
    if side is not None:
        x=x[:,:,side:side+1]
    if stress is not None:
        x=x[:,:,:,stress:stress+1]
    return x


def signature(p):
    v=p.stat()
    return v.st_size,v.st_mtime_ns


def read_grid(f,dtype,offset,positions,cache,prefix,*,budget=BUDGET):
    """One lossless record per selected stock-day. Only keep the recent lookback in memory."""
    out=np.empty(len(positions),dtype)
    n=max(1,budget//dtype.itemsize)
    for i,j in enumerate(positions):
        key=prefix,int(j)
        if key in cache:
            blob=cache[key]
            cache.move_to_end(key)
        else:
            start,stop=map(int,offset[j:j+2])
            if not 0<=start<stop:
                raise ValueError('Invalid T4 compression offset')
            f.seek(start)
            blob=blocks.CODEC.decompress(f.read(stop-start),dtype.itemsize)
            cache[key]=blob
            if len(cache)>n:
                cache.popitem(last=False)
        out[i]=np.frombuffer(blob,dtype=dtype,count=1)[0]
    return out


class MappedBank(local.ParentBank):
    def __init__(self,ref,name):
        self.ref=ref
        self.sector=name
        self.day0=next(i for i,d in enumerate(ref.days) if d[:7]>=ref.months[0])
        self.stop=max(i for i,d in enumerate(ref.days) if d[:7]<=ref.months[-1])+1
        self.clocks=np.array([int((datetime.fromisoformat(ref.calendar[d][1])+timedelta(minutes=1)).timestamp())
                              for d in ref.days],np.int64)*10**9
        self.origins=np.array([int((datetime.fromisoformat(ref.calendar[d][0])+timedelta(minutes=clock.FIRST)).timestamp())
                               for d in ref.days],np.int64)*10**9
        if np.any(self.clocks[:-1]>=self.origins[1:]) or ref.days[-1]>=w.END:
            raise ValueError('Training labels not mature')
        original=np.load(index_location(ref.index)/'order.npy',mmap_mode='r',allow_pickle=False)
        x=original[group_mask(original,name,ref.symbols)]
        if x.dtype!=SCHEMA or not len(x) or len(x)!=ref.support['coverage'][name]['days']:
            raise ValueError('Changed sample size, or no stocks admitted')
        self.order=x
        self.which=x['month'].astype(np.int32)*3+x['which']
        self.groups={}
        self.cache=OrderedDict()
        self.quotes=OrderedDict()
        self.meta={}
        self.commits=[storage.digest(ref.id),ref.support['files']['order.npy']]
        for code in np.unique(self.which):
            month,which=divmod(int(code),3)
            # Each group is a sorted, possibly non-contiguous subset of the original month.
            lo,hi=np.searchsorted(x['month'],[month,month+1])
            ids=np.flatnonzero(self.which[lo:hi]==code)+lo
            pos=x['pos'][ids]
            folder,receipt=shard(ref,which,month,False)
            file=folder/('index.npz' if which else P+'.npz')
            block=folder/'grid.bin' if which else file
            for link in set((file,block))|({folder/'layout.json'} if which else set()):
                if storage.file_hash(link)!=receipt['files'][link.name]:
                    raise ValueError('Substituted T4 grid')
            self.commits.append(storage.digest(receipt['files']))
            group=SimpleNamespace(path=block,version=signature(block),which=which,month=ref.months[month],
                                  ids=ids,pos=pos)
            with np.load(file,allow_pickle=False) as raw:
                for k in b.META:
                    val=raw[k][pos]
                    if k not in self.meta:
                        self.meta[k]=np.empty((len(x),*val.shape[1:]),dtype='<U64' if k=='asset' else val.dtype)
                    self.meta[k][ids]=val
                    if not np.array_equal(self.meta[k][ids],val,equal_nan=val.dtype.kind in 'fc'):
                        raise ValueError('Lossy input link')
                if which:
                    layout=storage.read(folder/'layout.json')
                    group.dtype=blocks.dtype_of(layout)
                    group.offset=raw['offset']
                    if (group.dtype.hasobject or set(group.dtype.names)!=set(blocks.GRID)
                        or group.offset[-1]!=group.version[0] or np.any(np.diff(group.offset)<=0)
                        or not np.array_equal(raw['original_sector'][pos],x['sector'][ids])):
                        raise ValueError('Wrong compressed T4 layout')
                else:
                    group.header=local.member_offsets(file)
            self.groups[code]=group
        self.meta['idx']=np.arange(len(x))
        unique,back=np.unique(self.meta['asset'],return_inverse=True)
        self.meta['ticker_id']=np.asarray([b.research._asset_id(s) for s in unique],np.int64)[back]
        if (any(not np.array_equal(x[k],self.meta[k]) for k in ('rank','day','row')) or
            not np.array_equal(np.isfinite(self.meta['daily']).all(axis=1),x['has_daily']) or
            not np.isin(self.meta['width'],[project.WIDTH,project.SHORT]).all() or
            x['day'][0]<self.day0 or x['day'][-1]>=self.stop or np.any(np.diff(x['day'])<0)
            or len(np.unique(self.meta['ticker_id']))!=len(unique)):
            raise ValueError('Misaligned compressed input')
        self.commits.append(storage.digest(self.meta['row'].tolist()))

    def load(self,rows,fields=b.NORMAL,*,side=None,stress=None):
        rows=local.rows_for(rows,len(self.order))
        out=self.subset(rows)
        names=tuple(k for k in fields if k not in out)
        if not names:
            return out
        if set(names)-set(blocks.GRID):
            raise ValueError('Unexpected field')
        codes=self.which[rows]
        for code in np.unique(codes):
            ids=np.flatnonzero(codes==code)
            g=self.groups[code]
            if signature(g.path)!=g.version:
                raise ValueError('Changed T4 month')
            pos=self.order['pos'][rows[ids]]
            if g.which:
                with g.path.open('rb',buffering=0) as f:
                    data=read_grid(f,g.dtype,g.offset,pos,self.cache,int(code))
            for k in names:
                if g.which:
                    view=data[k]
                else:
                    dt,at,shape=g.header[k]
                    view=np.memmap(g.path,dtype=dt,mode='r',offset=at,shape=shape)
                if k=='paths':
                    view=path_subset(view,side,stress)
                if k not in out:
                    out[k]=np.empty((len(rows),*view.shape[1:]),dtype=view.dtype)
                if out[k].dtype!=view.dtype:
                    raise ValueError('Grid dtype drift')
                out[k][ids]=view if g.which else view[pos]
                del view
            if g.which:
                del data
        return out

    def raw(self,rows):
        rows=local.rows_for(rows,len(self.order))
        out=np.full((len(rows),390,5),np.nan)
        codes=self.which[rows]
        for code in np.unique(codes):
            if code not in self.quotes:
                g=self.groups[code]
                names={int(self.order['row'][i]):dict(day=self.name(int(self.order['day'][i])),
                       asset=str(self.meta['asset'][i]),vendor=int(self.meta['feed'][i])) for i in g.ids}
                if g.which==2:
                    iterator=self.ref.read_etf(g.month,names)
                else:
                    source,ready=self.ref.raw_sources[g.which]
                    iterator=project.archive(self.ref.tape,source,ready,g.month,names)
                found={}
                for x in iterator:
                    rid=x['row']
                    if rid in found or x['vendor']!=names[rid]['vendor']:
                        raise ValueError('Sequence is from another path')
                    found[rid]=np.frombuffer(x['tape'],dtype='<f8').reshape(-1,5)
                if set(found)!=set(names):
                    raise ValueError('Missing sequence rows')
                self.quotes[code]=found
                if len(self.quotes)>6:
                    self.quotes.popitem(last=False)
            self.quotes.move_to_end(code)
            for i in np.flatnonzero(codes==code):
                value=self.quotes[code][int(self.order['row'][rows[i]])]
                out[i,:len(value)]=value
        empty=out[:,:,4]==0
        out[:,:,:4][empty]=out[:,:,3][empty,None]
        return out


def source_info(original):
    """Check every original industry against the frozen prior before attaching a fund label."""
    def read(cat,bk,ids):
        if not bk.sector.startswith(HOLD) and bk.sector!=ALL:
            return original(cat,bk,ids)
        sectors=bk.order['sector'][ids]
        tables=[]
        order=[]
        for sector in np.unique(sectors):
            part=np.flatnonzero(sectors==sector)
            shadow=SimpleNamespace(meta=bk.meta,sector=str(sector),name=bk.name)
            tables.append(original(cat,shadow,ids[part]))
            order.extend(part.tolist())
        data=pa.concat_tables(tables).take(pa.array(np.argsort(order)))
        if not np.array_equal(data['sector'].to_numpy(),sectors):
            raise ValueError('Wrong industry identity')
        data=data.append_column('original_sector',data['sector'])
        return data.set_column(data.schema.get_field_index('sector'),'sector',pa.array([bk.sector]*len(ids)))
    return read


@contextmanager
def provider(base,support,key,name,optimizer,extra_code=()):
    if name not in support['coverage'] or support['coverage'][name]['days']<1:
        raise ValueError('Missing coverage for '+name)
    ident=dict(index=key,name=name,prior=base.tape['daily'],opening=clock.POLICY,optimizer=optimizer,
        order_index=support['files']['order.npy'],modules=w.pipeline._implementation(*CODE,*extra_code))
    ref=SimpleNamespace(**{**vars(base),'id':ident,'index':key,'support':support})
    def frames_for(tape,partial=None):
        if tape!=base.tape_key or partial is not None:
            raise ValueError('Only committed full training')
        return ref
    def get_bank(source,label):
        if source is not ref or label!=name:
            raise ValueError('Wrong group entered local fitting')
        return MappedBank(ref,label)
    sector_codes=SECTORS if name in SECTORS else (name,)
    with rules.activate():
        rule=dict(w.PROTOCOL,purpose=universe.PLAN['contexts'],membership=universe.PLAN['membership'],
                  universe=name,methods=universe.FAMILIES,study=universe.NAME,
                  local_category='one constant sector code inside a held-out separate local model')
        if name.startswith(ETF):
            rule.update(membership='ETF instrument. Documented historical strategy periods only. No 13F rank.',
                        interval='available historical ETF days before 2026',training='all dated ETF orders',
                        score='every historical ETF order following the warm-up',rank='1 is an unfiltered sentinel')
        with (temporary(w,'PROTOCOL',rule),temporary(w,'SECTORS',sector_codes),
              temporary(b,'frames_for',frames_for),temporary(b,'Bank',get_bank),
              temporary(daily,'source',lambda:ref.prior),
              temporary(book,'source_info',source_info(book.source_info))):
            yield base.tape_key,ref


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('projection')
    a=p.parse_args()
    build(a.binding,a.projection)
