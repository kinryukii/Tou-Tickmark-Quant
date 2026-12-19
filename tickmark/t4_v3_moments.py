"""Bounded, integrity-bound sufficient statistics. Preserve Gram and fold order verbatim."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import (t4_v3 as v,t4_v3_store as disk,t4_tech_stock as stock,t4_wide as w,study,storage)
from .t4_research_ten_hooks import temporary

@lru_cache(maxsize=16)
def triangle(d):
    if not 1<=d<=512:
        raise ValueError('Unexpected Gram size')
    return np.triu_indices(d)

def compact(a):
    if (a.ndim!=2 or a.shape[0]!=a.shape[1] or a.dtype!=np.float64 or
        not np.isfinite(a).all()):
        raise ValueError('Not a bounded sufficient statistic')
    i,j=triangle(len(a))
    top=a[i,j]
    if top.tobytes()!=a[j,i].tobytes():
        return (0,a)
    return len(a),top

def expand(packed):
    n,x=packed
    if n==0:
        return x
    i,j=triangle(n)
    a=np.empty((n,n),dtype='d')
    a[i,j]=a[j,i]=x
    return a

def convert(heads,fn):
    return [{k:dict(info,gram=fn(info['gram'])) for k,info in side.items()} for side in heads]

class Journal:
    def __init__(self,chain):
        self.chain=chain
        self.db=db=chain.db
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS moment_meta (slot INTEGER PRIMARY KEY, design TEXT, fold INTEGER, link TEXT, root TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS moment_state (symbol TEXT PRIMARY KEY, digest TEXT, state BLOB)')
    def root(self):
        return storage.digest(self.db.execute('SELECT symbol,digest FROM moment_state ORDER BY symbol').fetchall())
    def head(self):
        r=self.db.execute('SELECT design,fold,link,root FROM moment_meta WHERE slot=1').fetchone()
        if not r:
            return 0
        key,fold,link,root=r
        if (key!=self.chain.key or not 0<fold<=len(self.chain.items) or link!=self.link(fold)
                or root!=self.root()):
            raise ValueError('Stale rolling state')
        return fold
    def link(self,fold):
        return self.chain.last if fold==len(self.chain.items) else self.chain.items[fold]['previous']
    def save(self,table,number,names):
        if number!=len(self.chain.items):
            raise ValueError('Only a completed fit may have a checkpoint')
        with self.db:
            for symbol in sorted(names):
                raw=disk.pack(convert(table[symbol],compact))
                self.db.execute('INSERT OR REPLACE INTO moment_state VALUES(?,?,?)',(str(symbol),disk.digest(raw),raw))
            if self.db.execute('SELECT count(*) FROM moment_state').fetchone()[0]!=len(table):
                raise ValueError('Missing sufficient statistics')
            self.db.execute('INSERT OR REPLACE INTO moment_meta VALUES(1,?,?,?,?)',
                            (self.chain.key,number,self.link(number),self.root()))
    def load(self):
        return {s:convert(disk.unpack(blob,check),expand) for s,check,blob in
                self.db.execute('SELECT symbol,digest,state FROM moment_state ORDER BY symbol')}

@contextmanager
def restoring(k):
    if k!='individual':
        yield
        return
    spec=v.register('bounded individual sufficient statistics',['t4_v3_moments','t4_v3_store','t4_tech_stock'],
        policy='Five completed origins per incremental checkpoint. Original update chunks. Bitwise mirrored equality before packing. No new choices.')
    with study.track(w.scope(),'fit',spec) as trial:
        count=dict(checkpointed=0,loaded_origin=0,reconstructed=0,new_fits=0)
        old=stock.train
        journal=None
        checkpoint=0
        def train(e):
            nonlocal journal,checkpoint
            if journal is None:
                journal=Journal(e.chain)
                checkpoint=journal.head()
                if checkpoint:
                    table=journal.load()
                    count['loaded_origin']=checkpoint
                    # Reuse complete chunks, then only replay the missing mature suffix.
                    last=e.origins[checkpoint-1]
                    for j in range(checkpoint,e.number):
                        after=e.origins[j]
                        stock.accumulate(table,e.bk,e.bk.history(after,after-last),e.guard)
                        last=after
                        count['reconstructed']+=1
                    e.cache.update(start=last,table=table)
            if e.cache and e.number-checkpoint>=5:
                if e.cache['start']!=e.origins[e.number-1]:
                    raise ValueError('Sufficient statistics not aligned with committed origin')
                since=e.origins[checkpoint-1] if checkpoint else e.bk.day0
                ids=e.bk.dates(since,e.cache['start'])
                journal.save(e.cache['table'],e.number,set(e.bk.meta['asset'][ids]))
                checkpoint=e.number
                count['checkpointed']+=1
            return old(e)
        with temporary(stock,'train',train):
            yield
        trial.result=count
