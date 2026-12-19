"""One resumable chain per method and cohort. The original model and forecast slots remain distinct."""
from pathlib import Path
from collections import OrderedDict
from contextlib import contextmanager,closing
from hashlib import sha256
import pickle
import struct
import sqlite3
import json
import numpy as np
import pyarrow as pa
from . import t4_v3 as v,storage,t4_wide as w
from .layout import safe_child

CODEC=pa.Codec('zstd',compression_level=2)
def digest(blob):
    return sha256(blob).hexdigest()

def pack(obj):
    raw=pickle.dumps(obj,protocol=5)
    return struct.pack('<Q',len(raw))+CODEC.compress(raw).to_pybytes()

def unpack(blob,expected):
    if not blob or digest(blob)!=expected:
        raise ValueError('Incomplete V3 payload')
    size=struct.unpack_from('<Q',blob)[0]
    if size>4*1024**3:
        raise ValueError('Unexpected V3 object')
    return pickle.loads(CODEC.decompress(memoryview(blob)[8:],size))

def base(role,label,group):
    return v.path(role,'models' if role=='training' else 'oof',label,group)

def complete(label,group):
    p=base('training',label,group)/'complete.json'
    return storage.read(p) if p.is_file() else None

class Chain:
    def __init__(self,label,group,key,*,create=True):
        self.key=key
        self.label=label
        self.group=group
        self.t=base('training',label,group)
        self.r=base('results',label,group)
        self.cache=OrderedDict()
        self.size=0
        self.db=None
        train=safe_child(self.t,'fits.db')
        rows=safe_child(self.r,'orders.db')
        if create:
            self.t.mkdir(exist_ok=True,parents=True)
            self.r.mkdir(exist_ok=True,parents=True)
        elif not train.is_file() or not rows.is_file():
            raise ValueError('Missing released series')
        self.paths=train,rows
        mode='rwc' if create else 'ro'
        self.db=db=sqlite3.connect(train.as_uri()+'?mode='+mode,uri=True,timeout=60)
        db.execute('ATTACH DATABASE ? AS oof',(rows.as_uri()+'?mode='+mode,))
        db.execute('PRAGMA temp_store=MEMORY')
        for name in ['main','oof']:
            db.execute('PRAGMA '+name+'.cache_size=-8192')
        if create:
            # Both databases reside on D:. One rollback-journal commit publishes a matched pair.
            with db:
                for ns in ['main','oof']:
                    db.execute('PRAGMA '+ns+'.journal_mode=TRUNCATE')
                    db.execute('PRAGMA '+ns+'.synchronous=NORMAL')
                db.execute('CREATE TABLE IF NOT EXISTS fit (i INTEGER PRIMARY KEY, name TEXT UNIQUE, item BLOB, hash TEXT, payload BLOB)')
                db.execute('CREATE TABLE IF NOT EXISTS oof.forecast (i INTEGER PRIMARY KEY, name TEXT UNIQUE, payload BLOB)')
        self.items=[]
        self.last=None
        for i,name,item,check in db.execute('SELECT i,name,item,hash FROM fit ORDER BY i'):
            record=json.loads(item)
            if (i!=len(self.items) or check!=digest(item) or record['previous']!=self.last or record['key']!=key or record['name']!=name):
                raise ValueError('Broken fit chain')
            self.items.append(record)
            self.last=check
        self.byname={s['name']:i for i,s in enumerate(self.items)}
        if not create:
            self.check_head()

    def close(self):
        self.cache.clear()
        if self.db:
            self.db.close()
            self.db=None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def check_head(self):
        meta=complete(self.label,self.group)
        if not meta or meta['design']!=self.key or meta['head']!=self.last or meta['origins']!=len(self.items):
            raise ValueError('Unsealed V3 series')
        return meta

    def validate(self):
        for i,item in enumerate(self.items):
            if item['oof'] is not None:
                value=self.db.execute('SELECT payload FROM oof.forecast WHERE i=?',(i,)).fetchone()
                if value is None or digest(value[0])!=item['oof']:
                    raise ValueError('Changed forecast')
            if (i==len(self.items)-1 and item['model'] is not None) or self.group in ('intraday','terminal'):
                value=self.db.execute('SELECT payload FROM fit WHERE i=?',(i,)).fetchone()
                if value is None or not value[0] or digest(value[0])!=item['model']:
                    raise ValueError('Changed training checkpoint')
        if self.db.execute('SELECT count(*) FROM oof.forecast').fetchone()[0]!=sum(r['oof'] is not None for r in self.items):
            raise ValueError('Extraneous forecast')

    def size_on_disk(self):
        return sum(p.stat().st_size for p in self.paths if p.exists())

    def model(self,name):
        i=self.byname[name]
        raw=self.db.execute('SELECT payload FROM fit WHERE i=?',(i,)).fetchone()[0]
        return unpack(raw,self.items[i]['model'])

    def output(self,name,fields=None):
        i=self.byname[name]
        if i in self.cache:
            raw=self.cache.pop(i)
            self.cache[i]=raw
        else:
            blob=self.db.execute('SELECT payload FROM oof.forecast WHERE i=?',(i,)).fetchone()
            if not blob:
                raise ValueError('Missing forward output')
            raw=unpack(blob[0],self.items[i]['oof'])
            for a in raw.values():
                a.flags.writeable=False
            self.cache[i]=raw
            self.size+=sum(x.nbytes for x in raw.values())
            while len(self.cache)>1 and (self.size>48*2**20 or len(self.cache)>8):
                self.size-=sum(x.nbytes for x in self.cache.popitem(last=False)[1].values())
        return {k:raw[k] for k in (fields or raw)}

    def add(self,name,info,model,output,keep=True):
        i=len(self.items)
        if name in self.byname:
            raise ValueError('Duplicate origin')
        raw=pack(model) if keep else None
        pred=pack(output) if output is not None else None
        item=dict(info,key=self.key,name=name,previous=self.last,
                  model=digest(raw) if raw is not None else None,oof=digest(pred) if pred is not None else None)
        payload=storage.encode(item)
        sig=digest(payload)
        with self.db:
            if self.group not in ('intraday','terminal') and i>0:
                self.db.execute('UPDATE fit SET payload=NULL WHERE i=? AND payload IS NOT NULL',(i-1,))
            self.db.execute('INSERT INTO fit VALUES(?,?,?,?,?)',(i,name,payload,sig,raw))
            if pred is not None:
                self.db.execute('INSERT INTO oof.forecast VALUES(?,?,?)',(i,name,pred))
        self.items.append(item)
        self.last=sig
        self.byname[name]=i
        return item

    def seal(self,**info):
        item=dict(info,design=self.key,head=self.last,origins=len(self.items),label=self.label,group=self.group,cutoff=w.END)
        p=self.t/'complete.json'
        if p.exists():
            if storage.digest(storage.read(p))!=storage.digest(item):
                raise ValueError('Different V3 chain')
        else:
            storage.atomic_write(p,item)
        return self.check_head()

def open_release(label,group):
    x=complete(label,group)
    if not x or x['label']!=label or x['group']!=group or x['cutoff']!=w.END:
        raise ValueError('Missing V3 release '+label+' '+group)
    return Chain(label,group,x['design'],create=False)
