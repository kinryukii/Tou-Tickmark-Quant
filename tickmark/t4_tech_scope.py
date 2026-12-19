"""Restrict T4's existing bank to a registered XLK theme. No changes to the fitting algorithms."""
from contextlib import contextmanager
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_STORED
from math import prod
import struct

import numpy as np

from . import (storage, t4_wide as w, t4_wide_bank as bank, t4_tech_inputs as groups)
from .t4_research_ten_hooks import temporary

PARENT = groups.PARENT
THEMES = groups.THEMES
ParentBank = bank.Bank


def rows_for(rows,n):
    raw = np.asarray(rows)
    if (raw.ndim!=1 or raw.dtype.kind not in 'ui' or not len(raw)
        or raw.min()<0 or raw.max()>=n or np.any(raw[1:] < raw[:-1])):
        raise ValueError('Bad T4 theme row order')
    return raw.astype(np.int64,copy=False)


def member_offsets(path):
    """Only access the already hash-checked, contiguous numpy payloads in an XLK projection."""
    fields = {}
    with ZipFile(path,'r') as z, open(path,'rb') as f:
        for info in z.infolist():
            name = info.filename.removesuffix('.npy')
            if (name not in bank.ALL_FIELDS or name in fields or info.compress_type!=ZIP_STORED
                or info.flag_bits & 1 or info.compress_size!=info.file_size):
                raise ValueError('Not a T4 uncompressed projection')
            f.seek(info.header_offset)
            if f.read(4)!=b'PK\x03\x04':
                raise ValueError('Bad projection header')
            f.seek(info.header_offset+26)
            a,c=struct.unpack('<HH',f.read(4))
            start=f.tell()+a+c
            f.seek(start)
            version=np.lib.format.read_magic(f)
            if version!=(1,0):
                raise ValueError('Unsupported T4 numpy version')
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
            if (fortran or dtype.hasobject or not shape or
                f.tell()+prod(shape)*dtype.itemsize != start+info.file_size):
                raise ValueError('Unsafe T4 projection layout')
            fields[name]=(dtype,f.tell(),shape)
    if set(fields)!=set(bank.ALL_FIELDS):
        raise ValueError('Missing projected fields')
    return fields


class ThemeBank(ParentBank):
    """Indices in models are local, row IDs and sequences continue to address the original tape."""
    def __init__(self, parent, ref, mask):
        if (parent.sector!=PARENT or mask.dtype!=np.bool_ or mask.shape!=parent.meta['day'].shape
            or not mask.any() or ref.id['parent']!=parent.ref.id):
            raise ValueError('Invalid parent or theme mask')
        self.ref,self.sector,self.base=ref,PARENT,parent
        self.day0,self.stop=parent.day0,parent.stop
        self.clocks,self.origins=parent.clocks,parent.origins
        self.source_rows=np.flatnonzero(mask)
        self.meta=parent.subset(self.source_rows)
        self.meta['idx']=np.arange(len(self.source_rows))
        self.commits=[storage.digest(parent.commits),storage.digest(ref.id),
                      storage.digest(self.meta['row'].tolist())]
        self.headers={}

    def raw(self,rows):
        local=rows_for(rows,len(self.source_rows))
        return self.base.raw(self.source_rows[local])

    def load(self,rows,fields=bank.NORMAL,*,side=None,stress=None):
        local=rows_for(rows,len(self.source_rows))
        out=self.subset(local)
        src=self.source_rows[local]
        offsets=self.base.offsets
        file_ids=np.searchsorted(offsets[1:],src,side='right')
        for g in np.unique(file_ids):
            path,_,size,tick=self.base.files[g]
            st=path.stat()
            if (size,tick)!=(st.st_size,st.st_mtime_ns):
                raise ValueError('Training inputs were replaced')
            if g not in self.headers:
                self.headers[g]=member_offsets(path)
            lo,hi=np.searchsorted(file_ids,(g,g+1))
            section=src[lo:hi]-offsets[g]
            for name in fields:
                if name in self.meta:
                    continue
                dtype,at,shape=self.headers[g][name]
                if shape[0]!=offsets[g+1]-offsets[g]:
                    raise ValueError('Bad bank axis')
                view=np.memmap(path,dtype=dtype,mode='r',offset=at,shape=shape)
                if name=='paths':
                    if side is not None:
                        view=view[:,:,side:side+1]
                    if stress is not None:
                        view=view[:,:,:,stress:stress+1]
                if name not in out:
                    out[name]=np.empty((len(src),*view.shape[1:]),dtype=dtype)
                out[name][lo:hi]=view[section]
                del view
        return out


def selection(key,name):
    if name not in THEMES:
        raise ValueError('Unknown T4 technology theme')
    m,spec=groups.verify(key)
    shared=spec['input']
    base_ref=bank.frames_for(m['tape'])
    if (base_ref.id!=m['parent'] or storage.digest(base_ref.hashes)!=shared['blocks']
        or base_ref.tape['daily']!=shared['daily'] or base_ref.days[-1]>=w.END):
        raise ValueError('Changed parent blocks')
    # A separate content identity for each view. Keep the original XLK encoding in the model.
    identity=dict(binding=key, parent=base_ref.id, theme=name, sector=PARENT, scope=groups.NAME,
                  membership=m['files']['membership.npz'], code=w.pipeline._implementation('t4_tech_scope'),
                  profile=shared['profile'], rule='one as-of theme; original columns and calendar')
    ref=SimpleNamespace(**{**vars(base_ref),'id':identity})
    return base_ref,ref,m,spec


def checked_bank(key,name,base_ref,ref,m):
    obj=ParentBank(base_ref,PARENT)
    if storage.digest(obj.commits)!=m['source']:
        raise ValueError('XLK row commitments changed')
    with np.load(groups.root(key)/'membership.npz',allow_pickle=False) as v:
        if not np.array_equal(v['row'],obj.meta['row']):
            raise ValueError('Non-identical XLK row IDs')
        mask=(v['groups'] & (1<<THEMES.index(name)))>0
    view=ThemeBank(obj,ref,mask)
    if (len(view.source_rows)!=m['coverage'][name]['train_stock_days'] or
        not np.array_equal(view.meta['row'],obj.meta['row'][mask])):
        raise ValueError('Wrong technology coverage')
    return view


@contextmanager
def scoped(key,name):
    """A process-local projection provider for the unmodified historical T4 entry points."""
    base_ref,ref,m,spec=selection(key,name)
    def frames(tape_key,partial=None):
        if tape_key!=m['tape'] or partial is not None:
            raise ValueError('Unregistered T4 projection request')
        return ref
    def factory(selected,sector_id):
        if sector_id!=PARENT or selected is not ref:
            raise ValueError('Technology fit must use the registered parent')
        return checked_bank(key,name,base_ref,ref,m)
    with temporary(bank,'frames_for',frames), temporary(bank,'Bank',factory):
        yield m['tape'],ref,spec['input']
