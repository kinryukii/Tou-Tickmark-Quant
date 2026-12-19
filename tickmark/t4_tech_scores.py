"""Store extended-study daily contrasts losslessly, keeping the wide scoring and block intervals unchanged."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,shutil
import pyarrow as pa
import numpy as np
from . import storage,t4_wide_stats as stats,t4_wide as w
from .t4_research_ten_hooks import temporary

FILE='daily.npy.zst'
LABEL='daily.npy, identical float64 NPY layout in Zstd, uncompressed checksum in receipt'


class Proxy:
    def __init__(self,module,**options):
        self.__dict__.update(options)
        self._obj=module

    def __getattr__(self,k):
        return getattr(self._obj,k)


def pack(source,dest):
    with source.open('rb') as f,pa.OSFile(str(dest),'wb') as file,pa.CompressedOutputStream(file,'zstd') as out:
        shutil.copyfileobj(f,out,1024**2)
    h=hashlib.sha256()
    with pa.input_stream(str(dest),compression='zstd') as stream:
        while block:=stream.read(2**20):
            h.update(block)
    if h.hexdigest()!=storage.file_hash(source):
        raise ValueError('Changed daily paired comparisons')
    return dict(daily_format=LABEL,daily_bytes=source.stat().st_size,daily_sha=h.hexdigest())


def spec(original):
    def configure(cat):
        config,_,pairs=original(cat)
        config['protocol']['config']['storage']=LABEL
        config['protocol_id']=storage.digest(config['protocol']['config'])
        config['code'].update(w.pipeline._implementation('t4_tech_scores'))
        return config,storage.digest(dict(stage='evaluation',spec=config)),pairs
    return configure


def wrapper(original):
    def summarize(cat,sector,key,pairs,stage,meter):
        with TemporaryDirectory(dir=w.path('training','progress'),prefix='.daily-') as directory:
            source=Path(directory)/'daily.npy'
            def remap(fn):
                def inner(path,*a,**kw):
                    return fn(source if path==stage/'daily.npy' else path,*a,**kw)
                return inner
            def seal(path,identity,**values):
                if path!=stage:
                    raise ValueError('Unexpected summary output folder')
                w.seal(path,identity,**values,**pack(source,stage/FILE))
            fmt=Proxy(np.lib.format,open_memmap=remap(np.lib.format.open_memmap))
            arrays=Proxy(np,lib=Proxy(np.lib,format=fmt),load=remap(np.load))
            with temporary(stats,'np',arrays),temporary(stats,'w',Proxy(w,seal=seal)):
                return original(cat,sector,key,pairs,stage,meter)
    return summarize


@contextmanager
def enabled():
    with (temporary(stats,'specification',spec(stats.specification)),
          temporary(stats,'summarize',wrapper(stats.summarize))):
        yield
