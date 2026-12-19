"""One earlier training receipt for matched full-cycle continuation benchmarks."""
from argparse import ArgumentParser
from pathlib import Path
import struct
from . import (storage,t4_tech_compute as compute,t4_tech_runtime_fold as fold,
               t4_wide as w,t4_wide_classic as classic,t4_wide_run as run)
from .t4_research_ten_hooks import temporary
from .t4_tech_scores import Proxy

CODE=('t4_tech_continuation','t4_wide_classic','t4_windowed_models')
define,perform=fold.define,fold.perform


def predecessor(engine):
    if engine.group!='window' or engine.number<=0 or len(engine.completed)!=engine.number:
        raise ValueError('Expected a matched expanding window')
    label,model,forecast=engine.completed[-1]
    if not (label==engine.bk.name(engine.origins[engine.number-1])<engine.name<w.END):
        raise ValueError('Unexpected continuation clock')
    for folder,key in ((engine.training,model),(engine.result,forecast)):
        if storage.file_hash(folder/label/'manifest.json')!=key:
            raise ValueError('Previous receipt mismatch')
    source=storage.read(engine.training/label/'manifest.json')
    observed=storage.read(engine.result/label/'manifest.json')
    info=source['info']
    if (info['label']!=label or info['study']!=engine.key or info['end_exclusive']!=engine.name or
        info['origin']!=engine.origins[engine.number-1] or observed['fit']!=model):
        raise ValueError('Bad prediction linkage')
    return label


def template(engine,policy,mode):
    spec,meta,out=define(engine,policy,mode)
    predecessor(engine)
    spec['input']['continuation']=dict(code=w.pipeline._implementation(*CODE),receipt=engine.completed[-1])
    return spec,meta,out


def equal_states(left,right):
    for k in ('cutoff','history','pending','training_plans'):
        if left[k]!=right[k]:
            raise ValueError('Changed continuation metadata')
    for a,b in zip(left['states'],right['states'],strict=True):
        for i,j in zip(a,b,strict=True):
            if struct.pack('d',i.square)!=struct.pack('d',j.square):
                raise ValueError('Changed cumulative target norm')
            for u,v in ((i.gram,j.gram),(i.cross,j.cross)):
                if u.dtype!=v.dtype or u.shape!=v.shape or u.tobytes()!=v.tobytes():
                    raise ValueError('Changed cumulative statistics')


def check(engine,source,outputs,trial,where):
    original=engine.training
    label=predecessor(engine)
    def trusted(folder):
        if folder!=Path(where)/label:
            raise ValueError('Unregistered read in scratch')
        return run.read_model(original/label)
    with temporary(classic,'run',Proxy(run,read_model=trusted)):
        ret=perform(engine,source,outputs,trial,where)
    # Not part of either timing or the recorded memory interval.
    equal_states(run.read_model(original/engine.name),run.read_model(engine.training/engine.name))
    ret['continuation_verified']=True
    return ret


def measure(keys,subject,method,steps,profiled=False):
    if method!='window':
        raise ValueError('Unexpected method')
    with temporary(fold,'define',template),temporary(fold,'perform',check):
        compute.measure(keys,subject,method,steps,profiled)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    p.add_argument('method',choices=('window',))
    p.add_argument('--steps',type=int,nargs='+',choices=compute.BUDGET,default=[])
    p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    measure(args.keys,args.subject,args.method,args.steps,args.profile)
