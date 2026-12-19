"""Measured execution alternatives for the registered, unchanged T4 sector models.

Only process-local context managers.  No change to the chronological sampler,
estimator parameters, saved estimator classes, or portfolio/settlement rules.
"""
from collections import deque
from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import ctypes as ct
import weakref

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import validate_data

from . import (t4_wide as w, t4_wide_final as final, t4_wide_four as four,
               t4_research_models as tab, t4_research_fast_fit as fast,
               pipeline, storage)
from .t4_research_ten_hooks import temporary


def numeric_tree(x, y):
    """Use precisely 1.9's sampled bin thresholds, without a full float64 input copy."""
    tree=final.HistGradientBoostingRegressor(**final.parent.intra.GBDT)
    if (version('scikit-learn')!='1.9.0' or x.dtype!=np.float32 or x.ndim!=2
            or tree.early_stopping is not False or tree.warm_start
            or tree.categorical_features not in ('from_dtype',None)):
        return tree.fit(x,y)
    original=tree._preprocess_X
    def preprocess(values,*,reset):
        if not reset:
            return original(values,reset=reset)
        if values is not x:
            raise ValueError('Unexpected conversion of numeric input')
        # The mapper sees the same numeric types as the reference. No category remapping.
        original(x[:1],reset=True)
        result=validate_data(tree,values,dtype=np.float32,ensure_all_finite=False)
        if tree.is_categorical_ is not None or tree._preprocessor is not None:
            raise ValueError('Numeric views only')
        return result,None
    def binning(values,sample_weight,is_training_data):
        if not is_training_data or sample_weight is not None:
            raise ValueError('Unexpected split or sample weights')
        mapper=tree._bin_mapper
        n=len(values)
        sub=mapper.subsample
        if sub is not None and n>sub:
            subset=check_random_state(mapper.random_state).choice(n,sub,replace=True,p=None)
            # Index the first axis directly. np.take may copy a strided 5-column view.
            mapper.fit(values[subset])
        else:
            mapper.fit(values)
        work=np.empty(values.shape,dtype=np.uint8,order='F')
        for part in final.portions(n):
            work[part]=mapper.transform(values[part])
        return work
    tree._preprocess_X=preprocess
    tree._bin_data=binning
    try:
        tree.fit(x,y)
    finally:
        del tree._preprocess_X,tree._bin_data
    return tree


def fit_all(folder,data,target_y,guard):
    # Same order, number and size of StandardScaler batches and the unmodified sklearn ridge.
    # Only the histogram input changes physical representation.
    fitted={}
    for name,width in zip(final.RULE['views'],(final.RULE['split'],final.WIDTH),strict=True):
        x=data[:,:width]
        model=final.methods._model('ridge')
        scaler,ridge=model.steps[0][1],model.steps[1][1]
        for loc in final.portions(len(x)):
            scaler.partial_fit(x[loc])
        guard()
        with final.scratch(folder,np.float32,x.shape) as z:
            for loc in final.portions(len(x)):
                z[loc]=scaler.transform(x[loc])
            z.flush()
            ridge.set_params(copy_X=False)
            ridge.fit(z,target_y)
            ridge.set_params(copy_X=True)
        guard()
        tree=numeric_tree(x,target_y)
        if not all(np.isfinite(m.predict(x[:16])).all() for m in (model,tree)):
            raise ValueError('Nonfinite full-history result')
        fitted[name]=model,tree
        guard()
    return fitted


def fingerprint(array):
    a=np.ascontiguousarray(array)
    return a.dtype.str,a.shape,sha256(a.view(np.uint8)).digest()


def shared_heads(original):
    """Reuse a fitted histogram head only for byte-identical chunk inputs and targets."""
    @wraps(original)
    def fit(*args,**kwargs):
        chunk=fast._fit_chunk
        cache={}
        @wraps(chunk)
        def exact(name,x,y,**opts):
            if name!='hist_gbdt':
                return chunk(name,x,y,**opts)
            identity=fingerprint(x)
            keys=[(identity,fingerprint(col)) for col in y.T]
            skip=[i for i,k in enumerate(keys) if k in cache]
            work=y
            if len(skip)==len(keys):
                return [cache[k] for k in keys]
            if skip:
                work=y.copy()
                work[:,skip]=np.nan
            fitted=chunk(name,x,work,**opts)
            for i,k in enumerate(keys):
                if i in skip:
                    fitted[i]=cache[k]
                elif fitted[i] is not None:
                    cache[k]=fitted[i]
            return fitted
        # All candidates inside one sector, fold, round and direction. No persistent cache.
        with temporary(fast,'_fit_chunk',exact):
            return original(*args,**kwargs)
    return fit


def fusion_once(original):
    """Cache one trigger vector, never full prediction matrices, until its paired R1 call."""
    @wraps(original)
    def forecast(rule,a,tape,side,models,keys,earlier):
        fusion=models.get('r1_fusion')
        if not (earlier and type(fusion) is tuple and len(fusion)==2
                and fusion[0] is models.get('r1_ridge') and fusion[1] is models.get('r1_hist_gbdt')
                and 'r1_fusion' in keys and 'r1_hist_gbdt' in keys
                and keys.index('r1_hist_gbdt')<keys.index('r1_fusion')):
            return original(rule,a,tape,side,models,keys,earlier)
        apply=four.signal
        pending=deque()
        @wraps(apply)
        def signal(model,x,assets,seq,pair):
            if model is fusion[1]:
                values=model.predict(x,assets)
                blended=.5*(fusion[0].predict(x,assets)+values)
                pending.append((fingerprint(x),fingerprint(assets),four.previous._trigger(blended)))
                return four.previous._trigger(values)
            if model is fusion and pending:
                features,tickers,answer=pending.popleft()
                if features==fingerprint(x) and tickers==fingerprint(assets):
                    return answer
            return apply(model,x,assets,seq,pair)
        with temporary(four,'signal',signal):
            return original(rule,a,tape,side,models,keys,earlier)
    return forecast

SOURCE=Path(__file__).with_name('t4_wide_native.cpp')
OPTIONS=['/LD','/O2','/arch:AVX2','/fp:precise','/EHsc','/std:c++17','/MD','/utf-8','/nologo',
         '/Fe:wide.dll','/Fo:wide.obj']
NAMES=('bounded_histogram','identical_head','shallow_histogram','extra_trees','fusion_trigger')


def binary():
    identity=storage.digest(dict(source=storage.file_hash(SOURCE),cl=OPTIONS))
    return w.path('training','kernels',identity),identity


def compile_if_needed():
    import os
    import subprocess
    import shutil
    from .t4_sector import single_writer
    folder,identity=binary()
    def build(tmp):
        exe=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
        root=subprocess.check_output([str(exe),'-latest','-products','*','-requires',
                    'Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],
                    encoding='utf-8').strip()
        setup=Path(root)/'VC/Auxiliary/Build/vcvars64.bat'
        if not setup.is_file():
            raise RuntimeError('MSVC x64 setup not found')
        raw=subprocess.check_output(['cmd.exe','/d','/u','/c','call',str(setup),'>nul','&&','set'],
                                     cwd=tmp,encoding='utf-16le')
        env=dict(os.environ)
        fields={k.upper():v for k,_,v in (line.partition('=') for line in raw.splitlines())}
        for k in ('PATH','LIB','INCLUDE','LIBPATH'):
            env[k]=fields[k]
        cl=shutil.which('cl.exe',path=env['PATH'])
        if not cl:
            raise ValueError('MSVC x64 compiler unavailable')
        env['TMP']=env['TEMP']=str(tmp)
        subprocess.run([cl,*OPTIONS,str(SOURCE),'/link','/Brepro','/NOIMPLIB','/NOEXP'],cwd=tmp,
                       env=env,check=True)
        for name in ('wide.exp','wide.lib','wide.obj'):
            (tmp/name).unlink(missing_ok=True)
        w.seal(tmp,identity,compiler=storage.file_hash(cl),options=OPTIONS,source=storage.file_hash(SOURCE))
    with single_writer(folder.parent/('lock-'+identity)):
        new=storage.publish(folder,build)
        manifest=w.verify(folder,identity)
    w.emit('native_ready',created=new,source=identity,dll=manifest['files']['wide.dll'],
           compiler=manifest['compiler'])


def load_binary():
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX2') or version('scikit-learn')!='1.9.0':
        raise RuntimeError('Validated native environment unavailable')
    folder,identity=binary()
    manifest=w.verify(folder,identity)
    if 'wide.dll' not in manifest['files']:
        raise ValueError('Native kernel missing')
    lib=ct.CDLL(str(folder/'wide.dll'))
    f,d,i=(np.ctypeslib.ndpointer(dtype,ndim=1,flags='C_CONTIGUOUS, ALIGNED')
            for dtype in (np.float32,np.float64,np.int32))
    lib.wide_hist.argtypes=[f,ct.c_int,ct.c_int,d,ct.c_int,ct.c_double,d]
    lib.wide_extra.argtypes=[f,ct.c_int,ct.c_int,i,f,d,ct.c_int,d]
    lib.wide_hist.restype=lib.wide_extra.restype=ct.c_int
    return lib


def hist_pack(model):
    roots=np.stack([t[0].nodes[0] for t in model._predictors])
    # A leaf at depth zero or one is expanded by repeating its value on both branches.
    if len(roots)!=48 or model.n_features_in_!=14 or model.max_depth!=2 or model.is_categorical_ is not None:
        raise ValueError('Unexpected shallow histogram schema')
    packed=np.zeros((48,10),dtype=np.float64)
    for j,(tree,) in enumerate(model._predictors):
        nodes=tree.nodes
        row=packed[j]
        r=nodes[0]
        if r['is_leaf']:
            row[6:]=r['value']
            continue
        row[:2]=(r['feature_idx'],r['num_threshold'])
        for column,child in enumerate(('left','right')):
            q=nodes[r[child]]
            dest=6+column*2
            if q['is_leaf']:
                row[dest:dest+2]=q['value']
            else:
                row[dest-4:dest-2]=(q['feature_idx'],q['num_threshold'])
                for k,member in enumerate(('left','right')):
                    v=nodes[q[member]]
                    if not v['is_leaf']:
                        raise ValueError('Histogram depth exceeded')
                    row[dest+k]=v['value']
    return packed.ravel(),len(packed),float(model._baseline_prediction[0,0])


def extra_pack(model):
    nt=len(model.estimators_)
    if nt!=32 or model.n_features_in_!=14 or model.max_depth!=6 or model.n_outputs_!=1:
        raise ValueError('Unexpected extra-trees schema')
    column=np.zeros((nt,63),np.int32)
    upper=np.zeros((nt,63),np.float64)
    answer=np.zeros((nt,64),np.float64)
    for j,est in enumerate(model.estimators_):
        tree=est.tree_
        left,right,feature,threshold=tree.children_left,tree.children_right,tree.feature,tree.threshold
        active=np.zeros(1,dtype=np.intp)
        for k in range(6):
            split=left[active]>=0
            view=slice(2**k-1,2**(k+1)-1)
            column[j,view]=np.where(split,feature[active],0)
            upper[j,view]=np.where(split,threshold[active],0.)
            active=np.stack((np.where(split,left[active],active),
                             np.where(split,right[active],active)),axis=1).ravel()
        if (left[active]>=0).any():
            raise ValueError('ExtraTrees depth exceeded')
        answer[j]=tree.value[active,0,0]
    # For any finite float32 feature, x <= double cut iff x <= greatest float32 <= cut.
    cut=upper.astype(np.float32)
    up=cut>upper
    cut[up]=np.nextafter(cut[up],np.float32(-np.inf))
    return column.ravel(),cut.ravel(),answer.ravel(),nt


def native_predict(old,enabled):
    from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
    lib=load_binary()
    cache=weakref.WeakKeyDictionary()
    @wraps(old)
    def predict(self,x):
        if (type(x) is not np.ndarray or x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=14
                or not 0<len(x)<=32768 or not np.isfinite(x).all()):
            return old(self,x)
        cls=type(self.members[0][0][1])
        hist=cls is HistGradientBoostingRegressor and 3 in enabled
        extra=cls is ExtraTreesRegressor and 4 in enabled
        if not (hist or extra) or not all(type(m) is cls for h in self.members for _,m in h):
            return old(self,x)
        data=np.ravel(x,order='F' if hist else 'C')
        callback=lib.wide_hist if hist else lib.wide_extra
        result=np.empty((len(x),len(self.members)),dtype=np.float64)
        work=np.empty(len(x),np.float64)
        for col,head in enumerate(self.members):
            total=np.zeros(len(x),np.float64)
            count=0
            for weight,m in head:
                if m not in cache:
                    cache[m]=hist_pack(m) if hist else extra_pack(m)
                if callback(data,len(x),14,*cache[m],work):
                    raise ValueError('Invalid native prediction layout')
                if extra:
                    work/=len(m.estimators_)
                total+=weight*work
                count+=weight
            result[:,col]=total/count
        return result
    return predict


@contextmanager
def enabled(choices):
    choices=frozenset(choices)
    if choices-set(range(1,6)) or version('scikit-learn')!='1.9.0':
        raise ValueError('Wrong T4 execution plan or package')
    with ExitStack() as stack:
        if 1 in choices:
            stack.enter_context(temporary(final,'fit_all',fit_all))
        if 2 in choices:
            stack.enter_context(temporary(four,'fit_round',shared_heads(four.fit_round)))
        if choices & {3,4}:
            four.kernels()
            replacement=native_predict(tab._TreeHeads.predict,choices)
            stack.enter_context(temporary(tab._TreeHeads,'predict',replacement))
        if 5 in choices:
            stack.enter_context(temporary(four,'forecast',fusion_once(four.forecast)))
        yield

