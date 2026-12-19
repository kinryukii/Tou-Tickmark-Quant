"""Share the weighted training bins only inside a single context tournament, with exact feature identities."""
from argparse import ArgumentParser
from contextlib import contextmanager,closing
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter,process_time
import json,sqlite3
import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_tech_open_bank as opened,t4_tech_sampled as applied,
               t4_tech_store as compact,t4_wide as w,t4_wide_bank as b,t4_wide_context as ctx)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

PLAN=dict(target='T4',stage='context tournament resource comparison on the actual 120-session opening-clock view',
          cutoff_exclusive=w.END,origin='2024-12-02',side=0,views=ctx.VIEWS,local='default first four pairs, distinct from peer16',model=ctx.base.GBDT,
          choice='No outcomes. Exact training support and model+prediction checksums required. At least five percent less CPU and no more than 5 percent wall or 32 MiB peak growth.',
          repeat='distinct single-thread processes, same pilot as before and after. No weights promoted from this benchmark.')
CODE=('t4_tech_bins','t4_tech_fast','t4_tech_open_bank','t4_wide_context','t4_intraday','t4_tech_time_rules')


def fingerprint(x):
    a=np.ascontiguousarray(x)
    return a.dtype.str,a.shape,sha256(a).digest()


def reuse(original):
    def trees(bk,ids,side,columns):
        if (version('scikit-learn')!='1.9.0' or not np.array_equal(columns['all34'],np.arange(ctx.WIDTH+34))
            or 'peer16' not in columns or 'local16' not in columns or ctx.base.GBDT['early_stopping']):
            return original(bk,ids,side,columns)
        ordered={'all34':columns['all34'],**columns}
        planned=iter((key,ix) for key,ix in ordered.items() if key!='local16' or not np.array_equal(ix,ordered['peer16']))
        memo={}
        constructor=ctx.HistGradientBoostingRegressor
        def estimator(**kwargs):
            name,cols=next(planned)
            tree=constructor(**kwargs)
            native=tree._bin_data
            def fit(values,sample_weight,is_training_data):
                if (not is_training_data or sample_weight is None or tree._preprocessor is not None
                    or tree.is_categorical_ is not None or len(cols)!=values.shape[1]):
                    raise ValueError('Expected fixed numeric weighted support')
                sig=(fingerprint(sample_weight),tree._bin_mapper.random_state,tree._bin_mapper.subsample,
                     tree._bin_mapper.n_bins,tree._bin_mapper.is_categorical is None)
                hashes=[fingerprint(x) for x in values.T]
                if name=='all34':
                    mapped=native(values,sample_weight,True)
                    memo.update(inputs=hashes,params=sig,mapper=deepcopy(tree._bin_mapper),x=mapped.copy(order='F'))
                    return mapped
                if memo['params']!=sig or hashes!=[memo['inputs'][i] for i in cols]:
                    raise ValueError('Shared learning histograms would use different rows')
                source=memo['mapper']
                dest=tree._bin_mapper
                dest.is_categorical_=source.is_categorical_[cols].copy()
                dest.missing_values_bin_idx_=source.missing_values_bin_idx_
                dest.bin_thresholds_=[source.bin_thresholds_[k].copy() for k in cols]
                dest.n_bins_non_missing_=source.n_bins_non_missing_[cols].copy()
                if hasattr(source,'n_features_in_'):
                    dest.n_features_in_=len(cols)
                return np.asfortranarray(memo['x'][:,cols])
            tree._bin_data=fit
            return tree
        with temporary(ctx,'HistGradientBoostingRegressor',estimator):
            fitted,record=original(bk,ids,side,ordered)
        if not fitted:
            return fitted,record
        for tree in set(fitted.values()):
            del tree._bin_data
        return {'hist_'+name:fitted['hist_'+name] for name in columns},record
    return trees


@contextmanager
def activate(enabled):
    if enabled:
        with temporary(ctx,'trees',reuse(ctx.trees)):
            yield
    else:
        yield


def spec(key,profile):
    return dict(protocol=PLAN,input=dict(binding=key,profile=profile),
                code=w.pipeline._implementation(*CODE),sklearn=version('scikit-learn'))


def measure(key,profile,setting):
    m,conf=applied.certify(key,profile)
    rule=spec(key,profile)
    meter=JobMeter()
    with (study.track(w.scope(),'fit',dict(rule,measurement=setting)) as trial,
          threadpool_limits(limits=1),opened.provider(key,opened.PARENT) as (tape,ref,shared),
          applied.apply(conf,'context'),activate(setting=='optimized')):
        w.emit('bin_trial',attempt=trial.attempt,variant=setting)
        bk=b.Bank(ref,opened.PARENT)
        origin=ref.days.index(PLAN['origin'])
        ids=bk.history(origin,ctx.LOOKBACK)
        columns=ctx.COLS.copy()
        if np.array_equal(columns['peer16'],columns['local16']):
            raise ValueError('Use six distinct menus')
        w.guard(meter)
        t,c=perf_counter(),process_time()
        fitted,record=ctx.trees(bk,ids,0,columns)
        cost=dict(wall=perf_counter()-t,cpu=process_time()-c)
        if len(fitted)!=6 or len(set(map(id,fitted.values())))!=6:
            raise ValueError('Insufficient view coverage '+str([len(fitted),record]))
        digests={}
        for name,cols in columns.items():
            model=fitted['hist_'+name]
            x=np.random.default_rng(412).normal(size=(2000,len(cols)))
            digests[name]=[sha256(compact.data(model)).hexdigest(),sha256(model.predict(x)).hexdigest()]
        trial.result=dict(new_fits=6,new_bytes=0,variant=setting,rows=record,resources=w.guard(meter),cost=cost,
                          proof=storage.digest(digests),checks=digests)
        w.emit('bins',attempt=trial.attempt,rows=record,cost=cost,proof=trial.result['proof'],
               peak=trial.result['resources']['process_peak_working_set_bytes']//2**20)


def decision(key,profile,attempts):
    plan=spec(key,profile)
    result=[]
    url=(w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro'
    with closing(sqlite3.connect(url,uri=True)) as db:
        for i,kind in zip(attempts,('baseline','optimized'),strict=True):
            row=db.execute('SELECT a.result,d.spec FROM attempts a JOIN designs d ON a.design_id=d.id WHERE a.id=? AND a.status=?',
                           (i,'completed')).fetchone()
            if not row or storage.digest(json.loads(row[1]))!=storage.digest(dict(plan,measurement=kind)):
                raise ValueError('Timing trial does not match this study')
            result.append(json.loads(row[0]))
    a,z=result
    cpu=z['cost']['cpu']/a['cost']['cpu']
    wall=z['cost']['wall']/a['cost']['wall']
    peak=(z['resources']['process_peak_working_set_bytes']-a['resources']['process_peak_working_set_bytes'])/2**20
    same=a['proof']==z['proof'] and a['rows']==z['rows']
    return dict(bins=same and cpu<=.95 and wall<=1.05 and peak<=32,cpu=cpu,elapsed=wall,peak_delta=peak,
                     identical=same,measurements=attempts,checks=[item['proof'] for item in result])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('profile')
    p.add_argument('mode',choices=('baseline','optimized','compare'))
    p.add_argument('--attempts',type=int,nargs=2)
    args=p.parse_args()
    if args.mode=='compare':
        w.emit('bin_comparison',**decision(args.binding,args.profile,args.attempts))
    else:
        measure(args.binding,args.profile,args.mode)
