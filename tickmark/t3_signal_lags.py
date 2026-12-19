"""Retrospective ETF context sensitivity. Earlier inputs only, never a future or random date swap."""
import argparse
from types import SimpleNamespace
import sys
import warnings

import numpy as np

from . import (storage,study,t3_signal_daily as daily,t3_signal_math as sm,t3_signal_models as models,
               t3_signal_study as parent,t3_long_inputs as li,t3_long_metrics as mt,t3_sector_plan as plan,
               t3_long_rounds as rounds,t3_long_bank as bank,pipeline)
from .resources import JobMeter

LAGS=(5,20)
ETFS=('soxx','xsd','igv')
PEERS=('fund5','fund20','rotation','all')
CORR=('rolling','shrinkage','dcc')
RULES=dict(days=LAGS,anchors=ETFS,theme=PEERS,corr=CORR,
        semantics='current minus delayed. Update raw ETF state and affected products only. Keep stock input and flags fixed',
        months='true historical session offsets, require both contexts on the original decision calendar, no carry',
        slate='all scoring support before outcome, paired winner as in T3, count gross and both costs',
        primary='no promotion, evaluation after original price-only and ETF composites seen; no account',
        probes='each lag, by symbol, 10 and 20 day horizon and joint. Prior time signal kept conditional on unchanged context',
        uncertainty='two-sided moving blocks envelope by cohort, scoring arm and target, including both lags',
        models='restore archived theme weights. Reconstruct same technology round at each scored fold, check every output')

def design(ctx,scope):
    part='lag-'+scope
    job=parent.design(ctx,'models-'+scope)
    mapping={'XLK':'XLK'} if scope=='sector' else job.mapping
    protocol=dict(job.spec['protocol'],design=li.NAME+'-'+parent.NAME+'-'+part,method=RULES,cohorts=mapping,
               stage='Retrospective unchanged configuration, no new chosen model. Reproduction fits counted separately.')
    files=[__file__,daily.__file__,*daily.DEPS,*rounds.CODE,models.fast.fast.__file__]
    spec=dict(job.spec,protocol=protocol,protocol_id=storage.digest(protocol),
              code=job.spec['code']+[storage.file_hash(p) for p in dict.fromkeys(files)])
    uid=storage.digest(dict(stage='evaluation',spec=spec))
    return SimpleNamespace(**dict(vars(job),part=part,task='lag',spec=spec,uid=uid,mapping=mapping,
              engine=sys.modules[__name__],root=li.path(ctx.layout,'results',parent.NAME,part,uid)))


def dates(n,t,x):
    """Require one common ETF state per date, including support outside the score window."""
    out=np.full((n,x.shape[1]),np.nan)
    out[t]=x
    if not np.allclose(x,out[t],atol=1.e-11,rtol=0,equal_nan=True):
        raise ValueError('ETF state differs by asset')
    return out


def theme_vectors(n,g):
    if tuple(g.names['peer'])!=bank.PEER:
        raise ValueError('Changed peer vector')
    x=g.x['peer']
    i=np.flatnonzero(g.ok['peer']&g.fit&~g.shadow)
    p=x[i]
    if not np.allclose(p[:,6]*p[:,7],p[:,8],atol=1e-11,rtol=0):
        raise ValueError('Theme interaction mismatch')
    return dates(n,g.day[i],np.column_stack([p[:,1]-p[:,5],p[:,2]-p[:,6],p[:,7]]))


def adjust_theme(x,lag,field):
    y=x.copy()
    if field in ('fund5','all'):
        y[:,5]=x[:,1]-lag[:,0]
    if field in ('fund20','all'):
        y[:,6]=x[:,2]-lag[:,1]
    if field in ('rotation','all'):
        y[:,7]=lag[:,2]
    y[:,8]=y[:,6]*y[:,7]
    return y


def class_vectors(n,g,branch):
    cols=rounds.NAMES[branch]
    x=np.full((len(g.ids),len(cols)),np.nan)
    for i,v in g.raw.items():
        if branch in v['vectors']:
            x[i]=v['vectors'][branch]
    k=np.flatnonzero(np.isfinite(x).all(axis=1))
    if branch in CORR:
        names=['tech_etf_mean_correlation']
    else:
        names=[s+'_relative_'+str(h) for s in (('soxx',) if branch=='soxx' else ETFS) for h in (10,20)]
    positions=[cols.index(c) for c in names]
    flags=[cols.index(c+'_present') for c in names]
    source=np.where(x[k][:,flags]==1.,x[k][:,positions],np.nan)
    states=dates(n,g.day[k],source)
    return x,states,names


def adjust_sector(x,prev,names,key,branch,g,ix):
    """Only active paired ETF horizons move. Masked stock interaction columns stay masked."""
    cols=rounds.NAMES[branch]
    y=x.copy()
    if branch in CORR:
        j=cols.index('tech_etf_mean_correlation')
        y[:,j]=prev[:,0]
        coeff=np.array([g.raw[t]['rank_predictions']['relative_20'] for t in ix],float)
        norm=g._norm[ix]
        for label,z in [('correlation_x_stock_strength',coeff),('correlation_x_realized_strength',norm)]:
            ok=x[:,cols.index(label+'_present')]==1.
            col=cols.index(label)
            if not np.allclose(x[ok,col],z[ok]*x[ok,j],atol=1.e-11,rtol=0):
                raise ValueError('Changed interaction basis')
            y[ok,col]=z[ok]*prev[ok,0]
        return y
    for a,c in enumerate(names):
        if key not in ('all',c,c.split('_')[0]):
            continue
        j=cols.index(c)
        y[:,j]=prev[:,a]
        if branch=='soxx':
            z=c+'_x_stock_strength'
            ok=x[:,cols.index(z+'_present')]==1.
            u=cols.index(z)
            strengths=g.x['enhanced'][ix,plan.ENHANCED.index('relative_strength_20')]
            if not np.allclose(x[ok,u],strengths[ok]*x[ok,j],atol=1.e-11,rtol=0):
                raise ValueError('Wrong SOXX interaction')
            y[ok,u]=strengths[ok]*prev[ok,a]
    return y


def probes(branch,labels):
    if branch in CORR:
        return ['correlation']
    if branch=='peer':
        return list(PEERS)
    return [*labels,*(('soxx',) if branch=='soxx' else (*ETFS,'all'))]


class Work:
    def __init__(self,d,g,branch,values,features,state,labels):
        self.x=features
        self.branch=branch
        self.score=values
        self.rows=np.flatnonzero(mt.eligible(d,g)&np.isfinite(values))
        self.day=g.day[self.rows]
        self.gap=0.
        n=len(d.days)
        if (self.day[:-1]>self.day[1:]).any():
            raise ValueError('Unsorted date grid')
        self.valid={}
        self.alternatives={}
        self.labels=labels
        self.state=state
        for lag in LAGS:
            mask=np.isfinite(state).all(axis=1)
            eligible=np.zeros(n,bool)
            eligible[lag:]=mask[lag:]&mask[:-lag]
            self.valid[lag]=eligible[self.day]
            for k in probes(branch,labels):
                self.alternatives[lag,k]=np.full(len(self.day),np.nan)

    def refresh(self,start,g,fun):
        a,b=self.day.searchsorted([start,start+plan.BLOCK])
        if a==b:
            return
        test=self.rows[a:b]
        gap=float(np.max(np.abs(fun(self.x[test])-self.score[test])))
        if not np.isfinite(gap) or gap>1.e-10:
            raise ValueError('Incorrect archived context projection '+str((self.branch,gap)))
        self.gap=max(self.gap,gap)
        for lag,mask in self.valid.items():
            idx=a+np.flatnonzero(mask[a:b])
            if not len(idx):
                continue
            ix=self.rows[idx]
            prev=self.state[self.day[idx]-lag]
            x=self.x[ix]
            for k in probes(self.branch,self.labels):
                y=(adjust_theme(x,prev,k) if self.branch=='peer' else
                      adjust_sector(x,prev,self.labels,k,self.branch,g,ix))
                self.alternatives[lag,k][idx]=fun(y)

    def summary(self,d,g,unit):
        n=len(d.days)
        entries=[]
        for lag,mask in self.valid.items():
            ix=self.rows[mask]
            columns={k:v[mask] for (h,k),v in self.alternatives.items() if h==lag}
            new=self.score[ix]
            old=np.column_stack(list(columns.values()))
            if not np.isfinite(old).all():
                raise ValueError('Missing dated context prediction')
            t=g.day[ix]
            valid=np.isfinite(g.y[ix])
            picked=sm.payoffs(n,t,g.asset[ix],g.own[ix],g.y[ix],np.column_stack([new,old]))
            if unit=='excess_return':
                y=g.y[ix][valid,None]
                loss=(np.abs(old[valid]-y)-np.abs(new[valid,None]-y))*10000
                picked['mae']=sm.byday(n,t[valid],loss)
            for j,k in enumerate(columns):
                r=dict(field=k,lag=lag,scored=len(self.rows),support=len(ix),moved=int((np.abs(old[:,j]-new)>1.e-12).sum()),
                       days=int(np.isfinite(picked['flip'][:,j]).sum()),
                       changed=int((picked['flip'][:,j]>0).sum()),unit=unit,gap=self.gap)
                for key,z in picked.items():
                    r[key]=mt.average(z[:,j])
                entries.append((r,{k:v[:,j] for k,v in picked.items()}))
        for key in ('high','mae'):
            if key=='mae' and unit!='excess_return':
                continue
            a=np.column_stack([v[key] for _,v in entries])
            for j,ci in enumerate(sm.intervals(a)):
                r=entries[j][0]
                r[key+'_interval']=ci
                v=models.describe(d,a[:,j])
                r[key+'_days']=v['days']
                r[key+'_years']=v['years']
        return [r for r,_ in entries]


def sector(job):
    args=(job.layout,job.b,job.early)
    cat=models.fast.fast.Catalog(*args)
    obj=cat.method('rounds-tech')
    src=parent.bind(job,cat.source('rounds-tech'))
    d=models.deep.Extended(*args[:2],cat.ready,'XLK')
    g=d.group('XLK')
    stage=models.read.stage(d,g,src[0],src[1],expected=src[2]['groups'][g.name]['manifest'],weights=True)
    obj.attach(g)
    f=models.pq.read_table(obj.path,columns=['sample_id','norm'],use_threads=False)
    g._norm=models.pc.take(f['norm'],models.pc.index_in(models.pa.array(g.ids),value_set=f['sample_id'])).to_numpy()
    work={}
    for branch in ('soxx','compact','relative_only',*CORR):
        x,s,names=class_vectors(len(d.days),g,branch)
        for method in (['pairwise',*rounds.REGRESSORS] if branch in ('soxx','compact') else ['pairwise']):
            a='Tech_'+branch+'_'+method
            work[a]=Work(d,g,branch,stage.values[a],x,s,names)
    spec=dict(protocol=dict(target='T3',design=li.NAME+'-reproduce-tech-context',cutoff_exclusive=li.END,
               settings=obj.SPEC,diagnostics=RULES),evaluation=job.uid,input=src[0],manifest=stage.id,code=job.spec['code'])
    meter=JobMeter()
    count=0
    with study.track(li.scope(job.layout),'fit',spec) as trial:
        for j,start in enumerate(d.starts):
            if not any(v.day.searchsorted(start)<v.day.searchsorted(start+plan.BLOCK) for v in work.values()):
                continue
            test=bank.forward(g,start,len(d.days))
            with warnings.catch_warnings(record=True),np.errstate(under='ignore'):
                block=obj.fit(g,start,d.origin(start),test,False)
            if block['fits']!=stage.receipt['folds'][j]['fits']:
                raise ValueError('Changed technology fit count')
            count+=block['fits']
            for a,v in work.items():
                if a not in block['model']:
                    if np.isfinite(stage.values[a][test]).any():
                        raise ValueError('Unexplained specialist outputs')
                    continue
                m=block['model'][a]
                fun=m.predict if a.endswith('pairwise') else lambda x:rounds.models.predict(m,x)
                oi=stage.values[a][test]
                if not np.allclose(oi,np.asarray(block['pred'][a],float),equal_nan=True,atol=1.e-10,rtol=0):
                    raise ValueError('Technology reconstruction failed')
                v.refresh(start,g,fun)
        trial.result=dict(fit=trial.key,new_fits=count,reconstructions=count,new_bytes=0,new_oof=0,
                 original=src[0],max_gap=max(v.gap for v in work.values()),resources=meter.snapshot())
        run=trial.key
    return dict(anchor=g.target,methods={k:v.summary(d,g,stage.units[k]) for k,v in work.items()},
             replay=dict(fit=run,count=count))


def themes(d,g,src):
    methods=['fund','peer','peer_hist']
    a=models.columns.load(d,g,src,methods,weights=False)
    common=theme_vectors(len(d.days),g)
    work={}
    for k in methods:
        work[k]=Work(d,g,'peer',a.values[k],g.x[daily.FINE[k]],common,[])
    for f,s in enumerate(d.starts):
        if not any(v.day.searchsorted(s)<v.day.searchsorted(s+plan.BLOCK) for v in work.values()):
            continue
        weights=daily.folded(src,g,d.origin(s),d.days[s],a.receipt['folds'][f])
        for k,v in work.items():
            if v.day.searchsorted(s)==v.day.searchsorted(s+plan.BLOCK):
                continue
            m=daily.models(g,weights,k,g.names[daily.FINE[k]])[0]
            v.refresh(s,g,lambda x:daily.estimators.predict(m,x))
    return dict(anchor=g.target,methods={k:v.summary(d,g,'excess_return') for k,v in work.items()})


def run(job,names):
    if job.scope=='sector':
        yield 'XLK',sector(job)
        return
    src,_,d=daily.data(job)
    for n in names:
        yield n,themes(d,d.group(n),src)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify'])
    p.add_argument('--scope',choices=['sector','themes'],required=True)
    for opt in ('cash-supplement','industry','early','continuous-report','history-report'):
        p.add_argument('--'+opt,type=li.digest_key,required=True)
    a=p.parse_args(argv)
    return parent.execute(design(parent.inputs(pipeline.LAYOUT,a),a.scope),a.action=='verify')


if __name__=='__main__':
    main()
