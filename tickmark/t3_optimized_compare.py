"""Post-optimization continuous comparisons. Completed evaluations retain their original IDs."""
import gc

from . import (t3_continuous_compare as base,t3_optimized as fast,t3_fold_projection as columns,
               t3_optimized_review as review,t3_long_runner as runner)

PENDING=('common','methods','minutes')
CODES=[*base.CODES,__file__,fast.__file__,columns.__file__]
REVIEW_CODES=[review.__file__,review.top.__file__]


def design(layout,b,ek,task,*,prepared=None):
    if task not in PENDING:
        return base.design(layout,b,ek,task,prepared=prepared)
    files=CODES
    cohorts=base.plan.PRIMARY
    if task=='minutes':
        inputs=base.design(layout,b,ek,task,prepared=prepared)[3]
        files=[*files,*REVIEW_CODES]
        cohorts=base.plan.ACTIVE
    else:
        cat=fast.Catalog(layout,b,ek)
        inputs={'control':cat.source('controls')}
        if task=='common':
            inputs.update(rank=cat.source('ranking'),pool=cat.source('joint-pool'))
        else:
            for name in (*base.models.core.CORE,*base.models.METHODS):
                if name not in ('controls','iterations'):
                    inputs[name]=cat.source(name)
    rule=dict(config=base.CONFIG[task],basis=base.market.RULES,
              exposure='post-coverage exploratory diagnostics, no model selection',
              execution=dict(reader=columns.__name__,review=review.top.__name__ if task=='minutes' else None))
    return base.paired.identity(layout,'sector',base.market.NAME+'-'+task,rule,inputs,list(cohorts),files)


def methods(d,g,inputs,ref):
    values=base.read.aligned(d,g,ref)
    units={k:'excess_return' for k in values}
    audit={}
    for name,item in inputs.items():
        if name=='control' or g.name not in item[2]['groups']:
            continue
        projection=columns.load(d,g,item)
        if values.keys()&projection.units.keys():
            raise ValueError('Conflicting sector methods '+name)
        values.update(projection.values)
        units.update(projection.units)
        audit[name]=dict(manifest=projection.id,fits=projection.receipt['total_fits'],
             terminal=projection.receipt['last_support'],warnings=dict(projection.warning),
             missing={k:{label:int(projection.reasons[k,c]) for c,label in runner.CODES.items()
                      if c and projection.reasons[k,c]} for k in projection.units})
        del projection
    return dict(anchor=g.name,control='AB34',audit=audit,
                models=base.secondary.scores.diagnostic(d,g,values,units,'AB34'))


def common(d,g,inputs,ref):
    v=base.read.aligned(d,g,ref)
    values=dict(AB8=v['AB8'],AB34=v['AB34'],industry=v['J'],rs20=g.rs)
    for tag,fields in (('rank',base.same.RANK),('pool',[base.same.LEARN])):
        values.update(columns.load(d,g,inputs[tag],fields).values)
    return base.same.compare(d,g,values)


def daily(layout,b,ek,task,inputs):
    compare={'common':common,'methods':methods}[task]
    ready=base.market.panels(layout,b,ek)
    ref=base.controls(inputs['control'])
    groups={}
    for name in base.plan.PRIMARY:
        d=base.deep.Extended(layout,b,ready,name)
        groups[name]=compare(d,d.broad(name),inputs,ref)
        print('reconciled',task,name,flush=True)
        del d
        gc.collect()
    return dict(scope='sector',groups=groups)


def run(layout,b,ek,task,*,verify=False):
    if task not in PENDING:
        return base.run(layout,b,ek,task,verify=verify)
    prepared={}
    def compute(inputs):
        if task=='minutes':
            return review.execute(layout,b,inputs,prepared['minute'])
        return daily(layout,b,ek,task,inputs)
    request=design(layout,b,ek,task,prepared=prepared)
    return base.paired.run_evaluation(layout,request,compute,verify)
