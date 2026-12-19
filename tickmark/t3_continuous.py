"""Development-only second vintage on the existing t3-long entry."""
from . import storage,t3_long_inputs as li,t3_sector_plan as plan

INPUTS=('data',)
FITS=('controls','daily','full34','specialists','sector-post','blend','iterations','review-sector')
METRICS={'compare-sector':'coverage','same-sector':'common','numerics-sector':'numerics',
         'iterations-sector':'iterations','models-sector':'methods','intraday-sector':'minutes'}
PARTS=(*INPUTS,*FITS,*METRICS,'report')


def info():
    return dict(flag='--continuous',parts=PARTS,
                intent='second industry vintage. Same 13F pool and folds. Effective-date splits and cash, completed bars',
                original='retain all prior results and use prior sector controls on the exact common samples',
                scope='six primary industry studies, short XLP, no extra themes, no real-time, test or account',
                inputs='seven reconciled ETF archives under DATA/T3/sector-etf-daily, no online request from this entry')


def select(action,part):
    available={'status':(),'prepare':INPUTS,'train':FITS,'evaluate':tuple(METRICS),
               'report':('report',),'run':PARTS,'verify':PARTS}
    permitted=available[action]
    if part=='all':
        return permitted
    if part not in permitted:
        raise ValueError('Requested stage does not belong to this continuous sector study')
    return (part,)


def status(layout,b,ek):
    from . import t3_continuous_market as market,t3_continuous_fit as core
    ready=market.panels(layout,b,ek)
    dates=sorted(ready[1]['calendar'])
    studies={}
    for name,m in core.CORE.items():
        key,_,roots,_=core.design(layout,b,ek,m,ready=ready)
        dest=roots['training']/'summary'/'fit.json'
        r=dict(fit=key,complete=False)
        if dest.is_file():
            doc=core.deep.controls.verified_manifest(roots,key)
            r.update(summary=storage.digest(doc),complete=True,count=doc['regressors'])
        studies[name]=r
    return dict(stage='exploratory_development',continuous=True,cutoff_exclusive=li.END,
          first=dates[0],through=dates[-1],sessions=len(dates),input=ready[1]['id'],
          core=plan.PRIMARY,short_only=plan.SHORT,primary_manifest_status=studies,formal_test=False)


def step(layout,b,ek,part,verify):
    args=layout,b,ek
    if part=='data':
        from . import t3_continuous_market as market,t3_continuous_context as context
        market.supplier.run(layout,plan.ACTIVE,verify=True)
        for name in market.BLOCKS:
            market.run(*args,name,verify=verify)
        for kind in context.OPTIONS:
            context.run(*args,kind,verify=verify)
    elif part in ('controls','daily','full34'):
        from . import t3_continuous_fit as core
        names={'controls':['controls'],'daily':['features','ranking','structure','distribution'],
               'full34':['kernel','full-kernels']}
        core.run(*args,names[part],verify=verify)
    elif part=='review-sector':
        from . import t3_continuous_review as intraday
        intraday.run(*args,verify=verify)
    elif part=='blend':
        from . import t3_optimized as optimized
        optimized.train(*args,verify=verify)
    elif part in ('specialists','sector-post','iterations'):
        from . import t3_continuous_models as m
        if part=='sector-post':
            m.anchor.run(*args,verify=verify)
        names={'specialists':[s for s in (*m.FIRST,*m.SECOND) if s!='iterations'],
               'iterations':['iterations'],'sector-post':m.OUTCOMES}
        m.run(*args,names[part],verify=verify)
    elif part in METRICS:
        from . import t3_optimized_compare as evaluate
        return evaluate.run(*args,METRICS[part],verify=verify)['evaluation']
    elif part=='report':
        from . import t3_continuous_report as report
        return report.run(*args,verify=verify)
    else:
        raise ValueError('Unexpected continuous sector stage')
    return None
