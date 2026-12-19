"""Additional T4 OOF reports. Consume existing chronological forecasts without duplicating the main ledger."""
from argparse import ArgumentParser
from contextlib import contextmanager
from types import SimpleNamespace
import gc
import numpy as np
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_cards as cards,t4_tech_stock as stocks,t4_tech_views as view,
               t4_tech_sampled as sampled,t4_tech_open_bank as early,t4_tech_clock as clock,
               t4_wide as w,t4_wide_bank as b,t4_wide_book as book,t4_wide_four as four,
               t4_wide_stats as stats,t4_wide_run as run)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary
from .t4_sector import single_writer

ADDED='sampled'
LOCAL='matched_stock'
FAMILIES={ADDED:tuple(sampled.SUPPLEMENT),LOCAL:(stocks.GROUP,)}
ARMS={ADDED:tuple(k+'.'+a for k in FAMILIES[ADDED] for a in four.protocol(k)['arms']),
      LOCAL:tuple(stocks.MATCHED)}
RULE=dict(target='T4',stage='new opening: retained sampled families and direct security-specific feature contrasts',
    cutoff_exclusive=w.END,clock=clock.POLICY,universe='rolling OOF only, 13F 1 to 150 as of first decision',
    observations='stock day x two sizes x two sides. Never pool overlapping sectors or memberships.',
    sampled='all original offset families / baselines, including fallback. No action replacement or score-based selection.',
    individual='all six ridge views require a direct model or deadline decision on the same stock plan. '
               'All six executions, immediate and ten must share full evidence in both scenarios.',
    comparison='each matched stock view vs matched minute, and three historical sampled families vs immediate and ten. '
               'Sampled stage 2 vs stage 1, paired TCN vs linear, same normal/stress evidence.',
    effects=cards.RULE['unit'],aggregation=cards.RULE['metrics'],uncertainty=cards.RULE['uncertainty'],
    classification='Previously exposed development, secondary, exploratory only. Never select which arms to run by outcomes.',
    bases=stats.BOTH,methods=ARMS,weight=.5)
CODE=('t4_tech_groups','t4_tech_cards','t4_tech_stock','t4_wide_run','t4_wide_book','t4_wide_stats',
      't4_wide_four','t4_tech_sampled','t4_research_score')


@contextmanager
def source(key,name,mode,profile=None,serial=None):
    if mode==ADDED:
        if name not in early.UNIVERSES or serial is not None or profile is None:
            raise ValueError('Sampled family scope mismatch')
        sampled.certify(key,profile)
        with early.provider(key,name) as (_,ref,_):
            yield ref,early.PARENT
    else:
        if name!=view.ALL or mode!=LOCAL or not serial or not profile:
            raise ValueError('Individual scope mismatch')
        with cards.provider(key,name,profile,serial) as data:
            yield data


def prepare(ref,name,label,mode,profile,serial):
    if ref.first_minute!=29 or max(ref.days)>=w.END:
        raise ValueError('Not the approved T4 development clock')
    module=four if mode==ADDED else stocks
    definitions={g:run.design(module,g,ref,False) for g in FAMILIES[mode]}
    fits={g:run.key_for(s) for g,s in definitions.items()}
    catalog=SimpleNamespace(ref=ref,fits=fits,specs=definitions,
          arms=tuple(g+'.'+a for g,s in definitions.items() for a in s['protocol']['rule']['arms']))
    links={g:storage.file_hash(run.locations(fit,label)[0]/'complete.json') for g,fit in fits.items()}
    details=dict(fit_identity=fits,protocol=dict(RULE,scope=mode,name=name),protocol_id=storage.digest(RULE),weight=.5,
           upstream=dict(ref=ref.id,series=links,profile=profile,serial=serial),code=w.pipeline._implementation(*CODE))
    return catalog,details


def columns(bk,cat,ids,mode,links,requested=None):
    # Use the production chain checks without writing duplicate folds, legacy rows or feature logs.
    snapshots={}
    def observe(f,rows,fields=None):
        if f.name not in ('folds.csv','selection.csv','legacy_half_hour.csv') or f.name in snapshots:
            raise ValueError('Unrecognized T4 forecast side table')
        snapshots[f.name]=len(rows)
    with temporary(book,'csvfile',observe):
        a,c,hashes=book.collect(cat,bk,ids,w.path('training','progress'))
    if hashes!=links or snapshots['folds.csv']!=len(bk.folds())*len(cat.fits):
        raise ValueError('Forecast series changed')
    if requested is not None:
        if mode!='paired_scope' or len(set(requested))!=len(requested) or not requested:
            raise ValueError('Wrong cross-scope policy request')
        fields=list(requested)
    else:
        fields=list(ARMS[mode])
        if mode==LOCAL:
            fields=[stocks.GROUP+'.'+k for k in fields]
    ix=[cat.arms.index(k) for k in fields]
    a=a.reshape(len(ids),2,2,-1)[...,ix]
    c=c.reshape(len(ids),2,2,-1)[...,ix]
    if (np.any((a<0)!=(c==6)) or np.any(a>=bk.meta['width'][ids,None,None,None])
             or (mode==ADDED and np.any(a<0))):
        raise ValueError('Inadmissible or absent start in T4 extension')
    return a,c


def common(values,starts,codes,mode):
    complete=np.isfinite(values).all(axis=-1)&(values[...,2:]>=0).all(axis=-1)
    direct=(codes<=1)&(starts>=0)
    shared=complete.all(axis=-1)&direct.all(axis=-1)
    if mode==LOCAL:
        # Lookups of the already required anchor at zero are masked; a missing decision never enters a score.
        values[~shared]=np.nan
    return dict(common_direct=int(direct.all(axis=-1).sum()),paired_common_direct=int(shared.sum()),
                per_policy={a:dict(applicable=int((starts[...,i]>=0).sum()),direct=int(direct[...,i].sum()),
                              no_model=int((codes[...,i]==3).sum())) for i,a in enumerate(ARMS[mode])})


def pairs(mode):
    if mode==LOCAL:
        return [(a,'ridge_minute') for a in ARMS[mode] if a!='ridge_minute']
    return [(a,a.replace('.r2_','.r1_')) for a in ARMS[mode] if '.r2_' in a]+[
        ('pairedseq.tcn','pairedseq.sequence_linear')]


def deltas(bk,ids,values,mode,name):
    days=bk.meta['day'][ids].astype(int)-bk.day0-b.FIRST
    nd=bk.stop-bk.day0-b.FIRST
    weights=stats.blocks(nd)
    complete=np.isfinite(values).all(axis=-1)&(values[...,2:]>=0).all(axis=-1)
    for a,r in pairs(mode):
        ai,ri=ARMS[mode].index(a),ARMS[mode].index(r)
        for side in (0,1):
            use=complete[:,:,side,ai]&complete[:,:,side,ri]
            ix,q,delta=cards.comparison(values[:,:,side,ai,:],values[:,:,side,ri,:],use)
            for size in (None,0,1):
                mask=np.ones(len(ix),bool) if size is None else q==size
                row=dict(name=name,arm=a,reference=r,side=w.SIDES[side],
                         quantity='all' if size is None else str(w.SHARES[size]),plans=len(ids)*(2 if size is None else 1))
                yield cards.row_summary(row,days[ix[mask]],delta[mask],nd,weights)[0]


def build(folder,key,cat,design,label,name,mode,meter):
    bk=b.Bank(cat.ref,label)
    ids=np.flatnonzero((bk.meta['day']>=bk.day0+b.FIRST)&(bk.meta['rank']<=150))
    starts,reasons=columns(bk,cat,ids,mode,design['upstream']['series'])
    guard=lambda:w.guard(meter)
    values=cards.outcomes(bk,ids,np.maximum(starts,0),guard)
    info=common(values,starts,reasons,mode)
    with temporary(cards,'METHODS',{mode:ARMS[mode]}):
        tables=cards.aggregate(bk,ids,values,starts,reasons,mode,name)
    if mode==LOCAL and (any(r['orders']!=r['paired_direct'] for r in tables[0]) or
                        sum(r['orders'] for r in tables[0] if r['quantity']=='all'
                            and r['arm']=='ridge_minute' and r['reference']==stats.BOTH[0])!=info['paired_common_direct']):
        raise ValueError('Stock feature comparison lost matched support')
    for file,rows in zip(('policy','issuers','years'),tables,strict=True):
        book.csvfile(folder/(file+'.csv'),rows)
    book.csvfile(folder/'contrasts.csv',list(deltas(bk,ids,values,mode,name)))
    coverage=dict(stock_days=len(ids),plans=len(ids)*4,tickers=len(set(bk.meta['asset'][ids])),**info)
    guard()
    w.seal(folder,key,name=name,group=mode,coverage=coverage,fit=cat.fits,series=design['upstream']['series'],
           policies=list(ARMS[mode]),clock=clock.POLICY)


def execute(key,name,mode,profile,serial=None):
    with source(key,name,mode,profile,serial) as (ref,label),threadpool_limits(limits=1):
        cat,design=prepare(ref,name,label,mode,profile,serial)
        meter=JobMeter()
        with study.track(w.scope(),'evaluation',design,planned_fit=next(iter(cat.fits.values())),weight=.5) as trial:
            w.emit('additional_start',attempt=trial.attempt,group=mode,name=name)
            output=w.path('results','cards',trial.key)
            with single_writer(w.path('training','locks',trial.key,'extension')):
                written=storage.publish(output,lambda tmp:build(tmp,trial.key,cat,design,label,name,mode,meter))
                result=w.verify(output,trial.key)
                if result['series']!=design['upstream']['series'] or result['fit']!=cat.fits:
                    raise ValueError('Unexpected linkage')
            gc.collect()
            trial.result=dict(report=trial.key,coverage=result['coverage'],group=mode,subject=name,
                   new_fits=0,new_bytes=storage.tree_bytes(output) if written else 0,resources=w.guard(meter))
            w.emit('additional_end',attempt=trial.attempt,key=trial.key,group=mode,name=name,added=trial.result['new_bytes'],
                   paired=result['coverage']['paired_common_direct'])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('key')
    p.add_argument('profile')
    p.add_argument('mode',choices=tuple(ARMS))
    p.add_argument('subjects',nargs='+')
    p.add_argument('--serial')
    args=p.parse_args()
    for subject in args.subjects:
        execute(args.key,subject,args.mode,args.profile,args.serial)
