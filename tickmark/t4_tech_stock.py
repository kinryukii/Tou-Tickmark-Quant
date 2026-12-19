"""Per-security T4 timing fits. One expanding path per original security and order side, no shared coefficients."""
from collections import Counter
from types import SimpleNamespace
import sys
import numpy as np

from . import (storage,t4_tech_views as view,t4_wide as w,t4_wide_bank as b,t4_wide_run as run,
               t4_wide_context as ctx)
from .t4_research_ten_hooks import temporary

MATCHED=tuple('ridge_'+name for name in ctx.VIEWS)
ALL='all34_with_fallback'
LOCAL='local16_with_fallback'
ARMS=('ridge_unrestricted',*MATCHED,ALL,LOCAL)
GROUP='individual'
DEPENDENCIES=('t4_wide_context',*ctx.DEPENDENCIES,'t4_tech_views','t4_tech_time_rules','t4_tech_fast')


def protocol(group):
    if group!=GROUP:
        raise ValueError('Wrong security model')
    return dict(arms=ARMS,first=b.FIRST,step=b.STEP,
        scope='individual CUSIP, no later eligibility screen. Side-specific stock timing; no funds as instruments here.',
        controls='same plans and clock: immediate, wait ten, capacity, same industry and eligible fund member models',
        target='net cost of waiting for next capacity minus now. Trigger at first nonnegative estimate, same missing-data controls.',
        history='expanding all previously admitted and matured decisions. Fit thresholds per security and side.',
        input_views=ctx.VIEWS,minutes=b.sector.FEATURES,local_pairs=ctx.PAIRS,
        method='Ridge, 1.0 diagonal penalty, centered and scaled using training history only, all minute labels with equal order weights',
        minimum=dict(days=ctx.MIN_SESSIONS,plans=ctx.MIN_PLANS),
        daily='matched complete support only. local16 pairs chosen from previous origin only. All34 and local16 have separate fallback versions.',
        absence='cold starts use capacity. No synthetic features, no action from another security, emit every OOF order.',
        terminal='last eligible history by ticker is for future use only and never scored in-sample',
        seed='deterministic',peak_limit_bytes=3*1024**3)


def blank():
    return dict(unrestricted=ctx.moment(ctx.WIDTH),matched=ctx.moment(ctx.WIDTH+34))


def groups(keys):
    order=np.argsort(keys,kind='stable')
    if len(order):
        x=keys[order]
        cuts=np.r_[0,1+np.flatnonzero(x[1:]!=x[:-1]),len(x)]
        for start,end in zip(cuts[:-1],cuts[1:]):
            yield str(x[start]),order[start:end]


def accumulate(table,bk,ids,guard):
    """Chunk on complete order rows. A CUSIP occurs at most once per date, checked before updating."""
    for lo in range(0,len(ids),64):
        if lo%640==0:
            guard()
        piece=ids[lo:lo+64]
        assets=bk.meta['asset'][piece]
        for side in (0,1):
            x,z,y,weight,days,orders=ctx.train_rows(bk,piece,side)
            labels=bk.meta['ticker_id'][piece][orders//2]
            for _,ix in groups(labels):
                sym=str(assets[orders[ix[0]]//2])
                if sym not in table:
                    table[sym]=[blank(),blank()]
                state=table[sym][side]
                ctx.update(state['unrestricted'],x[ix],y[ix],weight[ix],days[ix],orders[ix])
                eligible=ix[np.isfinite(z[ix]).all(axis=1)]
                if len(eligible):
                    ctx.update(state['matched'],np.column_stack([x[eligible],z[eligible]]),
                               y[eligible],weight[eligible],days[eligible],orders[eligible])


def fit_one(state,local):
    pred={'ridge_unrestricted':ctx.linear(state['unrestricted'],ctx.COLS['minute'])}
    fitted={}
    for name,cols in dict(ctx.COLS,local16=local).items():
        tag=tuple(cols)
        if tag not in fitted:
            fitted[tag]=ctx.linear(state['matched'],cols)
        pred['ridge_'+name]=fitted[tag]
    pred={k:v for k,v in pred.items() if v is not None}
    counts={k:tuple(state[k][f] for f in ('days','plans','rows')) for k in state}
    future=ctx.local_columns(dict(pred=pred,state=state))
    return dict(pred=pred,chosen='ridge_local16',local=local,next_columns=future,counts=counts)


def train(engine):
    bk=engine.bk
    previous={}
    if engine.number:
        previous=run.read_model(engine.training/engine.completed[-1][0])
    if not engine.cache:
        engine.cache.update(start=bk.day0,table={})
    table=engine.cache['table']
    last=engine.cache['start']
    ids=bk.history(engine.origin,engine.origin-last)
    pairs=np.rec.fromarrays((bk.meta['day'][ids],bk.meta['ticker_id'][ids]))
    if len(np.unique(pairs))!=len(ids):
        raise ValueError('Repeated stock in a session')
    # On crash/restart rebuild only the sufficient statistics in the same fold and chunk order.
    prior=engine.origins[engine.number-1] if engine.number else bk.day0
    if last<prior:
        for i in range(engine.number):
            before,after=([bk.day0]+engine.origins)[i:i+2]
            accumulate(table,bk,bk.history(after,after-before),engine.guard)
        ids=bk.history(engine.origin,engine.origin-prior)
    updated=set(bk.meta['asset'][ids])
    accumulate(table,bk,ids,engine.guard)
    engine.cache['start']=engine.origin
    out={}
    counts=Counter()
    fits=0
    for symbol in sorted(table):
        heads=[]
        for side,state in enumerate(table[symbol]):
            old=previous[symbol][side] if symbol in previous else None
            local=old['next_columns'] if old is not None else ctx.COLS['local16'].copy()
            if symbol in updated or old is None or not np.array_equal(local,old['local']):
                info=fit_one(state,local)
                fits+=len(set(map(id,info['pred'].values())))
            else:
                info=old
            counts.update(info['pred'].keys())
            heads.append(info)
        out[symbol]=heads
    details=dict(assets=len(out),new_days=len(ids),with_model=counts,per_model='days, original plans, decision rows',
                 cutoff_ns=int(bk.cutoff(engine.origin)),forward_end=bk.name(engine.end))
    return out,details,fits


def predict(engine,models,details,out):
    bk=engine.bk
    market=bk.meta['asset'][out.rows]
    fallback=dict(pred={},chosen='ridge_local16',local=ctx.COLS['local16'])
    def forward(side,name,choice,*,indices):
        out.put(side,LOCAL if name=='adaptive' else name,choice,indices=indices)
    adapter=SimpleNamespace(put=forward)
    with temporary(ctx,'MATCHED',MATCHED):
        for j,(sym,positions) in enumerate(groups(market)):
            if j%20==0:
                engine.guard()
            a=bk.load(out.rows[positions],fields=('history','live','schedule'))
            for side in (0,1):
                head=models[sym][side] if sym in models else fallback
                ctx.predict_grid(bk,a,side,head,adapter,positions)
    if np.any(out.start[:,:,:,[out.where[k] for k in ('ridge_unrestricted',ALL,LOCAL)]]<0):
        raise ValueError('Operational stock order missing')


def execute(tape):
    module=sys.modules[__name__]
    def implementation(name):
        if name!=GROUP:
            raise ValueError('Mixed groups')
        return module
    with temporary(run,'family_module',implementation):
        return run.execute(tape,GROUP,GROUP,[view.ALL],False)
