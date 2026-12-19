"""Minute of the first proved positive fill on the new T4 clock, including partial executions."""
import numpy as np
from . import (t4_tech_clock as clock,t4_wide as w,t4_wide_stats as stats,t4_wide_book as book)
RULE=dict(arm=stats.ADAPT,clock=clock.POLICY,controls=stats.BOTH,
    population='All earlier-clock orders regardless of baseline pricing support; zero, unproved or positive',
    timing='first positive verified volume minute in a contiguous prefix for a proven final fraction. Includes partial fills.',
    weights='plan count by quantity, direction, scenario and minute, separate from equal-day economics',
    scope='new clock only; no comparison with an original-clock decision or fit')


def market(minute):
    h,m=divmod(9*60+30+int(minute),60)
    return f'{h:02d}:{m:02d}'


def tick_support(bk,meter):
    n=len(bk.meta['row'])
    states=np.empty((n,390),dtype=np.int8)
    for start in range(0,n,128):
        w.guard(meter)
        ids=np.arange(start,min(start+128,n))
        vol=bk.raw(ids)[:,:,4]
        if np.any((vol>0)&(vol<1)):
            raise ValueError('Cannot infer positive participation from a sub-share bar')
        states[ids]=np.where(np.isfinite(vol),vol>0,-1)
    return states


def first_positive(ticks,rows,start,fill,lag):
    """T4 fractional-share minimum is below the participation amount on one share."""
    if lag not in (1,2) or min(w.EXECUTION['participation'],w.STRESS['participation'])<1e-6:
        raise ValueError('Unsupported execution setting')
    ix=np.flatnonzero(np.isfinite(fill)&(fill>0))
    window=clock.FIRST+start[ix,None]+lag+np.arange(clock.WINDOW)
    if (np.any(start[ix]<0) or np.any(window>=ticks.shape[1])):
        raise ValueError('Unbounded opening trade window')
    evidence=ticks[rows[ix,None],window]
    good=(evidence>0)&np.logical_and.accumulate(evidence>=0,axis=1)
    if not good.any(axis=1).all():
        raise ValueError('Positive fill without a verified volume prefix')
    when=np.full(len(rows),-1,dtype=np.int16)
    when[ix]=window[:,0]+good.argmax(axis=1)
    return when


def first_fill(ledger,theme,bk_index,ticks,output,*,arm=stats.ADAPT,verified=None):
    a=ledger.get(arm)
    if not a.admit.all():
        raise ValueError('Operational policy coverage lost')
    for z,regime in enumerate(book.REGIMES):
        fill=a.fill[:,z]
        when=first_positive(ticks,np.repeat(bk_index,4),a.start,fill,z+1) if verified is None else verified[:,z]
        for (side,quantity),all_plans in ledger.views.items():
            positive=all_plans&(when>=0)
            minutes=when[positive]
            dist=np.bincount(minutes,minlength=390)
            n=len(minutes)
            earliest=clock.START+z
            if np.any(minutes<earliest) or np.any(minutes>=390):
                raise ValueError('Impossible early trade')
            low,mid,high=(np.quantile(minutes,[.1,.5,.9],method='higher').tolist() if n else [None]*3)
            meta=dict(theme=theme,arm=arm,scenario=regime,side=side,quantity=quantity)
            output['first_fill'].append(dict(**meta,plans=int(all_plans.sum()),positive=n,
                zero=int((all_plans&(fill==0)).sum()),unproved=int((all_plans&~np.isfinite(fill)).sum()),
                partial=int((positive&(fill<1)).sum()),full=int((positive&(fill==1)).sum()),
                started_first=int((all_plans&(a.start==0)).sum()),filled_first=int(dist[earliest]),
                filled_before_1031=int(dist[:61].sum()),
                filled_at_opening_share=stats.rate(int(dist[earliest]),n),early_share=stats.rate(int(dist[:61].sum()),n),
                p10=low,p50=mid,p90=high))
            if quantity=='all':
                for k in np.flatnonzero(dist):
                    output['minute_counts'].append(dict(**meta,elapsed=int(k),et=market(k),first_fills=int(dist[k])))



def verify(rows):
    if not rows or any(x['zero']+x['unproved']+x['positive']!=x['plans']
        or x['full']+x['partial']!=x['positive'] or x['filled_first']>x['started_first'] for x in rows):
        raise ValueError('Missing or inconsistent fill evidence')


def sheet(bk,ids,starts,values,methods,subject,meter):
    from collections import defaultdict
    from types import SimpleNamespace
    result=defaultdict(list)
    ticks=tick_support(bk,meter)
    n=len(ids)*4
    order=np.arange(n)
    views=stats.sample_indices(order%2,np.asarray(w.SHARES)[(order//2)%2],None)
    if len(methods)+2!=values.shape[-2] or starts.shape!=(len(ids),2,2,len(methods)):
        raise ValueError('Unregistered T4 timing methods')
    for j,arm in enumerate((*methods,*stats.BOTH)):
        if j<len(methods):
            start=starts[...,j].reshape(-1)
        else:
            start=np.full(n,0 if arm==stats.BOTH[0] else 10,dtype=np.int16)
        if np.any(start<0) or np.any(start>=np.repeat(bk.meta['width'][ids],4)):
            raise ValueError('Invalid operational plan')
        raw=values[...,j,2:].reshape(n,2)
        if np.any(raw>1) or np.any((raw<0)&(raw>-1)):
            raise ValueError('Inadmissible execution evidence')
        action=SimpleNamespace(start=start,admit=np.ones(n,bool),fill=np.where(raw>=0,raw,np.nan))
        one=SimpleNamespace(views=views,get={arm:action}.__getitem__)
        first_fill(one,subject,ids,ticks,result,arm=arm)
        w.guard(meter)
    verify(result['first_fill'])
    if len(result['first_fill'])!=(len(methods)+2)*len(views)*len(book.REGIMES):
        raise ValueError('Incomplete execution scenarios')
    return result


def document(lines):
    from . import t4_wide_report as output
    values=[]
    for row in lines:
        if row['quantity']!='all' or row['side']=='both':
            continue
        time=market(row['p50']) if row['p50'] is not None else '—'
        values.append([row['arm'],'买' if row['side']=='buy' else '卖','正常' if row['scenario']=='base' else '压力',
             row['plans'],row['started_first'],row['filled_first'],row['filled_before_1031'],
             row['partial'],row['full'],row['zero'],row['unproved'],time])
    doc=['# T4 首次模拟成交时间 · '+lines[0]['theme'],'',
       '每个数对应原始订单笔数。美东 09:59 首判，正常与压力情形的首个可成交分钟分别为 10:00 和 10:01。'
       '首判启动表示模型选择在 09:59 开始执行。最早成交列要求首个可成交分钟出现可验证的正成交量。'
       '部分成交也计入首次成交时间。','',
       '10:31 前成交包括一切有证据的首次正成交。该时段与最早成交列重合，不能相加。'
       '部分、全部、零成交和证据不足四列互斥，合计等于计划数。中位时间只计算有正成交证据的计划。','',
       '使用已暴露的 2026 年以前开发历史。按原始订单计数。成交时刻的分布不代表节省成本。','']
    doc+=output.mdtable(['方案','方向','情形','计划','首判启动','最早成交','10:31 前成交',
               '部分','全部','零成交','证据不足','中位时间'],values)
    doc+=['[按股数及情形的计数](first_fill.csv) · [逐分钟分布](minute_counts.csv)','']
    return '\n'.join(doc)


BATCH=960


def bounded(bk,ids,starts,reasons,methods,subject,meter,*,batch=BATCH):
    """Keep only fills and their proved minute. Prices and complete-session volume are local to a block."""
    from collections import defaultdict
    from types import SimpleNamespace
    from . import t4_tech_cards as cards,t4_wide_run as run
    n=len(ids)*4
    arms=(*methods,*stats.BOTH)
    if (not n or batch<=0 or starts.shape!=(len(ids),2,2,len(methods)) or starts.shape!=reasons.shape
            or (starts<0).any() or (reasons==6).any()):
        raise ValueError('Incomplete T4 signal batch')
    all_times=np.empty((len(arms),n),np.int16)
    all_times[:len(methods)]=starts.reshape(n,-1).T
    all_times[-2]=0
    all_times[-1]=10
    if np.any(all_times>=np.repeat(bk.meta['width'][ids],4)):
        raise ValueError('Outside trade window')
    fraction=np.empty((len(arms),n,2),np.float64)
    minutes=np.empty((len(arms),n,2),np.int16)
    def guard():
        w.guard(meter)
    for start in range(0,len(ids),batch):
        subset=slice(start,min(start+batch,len(ids)))
        rows=ids[subset]
        local=slice(4*subset.start,4*subset.stop)
        tape=SimpleNamespace(meta=dict(row=rows),raw=lambda x:bk.raw(rows[x]))
        ticks=tick_support(tape,meter)
        prices=cards.outcomes(bk,rows,starts[subset],guard)
        raw=prices[...,2:].reshape(4*len(rows),len(arms),2).transpose(1,0,2)
        if np.any(raw>1) or np.any((raw<0)&(raw>-1)):
            raise ValueError('Inadmissible execution evidence')
        fraction[:,local]=np.where(raw>=0,raw,np.nan)
        stock_day=np.repeat(np.arange(len(rows)),4)
        for j in range(len(arms)):
            for z in range(len(book.REGIMES)):
                minutes[j,local,z]=first_positive(ticks,stock_day,all_times[j,local],fraction[j,local,z],z+1)
        del ticks,prices,raw
        guard()
    result=defaultdict(list)
    order=np.arange(n,dtype=np.int32)
    views=stats.sample_indices(order%2,np.asarray(w.SHARES)[(order//2)%2],None)
    reason_map=reasons.reshape(n,-1)
    for j,arm in enumerate(arms):
        action=SimpleNamespace(start=all_times[j],fill=fraction[j],admit=np.ones(n,bool))
        one=SimpleNamespace(views=views,get={arm:action}.__getitem__)
        first_fill(one,subject,ids,None,result,arm=arm,verified=minutes[j])
        if j<len(methods):
            why=reason_map[:,j]
            if not set(np.unique(why))<=set(run.CODES):
                raise ValueError('Unknown first execution reason')
            for (side,size),mask in views.items():
                for cause in np.unique(why[mask]):
                    selected=mask&(why==cause)
                    now=selected&(all_times[j]==0)
                    early=(minutes[j]==np.array([clock.START,clock.START+1]))&selected[:,None]
                    if np.any(early&~now[:,None]):
                        raise ValueError('An early fill preceded its release')
                    result['reasons'].append(dict(subject=subject,arm=arm,side=side,quantity=size,code=int(cause),
                        reason=run.CODES[int(cause)],plans=int(selected.sum()),started_first=int(now.sum()),
                        earliest_signal=market(clock.FIRST+all_times[j,selected].min()),
                        earliest_base=int(early[:,0].sum()),earliest_stress=int(early[:,1].sum())))
        guard()
    verify(result['first_fill'])
    for r in result['first_fill']:
        if r['arm'] not in methods:
            continue
        parts=[p for p in result['reasons'] if all(p[k]==r[k] for k in ('arm','side','quantity'))]
        if (sum(v['plans'] for v in parts)!=r['plans'] or
            sum(v['started_first'] for v in parts)!=r['started_first'] or
            sum(v['earliest_'+r['scenario']] for v in parts)!=r['filled_first']):
            raise ValueError('Causes do not reconcile')
    return result


def explanation(rows):
    from . import t4_wide_report as output
    labels={0:'模型触发',1:'最迟启动',2:'信号缺失转容量',3:'尚无拟合转容量',
            4:'增强特征缺失转基础策略',5:'信息层回退',7:'选择器默认方案'}
    lines=['','## 首判与首个成交分钟的来源','',
       '每行按保存的决策原因统计。前三个数量依次是全部计划、09:59 启动及 10:00 首次模拟成交。'
       '增强模型转入基础策略的订单单列，不能作为增强特征在首判生效的证据。','']
    lines+=output.mdtable(['方案','方向','原因','计划','首判启动','正常 10:00','压力 10:01','最早启动'],
       [[r['arm'],'买' if r['side']=='buy' else '卖',labels[r['code']],r['plans'],r['started_first'],
          r['earliest_base'],r['earliest_stress'],r['earliest_signal']] for r in rows
          if r['side']!='both' and r['quantity']=='all'])
    return '\n'.join(lines+['[分方向和股数的原因明细](reasons.csv)',''])


def publish_tables(tmp,result,reference,links,subject,mode):
    from tempfile import TemporaryDirectory
    from . import storage
    def store(target):
        book.csvfile(target/'first_fill.csv',result['first_fill'])
        book.csvfile(target/'minute_counts.csv',result['minute_counts'],
                     fields=['theme','arm','scenario','side','quantity','elapsed','et','first_fills'])
    note=explanation(result['reasons'])
    if reference:
        root=w.path('analysis','reports',reference)
        original=w.verify(root,reference)
        if (original['source']!=links or original['theme']!=subject or original['group']!=mode or
                original['clock']!=clock.POLICY):
            raise ValueError('First fill reference mismatch')
        with TemporaryDirectory(dir=w.path('training','progress'),prefix='.verify-minutes-') as name:
            from pathlib import Path
            target=Path(name)
            store(target)
            for file in ('first_fill.csv','minute_counts.csv'):
                if storage.file_hash(target/file)!=original['files'][file]:
                    raise ValueError('Changed a first fill or a time summary')
        body=('# T4 首判来源核对 · '+subject+'\n\n两份完整统计表与原来逐字节一致。'
              '保留[原始首笔成交报告](../'+reference+'/timing.md)和逐分钟明细。\n')
    else:
        store(tmp)
        body=document(result['first_fill'])
    book.csvfile(tmp/'reasons.csv',result['reasons'])
    (tmp/'timing.md').write_text(body+note,encoding='utf-8')


def execute(key,subject,mode='intraday',profile=None,serial=None,reference=None):
    if reference and (len(reference)!=64 or set(reference)-set('0123456789abcdef')):
        raise ValueError('Invalid baseline')
    from types import SimpleNamespace
    from threadpoolctl import threadpool_limits
    from . import (storage,study,t4_tech_cards as cards,t4_tech_groups as groups,t4_tech_views as view,
        t4_tech_stock as stock,t4_wide_bank as b,t4_wide_context as ctx,t4_wide_two as two,t4_wide_run as run)
    from .resources import JobMeter
    from .t4_sector import single_writer
    if (mode=='individual')!=(subject==view.ALL):
        raise ValueError('Invalid security group')
    methods=cards.METHODS[mode] if mode!='context' else ('adaptive',)
    module={'intraday':two,'context':ctx,'individual':stock}[mode]
    with cards.provider(key,subject,profile,serial) as (ref,label),threadpool_limits(limits=1):
        if ref.first_minute!=clock.FIRST or max(ref.days)>=w.END:
            raise ValueError('Wrong T4 opening or terminal bounds')
        raw=run.design(module,mode,ref,False)
        fit=run.key_for(raw)
        trained,_=run.locations(fit,label)
        links={mode:storage.file_hash(trained/'complete.json')}
        cat=SimpleNamespace(fits={mode:fit},specs={mode:raw},arms=tuple(mode+'.'+k for k in raw['protocol']['rule']['arms']))
        rule=dict(RULE,arm=methods,subject=subject,group=mode,target='T4',stage='bounded verified first positive simulated fill and decision reasons',block=BATCH,
                  cutoff_exclusive=w.END,first=clock.FIRST,opening=clock.POLICY,selection='fixed historical policy, no refit')
        spec=dict(protocol=rule,protocol_id=storage.digest(rule),weight=.5,fit_identity=cat.fits,
            input=dict(ref=ref.id,links=links,baseline=reference),code=w.pipeline._implementation('t4_tech_fills','t4_tech_cards',
                 't4_tech_groups','t4_wide_book','t4_wide_stats','t4_wide_report','t4_wide_run','t4_tech_clock'))
        meter=JobMeter()
        with study.track(w.scope(),'evaluation',spec,planned_fit=fit,weight=.5) as trial:
            w.emit('first_fill',attempt=trial.attempt,group=mode,subject=subject,key=trial.key)
            folder=w.path('analysis','reports',trial.key)
            def build(tmp):
                bk=b.Bank(ref,label)
                ids=np.flatnonzero((bk.meta['day']>=bk.day0+b.FIRST)&(bk.meta['rank']<=150))
                if not len(ids):
                    raise ValueError('No eligible timing instructions')
                starts,reasons=groups.columns(bk,cat,ids,'paired_scope',links,requested=[mode+'.'+k for k in methods])
                if np.any(reasons==6):
                    raise ValueError('No operational decision')
                result=bounded(bk,ids,starts,reasons,methods,subject,meter)
                publish_tables(tmp,result,reference,links,subject,mode)
                overall=[r for r in result['first_fill'] if r['side']=='both' and r['quantity']=='all']
                w.seal(tmp,trial.key,group=mode,theme=subject,source=links,plans=4*len(ids),
                       aggregates=overall,clock=clock.POLICY,reference=reference,
                       causes=[v for v in result['reasons'] if v['side']=='both' and v['quantity']=='all'])
            with single_writer(w.path('training','locks',trial.key,'first-fill')):
                added=storage.publish(folder,build)
                m=w.verify(folder,trial.key)
                if m['source']!=links:
                    raise ValueError('Changed historical policy')
            trial.result=dict(report=trial.key,group=mode,subject=subject,plans=m['plans'],
                         aggregates=m['aggregates'],reference=reference,causes=m['causes'],new_fits=0,new_bytes=storage.tree_bytes(folder) if added else 0,
                         resources=w.guard(meter))
            w.emit('first_fill_end',attempt=trial.attempt,key=trial.key,plans=m['plans'],added=trial.result['new_bytes'])


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('key')
    p.add_argument('subject')
    p.add_argument('--mode',choices=('intraday','context','individual'),default='intraday')
    p.add_argument('--profile')
    p.add_argument('--serial')
    p.add_argument('--reference')
    execute(**vars(p.parse_args()))
