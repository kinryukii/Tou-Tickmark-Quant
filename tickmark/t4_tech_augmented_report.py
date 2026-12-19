"""Reconcile the four independently augmented funds with the initial 27-fund grid."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
import csv
import numpy as np
from . import (storage,study,t4_wide as w,t4_wide_book as book,t4_tech_views as view,t4_tech_clock as clock,
               t4_tech_augmented as extra,t4_tech_fund_supply as source)
from .resources import JobMeter
from .t4_sector import single_writer

RULE=dict(source.RULE,stage='supplementary ETF source coverage and proof of common plan identifiers',
          comparison='all four identified symbols. No economic outcomes or models. Count recovered and lost comparator evidence separately on original orders.')


def cohort(index,meter,tag=None):
    out={}
    with (extra.enabled(tag['survey']) if tag else nullcontext()):
        ref,manifest,binding=extra.etf.reference(index)
        with source.rules.activate():
            rows,ok,stats=source.collect(ref,index,manifest,meter)
        used=Counter()
        if tag:
            for i,_ in enumerate(ref.months):
                folder,m=view.shard(ref,2,i)
                if m['coverage'].get('days'):
                    with np.load(folder/'index.npz',allow_pickle=False) as info:
                        use=(info['feed']==extra.bars.VENDORS.index(extra.ALTERNATE))
                        used.update(info['asset'][use].tolist())
        for sym in extra.SYMBOLS:
            mask=ok&(rows['sector']==view.ETF+sym)
            subset=rows[mask]
            status=stats[mask].all(axis=(-1,-2))
            if len(subset)!=manifest['coverage'][view.ETF+sym]['score']:
                raise ValueError('Missing ETF score day')
            dates={int(v['row']):(int(v['day']),bool(v['has_daily'])) for v in subset}
            if len(dates)!=len(subset):
                raise ValueError('Repeated ETF plan day')
            paired={(int(subset['row'][i]),int(size),int(side)) for i,size,side in zip(*np.nonzero(status),strict=True)}
            out[sym]=dict(dates=dates,paired=paired,chosen=used[sym])
    return out,binding


def difference(symbol,old,new):
    if any(new['dates'].get(r)!=x for r,x in old['dates'].items()):
        raise ValueError('Original ETF universe, date or feature eligibility changed')
    a,b=old['paired'],new['paired']
    return dict(symbol=symbol,chosen=new['chosen'],before_days=len(old['dates']),after_days=len(new['dates']),
         new_days=len(new['dates'])-len(old['dates']),before=len(a),after=len(b),same=len(a&b),
         gained=len(b-a),lost=len(a-b),delta=len(b)-len(a),both34=sum(new['dates'][r][1] for r,_,_ in b))


def build(tmp,key,tag,latest,original,origin,meter):
    old,b1=cohort(tag['original'],meter)
    now,b2=cohort(latest,meter,tag)
    if b1!=b2:
        raise ValueError('Mixed technology universes')
    rows=[difference(sym,old[sym],now[sym]) for sym in extra.SYMBOLS]
    with (origin/'funds.csv').open(encoding='utf-8-sig') as f:
        previous={r['symbol']:r for r in csv.DictReader(f)}
    if (len(previous)!=27 or any(int(previous[r['symbol']]['joint'])!=r['before'] for r in rows)):
        raise ValueError('Previous benchmark evidence does not reconcile')
    gt={k:sum(x[k] for x in rows) for k in rows[0] if k!='symbol'}
    book.csvfile(tmp/'changes.csv',rows)
    lines=['# T4 额外分钟行情能补回多少可比订单','',
      '四只基金有通过日期与证券身份核验的历史行组。只在首判时根据已发布的分钟数和预先确定的来源顺序选取当天的单一行情。'
      '没有混用当日来源，也没有用成交后的完整度或成本来挑选。原批次保留。','',
      f"新增来源被选中 {gt['chosen']:,} 个训练基金日，增加 {gt['new_days']:,} 个预热后基金日。"
      f"以基金、交易日、买卖方向和订单股数对齐，两项基准的可比上限从 {gt['before']:,} 笔变为 {gt['after']:,} 笔。"
      f"其中增加 {gt['gained']:,} 笔，另有 {gt['lost']:,} 笔不再具备完整证据。",'',
      '| 基金 | 采用补充源的交易日 | 原可比上限 | 新可比上限 | 两边都有 | 增加 | 减少 | 净变化 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['symbol']} | {r['chosen']:,} | {r['before']:,} | {r['after']:,} | {r['same']:,} | "
           f"{r['gained']:,} | {r['lost']:,} | {r['delta']:+,} |")
    lines+=['','可比上限同时要求立即与等十分钟两项基准在正常和压力条件下均可核对成本和成交率。'
         '明确零成交保留，缺少证据单列。模型实际可比数还要核查自身的启动时点。','',
         '未进入这四只基金补数的标的仍以原清单为准。不能重复相加两批的计划。'
         '这是已暴露的 2026 年前开发资料，只核验数据覆盖，不代表策略收益。当前无建议使用金额。','',
         f'[初始 27 只基金与成分股](../{original}/funds.md) · [逐只变化明细](changes.csv)','',
         '[公开分钟档案](https://huggingface.co/datasets/CryptoSpartan/stocks_bars_1m) · '
         '[分钟起点定义](https://docs.alpaca.markets/us/docs/market-data-faq)','',
         f"原输入 `{tag['original']}`。补充输入 `{latest}`。数据交付 `{tag['delivery']}`。"]
    (tmp/'changes.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    w.seal(tmp,key,summary=gt,rows=rows,clock=clock.POLICY)


def execute(latest,original):
    if any(len(s)!=64 or set(s)-set('0123456789abcdef') for s in (latest,original)):
        raise ValueError('Invalid report or grid')
    tag=extra.validate(latest)
    origin=w.path('analysis','reports',original)
    earlier=w.verify(origin,original)
    if earlier['funds']!=tag['original'] or earlier['clock']!=clock.POLICY:
        raise ValueError('Wrong original coverage report')
    spec=dict(protocol=RULE,input=dict(tag=tag,index=latest,report=original,proof=earlier['files']),
        code=w.pipeline._implementation('t4_tech_augmented_report','t4_tech_augmented',*source.CODE))
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(w.path('training','locks',latest,'comparison')):
        dest=w.path('analysis','reports',trial.key)
        made=storage.publish(dest,lambda tmp:build(tmp,trial.key,tag,latest,original,origin,meter))
        meta=w.verify(dest,trial.key)
        trial.result=dict(report=trial.key,summary=meta['summary'],new_bytes=storage.tree_bytes(dest) if made else 0,
                         new_fits=0,resources=w.guard(meter))
        w.emit('change',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('index')
    p.add_argument('initial_report')
    a=p.parse_args()
    execute(a.index,a.initial_report)
