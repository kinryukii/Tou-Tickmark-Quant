"""Auditable supply of the 34 daily inputs on each order cohort. No price outcomes are used."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import (storage,study,t4_tech_views as view,t4_tech_inputs as groups,t4_tech_clock as clock,
               t4_wide as w,t4_wide_bank as bank,t4_wide_book as book,t4_wide_context as ctx)
from .resources import JobMeter
from .t4_sector import single_writer

NAMES=dict(zip(w.SECTORS,('原材料','通信服务','能源','金融','工业','信息技术','日常消费',
              '房地产','公用事业','医疗保健','非必需消费'),strict=True))
RULE=dict(target='T4',stage='eligible inputs by stock cohort and original missing reason',
          cutoff_exclusive=w.END,clock=clock.POLICY,unit='unique dated original equity across the 13F rank-eligible pool',
          analysis='No pricing, scores, holdings changes or data imputation. Exposed development only.',
          eligibility='first decision at 29, ranks 1..200 train, 1..150 after warmup for forward support',
          methods='per security, 11 industries, historical XLK themes and 27 overlapping eligible fund portfolios',
          fields=w.DAILY,columns=ctx.VIEWS,entry=bank.FIRST,labels=NAMES)
CODE=('t4_tech_supply','t4_tech_views','t4_tech_inputs','t4_tech_universe','t4_tech_clock',
      't4_wide_daily','t4_wide_bank','t4_wide_context')


def selections(idx,symbols):
    known=idx['sector']!='unknown'
    parent=idx['sector']==view.P
    holding=idx['funds']!=0
    theme=idx['groups']!=0
    if not np.array_equal(holding,theme) or np.any(~known&~holding):
        raise ValueError('Unclassified day without a dated holding')
    yield 'deduplicated',view.ALL,'全部入池股票',known|holding
    yield 'deduplicated','classified','已知行业',known
    yield 'deduplicated','unknown','只有历史持股证据',~known
    yield 'deduplicated','any_etf','至少一只基金持有',holding
    yield 'deduplicated','any_theme','科技主题并集',theme&parent
    for name in w.SECTORS:
        yield 'industry',name,NAMES[name],view.group_mask(idx,name,symbols)
    for i,t in enumerate(groups.THEMES):
        yield 'theme',t,groups.LABELS[t],parent&((idx['groups']&(1<<i))!=0)
    for s in symbols:
        yield 'holdings',view.HOLD+s,s+' 成分股',view.group_mask(idx,view.HOLD+s,symbols)


def columns(ref,idx,meter):
    if max(ref.days)>=w.END or ref.first_minute!=clock.FIRST or not np.all(np.diff(idx['row'])>0):
        raise ValueError('Out of scope daily data')
    offset=0
    cursor=0
    assets=[]
    why=[]
    names=['day','asset','sector','rank','reason','x34']
    f=pq.ParquetFile(ref.prior[0]/'prior.parquet')
    for batch in f.iter_batches(columns=names,batch_size=8192,use_threads=False):
        end=offset+len(batch)
        stop=int(np.searchsorted(idx['row'],end))
        if stop>cursor:
            w.guard(meter)
            select=idx[cursor:stop]
            sub=batch.take(pa.array(select['row']-offset))
            if (not np.array_equal(sub['sector'].to_numpy(zero_copy_only=False),select['sector'])
                or not np.array_equal(sub['rank'].to_numpy(zero_copy_only=False),select['rank'])
                or not np.array_equal(sub['day'].to_numpy(zero_copy_only=False),np.asarray(ref.days)[select['day']])
                or not np.array_equal(sub['x34'].is_valid().to_numpy(zero_copy_only=False),select['has_daily'])):
                raise ValueError('Daily input does not match opening order')
            assets.extend(sub['asset'].to_pylist())
            why.extend(sub['reason'].to_pylist())
            cursor=stop
        offset=end
        if cursor==len(idx):
            break
    if len(assets)!=len(idx) or any(bool(reason)==bool(available) for reason,available in zip(why,idx['has_daily'],strict=True)):
        raise ValueError('No reason for missing daily input')
    return np.asarray(assets),np.asarray(why)


def record(name,kind,label,take,admit,idx,assets,reasons,days):
    mask=admit&take
    rows=idx[mask]
    values=assets[mask]
    count=len(rows)
    n=int(rows['has_daily'].sum())
    details=Counter(reasons[mask&~idx['has_daily']].tolist())
    if sum(details.values())+n!=count:
        raise ValueError('Missing reason not exhaustive')
    stats=dict(kind=kind,subject=name,title=label,train_days=int(take.sum()),
               train_prior34=int(idx['has_daily'][take].sum()),score_days=count,
               n_assets=len(np.unique(values)),sessions=len(np.unique(rows['day'])),
               first=days[rows['day'][0]] if count else '',last=days[rows['day'][-1]] if count else '',
               prior34=n,prior_fraction=n/count if count else None,
               plans=4*count,unclassified=int((rows['sector']=='unknown').sum()),
               not_xlk=int((rows['sector']!=view.P).sum()))
    missing=[dict(kind=kind,subject=name,title=label,reason=k,days=v,fraction=v/count)
             for k,v in sorted(details.items(),key=lambda entry:(-entry[1],entry[0]))]
    return stats,missing


def markdown(rows,missing):
    summary={r['subject']:r for r in rows}
    x=summary[view.ALL]
    y=summary['unknown']
    a=summary['any_etf']
    b=summary['any_theme']
    text=['# T4 股票训练与特征覆盖','',
      f"开盘后第 29 分钟首次判断。{x['n_assets']:,} 只证券有折外计划，合计 {x['score_days']:,} 个股票日、{x['plans']:,} 笔计划。"
      f"其中 {x['prior34']:,} 个股票日具备全部 34 列日频输入，占 {x['prior_fraction']:.2%}。"
      '每个证券日分为买入和卖出、10 股和 1,000 股。折外计划数包含可能没有完整执行证据的计划。','',
      f"27 只 ETF 的历史持仓在股票候选池中合并去重后，覆盖 {a['score_days']:,} 个折外股票日。"
      f"其中 {y['score_days']:,} 个股票日没有可用的历史行业，只进入相应持仓池和逐股模型。"
      f"科技母行业内九个主题合并去重后覆盖 {b['score_days']:,} 个股票日。各组交叉，不能横向相加。",'',
      '此表只核对股票样本。基金本身沿用独立行情和单独的更新区间。历史开发截至 2025 年，已暴露。'
      '13F 在首判时前 200 名进入训练，前 150 名在预热后进入折外评价。','',
      '## 完整日频输入缺失的原因','',
      '| 原始原因 | 股票日 | 占全部可评价股票日 |','|---|---:|---:|']
    for row in missing:
        if row['subject']==view.ALL:
            text.append(f"| {row['reason']} | {row['days']:,} | {row['fraction']:.2%} |")
    text.extend(['','34 列包括基础行情、信号路径、同业信息和可用性标记。即使 34 列都可输入，也要保留各标记的实际取值。'
             '对照组在同一批有完整输入的股票日上比较。其余合格订单仍可参加分钟模型和预设回退。'])
    for kind,title in [('industry','行业'),('theme','科技母行业内的主题'),('holdings','各 ETF 当时持有的候选股票')]:
        text.extend(['','## '+title,'','| 组别 | 证券数 | 训练股票日 | 折外股票日 | 完整 34 列 | 覆盖率 |',
                         '|---|---:|---:|---:|---:|---:|'])
        for r in rows:
            if r['kind']==kind:
                pct=f"{r['prior_fraction']:.1%}" if r['score_days'] else '无'
                label=r['title']+(' '+r['subject'] if kind=='industry' else '')
                text.append(f"| {label} | {r['n_assets']} | {r['train_days']:,} | {r['score_days']:,} | {r['prior34']:,} | {pct} |")
    text.extend(['','[逐组覆盖](coverage.csv) · [缺失原因](missing.csv) · [34 列字段及分组](features.csv)',
           '','局部 16 列的起点见字段表。随后每折只用先前历史选列。没有用今天的持仓回填过去，也没有把缺失记录写成零收益。'])
    return '\n'.join(text)+'\n'


def build(dest,identity,key,ref,frozen,base,meter):
    idx=np.load(view.index_location(key)/'order.npy',allow_pickle=False,mmap_mode='r')
    if len(idx)!=frozen['rows'] or tuple(frozen['symbols'])!=tuple(ref.symbols):
        raise ValueError('Stock index changed')
    assets,reasons=columns(ref,idx,meter)
    start=next(i for i,d in enumerate(ref.days) if d[:7]>=ref.months[0])+bank.FIRST
    admit=(idx['day']>=start)&(idx['rank']<=150)
    rows=[]
    missing=[]
    for kind,name,label,mask in selections(idx,ref.symbols):
        v,r=record(name,kind,label,mask,admit,idx,assets,reasons,ref.days)
        if name in frozen['coverage']:
            original=frozen['coverage'][name]
            if any(original[k]!=v[f] for k,f in [('days','train_days'),('score','score_days'),('prior34','prior34'),('plans','plans')]):
                raise ValueError('Cohort does not match training')
        if kind=='theme':
            original=base['coverage'][name]
            if any(original[k]!=v[f] for k,f in [('train_stock_days','train_days'),('oof_stock_days','score_days'),
                    ('oof34','prior34'),('oof_names','n_assets')]):
                raise ValueError('The two sources disagree on the same tech theme')
        rows.append(v)
        missing.extend(r)
    fields=[dict(position=i+1,name=key0,**{k if k!='local16' else 'local16_initial':int(key0 in names)
                      for k,names in ctx.VIEWS.items()}) for i,key0 in enumerate(w.DAILY)]
    book.csvfile(dest/'coverage.csv',rows)
    book.csvfile(dest/'missing.csv',missing)
    book.csvfile(dest/'features.csv',fields)
    (dest/'coverage.md').write_text(markdown(rows,missing),encoding='utf-8')
    w.seal(dest,identity,stock=key,summary=rows[:5],reasons={r['reason']:r['days'] for r in missing if r['subject']==view.ALL},
           rows=len(rows),clock=clock.POLICY)


def execute(key):
    ref,frozen,binding=view.stock_reference(key)
    base,_=groups.verify(binding)
    spec=dict(protocol=RULE,input=dict(index=key,binding=binding,order=frozen['files']['order.npy'],daily=ref.prior[0].name),
              code=w.pipeline._implementation(*CODE))
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(w.path('training','locks',key,'supply')):
        target=w.path('analysis','reports',trial.key)
        made=storage.publish(target,lambda tmp:build(tmp,trial.key,key,ref,frozen,base,meter))
        manifest=w.verify(target,trial.key)
        trial.result=dict(new_fits=0,new_bytes=storage.tree_bytes(target) if made else 0,report=trial.key,
             rows=manifest['rows'],summary=manifest['summary'],reasons=manifest['reasons'],resources=w.guard(meter))
        w.emit('supply',attempt=trial.attempt,key=trial.key,added=trial.result['new_bytes'],
               subjects=manifest['rows'],reasons=manifest['reasons'],names=manifest['summary'][0]['n_assets'])


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('index')
    execute(parser.parse_args().index)
