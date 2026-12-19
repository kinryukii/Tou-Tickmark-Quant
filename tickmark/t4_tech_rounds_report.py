"""Validate the next five full-fold cost checks and their real opening stock workers."""
from argparse import ArgumentParser
from collections import defaultdict
from . import (storage,study,t4_tech_compute_report as prior,t4_tech_overview as overview,
               t4_tech_rounds as rounds,t4_tech_dispatch as dispatch,t4_wide as w)
from .t4_sector import single_writer

NAMES={28:'直接生成样条基函数',29:'相同有效行共用矩阵',30:'相同参数共用标准化结果',
       31:'相同权重共用矩阵',32:'候选时序网络按需加载 Adam'}
METHODS={'smooth':'平滑模型','paired':'配对模型','candidates':'候选模型'}
RULE=dict(prior.RULE,stage='check the opening resource extension and its deployed fits',
          steps=rounds.ADDITIONAL,scope='Same source per method. Use measured timings only. No economic selection.')


def summarize(rows,timings):
    if sorted(x['step'] for x in rows)!=list(rounds.ADDITIONAL):
        raise ValueError('Need a decision for each new step')
    by_id={x['attempt']:x for x in timings}
    if len(by_id)!=len(timings):
        raise ValueError('Duplicate timing')
    series=defaultdict(list)
    for x in sorted(rows,key=lambda r:r['step']):
        if x['baseline']!='current' or x['activated']!=x['accepted'] or x['phase'] not in METHODS:
            raise ValueError('Unconfirmed decision')
        key=x['subject'],x['phase']
        for side in ('before','after'):
            ids=list(map(int,x[side].split(',')))
            if len(set(ids))<2 or len(set(ids))!=len(ids):
                raise ValueError('Missing independent comparison')
            for n in ids:
                r=by_id[n]
                if (r['subject'],r['phase'])!=key or r['original']:
                    raise ValueError('Unmatched measurement')
                series[key].append(r['signature'])
    if any(len(set(proofs))!=1 for proofs in series.values()):
        raise ValueError('Changed counts, model detail or predictions')
    result=[]
    for subject,phase in sorted(series):
        chain=sorted((x for x in rows if x['subject']==subject and x['phase']==phase and x['activated']),
                     key=lambda r:r['step'])
        if not chain:
            continue
        first,last=chain[0],chain[-1]
        if any(current['before']!=earlier['after'] for earlier,current in zip(chain,chain[1:])):
            raise ValueError('Do not combine unrelated measurements')
        result.append(dict(subject=subject,phase=phase,steps=','.join(str(x['step']) for x in chain),
            before_s=first['wall_before'],after_s=last['wall_after'],
            wall_saved_pct=100*(1-last['wall_after']/first['wall_before']),
            cpu_saved_pct=100*(1-last['cpu_after']/first['cpu_before']),
            peak_saved_mib=first['working_before_mib']-last['working_after_mib'],
            commit_saved_mib=first['commit_before_mib']-last['commit_after_mib']))
    return result


def measured(db,keys,source):
    old=overview.source(db,source,'cost')
    if old.data['keys']!=list(keys) or old.meta['summary']['rounds']!=len(rounds.PRIOR):
        raise ValueError('Missing previous generation')
    decisions,timings,releases=prior.trials(db,keys,titles=NAMES)
    rows=[x for x in decisions if x['step'] in rounds.ADDITIONAL]
    indices={int(i) for r in rows for side in ('before','after') for i in r[side].split(',')}
    probes=[x for x in timings if x['attempt'] in indices]
    combined=summarize(rows,probes)
    return old.link,dict(comparisons=rows,timings=probes,combined=combined),releases


def inspect(keys,source,reopened):
    policy=prior.scope.roster(*keys)
    with dispatch._read() as db:
        previous,tables,active=measured(db,keys,source)
        examples=[prior.rollout(db,keys,policy,active,{},n,m) for n,m in reopened]
    expected={(x['phase'],x['steps']) for x in tables['combined']}
    if (not examples or len(examples)!=len(expected) or any(x['profile']!='new' for x in examples)
            or {(x['method'],x['steps']) for x in examples}!=expected):
        raise ValueError('Supply one complete fit and zero-increment reopen for every released method')
    tables['rollouts']=examples
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,
              fit_identity={x['subject']+'/'+x['method']:x['fit'] for x in examples},
              input=dict(keys=list(keys),previous=previous,links={k:storage.digest(v) for k,v in tables.items()}),
              code=w.pipeline._implementation(*prior.CODE,'t4_tech_rounds','t4_tech_rounds_report','t4_tech_overview',
                    *(prior.compute.module_name(i) for i in rounds.ADDITIONAL)))
    return spec,tables


def render(folder,key,spec,tables):
    for name,data in tables.items():
        prior.previous.table(folder/(name+'.csv'),data)
    runs=tables['timings']
    values=sum({r['output_hash']:r['values'] for r in runs}.values())
    summary=dict(rounds=len(tables['comparisons']),approved=sum(x['activated'] for x in tables['comparisons']),
                 runs=len(runs),values=values,applications=len(tables['rollouts']))
    text=['# T4 开盘半小时训练的五轮计算优化','',
          f"共核对 {len(runs)} 个独立计时进程。按输出摘要去重后，{values:,} 个前推数值逐位一致。"
          "各轮同时核对模型数量和训练明细。只使用 2026 年以前的开发数据。",
          '','## 各方法的合计变化','',
          '每行比较同一来源、覆盖 2024 年 11 月 29 日的完整训练折。耗时从读取历史到保存模型、读回并完成预测。'
          '每侧至少运行两次，取中位数。各方法和样本的用时差异较大，整批节省量需要另测。','',
          '| 样本 | 方法 | 原耗时（秒） | 新耗时（秒） | 耗时节省 | CPU 节省 | 工作集峰值减少（MiB） | 提交内存峰值减少（MiB） |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in tables['combined']:
        label=r['subject'].replace('hold_','')+' 成分股' if r['subject'].startswith('hold_') else overview.themes.LABELS.get(r['subject'],r['subject'])
        text.append(f"| {label} | {METHODS[r['phase']]} | {r['before_s']:.2f} | {r['after_s']:.2f} | {r['wall_saved_pct']:.1f}% | {r['cpu_saved_pct']:.1f}% | {r['peak_saved_mib']:.1f} | {r['commit_saved_mib']:.1f} |")
    text+=['','## 逐轮对照','',
           '每轮只改变一处计算。内存变化为负表示占用下降。','',
           '| 轮次 | 改动 | 耗时节省 | CPU 节省 | 工作集变化（MiB） | 提交内存变化（MiB） | 已启用 |',
           '|---:|---|---:|---:|---:|---:|---|']
    for r in sorted(tables['comparisons'],key=lambda item:item['step']):
        text.append(f"| {r['step']} | {r['change']} | {r['wall_saved_pct']:.1f}% | {r['cpu_saved_pct']:.1f}% | {r['working_change_mib']:+.1f} | {r['commit_change_mib']:+.1f} | {'是' if r['activated'] else '否'} |")
    text+=['','## 分组训练复核','',
           '仅对尚未登记的相应方法启用改动。以下每组按原版本重开，新增拟合和新增正式文件字节均为零。','']
    for r in tables['rollouts']:
        text.append(f"- {r['subject']} 的{METHODS[r['method']]}使用第 {r['steps']} 轮，已核对 {r['origins']} 个节点、{r['fits']:,} 次拟合。首次登记 {r['first']}，重开 {r['again']}。")
    text+=['','[分方法汇总](combined.csv) · [逐轮证据](comparisons.csv) · [计时与预测摘要](timings.csv) · [训练复核](rollouts.csv)','']
    (folder/'resources.md').write_text('\n'.join(text),encoding='utf-8')
    w.seal(folder,key,clock=prior.clock.POLICY,links=spec['input']['links'],summary=summary)


def execute(keys,source,reopened,verify=False):
    spec,tables=inspect(keys,source,reopened)
    with study.track(w.scope(),'evaluation',spec,planned_fit=tables['rollouts'][0]['fit'],weight=.5) as trial:
        out=w.path('analysis','reports',trial.key)
        with single_writer(w.path('training','locks',trial.key,'analysis')):
            if verify and not out.is_dir():
                raise ValueError('No published resource extension to verify')
            made=storage.publish(out,lambda tmp:render(tmp,trial.key,spec,tables))
            meta=w.verify(out,trial.key)
        if meta['links']!=spec['input']['links'] or meta['clock']!=prior.clock.POLICY:
            raise ValueError('Changed inputs')
        trial.result=dict(report=trial.key,summary=meta['summary'],new_fits=0,
                          new_bytes=storage.tree_bytes(out) if made else 0)
        w.emit('resource_extension',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('previous',type=int)
    p.add_argument('--reopen',type=int,nargs=2,action='append',required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    execute(a.keys,a.previous,a.reopen,a.verify)
