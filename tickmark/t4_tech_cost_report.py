"""Publish a reproducible Chinese engineering note from the frozen timing and memory trials."""
from argparse import ArgumentParser
from contextlib import closing
import json,sqlite3
from . import (storage,study,t4_tech_speed as speed,t4_tech_gram as gram,t4_tech_perf as timing,
               t4_tech_store as compact,t4_wide as w,t4_wide_book as book)
from .t4_sector import single_writer

MIB=2**20
KERNELS=('逐分钟寻找首次启动','两阶段模型生成训练样本','日频组合抽样','盘中浅层树打分','向后推算特征矩阵','分钟特征生成')
NAMES=dict(context='日频特征组合',intraday='两阶段盘中',denseforest='全分钟树模型',smooth='平滑模型',
           window='滚动窗口',backward='向后推算',pilot15='错位抽样',paired='配对拟合')
RULE=dict(target='T4',stage='report measured open+30 compute resource tradeoffs',cutoff_exclusive=w.END,
     interpretation='engineering only, same historical information and execution semantics; no economic comparison or selection',
     units='seconds, MiB, lower is better. Isolated kernels are not an estimate of full training time.')


def read(key):
    path=compact.location(key)
    m=w.verify(path,key)
    record=storage.read(path/'profile.json')
    if key!=storage.digest(record):
        raise ValueError('Altered performance proof')
    return record,m


def load_trials(numbers):
    result=[]
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        for i in numbers:
            r=db.execute("SELECT result FROM attempts WHERE id=? AND status='completed'",(i,)).fetchone()
            if not r:
                raise ValueError('Missing completed evidence')
            result.append(json.loads(r[0]))
    return result


def line(j,label,a,z,yes):
    rss=lambda t:(t['resource'] if 'resource' in t else t['resources'])['process_peak_working_set_bytes']/MIB
    mem=lambda t:(t['resource'] if 'resource' in t else t['resources'])['job_peak_commit_bytes']/MIB
    x=a.get('cost',a)
    y=z.get('cost',z)
    return dict(round=j,operation=label,seconds_before=x['wall'],seconds_after=y['wall'],cpu_before=x['cpu'],
         cpu_after=y['cpu'],peak_working_mib_before=rss(a),peak_working_mib_after=rss(z),
         peak_commit_mib_before=mem(a),peak_commit_mib_after=mem(z),time_saved=1-y['wall']/x['wall'],
         exact=a['proof']==z['proof'],admitted=yes)


def publish(tmp,identity,perf,combined,trial9,settings):
    proof,_=read(perf)
    s,_=read(combined)
    seven,_=read(settings['fallback'])
    eight,_=read(settings['identity'])
    nine,_=read(trial9)
    if nine['spec']['input']['profile']!=settings['identity']:
        raise ValueError('Non-matching archive')
    original=load_trials(proof['attempts'])
    rows=[]
    for i,label in enumerate(KERNELS):
        x,z=original[2*i:2*i+2]
        if timing.assessment(x,z)!=proof['decisions'][str(i+1)]:
            raise ValueError('Changed benchmark result')
        rows.append(line(i+1,label,x,z,i+1 in proof['choices']))
    bins=s['input']['receipts']
    a,z=load_trials(bins)
    rows.append(line(10,'六套特征共用相同列的分箱',a,z,settings['use_bins']))
    if not all(q['exact'] for q in rows):
        raise ValueError('Unverified inference')
    book.csvfile(tmp/'compute.csv',rows)
    srows=[]
    for j,receipt in [(7,seven),(8,eight)]:
        for op,values in sorted(receipt['tests'].items()):
            x,y=values['before'],values['after']
            srows.append(dict(round=j,method=op,exact=values.get('identical',True),approved=values['passed'],
                 before=x['size'] if x else None,after=y['size'] if y else None,
                 seconds_before=x['wall'] if x else None,seconds_after=y['wall'] if y else None))
    for r in nine['test']:
        srows.append(dict(round=9,method='window_'+r['label'],exact=r['exact'],approved=r['passed'],
                     before=r['before']['size'],after=r['after']['size'],seconds_before=r['before']['wall'],
                     seconds_after=r['after']['wall']))
    book.csvfile(tmp/'weights.csv',srows)
    notes=['# T4 早盘成交模型的计算与内存实测','',
        '本次比较覆盖十轮。五项分钟计算优化通过，两轮模型读写按方法择优采用，第十轮只复用同一训练折、同一方向和同一样本的分箱。'
        '未采用第五轮和第九轮。对照使用已公开过的开发期数据，没有读取 2026 年观测。','',
        '## 计算时间和工作集','',
        '| 轮次 | 操作 | 耗时，秒 | 耗时减少 | 进程峰值，MiB | 采用 |',
        '|---:|---|---:|---:|---:|:---:|']
    for r in rows:
        notes.append(f"| {r['round']} | {r['operation']} | {r['seconds_before']:.4f} → {r['seconds_after']:.4f} | "
               f"{r['time_saved']:.1%} | {r['peak_working_mib_before']:.1f} → {r['peak_working_mib_after']:.1f} | "
               f"{'是' if r['admitted'] else '否'} |")
    notes.extend(['',f"前六轮使用 2024 年 11 月的 {original[0]['rows']} 个 XLK 成分股交易日。独立进程单线程预热后各计时七次，表中使用中位数。"
         '以数组和决策校验值一致为前提，比较耗时、CPU 和内存。第六轮的收益主要来自 CPU 时间，墙钟时间基本持平。','',
         f"第十轮使用截至 {speed.bins.PLAN['origin']} 首次决策前的 {a['rows']['days']} 个交易日，"
         f"共 {a['rows']['plans']:,} 笔计划、{a['rows']['rows']:,} 行训练记录。两个进程分别从头拟合六个模型，"
         '全部模型与固定探针预测的校验值相同。每个版本只计这一轮完整训练，不能由此推算全部行业的加速倍数。','',
         '## 权重保存与重载','',
         '| 轮次 | 模型 | 文件大小，KiB | 读写耗时，秒 | 采用 |',
         '|---:|---|---:|---:|:---:|'])
    for r in srows:
        s1=f"{r['before']/1024:.0f} → {r['after']/1024:.0f}" if r['before'] else '还原校验不一致'
        s2=f"{r['seconds_before']:.3f} → {r['seconds_after']:.3f}" if r['seconds_before'] else '未计时'
        notes.append(f"| {r['round']} | {NAMES.get(r['method'],r['method'])} | {s1} | {s2} | {'是' if r['approved'] else '否'} |")
    notes.extend(['','各轮测量和采用状态见上表。','',
         '## 应用范围与限制','',
         '扩展行业、各 ETF 持股池及基金本身的训练入口逐次验证性能配置。已运行的科技核心链保留原计算版本，'
         '补充的抽样方法启用前六轮中通过的五项。各算法只使用适用的优化。'
         '内存列为单进程在该试验期间的峰值，文件压缩比不代表内存节约比例。','',
         '工程结果与收益判断分开。没有账户回放、税后结果、正式测试或实盘证据，最低已测可执行资金未确定，当前无建议使用金额。','',
         '## 复核入口','',f"计算试验编号 {', '.join(map(str,proof['attempts']))} 及 {', '.join(map(str,bins))}。", '',
         f'计算配置 `{perf}`。',f'联合配置 `{combined}`。',f'未启用的矩阵试验 `{trial9}`。'])
    (tmp/'performance.md').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    w.seal(tmp,identity,profiles=[perf,combined,trial9],compute=len(rows),weights=len(srows))


def execute(binding,profile,serial,rejected):
    conf=speed.verify(binding,profile,serial)
    timing.verify(profile)
    if gram.verify(rejected)['gram']:
        raise ValueError('Incorrect inactive model profile')
    record,_=read(profile)
    fit=record['configuration']['input']['fit']
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),fit_identity=dict(reference=fit),weight=.5,
              input=dict(binding=binding,profile=profile,serial=serial,rejected=rejected),
              code=w.pipeline._implementation('t4_tech_cost_report','t4_tech_speed','t4_tech_gram','t4_tech_perf'))
    with study.track(w.scope(),'evaluation',spec,planned_fit=fit,weight=.5) as trial:
        folder=w.path('analysis','reports',trial.key)
        with single_writer(w.path('training','locks',trial.key,'analysis')):
            made=storage.publish(folder,lambda tmp:publish(tmp,trial.key,profile,serial,rejected,conf))
            result=w.verify(folder,trial.key)
        trial.result=dict(report=trial.key,files=result['files'],new_fits=0,new_bytes=storage.tree_bytes(folder) if made else 0)
        w.emit('performance',attempt=trial.attempt,path=str(folder),added=trial.result['new_bytes'])


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('binding','profile','serial','rejected'):
        p.add_argument(name)
    execute(**vars(p.parse_args()))
