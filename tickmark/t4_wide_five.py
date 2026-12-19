"""Five comparable T4 engineering experiments and receipt-checked execution."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter,process_time
from types import SimpleNamespace
import json
import os
import sqlite3

import numpy as np
from threadpoolctl import threadpool_limits

from . import (t4_wide_accel as accel,t4_wide as w,t4_wide_final as final,t4_wide_run as run,
               t4_wide_bank as bank,t4_wide_four as four,storage,study)
from .resources import JobMeter
from .t4_sector import single_writer

FOLD='2020-05-05'
LOCATION=('2020-03','2020-06')
COLD=('2013-08','2014-12')
NAMES=('按块转换直方图输入','复用相同目标的拟合','提升树批量预测','极端随机树批量预测','复用第一轮融合信号')
RULE={'parity':'identical digest of numeric parameters or predictions, decisions, reasons, teacher waits and matched execution inputs as applicable',
      'accept':'equal proof and observations, shorter wall time, <=64 MiB additional working set and process commitment',
      'resource':'separate Windows process per measurement, same input and one numerical thread, no change to the original sample',
      'scopes':(COLD,FOLD,LOCATION),'rounds':accel.NAMES,'execution_only':True}


class Proof:
    def __init__(self):
        self.digest=sha256()
        self.arrays=0
        self.cells=0
    def add(self,*values):
        for a in values:
            a=np.asarray(a)
            if a.dtype.hasobject:
                raise TypeError('Non-numeric proof')
            if a.dtype.fields:
                for name in a.dtype.names:
                    self.add(a[name])
                continue
            kind,shape,identity=accel.fingerprint(a)
            self.digest.update(storage.encode([kind,shape]))
            self.digest.update(identity)
            self.arrays+=1
            self.cells+=a.size
    def result(self):
        return dict(digest=self.digest.hexdigest(),arrays=self.arrays,cells=self.cells)


def versions(tape):
    folder,native=accel.binary()
    sealed=w.verify(folder,native)
    spec,ref,_=final.contract(tape,False)
    forest=run.key_for(run.design(four,'denseforest',ref,False))
    original=run.locations(forest,'XLK')[0]/FOLD/'manifest.json'
    return dict(tape=tape,projection=ref.id,forest=forest,reference=storage.file_hash(original),
                base108=run.key_for(spec),native=native,dll=sealed['files']['wide.dll'],
                execution=w.pipeline._implementation('t4_wide_five','t4_wide_accel','t4_research_ten_hooks'))


def config(v,action,**extra):
    return w.register('T4 engineering performance '+action,v,('t4_wide_five','t4_wide_accel','t4_research_ten_hooks'),
                      audit=RULE,**extra)


def forest_input(tape,v):
    bk=bank.Bank(bank.frames_for(tape,LOCATION),'XLK')
    origin=bk.ref.days.index(FOLD)
    lo,end=origin-20,origin+20
    if lo-10<bk.day0 or end>bk.stop:
        raise ValueError('Insufficient engineering months')
    folder,result=run.locations(v['forest'],'XLK')
    saved=folder/FOLD
    sealed=storage.read(saved/'manifest.json')
    if (storage.file_hash(saved/'manifest.json')!=v['reference'] or sealed['info']['study']!=v['forest']
            or sealed['info']['sector']!='XLK' or sealed['info']['cutoff_ns']!=int(bk.cutoff(origin))
            or sealed['info']['end_exclusive']!=bk.name(end)):
        raise ValueError('Incorrect reference fold')
    w.verify(saved,sealed['info']['key'])
    oof=w.verify(result/FOLD,sealed['info']['key'])
    if oof['fit']!=v['reference']:
        raise ValueError('Reference replay mismatch')
    prev=bk.name(lo)
    if sealed['info']['previous']!=storage.digest([prev,storage.file_hash(folder/prev/'manifest.json'),
                                                    storage.file_hash(result/prev/'manifest.json')]):
        raise ValueError('Bad teacher chain')
    return SimpleNamespace(bk=bk,origin=origin,forward=bk.dates(origin,end),rule=four.protocol('denseforest'),
                  number=1,origins=[lo,origin,end],completed=[[prev]],result=result,root=saved)


def record_tree(proof,tree):
    proof.add(tree._baseline_prediction,tree._bin_mapper.n_bins_non_missing_,*tree._bin_mapper.bin_thresholds_)
    for tree_list in tree._predictors:
        for t in tree_list:
            proof.add(t.nodes)


def measure_terminal(tape,proof,guard):
    bk=bank.Bank(bank.frames_for(tape,COLD),'XLY')
    base=w.path('training','kernels')
    base.mkdir(exist_ok=True,parents=True)
    old=final.sample
    def signature(*args,**kwargs):
        for x,y,rows,j in old(*args,**kwargs):
            proof.add(x,y,rows,j)
            yield x,y,rows,j
    with TemporaryDirectory(dir=base,prefix='.bench-') as temp,accel.temporary(final,'sample',signature):
        started=perf_counter(),process_time()
        fits,detail=final.measure_fit(Path(temp),bk,None,None,1,0,guard)
        wall,cpu=perf_counter()-started[0],process_time()-started[1]
    if detail['rows']<=200000 or len(fits)!=2:
        raise ValueError('Does not exercise the full binning path')
    for key,(model,tree) in fits.items():
        scaler,ridge=model.steps[0][1],model.steps[1][1]
        proof.add(scaler.mean_,scaler.var_,scaler.scale_,ridge.coef_,ridge.intercept_)
        record_tree(proof,tree)
        x=np.random.default_rng(47).normal(size=(1003,tree.n_features_in_)).astype(np.float32)
        proof.add(model.predict(x),tree.predict(x))
    return wall,cpu,detail


def measure_heads(e,proof):
    four.kernels()
    e.rule['families']=('hist_gbdt','fusion')
    ids=four.two.stage2(e)
    previous=four.two.previous(e,ids,tuple('wait_'+name for name in e.rule['families']))
    proof.add(ids,*previous.values())
    models,counts={},{}
    start=perf_counter(),process_time()
    made=four.fit_round(e,ids,0,previous,models,counts)
    wall,cpu=perf_counter()-start[0],process_time()-start[1]
    if made!=3:
        raise ValueError('Partial R2 test')
    probe=four.layout(e,ids[:48],0)[2]
    for m in (models['r2_hist_gbdt'],models['r2_fusion'][1]):
        for head in m.mean.members:
            for n,tree in head:
                proof.add(n)
                record_tree(proof,tree)
        proof.add(m.mean.predict(probe))
    return wall,cpu,dict(stock_days=len(ids),probes=len(probe),heads=counts)


def compare_output(e,models,proof,arms,record_raw=True):
    out=run.Output(e.bk,e.forward,arms)
    first=[name[3:] for name in arms if name.startswith('r1_')]
    for k in first:
        out.extra['wait_'+k]=np.full((len(e.forward),2,2,bank.WIDTH),-1,np.int16)
    old=four.tab.TabularModel.predict
    rows=[0]
    def traced(self,x,assets):
        y=old(self,x,assets)
        if record_raw:
            proof.add(y)
        rows[0]+=len(x)
        return y
    start=perf_counter(),process_time()
    with accel.temporary(four.tab.TabularModel,'predict',traced):
        for lo in range(0,len(e.forward),192):
            span=slice(lo,lo+192)
            ids=e.forward[span]
            a=e.bk.load(ids,(*four.two.FEATURES,'anchor','paths'))
            ends=bank.deadline(a['width'])
            schedule=a['schedule'].reshape(-1,bank.WIDTH)
            proof.add(a['day'],a['row'],schedule,ends)
            for side in (0,1):
                for prefix in ('r1_','r2_'):
                    keys=tuple(k for k in arms if k.startswith(prefix))
                    if not keys:
                        continue
                    grids=four.forecast(e.rule,a,None,side,models[side],keys,prefix=='r1_')
                    for k in keys:
                        values=grids[k]
                        proof.add(values)
                        result=bank.choose(values,schedule,ends)
                        out.put(side,k,result,indices=span)
                        if prefix=='r1_':
                            later=bank.choose(values,schedule,ends,waits=True)
                            out.extra['wait_'+k[3:]][span,:,side]=later.reshape(-1,2,bank.WIDTH)
                        for stress in (0,1):
                            values=bank.paths(a,side,stress)
                            proof.add(values[np.arange(len(ends)),result[0].ravel()])
                e.guard()
    wall,cpu=perf_counter()-start[0],process_time()-start[1]
    answer=out.save()
    expected=run.read_output(e.result/FOLD,tuple(answer.keys()))
    names=e.rule['arms']
    for name,got in answer.items():
        raw=expected[name]
        if name in ('start','reason','initial','final'):
            raw=raw[...,[names.index(k) for k in arms]]
        np.testing.assert_array_equal(got,raw)
        proof.add(got)
    return wall,cpu,dict(stock_days=len(e.forward),arms=arms,plans=4*len(e.forward),calls_rows=rows[0],
             reference_order_match=True)


def measure(tape,num,fast):
    meter=JobMeter()
    v=versions(tape)
    spec=config(v,'measure',number=num,candidate=fast)
    with study.track(w.scope(),'fit',spec) as t,threadpool_limits(limits=1):
        w.emit('bench_start',attempt=t.attempt,number=num,optimized=fast)
        proof=Proof()
        def guard():
            return w.guard(meter,final.LIMIT)
        guard()
        e=None
        if num!=1:
            e=forest_input(tape,v)
            e.guard=guard
            four.kernels()
        if num>=3:
            models=run.read_model(e.root)
        with accel.enabled([num] if fast else []):
            if num==1:
                sec,cpu,detail=measure_terminal(tape,proof,guard)
            elif num==2:
                sec,cpu,detail=measure_heads(e,proof)
            else:
                names={3:('r1_hist_gbdt','r1_quantile','r2_hist_gbdt','r2_quantile'),
                       4:('r1_extra_trees','r2_extra_trees'),5:('r1_ridge','r1_hist_gbdt','r1_fusion')}
                sec,cpu,detail=compare_output(e,models,proof,names[num],num!=5)
        res=guard()
        t.result=dict(number=num,optimized=fast,seconds=sec,cpu=cpu,proof=proof.result(),detail=detail,resources=res,
                   transient_fits=(4 if num==1 else 3 if num==2 else 0),new_fits=0,new_bytes=0)
        w.emit('benchmark',attempt=t.attempt,number=num,optimized=fast,seconds=round(sec,3),cpu=round(cpu,3),
             peak=res['job_peak_commit_bytes']//2**20,working=res['process_peak_working_set_bytes']//2**20,
             proof=t.result['proof']['digest'],n=detail.get('rows',detail.get('stock_days')))

def decisions(v,attempts):
    if len(attempts)!=10 or len(set(attempts))!=10:
        raise ValueError('One reference and one candidate per round required')
    rows=[]
    source=w.scope()/'research_trials.sqlite3'
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as db:
        for i in range(1,6):
            ids=attempts[(i-1)*2:i*2]
            pair=[]
            for j,attempt in enumerate(ids):
                key=run.key_for(config(v,'measure',number=i,candidate=bool(j)))
                found=db.execute("select result from attempts where id=? and design_id=? and status='completed'",
                                (attempt,key)).fetchone()
                if not found:
                    raise ValueError('No matching benchmark or code revision: '+str(attempt))
                pair.append(json.loads(found[0]))
            a,b=pair
            same=a['proof']==b['proof'] and a['proof']['cells']>0
            faster=b['seconds']<a['seconds']
            headroom=all(b['resources'][k]<=a['resources'][k]+64*2**20 for k in
                         ('job_peak_commit_bytes','process_peak_working_set_bytes'))
            rows.append(dict(round=i,name=accel.NAMES[i-1],attempts=list(ids),parity=same,
                      enabled=same and faster and headroom,ratio=a['seconds']/b['seconds'],
                      before=a,after=b,peak_acceptable=headroom))
    return rows


def where(key):
    if len(key)!=64 or any(k not in '0123456789abcdef' for k in key):
        raise ValueError('Invalid engineering report')
    return w.path('analysis','performance',key)


def markdown(path,rows,integrated):
    lines=['# T4 五轮计算优化','',
        '原版和候选分别在新进程中运行。表中计时覆盖对应计算步骤，峰值覆盖整个进程。并发负载会影响墙钟时间，速度倍数只适用于所测步骤，不能相乘或外推为全流程加速。','',
        '| 轮次 | 内容 | 原版秒 | 候选秒 | 加速倍数 | 工作集峰值 MiB | 提交峰值 MiB | 一致 | 采用 | 登记编号 |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row,name in zip(rows,NAMES,strict=True):
        a,b=row['before'],row['after']
        def pair(k):
            return ' → '.join(f"{q['resources'][k]/2**20:.1f}" for q in (a,b))
        lines.append(f"| {row['round']} | {name} | {a['seconds']:.3f} | {b['seconds']:.3f} | {row['ratio']:.2f}× | "
                     f"{pair('process_peak_working_set_bytes')} | {pair('job_peak_commit_bytes')} | "
                     f"{'是' if row['parity'] else '否'} | {'是' if row['enabled'] else '否'} | "
                     f"{row['attempts'][0]} / {row['attempts'][1]} |")
    n=rows[0]['before']['detail']['rows']
    d=rows[1]['before']['detail']['stock_days']
    lines+=['','只采用数值指纹一致、实测用时更短、工作集和提交峰值均未增加超过 64 MiB 的方案。每轮单独开关。未入选的实现不进入下一批计算。','',
        f'1. 可选消费，2013 年 8 月至 2014 年 12 月，第一轮买入共 {n:,} 条合格训练记录。直方图按行块转换，保留抽样种子、切点、岭回归与提升树参数，核对输入、标签和预测。此项期末训练不产生折外订单。',
        f'2. 信息技术，2020 年 5 月 5 日重估前 20 个交易日共 {d:,} 个股票交易日。仅复用同一行业、方向、轮次、特征和标签字节完全相同的提升树拟合，逐节点核对并验证输出。',
        '3. 信息技术同一折的深度二提升树按列分块预测，保留双精度比较和累加次序。',
        '4. 深度六极端随机树用固定树布局批量预测。阈值向下取到最近的单精度可表示值，与原双精度阈值对有限单精度输入的分支完全相同。',
        '5. 同一批特征和证券身份下复用第一轮提升树结果计算融合信号。每批仅保存触发值，顺序或输入变化时回退原流程。','',
        f"组合复核覆盖 {integrated['stock_days']:,} 个股票交易日、{integrated['plans']:,} 笔买卖计划、{len(integrated['arms'])} 个分支。核对原折的启动分钟、缺失原因、首末信号和逐分钟等待路径。两种情景的计价与成交输入均按同一订单和启动分钟索引。",
        '所有数据均为已暴露的开发期。优化不改变样本、训练密度、验证切分、成本、模型超参数或策略选择。完整指纹、CPU 时间与读写字节见 [测量记录](experiments.json)。','']
    (path/'performance.md').write_text('\n'.join(lines),encoding='utf-8')


def certify(tape,attempts):
    v=versions(tape)
    rows=decisions(v,attempts)
    choices=[r['round'] for r in rows if r['enabled']]
    spec=config(v,'combined',attempts=list(attempts),enabled=choices)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as t,threadpool_limits(limits=1):
        folder=where(t.key)
        w.emit('certify',attempt=t.attempt,choices=choices,identity=t.key)
        def build(stage):
            e=forest_input(tape,v)
            e.guard=lambda:w.guard(meter,final.LIMIT)
            models=run.read_model(e.root)
            proof=Proof()
            with accel.enabled(choices):
                sec,cpu,detail=compare_output(e,models,proof,tuple(e.rule['arms']),False)
            combined=dict(seconds=sec,cpu=cpu,proof=proof.result(),detail=detail)
            storage.write(stage/'experiments.json',dict(versions=v,attempts=attempts,checks=rows,combined=combined))
            markdown(stage,rows,detail)
            w.seal(stage,t.key,enabled=choices,rounds=5,checks=storage.digest(rows),versions=v,
                   combined=combined,attempts=attempts)
        with single_writer(folder.parent/('lock-'+t.key)):
            new=storage.publish(folder,build)
            w.verify(folder,t.key)
        t.result=dict(performance=t.key,new_fits=0,new_bytes=storage.tree_bytes(folder) if new else 0,
                      enabled=choices,resources=meter.snapshot())
        w.emit('certified',attempt=t.attempt,identity=t.key,enabled=choices,new_bytes=t.result['new_bytes'])


def verify(tape,key):
    folder=where(key)
    report=w.verify(folder,key)
    v=versions(tape)
    if v!=report['versions']:
        raise ValueError('Execution code, training definition or measurements changed')
    rows=decisions(v,report['attempts'])
    choices=[r['round'] for r in rows if r['enabled']]
    spec=config(v,'combined',attempts=report['attempts'],enabled=choices)
    if (key!=run.key_for(spec) or choices!=report['enabled'] or report['checks']!=storage.digest(rows)
        or not report['combined']['detail']['reference_order_match']):
        raise ValueError('Unverified execution profile')
    return v,choices


def execute(tape,profile,phase,sectors):
    v,approved=verify(tape,profile)
    use=[k for k in approved if (phase=='terminal')==(k==1)]
    if not use:
        raise ValueError('No approved kernel for this task. Use the unmodified trainer.')
    if sectors==['all']:
        sectors=list(w.SECTORS)
    if len(set(sectors))!=len(sectors) or set(sectors)-set(w.SECTORS):
        raise ValueError('Invalid request')
    spec=config(v,'apply',profile=profile,phase_name=phase,industries=sectors,enabled=use)
    old=w.emit
    child={}
    def capture(event,**data):
        if event in ('all_history','registered'):
            child.update(attempt=data['attempt'],design=data.get('key',data.get('design')))
        if event in ('all_history_done','done'):
            child.update(new_fits=data.get('new_fits',data.get('fits')),new_bytes=data['added'])
        old(event,**data)
    with study.track(w.scope(),'fit',spec) as t:
        old('optimized',attempt=t.attempt,enabled=use,phase=phase,profile=profile,sectors=sectors)
        with accel.enabled(use),accel.temporary(w,'emit',capture):
            if phase=='terminal':
                final.execute(tape,sectors,False)
            else:
                run.execute(tape,'four','denseforest',sectors,False)
        if child.get('design')!=v['base108' if phase=='terminal' else 'forest'] or 'new_bytes' not in child:
            raise ValueError('Inconsistent execution identity')
        t.result=dict(profile=profile,child=child,enabled=use,new_fits=0,new_bytes=0)
        old('optimized_complete',attempt=t.attempt,child=child)


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    sub=parser.add_subparsers(dest='action',required=True)
    meas=sub.add_parser('measure')
    meas.add_argument('round',type=int,choices=range(1,6))
    meas.add_argument('mode',choices=('before','after'))
    cert=sub.add_parser('certify')
    cert.add_argument('attempts',nargs=10,type=int)
    live=sub.add_parser('apply')
    live.add_argument('profile')
    live.add_argument('phase',choices=('terminal','forest'))
    live.add_argument('sectors',nargs='+')
    args=parser.parse_args()
    if args.action=='measure':
        measure(args.tape,args.round,args.mode=='after')
    elif args.action=='certify':
        certify(args.tape,args.attempts)
    else:
        execute(args.tape,args.profile,args.phase,args.sectors)


if __name__=='__main__':
    main()
