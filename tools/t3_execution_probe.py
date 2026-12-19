"""Paired synthetic timing checks for the five T3 execution changes. No development input is loaded."""
import argparse
from contextlib import ExitStack
from datetime import date,timedelta
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from tickmark import pipeline,storage,t3_long_runner as runner,t3_long_read as read,t3_fold_projection as columns
from tickmark.resources import JobMeter


def fingerprint(v):
    state=hashlib.sha256()
    def update(x):
        if isinstance(x,np.ndarray):
            state.update(repr((x.dtype.str,x.shape)).encode())
            if x.dtype.kind=='O':
                update(x.tolist())
            else:
                state.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):
                update(k)
                update(x[k])
        elif isinstance(x,(list,tuple)):
            state.update(str(len(x)).encode())
            for a in x:
                update(a)
        elif isinstance(x,np.generic):
            update(x.item())
        else:
            state.update(repr(x).encode())
        state.update(b';')
    update(v)
    return state.hexdigest()


def sample(ndays,count):
    n=ndays*count
    day=np.arange(n)//count
    seq=[(date(2013,1,1)+timedelta(days=i)).isoformat() for i in range(ndays+8)]
    def times(h):
        return np.array([s+h for s in seq],object)
    clocks=times('T21:05:00+00:00')
    starts=list(range(0,ndays,20))
    d=SimpleNamespace(days=seq[:ndays],clocks=clocks[:ndays].tolist(),starts=starts,
          windows=lambda:[*starts,ndays],origin=lambda j:clocks[j] if j<ndays else '2025-12-31T23:00:00+00:00')
    rng=np.random.default_rng(377)
    trade=rng.uniform(size=n)>.09
    own=rng.normal(0,.04,n)
    own[::67]=np.nan
    y=own-rng.normal(0,.007,n)
    y[::43]=np.nan
    release=clocks[day+5]
    settle=clocks[day+6]
    sector='XLK'
    g=SimpleNamespace(name=sector,parent=sector,target=sector,kind='sector',day=day,
          ids=np.array([f'synthetic-{i}' for i in range(n)],object),
          asset=np.tile(np.array([f'S{i:04}' for i in range(count)],object),ndays),
          decision=clocks[day],entry=times('T14:30:00+00:00')[day+1],end=times('T21:00:00+00:00')[day+5],
          rank=np.tile(np.arange(1,count+1),ndays),trade=trade,fit=np.ones(n,bool),shadow=np.zeros(n,bool),
          ok={'enhanced':np.ones(n,bool)},y=y,own=own,own_mature=release,mature=settle)
    return d,g,rng


def synthetic_folds(ctx,ndays=1120,count=12,width=16):
    d,g,rng=sample(ndays,count)
    roots={}
    for k in ('training','results'):
        directory=pipeline.LAYOUT.path(k,'engineering','t3')
        directory.mkdir(parents=True,exist_ok=True)
        roots[k]=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir=directory,prefix='fold-benchmark-')))
    def produce(g,start,origin,idx,terminal):
        fields=[f'output{j}' for j in range(width)]
        z={k:rng.normal(size=len(idx)) for k in fields}
        for j,v in enumerate(z.values()):
            v[j::27]=np.nan
        flags={k:np.where(np.isfinite(v),0,1).astype(np.uint8) for k,v in z.items()}
        return dict(units=dict.fromkeys(fields,'excess_return'),pred=z,status=flags,
               selected=[1,5],stats={},model={'fixture':True},fits=0)
    module=SimpleNamespace(fit=produce,HEAVY=False)
    folds=[]
    key='e'*64
    for i in d.windows():
        r=runner.checkpoint(d,g,module,i,key,roots)
        del r['created'],r['elapsed_s']
        folds.append(r)
    summary=dict(fit=key,group=g.name,target=g.target,folds=folds,rows=len(g.ids),eligible=int(g.trade.sum()))
    storage.publish(roots['training']/g.name/'summary',lambda p:storage.write(p/'fit.json',summary))
    return d,g,key,roots,storage.digest(summary)


def case1(ctx,fast):
    d,g,key,roots,proof=synthetic_folds(ctx)
    fun=columns.stage if fast else read.stage
    def work():
        r=vars(fun(d,g,key,roots,expected=proof,weights=True))
        if r.pop('id')!=proof or storage.digest(r.pop('receipt'))!=proof:
            raise ValueError('Unbound fold result')
        return r
    return work,dict(rows=len(g.ids),columns=16,folds=len(d.windows()))


def calibration_fixture(days=900,count=10):
    from tickmark import t3_long_blend as blend
    d,g,rng=sample(days,count)
    z={'own_ridge':rng.normal(0,.04,len(g.day))}
    for j,k in enumerate((*blend.RAW,*blend.TEMPERATURE)):
        a=rng.normal(0,.2,size=(len(g.day),3))
        if k in blend.TEMPERATURE:
            a=blend.direction._temperature(np.exp(a),1.)
        a[:(5-j)*35]=np.nan
        a[j::31]=np.nan
        for l,h in enumerate(blend.PROBS):
            z[k+'_'+h]=a[:,l]
    return d,g,z


def calibration_run(d,g,z,fast):
    from copy import copy
    from tickmark import t3_long_blend as blend,t3_packed_calibration as packed
    m=object.__new__(packed.Calibration if fast else blend.Calibrate)
    m.layer=lambda _,k,fields:{field:z[field] for field in fields}
    group=copy(g)
    outputs=[]
    for j in [len(d.days)-20,0,20,40,100,180,310,470,630,len(d.days)]:
        test=read.bank.forward(group,j,len(d.days))
        r=m.fit(group,j,d.origin(j),test,j==len(d.days))
        scores=r['model']['scores']
        r['model']={k:(v.intercept_,v.coef_,v.classes_,v.n_iter_) for k,v in scores.items()}
        outputs.append(r)
    return outputs


def case2(ctx,fast):
    d,g,z=calibration_fixture()
    return lambda:calibration_run(d,g,z,fast),dict(rows=len(g.ids),forecasts=7,origins=10)


def pool_fixture(days=800,count=10):
    from tickmark import t3_long_blend as blend
    d,g,rng=sample(days,count)
    z={}
    for j,k in enumerate(name for m in blend.MODELS for name in m.values()):
        for head in blend.UNITS:
            field=k+'_'+head
            z[field]=rng.normal(0,.015,len(g.ids))
            if head!='relative':
                z[field]=np.abs(z[field])
            z[field][j::197]=np.nan
        prefix=('C_' if k in blend.RAW else '')+k
        matrix=rng.uniform(.01,1.,(len(g.ids),3))
        matrix/=matrix.sum(1)[:,None]
        matrix[:j*20]=np.nan
        matrix[j::211]=np.nan
        for l,head in enumerate(blend.PROBS):
            z[prefix+'_'+head]=matrix[:,l]
    return d,g,z


def pool_run(d,g,z,fast):
    from copy import copy
    from tickmark import t3_long_blend as blend,t3_packed_pool as packed
    m=object.__new__(packed.Pool if fast else blend.Pool)
    m.layer=lambda _,k,fields:{field:z[field] for field in fields}
    group=copy(g)
    out=[]
    for j in [len(d.days)-20,0,20,40,90,180,320,460,640,len(d.days)]:
        test=read.bank.forward(group,j,len(d.days))
        out.append(m.fit(group,j,d.origin(j),test,j==len(d.days)))
    return out


def case3(ctx,fast):
    d,g,z=pool_fixture()
    return lambda:pool_run(d,g,z,fast),dict(rows=len(g.ids),heads=4,origins=10,members=5,pools=2)


def fusion_fixture(days=420,count=8):
    from tickmark import t3_long_blend as blend
    d,g,z=pool_fixture(days,count)
    d.meta={'calendar':dict(zip(d.days,d.clocks,strict=True))}
    g.x={'enhanced':np.zeros((len(g.ids),len(blend.plan.ENHANCED)))}
    g.banks=blend.layers(lambda _,fields:{k:z[k] for k in fields})
    g.states={day:('positive' if j%3 else 'negative',d.days[j-1]) for j,day in enumerate(d.days) if j>20}
    g.usable=g.fit&g.trade&g.ok['enhanced']
    # Stagger availability within a date, including at an exact fold boundary.
    g.mature[(np.arange(len(g.day))%11==0)&(g.day<days-28)]=d.origin(days-20)
    ix=np.flatnonzero((g.day==days//3)&np.isfinite(g.y))
    g.y[ix]=.004
    return d,g


def fusion_run(d,g,fast):
    from copy import copy
    from tickmark import t3_long_blend as blend,t3_indexed_fusion as indexed
    group=copy(g)
    model=object.__new__(indexed.Fusion if fast else blend.Fusion)
    model.d=d
    stream=((i,indexed.Fusion.row(model,group,i)) for i in np.flatnonzero(g.usable))
    if fast:
        group.tape=indexed.History(stream)
    else:
        group.raw=dict(stream)
        group.history=list(group.raw.values())
    out=[]
    for j in [len(d.days)-20,0,110,159,201,265,322,len(d.days)]:
        test=read.bank.forward(group,j,len(d.days))
        out.append(model.fit(group,j,d.origin(j),test,j==len(d.days)))
    return out


def case4(ctx,fast):
    d,g=fusion_fixture()
    return lambda:fusion_run(d,g,fast),dict(rows=len(g.ids),origins=8,heads=4,regimes=2,members=5)


def review_fixture(days=2200,count=14):
    d,g,rng=sample(days,count)
    g.kind='review'
    g.own[:]=np.nan
    g.x={'base':np.zeros((len(g.ids),8))}
    mask=g.trade.copy()
    mask[g.day%29==6]=False
    a,b=rng.normal(size=(2,len(g.ids))).round(1)
    a[g.day%13==1]=.5
    b[g.day%19==3]=.5
    a[::31]=np.nan
    b[::47]=np.nan
    g.y[g.day%41==5]=np.nan
    return d,g,a,b,mask


def case5(ctx,fast):
    from tickmark import t3_review_selection as top,t3_long_metrics as mt
    args=review_fixture()
    fn=top.selection if fast else mt.selection
    return lambda:fn(*args),dict(rows=len(args[1].ids),dates=len(args[0].days),arms=2)


CASES={1:case1,2:case2,3:case3,4:case4,5:case5}


def measure(number,fast,repeats):
    with threadpool_limits(limits=1),ExitStack() as ctx:
        work,profile=CASES[number](ctx,fast)
        gc.collect()
        meter=JobMeter()
        start=meter.snapshot()
        timings=[]
        cpu=[]
        ref=None
        for _ in range(repeats):
            gc.collect()
            a=time.perf_counter()
            c=time.process_time()
            v=work()
            cpu.append(time.process_time()-c)
            timings.append(time.perf_counter()-a)
            stamp=fingerprint(v)
            if ref is not None and ref!=stamp:
                raise ValueError('Unstable repeat')
            ref=stamp
            del v
        normal=meter.snapshot()
        gc.collect()
        tracemalloc.start()
        v=work()
        peak=tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        if fingerprint(v)!=ref:
            raise ValueError('Memory probe did not reproduce timing run')
        return dict(case=number,fast=fast,profile=profile,sha256=ref,wall=timings,seconds=median(timings),
                cpu=median(cpu),allocated_peak=peak,working_set_start=start['process_working_set_bytes'],
                working_set_peak=normal['process_peak_working_set_bytes'],job_peak=normal['job_peak_commit_bytes'],
                read=normal['io_read_bytes']-start['io_read_bytes'],write=normal['io_write_bytes']-start['io_write_bytes'])


def pair(number,repeats):
    rows=[]
    for side in ('original','optimized'):
        cmd=[sys.executable,'-B','-m','tools.t3_execution_probe',str(number),'--side',side,'--repeats',str(repeats)]
        r=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8')
        if r.returncode:
            raise ValueError(r.stderr[-1500:])
        rows.append(json.loads(r.stdout))
    a,b=rows
    if a['sha256']!=b['sha256'] or a['profile']!=b['profile']:
        raise ValueError('Changed outputs, status or validation inputs '+str(number))
    return dict(case=number,classification='engineering_synthetic',original=a,optimized=b,
           speedup=a['seconds']/b['seconds'],allocated_reduction=1-b['allocated_peak']/a['allocated_peak'],
           process_reduction=1-b['working_set_peak']/a['working_set_peak'])



ROUND_NAMES=('折外预测读取','滚动概率校准','两组模型组合','科技股分状态融合','分钟选股比较')
CHANGES=(
    '按交易日定位完整折，单次校验摘要并只解码指定列。保留每个缺失原因、模型校验和时点检查。',
    '按列保存历史预测，按各折已成熟的记录拟合。按行缓存温度损失，不将未来样本纳入更早的折。',
    '每个预测目标只保存可用的成员矩阵，沿用原有五个成员、两套配置、约束和求解器。',
    '按原始行号与日期索引横截面误差，迟到标签改变可用行时重新计算。保留所有市场状态与回退。',
    '先按相同可评分候选和股票代码定胜者，再调用原五日换仓和成本核算。缺失收益不补选。')


def publish(rows,versions=None):
    from tickmark import (t3_packed_calibration as cal,t3_packed_pool as pool,t3_indexed_fusion as fusion,
            t3_review_selection as top,t3_long_blend as blend,t3_long_intraday_metrics as minutes,
            t3_long_metrics as metrics,t3_optimized as training,t3_optimized_compare as compare)
    files=[columns,cal,pool,fusion,top]
    root=Path(__file__).resolve().parents[1]
    def version(p):
        return Path(p).resolve().relative_to(root).as_posix(),storage.file_hash(p)
    script=version(__file__)
    sources=dict([script]+[version(m.__file__) for m in [*files,training,compare,compare.review,
             read,runner,blend,blend.five,blend.direction,blend.risk,minutes,metrics,metrics.cm,metrics.ab]])
    if versions is None:
        versions=[dict((script,version(m.__file__))) for m in files]
    if [row['case'] for row in rows]!=list(CASES):
        raise ValueError('Incomplete or unordered performance measurements')
    for j,(m,row,stamp) in enumerate(zip(files,rows,versions,strict=True),1):
        name,sha=version(m.__file__)
        a,b=row['original'],row['optimized']
        if (set(stamp)!={name,script[0]} or stamp[name].lower()!=sha or len(bytes.fromhex(stamp[script[0]]))!=32
            or row['classification']!='engineering_synthetic' or not (j==a['case']==b['case'])
            or a['fast'] or not b['fast'] or a['profile']!=b['profile'] or a['sha256']!=b['sha256']
            or len(bytes.fromhex(a['sha256']))!=32 or len(a['wall'])!=len(b['wall']) or len(a['wall'])<3
            or any(min(v['wall'])<=0 or median(v['wall'])!=v['seconds'] for v in (a,b))
            or row['speedup']!=a['seconds']/b['seconds']
            or row['allocated_reduction']!=1-b['allocated_peak']/a['allocated_peak']
            or row['process_reduction']!=1-b['working_set_peak']/a['working_set_peak']):
            raise ValueError('Invalid comparison or changed implementation '+name)
    data=dict(classification='engineering_synthetic',seed=377,versions=runner.VERSIONS,threads=1,
             measurement_code=versions,publication_code=sources,rounds=rows)
    key=storage.digest(data)
    path=pipeline.LAYOUT.path('analysis','engineering','t3','execution-5',key)
    def mib(x):
        return x/(1<<20)
    lines=['# T3 五轮计算优化','',
        '以固定合成输入分别对照原实现与新实现。五项输出摘要全部相同，包含适用的预测、权重、缺失原因、状态、统计量与逐日结果。','',
        '| 轮次及环节 | 合成行数 | 耗时（秒） | 加速倍数 | 进程峰值（MiB） | 进程降幅 | 追踪分配峰值（MiB） | 分配降幅 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row,label in zip(rows,ROUND_NAMES,strict=True):
        a,b=row['original'],row['optimized']
        def peaks(k):
            return f"{mib(a[k]):.2f} → {mib(b[k]):.2f}"
        lines.append(f"| {row['case']} {label} | {a['profile']['rows']:,} | {a['seconds']:.3f} → {b['seconds']:.3f} | "
              f"{row['speedup']:.2f}× | {peaks('working_set_peak')} | {row['process_reduction']:.1%} | "
              f"{peaks('allocated_peak')} | {row['allocated_reduction']:.1%} |")
    lines+=['','## 计算变化','']+[f'{i}. {s}' for i,s in enumerate(CHANGES,1)]
    lines+=['','## 适用范围和复查','',
        '已启动的历史模型按原登记继续。连续行业版待算的联合校准、组合、科技股融合使用前四轮优化。共同样本及模型比较复用第一轮。分钟评估复用第一、五轮。','',
        '各行是不同任务，不能累乘或外推到整批。没有缩小股票池、删去失败预测、改变分类器或使用测试行情。此处只检验计算性能和实现一致性。','',
        '固定随机种子 377。每一侧各在独立进程限制数值库为单线程。用 '+str(len(rows[0]['original']['wall']))+
        ' 次计时的中位数，排除合成输入生成、指纹与内存追踪。进程峰值包含解释器、依赖和输入，取内存追踪启动前的工作集峰值。'
        '另做一次 tracemalloc 复算，统计可追踪的分配峰值，未涵盖全部原生内存。磁盘缓存及其他在算任务可能影响短时测量。','',
        '查看[分次时间、内存、读写量及版本摘要](measurements.json)。在项目单线程环境下运行 '
        +chr(96)+'python -B -m tools.t3_execution_probe 1'+chr(96)+' 可复查第一轮，末位换为 2 至 5 可按项复查。','']
    body='\n'.join(lines)
    def emit(tmp):
        storage.write(tmp/'measurements.json',data)
        (tmp/'report.md').write_text(body,encoding='utf-8',newline='\n')
    created=storage.publish(path,emit)
    if (storage.digest(storage.read(path/'measurements.json'))!=key or
        (path/'report.md').read_text(encoding='utf-8')!=body):
        raise ValueError('Publication readback mismatch')
    return dict(id=key,published=bool(created),path=str(path),rounds=len(rows),
                report=storage.file_hash(path/'report.md'),raw=storage.file_hash(path/'measurements.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case',type=int,choices=CASES)
    p.add_argument('--side',choices=('original','optimized'))
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1:
        raise ValueError('Positive repetitions required')
    print(json.dumps(measure(args.case,args.side=='optimized',args.repeats) if args.side else pair(args.case,args.repeats)))
