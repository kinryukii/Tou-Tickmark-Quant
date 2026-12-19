"""Read a sealed V3 joint development comparison and publish a compact bilingual data dictionary and Chinese summary."""
from collections import Counter,defaultdict
from contextlib import closing
from pathlib import Path
import csv,math,sqlite3,sys
import numpy as np
import pyarrow.parquet as pq
from tickmark import storage,t4_v3 as v,t4_wide as w,t4_v3_aggregate as joint,t4_v3_family as family
from tools.t4_v3_efficiency import PHASE

TEN=v.STUDY['primary']
SIDES=dict(buy='买入',sell='卖出')
GRADES=family.GRADES
RULE=family.RULE
COORDS=joint.score.paired.COORDS
FLAGS=joint.score.FLAGS
FIRST=['cohort','mode','phase','method','shares','side','grade','assessment','eligible','eligible_dates']
TIMING=[*FIRST,*('flag.'+x for x in FLAGS),*('paired.'+x for x in joint.AXES),
    'paired.supported','paired.point','within_suite.orders','within_suite.point','model_only.orders',
    'model_only.dates','model_only.point',*('stable_'+k+'.'+a for k in ('year','window') for a in ('eligible','passed','stable')),
    *('block'+str(k)+'.pass' for k in family.BLOCKS),*('block'+str(family.PRIMARY)+'.lower.'+c for c in COORDS),
    *[k+'.'+a for k in joint.SCENARIOS for a in ('abs_days.cost_bp','abs_days.fill','abs_days.zero','abs_days.partial',
        'abs_days.full','p95_cost_bp','worst5_cost_bp')]]
PRE=['cohort','shares','side','layout','aliases','parts','conditional','policy','scenario','assessment',
     'support.matched.cost_bp','support.matched.fill',
     *[p+'.'+x for p in ('days','date','order') for x in ('forecast.cost_bp','truth.cost_bp','mae.cost_bp',
        'forecast.fill','truth.fill','mae.fill','mae.minutes','brier','risk_covered','risk_mean_excess_bp')]]

def source(trial):
    if trial<1 or w.END!='2026-01-01' or TEN!=10 or tuple(SIDES)!=w.SIDES:
        raise ValueError('Unexpected development scope')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        rec=db.execute("""SELECT d.id,json_extract(a.result,'$.digest'),json_extract(a.result,'$.inputs'),
            json_extract(d.spec,'$.plan') FROM attempts a JOIN designs d ON d.id=a.design_id
            WHERE a.id=? AND a.status='completed' AND d.stage='evaluation'
            AND json_extract(d.spec,'$.protocol.target')='T4'
            AND json_extract(d.spec,'$.protocol.design')=? AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
            AND json_extract(d.spec,'$.protocol.stage')='Complete development comparison for registered T4 V3 methods only'
            AND json_extract(a.result,'$.new_fits')=0 AND json_extract(a.result,'$.key')=d.id""",(trial,v.NAME,w.END)).fetchone()
    if not rec or rec[3]!=storage.digest(v.plan()): raise ValueError('No matching registered comparison')
    key,digest,inputs,plan=rec
    root=v.path('results','assessment','joint',key)
    if storage.file_hash(root/'manifest.json')!=digest:
        raise ValueError('Mismatched result digest')
    proof=w.verify(root,key)
    if (proof['exposed'] is not True or proof['formal_test'] is not False or proof['account'] is not False
        or proof['classification']!=family.catalog.CLASS or proof['links']!=inputs or proof['plan']!=plan
        or proof['definitions']!=family.DEFINITION or proof['units']!=1412 or proof['panels']!=7640
        or set(proof['files'])!={'calendar.json','receipts.json',*(f+'.parquet' for f in joint.FILES)}):
        raise ValueError('Unverified development comparison')
    links=storage.read(root/'receipts.json')
    if storage.digest(links)!=inputs or len(links)!=proof['units'] or tuple(
        proof['counts'][name] for name in joint.FILES[:2])!=joint.size_checks(links):
        raise ValueError('Inconsistent comparison universe')
    return root,digest,proof

def batches(path,cols,count):
    with pq.ParquetFile(path,memory_map=False) as src:
        if src.metadata.num_rows!=count or len(set(cols))!=len(cols) or not set(cols)<=set(src.schema_arrow.names):
            raise ValueError('Unexpected fields or length in '+path.name)
        for x in src.iter_batches(batch_size=2048,columns=cols,use_threads=False):
            yield x.to_pydict()

def clean(x):
    if isinstance(x,float):
        if math.isnan(x):return ''
        if not math.isfinite(x):raise ValueError('Nonfinite field')
    return x

def timing_export(src,dst,n):
    overall=Counter()
    primary=Counter()
    counts=defaultdict(Counter)
    methods=defaultdict(Counter)
    totals=defaultdict(Counter)
    gaps=defaultdict(Counter)
    observed=set()
    seen=0
    with dst.open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.writer(out)
        wr.writerow(TIMING)
        for cols in batches(src,TIMING,n):
            overall.update(cols['grade'])
            seen+=len(cols['grade'])
            for j,q in enumerate(cols['shares']):
                if q!=TEN:continue
                cohort,mode,phase,method,qty,side,grade=(cols[k][j] for k in FIRST[:7])
                identity=cohort,mode,phase,method,qty,side
                if identity in observed or side not in SIDES or grade not in GRADES:
                    raise ValueError('Invalid primary identity')
                observed.add(identity)
                matrix=[cols['paired.'+c][j] for c in COORDS]
                if grade!='N':
                    if not all(x is not None and math.isfinite(x) for x in matrix):
                        raise ValueError('Undefined cost or completion')
                    cost=min(matrix[i] for i in (0,1,4,5))>=RULE['bps']
                    fill=min(matrix[i] for i in (2,3,6,7))>=-RULE['max_fill_loss']
                    if (cost and fill)!=(grade in 'SA'):
                        raise ValueError('Point gate does not match primary grade')
                    if grade not in 'SA':
                        gaps[side]['仅差成本' if fill else '仅差成交率' if cost else '两项都差']+=1
                primary[grade]+=1
                counts[cohort,side][grade]+=1
                methods[phase,side][grade]+=1
                totals[side][grade]+=1
                wr.writerow(clean(cols[name][j]) for name in TIMING)
    if n!=seen or not observed or set(overall)-set(GRADES):raise ValueError('Incomplete timing export')
    return overall,primary,counts,methods,totals,gaps

def forecast_export(src,dst,n):
    seen=rows=0
    with dst.open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.writer(out)
        wr.writerow(PRE)
        for cols in batches(src,PRE,n):
            seen+=len(cols['shares'])
            for j,q in enumerate(cols['shares']):
                if q!=TEN:continue
                if cols['side'][j] not in SIDES or cols['scenario'][j] not in joint.SCENARIOS:
                    raise ValueError('Unexpected forecast row')
                wr.writerow(clean(cols[k][j]) for k in PRE)
                rows+=1
    if seen!=n or not rows:raise ValueError('Incomplete forecast export')
    return rows

def table(rows,head,order,display):
    lines=['| '+head+' | 方向 | 总计 | '+' | '.join(GRADES)+' |','|---|---|---:|'+'---:|'*len(GRADES)]
    for name in order:
        for side,zh in SIDES.items():
            c=rows[name,side]
            lines.append('| '+display(name)+' | '+zh+' | '+f'{sum(c.values()):,} | '+' | '.join(f'{c[g]:,}' for g in GRADES)+' |')
    return lines

def labels(key):
    if key.startswith('etf_'):
        _,asset,idx=key.split('_')
        return asset+' ETF 分段 '+idx
    if key.startswith('hold_'):return key[5:]+' 成分股'
    if key=='per_security':return '逐只证券'
    if key.startswith('XL'):return key+' 行业成分股'
    return {'ai_and_robotics':'人工智能与机器人','software':'软件','semiconductors':'半导体',
        'cloud':'云计算','communications':'通信','internet':'互联网','digital_infrastructure':'数字基础设施',
        'cybersecurity':'网络安全','gaming':'游戏'}.get(key,key)

def summary(trial,proof,sourcepath,stats,predictions):
    overall,primary,counts,methods,totals,gaps=stats
    if Counter(proof['grades'])!=overall:raise ValueError('Grade totals changed')
    cohorts=sorted({a for a,s in counts},key=lambda a:(0 if a=='XLK' else 1 if a.startswith('XL') else
        4 if a=='per_security' else 3 if a.startswith('etf_') or a.startswith('hold_') else 2,
        a.split('_')[1:2] if a.startswith(('etf_','hold_')) else [a],a))
    if len(counts)!=2*len(cohorts):raise ValueError('Missing cohort side')
    phases=sorted({a for a,s in methods})
    mode={**PHASE,'batch':'分批及固定执行对照','conditional':'按股数条件建模及对照'}
    lines=['# T4 V3 开发期逐笔训练结果','',
        f'共 {len(cohorts)} 个统计对象，包含行业、科技子行业、ETF 历史分段、成分股池和逐只证券汇总。纳入 {sum(overall.values()):,} 项择时比较，其中 10 股 {sum(primary.values()):,} 项，另有 {predictions:,} 项 10 股交易前预测诊断。','',
        '## 10 股买卖结果','']
    for side,zh in SIDES.items():
        c=totals[side]
        gap=gaps[side]
        lines+=[f"**{zh}** 共 {sum(c.values()):,} 项。{c['S']+c['A']:,} 项通过点估计，包含 {c['S']:,} 项同时通过多重比较校正和稳定性要求。{c['N']:,} 项证据不足。",
            f"证据足够但未过点估计的比较中，{gap['仅差成本']:,} 项只差成本，{gap['仅差成交率']:,} 项只差成交率，{gap['两项都差']:,} 项两项都差。",'']
    lines+=['每项是一个统计对象下某一方法、股数和方向的组合。表中含固定执行对照和回退。股票可能在多个池出现，不能把这些计数解释为互不重叠的股票数或成功概率。ETF 各段沿用原编号，分别起算。','',
        '## 判定口径','',
        '训练及验证仅用 2026 年前已暴露的开发期。逐折向前训练，只使用当时已知的数据和已成熟标签。首个决策用开盘后 29 分钟可得信息，正常情形最早在开盘后 30 分钟开始执行。未成交部分统一按收盘计机会成本，缺少成交证据的记录不填成零成交。未读取正式测试期，未进行账户回测。','',
        '成本改善以基点计，正数代表节约成本。成交率变化按股数比例计，正数代表成交更多。用相同订单和交易日配对，按日期等权，分别对比立即执行和等 10 分钟执行，在常规和压力下形成四组成本差和四组成交率差。极端压力另列。','',
        f"至少需要 {RULE['min_plans']} 笔配对订单和 {RULE['min_dates']} 个日期。四种成本改善均需达到 {RULE['bps']:g} 个基点，四组成交率降幅均不得超过 {100*RULE['max_fill_loss']:g} 个百分点。成交率低于门槛可能涉及推迟、截止时间或容量，单凭这一项不能认定市场流动性不足。",'',
        '| 分级 | 含义 | 全部规格 | 10 股 |','|---|---|---:|---:|']
    meaning={'S':'通过点估计，主要区块的同时置信下界及两种稳定性也通过','A':'通过点估计，S 的附加条件没有全部通过',
        'B':'四组成本均有改善，但节约幅度或成交率未过门槛','C':'仅部分对照条件的成本有改善',
        'D':'四种条件均未取得正成本改善','N':'配对订单、日期不足或必要指标不全'}
    for g in GRADES:lines.append(f'| {g} | {meaning[g]} | {overall[g]:,} | {primary[g]:,} |')
    lines+=['','同时置信下界覆盖全部合格比较。按交易日同步分块抽样 2,000 次，主区块长度为 10 日，另列 5 日和 20 日。稳定性要求至少两个合格年度和两个合格的 252 日滚动窗口，各自过半通过点估计。B、C、D 仅作开发期描述。','',
        '## 10 股分方法统计','',*table(methods,'方法',phases,lambda key:mode.get(key,key)),
        '','## 10 股分对象统计','',*table(counts,'对象',cohorts,lambda key:labels(key)+' · '+key),'',
        '## 如何读明细','',
        '- [10 股择时](timing-10.csv) 逐行给出具体方法。paired 对应完整配对口径，含回退。within_suite 要求同族方法同时有支持。model_only 只保留直接触发及到期记录。flag 分列触发、到期、回退、其他和缺失。空白表示无有效值。','',
        '- [10 股交易前预测](preapproval-10.csv) 按拆单方式、政策、情景和买卖方向列出预测、实测和绝对误差。date 按交易日等权，order 按订单等权，days 给出有效天数。成本单位为基点，fill 为股数比例，minutes 为等待分钟。','',
        f'完整结果由开发验收回执 {trial} 封存，含全部规格的择时、交易前预测及 10 股分年诊断。各方法只覆盖其登记的股数和对象，历史方法按 10 股与 1,000 股口径评估。','',
        *[f'- [{name}.parquet]({(sourcepath/(name+".parquet")).as_uri()})' for name in joint.FILES],'']
    return '\n'.join(lines)

def run(trial):
    src,digest,proof=source(trial)
    key=storage.digest(dict(source=digest,trial=trial,writer=storage.file_hash(Path(__file__)),
        names=PHASE,columns=[TIMING,PRE]))
    dst=v.path('analysis','joint',key)
    def build(root):
        stats=timing_export(src/'timing.parquet',root/'timing-10.csv',proof['counts']['timing'])
        n=forecast_export(src/'preapproval.parquet',root/'preapproval-10.csv',proof['counts']['preapproval'])
        report=summary(trial,proof,src,stats,n)
        (root/'results.md').write_text(report,encoding='utf-8')
        if storage.file_hash(src/'manifest.json')!=digest:raise ValueError('Changed source')
        w.seal(root,key,trial=trial,input=digest,formal_test=False,account=False,
            rows={'timing-10.csv':sum(stats[1].values()),'preapproval-10.csv':n})
    storage.publish(dst,build)
    check=w.verify(dst,key)
    if check['trial']!=trial or check['input']!=digest or set(check['files'])!={'timing-10.csv','preapproval-10.csv','results.md'}:
        raise ValueError('Wrong summary bundle')
    for name,columns in [('timing-10.csv',TIMING),('preapproval-10.csv',PRE)]:
        with (dst/name).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.reader(f)
            if next(reader)!=columns or sum(1 for _ in reader)!=check['rows'][name]:
                raise ValueError('Unreadable table')
    w.emit('verified_overview',trial=trial,rows=check['rows'],report=str(dst/'results.md'))
    return dst

if __name__=='__main__':
    run(int(sys.argv[1]))
