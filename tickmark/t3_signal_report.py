"""Integrated T3 offline browser and new minute/reference tables. Reuse the daily release by hash."""
from collections import defaultdict
from statistics import median

from . import (storage,t3_long_inputs as li,t3_long_tables as tables,t3_signal_guide as guide,
         t3_signal_archive as archive,t3_signal_study as parent,t3_signal_references as refs,
         t3_signal_brief as brief,t3_signal_publication as pub,t3_signal_tables as tabs,t3_signal_view as view)
from .layout import safe_child

GRID=brief.GRID
fmt=brief.fmt
SOURCES=[__file__,refs.__file__,brief.__file__,view.__file__,view.ui.__file__,view.pages.__file__,view.pages.funds.__file__]
REF_FIELDS=dict(zip(
    'arm label ref flag possible slots days first last changed gross normal high lo hi status'.split(),
    '方法 中文名称 参照 原筛出 可排序日 共同日 结果日 首日 末日 首选不同日 毛差 常规净差 高成本净差 下界 上界 证据'.split(),strict=True))


def signed_reference(obj):
    prior=obj.prior
    if pub.require(prior)!=obj.spec['protocol']['prior']['daily']:
        raise ValueError('Daily evidence changed')
    source=obj.references
    if storage.digest(source.summary)!=obj.spec['protocol']['prior']['contrasts']:
        raise ValueError('Unregistered reference stress')
    return source


def supplemental(ctx,groups):
    _,meta=li.verified(ctx.layout,ctx.b)
    verified=li.evidence_rows(ctx.layout,ctx.b,meta['calendar'])
    tickers=defaultdict(set)
    for (_,key),r in verified.items():
        tickers[key].add(r['ticker'])
    for z in groups.values():
        for entry in z['supplement']:
            a=entry['证券标识']
            entry['代码']=next(iter(tickers[a])) if len(tickers[a])==1 else None


def check_strict(source,n,z):
    q=tabs.read(source,n)
    if q['anchor']!=brief.tick(z)['anchor'] or q['possible']!=brief.tick(z)['ranking_days']:
        raise ValueError('Different eligible universe for benchmark check')
    for r in q['contrasts']:
        lo,hi=r['interval']
        z['robust'].append(dict(arm=r['arm'],ref=r['reference'],label=guide.method(r['arm'],n),flag=int(r['selected']),
            possible=q['possible'],slots=q['slots'],days=r['days'],first=r['first'],last=r['last'],changed=r['changed'],
            gross=r['gross'],normal=r['normal'],high=r['high'],lo=lo,hi=hi,status=r['status']))
        tabs.annual(z,'共同参照',r['arm'],r['reference'],'高成本净差',r['years'])
    if len(z['robust'])!=len(refs.REFS)*len(refs.CANDIDATES):
        raise ValueError('Missing stress result')


def csvfile(groups,name,fields,include=None):
    rows=([n,*[r.get(k) for k in fields]] for n,z in groups.items() for r in z.get(name,[])
          if include is None or include(r))
    return tables.table('组别 '+' '.join(fields.values()),rows)


def extra_tables(groups):
    fields=tabs.DEFINITIONS
    return {'minute_factors.csv':csvfile(groups,'minute_factors',fields['minute_factors']),
            'minute_summary.csv':csvfile(groups,'factors',fields['factors'],lambda r:r['kind']=='盘中'),
            'common_controls.csv':csvfile(groups,'robust',REF_FIELDS),
            'followup_years.csv':csvfile(groups,'annual',fields['annual'],lambda r:
                  r['kind']=='共同参照' or r['arm'] in ('Cum8','Last8','Cum34'))}


def original_rows(obj,groups):
    """Cross-check aggregate joins against the published daily CSVs. Never copy the daily payload."""
    expected=storage.read(safe_child(obj.prior.root,'index.json'))
    if expected['versions']!=obj.ctx.versions or expected['part']!='daily':
        raise ValueError('Different predecessor report')
    for key,cols in tabs.DEFINITIONS.items():
        if key=='minute_factors':
            continue
        keep=None
        if key=='factors':
            keep=lambda v:v['kind']!='盘中'
        if key=='annual':
            keep=lambda v:v['kind']!='共同参照' and v['arm'] not in ('Cum8','Cum34','Last8')
        buf,n=csvfile(groups,key,cols,keep)
        if n!=expected['rows'][key] or buf!=safe_child(obj.prior.root,key+'.csv').read_bytes():
            raise ValueError('Mismatch against registered daily table '+key)
    return expected


def stress_grid(groups):
    rows=[]
    for group,z in groups.items():
        for k in refs.CANDIDATES:
            v={r['ref']:r for r in z.get('robust',[]) if r['arm']==k and r['flag']}
            if not v:
                continue
            q=v['peer']
            vals=[v[k]['high'] for k in refs.REFS]
            rows.append([brief.tag(group),k,q['days'],*[fmt(a) for a in vals],
                      sum(r['status']=='区间全正' for r in v.values())])
    return GRID('组别 算法 共同结果日 对8 对34 对强弱 对同行 对自身岭 过线数',rows)


def individual(groups):
    candidates=[(n,r) for n,z in groups.items() for r in z['factors'] if r['arm']=='AB34'
             and r['mode']!='标记与值联动' and r['status'] in ('净差区间全正','净差区间全负')]
    lines=[[brief.tag(n),r['title'],r['high_days'],r['changed'],fmt(r['mae']),fmt(r['high']),fmt(r['lo']),fmt(r['hi'])]
           for n,r in candidates]
    ranking=sorted((r for r in groups['XLK']['factors'] if r['arm']=='H32' and r['high'] is not None),
                   key=lambda x:-x['high'])
    tops='、'.join(r['title']+'（'+fmt(r['high'])+'）' for r in ranking[:3])
    return '\n\n'.join([
        f"按分组指标排序的条目为 {tops}。排序只用于描述本次输入。",
        '### 换到其他行业，哪些列改变了首选',
        '下表是 34 列等权模型跨过组内净差区间和样本要求的原始量，按观察到的结果筛选。没有对全行业和全基金的搜索统一校正。',
        GRID('分组 原始量 净差日 涉及改选日 误差改善 净差 下界 上界',lines)])


def histogram(groups):
    lines=[]
    for kind in brief.LABELS:
        for contrast in ('H32-H8','H34-H32','H34-H8'):
            obs=[q for z in groups.values() if brief.tick(z)['kind']==kind for q in z['three']
                   if q['比较']==contrast and q['高成本净差'] is not None]
            def across(x,u,positive=True):
                vals=[x[u+n] for n in ('5','20','40')]
                return None not in vals and (min(vals)>0 if positive else max(vals)<0)
            pos,count,med=brief.direction(obs,'高成本净差')
            lines.append([kind,contrast,count,pos,fmt(med),sum(across(x,'下限') for x in obs),
                          sum(across(x,'上限',False) for x in obs)])
    q=archive.find(groups['XLK']['three'],比较='H32-H8')
    lo=min(q['下限'+k] for k in ('5','20','40'))
    hi=max(q['上限'+k] for k in ('5','20','40'))
    x=archive.find(groups['XLK']['three'],比较='H34-H32')
    return '\n\n'.join([
       '### 旧 32 项量价在相同算法下如何',
       '固定直方图提升树、训练样本和评分股票，再要求三版的原首选都有结果。H8、H32、H34 分别代表基础、适配量价和增强输入。'
       '每组校正三种配对及正反方向。这与 8 项和 34 列等权模型的九路对照不同。',
       GRID('层级 方法 有结果 正向组 净差中位 区间全正 区间全负',lines),
       f"科技股 {q['三版结果日']:,} 个共同结果日，32 对 8 的毛差 {fmt(q['毛差'])}，常规净差 {fmt(q['常规净差'])}，"
       f"高成本净差 {fmt(q['高成本净差'])}，校正区间 {fmt(lo)} 至 {fmt(hi)}。"
       f"34 对 32 为 {fmt(x['高成本净差'])}。"])


def alternative_notes(groups):
    values=[r for z in groups.values() for r in z.get('robust',[]) if r['days']]
    positive=[r for r in values if r['status']=='区间全正']
    checks=[sum(r['ref']==k for r in positive) for k in ('peer','AB34','own_ridge')]
    return (f"共有 {len(values)} 项对照有结果，其中 {len(positive)} 项净差区间全正并满足样本条件。"
            f"其中对同行、34 列和自身收益岭回归的组次分别为 {checks[0]}、{checks[1]} 和 {checks[2]}。"
            '各对照的比较范围以共同可评分样本为准。')


def minutes_grid(groups):
    out=[]
    for n in [*guide.SECTORS,*guide.THEMES,'fund_SOXX','fund_SMH','fund_XSD','fund_SOXQ','fund_PSI','fund_IGV']:
        if n=='XLP':
            continue
        z=groups[n]
        def old(key):
            return archive.find(z['minutes'],比较及指标=key)
        r=old('Cum34-AB34/top')
        lows=[r['下限'+q] for q in ('5','20','40')]
        v={x['field']:x for x in z['factors'] if x['arm']=='Cum34'}
        out.append([brief.tag(n),r['共同日'],fmt(r['平均改善']),fmt(min(lows) if None not in lows else None),
            fmt(old('Cum34-AB34/mae')['平均改善']),fmt(old('Cum8-Last8/top')['平均改善']),
            *[fmt(x['high']) for x in v.values()]])
    return GRID('组别 修正日 修正净差 最低下限 误差改善 累计对上分钟 路径贡献 累计量贡献 相对路径贡献',out)


def feature_grid(z):
    rows=[]
    for x in z['factors']:
        if x['kind']=='盘中':
            rows.append([x['arm'],x['title'],x['high_days'],x['changed'],fmt(x.get('residual_ic'),3),
                fmt(x['mae']),fmt(x['high']),fmt(x['lo']),fmt(x['hi']),x['status']])
    return GRID('模型 变量 配对日 改选涉及日 残差IC 误差改善 净差 下界 上界 证据',rows)


def contrast_card(groups):
    rows=[]
    for n,z in groups.items():
        if n in guide.SECTORS:
            continue
        v=brief.tick(z)
        year=[k for k in z['periods'] if k['对照']=='AB34-AB8' and k['分期类别']=='years'
                    and k['日期数']>=40 and k['高成本净差'] is not None]
        pos=f"{sum(k['高成本净差']>0 for k in year)}/{len(year)}" if year else None
        rows.append([brief.tag(n),v['anchor'],v['paired'],fmt(v['gain']),fmt(v['floor']),pos,
               fmt(v['vsrs']),v['top'],fmt(v['after']),fmt(v['minute'])])
    return GRID('主题或基金 锚 结果日 34对8 最低下限 正年 34对强弱 去股对象 去股后 分钟修正',rows)


def factor_focus(z):
    rows=[]
    for x in z['factors']:
        if x['arm']=='AB34' and x['mode']!='标记与值联动' and x.get('mae_lo') is not None and x['mae_lo']>0:
            rows.append([x['title'],fmt(x['ic'],3),fmt(x['mae']),fmt(x['mae_lo']),fmt(x['mae_hi']),
                         fmt(x['high']),fmt(x['lo']),fmt(x['hi'])])
    return GRID('科技原始量 IC 误差改善 误差下界 误差上界 净差 净差下界 净差上界',rows)


def minute_consistency(groups):
    distribution=[]
    for category in brief.LABELS:
        levels=[z for n,z in groups.items() if brief.tick(z)['kind']==category and n!='XLP']
        rows=[r for z in levels for r in z['factors'] if r['arm']=='Cum34']
        for field in dict.fromkeys(r['field'] for r in rows):
            sub=[r for r in rows if r['field']==field and r['high'] is not None]
            b=next(r['title'] for r in rows if r['field']==field)
            positive=sum(r['status']=='净差区间全正' for r in sub)
            negative=sum(r['status']=='净差区间全负' for r in sub)
            distribution.append([category,b,len(sub),sum(r['high']>0 for r in sub),
                    fmt(median(r['high'] for r in sub) if sub else None),positive,negative,
                    sum((r['mae_lo'] or 0)>0 for r in sub),sum((r['mae_hi'] or 0)<0 for r in sub)])
    return GRID('层级 分钟输入 有结果组 净差正组 净差中位 区间正 区间负 误差改善组 误差变差组',distribution)


def fund_notes(groups,daily):
    names = [brief.tag(n) for n in groups if n.startswith('fund_')]
    return f"### 基金分组\n\n{'、'.join(names)}。各组指标见[日频报告]({daily})。"


def theme_reading(groups):
    """Keep comparisons with distinct prediction and outcome requirements separate."""
    steps=[]
    for n,z in groups.items():
        if n not in guide.THEMES and z['parent']!='ai_and_robotics':
            continue
        a,b,c=[archive.find(z['steps'],对照=k) for k in ('fund-local','peer-fund','peer-local')]
        if not c.get('共同结果日'):
            continue
        values=[q['高成本净差'] for q in (a,b,c)]
        if any(q['共同结果日']!=c['共同结果日'] for q in (a,b)) or abs(values[0]+values[1]-values[2])>1e-6:
            raise ValueError('Unmatched nested inputs '+n)
        lows=[c['下限'+i] for i in ('5','20','40')]
        steps.append([brief.tag(n),c['共同结果日'],*[fmt(v) for v in values],fmt(min(lows) if None not in lows else None),
            c['NVDA可选日'],c['剔除后结果日'],fmt(c['剔除后高成本净差'])])
    return '\n\n'.join([
        '### 先看 8 项已经做到什么',
        '在同一组九路结果日，34 对强弱的净差等于 8 对强弱加上 34 对 8。结果四舍五入后可能相差 0.01 个基点。',
        '### 个股、主题和同行三层输入各自的贡献',
        '固定岭回归，5 项只用个股，10 项加入相对主题强弱、交互与持有基金数，14 项再加入剔除本股的同行变量。'
        '三组共同日独立于上面的九路比较。下限为 14 对 5 的组内校正最低下限。NVDA 可选按决策日计，'
        '剔除时固定原模型和特征，另行重排，首选有结果的日数可能增减。未入选的股票也可能通过同行特征影响模型。',
        GRID('分组 共同结果日 10对5 14对10 14对5 下限 NVDA可选日 去股结果日 去NVDA后14对5',steps),
        '按共同结果日解读每个分组的差值和区间。'])


def contents(obj,groups,meta):
    daily=brief.original.link(obj.root,obj.prior.root/'report.md')
    directory=daily.rsplit('/',1)[0]
    replay=meta['reproduction']
    prior=meta['daily_rows']
    f=groups['XLK']
    return '\n\n'.join([
        '# T3 个股评估  ·  从特征到科技 ETF 成分',
        '[打开交互报告](review.html)　·　[日频报告与逐列解释]('+daily+')　·　[日频特征表]('+directory+'/factors.csv)　·　'
        '[逐算法表]('+directory+'/selections.csv)　·　[成分股贡献]('+directory+'/positions.csv)',
        '按共同结果日比较候选方法，分组列出变化及区间。',
        '本次覆盖七个行业（含日常消费短窗）、九个科技主题和 27 个基金组。历史已暴露，最长开发日历从 2013-08-16 到 2025-12-23，'
        '各组按数据和标签成熟情况开始。所有选列、拟合、校准及评价均早于 2026 年，没有使用 2026 年行情、目标或 MOOMOO。'
        '以市场时钟代理完整 K 线，持仓、公司行动和标签按历史可知条件核验。仅作历史开发比较。',
        '## 1　特征有效性',
        f"日频与背景共 {prior['factors']:,} 条分组和模型列记录，另有 {meta['sheets']['minute_summary.csv']:,} 条分钟修正记录。"
        '以下只列科技 34 列中组内误差改善下界大于零的值列。复算时仍保留其他字段和原模型。'
        '误差改善为打乱后减原始，首选净差为原始减打乱。收益和误差均用基点。',
        factor_focus(f),
        '21 个输入值和 13 个可得性标记一起构成 34 列。标记与其数值同时置换，不能把相同的贡献算两遍。'
        '原始量在同日有值候选间互换，钟点特征只在同一复核时点内互换。'
        '纯背景列使用直接 IC，ETF 公共状态另做[5 日和 20 日滞后检验]('+directory+'/context_lags.csv)。'
        '列之间可以互相替代，不能从一次置换直接推断删列重训后的净效果。',
        histogram(groups),
        individual(groups),
        '## 2　各算法能否稳定胜过不同对照',
        '同日九种方法都能评分，先按同一批股票选第一名、计成本，再要求所有首选有结果。'
        '每层依次为正向组数、组间净差中位数和原校正下限为正的组数。',
        GRID('对8项等权 行业正 中位 过线 主题正 中位 过线 基金正 中位 过线',brief.table(groups,brief.LABELS)),
        '方向概率另看 [Brier、命中和校准]('+directory+'/probabilities.csv)，分位、尾部和预测分布见'
        '[风险诊断]('+directory+'/diagnostics.csv)。不可将概率精度或低均值误差直接换算成选股收益。',
        '### 改换参照后的局部结果',
        '各组对照和区间见[共同对照](common_controls.csv)。',
        stress_grid(groups),alternative_notes(groups),
        '## 3　科技主题和基金成分组',
        '以当时已披露基金持仓与原始 13F、科技行业和价格条件的交集为准，基金成分组沿用共同主题锚。'
        '34 对 8 和 34 对 20 日强弱使用同一九路样本，正年只计至少 40 日的年份。剔除对象按对强弱的毛贡献识别，去股后重排，结果日可能改变。'
        '分钟修正使用单独的同钟点配对。各组持仓重叠，不能加总，不衡量 ETF 自身收益。',
        contrast_card(groups),
        fund_notes(groups,daily),theme_reading(groups),
        '## 4　分钟数据有没有新增信息',
        '累计量模型使用开盘以来的路径、相对上一交易日同一时点的累计量、相对基准路径。'
        '修正净差和误差改善将累计修正与同钟点的 34 列比较。“累计对上分钟”固定 8 项基准。'
        '最后三列分别比较保留某个输入与打乱该输入，在原 34 列修正树上的首选净差。三列不可相加。',
        minutes_grid(groups),
        '逐组比较盘中修正与日频对照。',
        '### 科技行业的分钟特征',
        feature_grid(f),
        '### 跨组一致性',
        '只汇总有该对照的组。净差区间正负列采用最低样本与改选日要求，误差两列仅看区间。'
        '分时点数据为描述性检查，不据此选择最佳入场时间。',
        minute_consistency(groups),
        '[逐组分钟列](minute_summary.csv) · [按纽约时点](minute_factors.csv) · [分钟与共同参照逐年结果](followup_years.csv)',
        '## 证据边界',
        '复核钟点从纽约 10:00 到 15:30，提前收市日缩短。分钟状态只用复核前已结束的 K 线。'
        '日频从次日开盘到第 5 日收盘，分钟复核按对应时点的执行价另算。常规和高成本换股分别用 12、44 个基点，'
        '对照各自按 5 个交易日前的首选计换股。5 日目标重叠，同一日的多个时点先汇总，不能直接年化。'
        'IGV 缺 2025 年 12 月补充分钟档。既往登记 311 曾显示两项超截止日的 ASML 公告日期，未用于历史可知性或模型输入。',
        '原九路和整套分钟对照沿用原单侧下限。新增结果取按交易日同步的 5、20、40 日移动区块，各 2,000 次，'
        '使用组内同模型各字段或同类输出各算法的双侧 95% 校正区间外包络。十路复核按本组 25 项比较校正。'
        '样本要求为至少 120 个配对日，两个年份各 40 日，净差还要求至少 30 个改选日。'
        '有限重抽样使极端分位数不稳定。区间不覆盖跨组搜索、历史方案选择和反复试验。'
        '没有独立测试、完整执行账本、最低实测资金或税后回报。当前无建议使用金额。',
        f"已完成的组中，科技专用模型复现 {replay['technology']:,} 次，分钟修正树复现 {replay['minute']:,} 次。"
        '科技组成分的分钟复核因内存暂停后续算，次数仅计完整组，已核验的组没有重复计算。'
        f"对历史已存预测的核对最大绝对差为 {replay['gap']:.3g}。复现未发布新模型或改动原预测。"
        '完整性见[输入与数量](index.json)和[文件回执](receipt.json)。'])+'\n'


def render(obj,groups,meta):
    source=signed_reference(obj)
    supplemental(obj.ctx,groups)
    for n in source.mapping:
        check_strict(source,n,groups[n])
    primary=original_rows(obj,groups)
    meta['daily_rows']=primary['rows']
    meta['daily']=obj.prior.uid
    meta['references']=source.uid
    meta['studies'][refs.PART]=dict(key=source.uid,proof=storage.digest(source.summary),groups=len(source.mapping))
    sheets=extra_tables(groups)
    meta['sheets']={k:n for k,(_,n) in sheets.items()}
    meta['rows']['robust']=meta['sheets']['common_controls.csv']
    meta['rows']['annual']=sum(len(z['annual']) for z in groups.values())
    files={k:payload for k,(payload,_) in sheets.items()}
    files['report.md']=contents(obj,groups,meta).encode('utf-8')
    files['review.html']=view.render(groups,meta)
    return files


def source(ctx):
    prior=brief.source(ctx)
    extra=refs.design(ctx,prior)
    extra.summary=parent.verify(extra)
    proof=dict(daily=pub.require(prior),contrasts=storage.digest(extra.summary))
    obj=pub.source(ctx,'report',SOURCES,prior=proof)
    obj.prior=prior
    obj.references=extra
    return obj


def run(ctx,verify_only):
    return pub.publish(source(ctx),render,verify_only)
