"""Signed daily evidence supplement, including tech holdings and context timing."""
import argparse
from collections import defaultdict
from statistics import median

from . import (pipeline,t3_long_inputs as li,t3_long_report as original,t3_long_tables as base,
    t3_long_explanation as words,t3_signal_archive as archive,t3_signal_guide as guide,t3_signal_study as parent,
    t3_signal_publication as pub,t3_signal_tables as tabs)
from .t3_signal_archive import find

GRID=words.grid
LABELS=('一级行业','主题并集','ETF成分组')
RANKS=('AB34','industry','extra','mlp','pairwise','lambdamart','Pool2Learned_relative')
METHODS=('34 列等权','行业或同行模型','极端随机树','MLP','成对排序','LambdaMART','模型池二学习权重')


def tick(z):
    return z['groups'][0]


def fmt(n,k=2,signed=True):
    if n is None:
        return '—'
    if abs(n)<.5*10**(-k):
        return f'{0:.{k}f}'
    return f'{n:+.{k}f}' if signed else f'{n:.{k}f}'


def direction(rows,key):
    v=[r[key] for r in rows if r.get(key) is not None]
    return (sum(x>0 for x in v),len(v),median(v) if v else None)


def stats(rows,key):
    a,b,c=direction(rows,key)
    return (str(a)+'/'+str(b) if b else '—',c)


def tag(n):
    return (guide.THEMES[n] if n in guide.THEMES else
        (guide.base.NAMES[n]+' '+n if n in guide.SECTORS else n.removeprefix('fund_')))


def table(groups,kind):
    matrix=[]
    for m,name in zip(RANKS,METHODS,strict=True):
        row=[name]
        for scope in kind:
            eligible=[find(z['common'],arm=m,reference='AB8') for z in groups.values() if tick(z)['kind']==scope]
            pos,num,med=direction(eligible,'high')
            trusted=sum((x.get('floor') or 0)>0 for x in eligible)
            row+=[str(pos)+'/'+str(num) if num else None,fmt(med),trusted]
        matrix.append(row)
    return matrix


def cohort_summary(groups):
    buckets=defaultdict(list)
    for z in groups.values():
        group=tick(z)['kind']
        for k,fields in [('factors',('arm','field','title')),('selections',('branch','arm','reference')),
                         ('probabilities',('channel','arm','reference')),('context_lags',('arm','field','lag'))]:
            for r in z[k]:
                ident=tuple(r[f] for f in fields)
                buckets[group,k,*ident].append(r)
    for key,rows in buckets.items():
        layer,table,*meta=key
        loss={'factors':'mae','selections':'mae_gain','context_lags':'mae','probabilities':'brier_gain'}[table]
        fmtloss='Brier' if table=='probabilities' else 'MAE'
        low='lo' if table=='probabilities' else 'mae_lo'
        upp='hi' if table=='probabilities' else 'mae_hi'
        count=lambda name,which:sum((r.get(name) or 0)*which>0 for r in rows)
        earn=direction(rows,'high')
        yield [layer,table,*meta,len(rows),*direction(rows,'ic'),fmtloss,*direction(rows,loss),
               count(low,1),count(upp,-1),*earn,
               *([count('lo',1),count('hi',-1)] if table!='probabilities' else [None,None])]


def compare_inputs(groups):
    xlk=groups['XLK']
    sample=[z for n,z in groups.items() if n in parent.plan.PRIMARY]
    rows=[]
    for r in xlk['factors']:
        if r['arm']!='AB34':
            continue
        related=[find(v['factors'],arm='AB34',field=r['field']) for v in sample]
        a,_=stats(related,'mae')
        b,_=stats(related,'high')
        rows.append([r['number'],r['title'],fmt(r['ic'],3),fmt(r['mae']),fmt(r['high']),
            f"[{fmt(r['lo'])}, {fmt(r['hi'])}]",r['status'],a,b])
    if len(rows)!=34:
        raise ValueError('Missing technology column')
    return GRID('序 34列逐项 科技IC 误差改善 净差 净差区间 科技证据 六行业误差正 六行业净差正',rows)


def supporting(groups):
    rows=[]
    for name,z in groups.items():
        if name not in guide.SECTORS:
            continue
        r=tick(z)
        a=find(z['selections'],arm='J',channel='models')
        x=find(z['probabilities'],arm='C_logistic',reference='logistic',channel='models')
        y=find(z['probabilities'],arm='C_gam',reference='gam',channel='models')
        rows.append([tag(name),guide.industry(name),r['paired'],fmt(r['gain']),fmt(r['h32']),fmt(r['h34']),
                     fmt(a.get('high')),fmt(x.get('brier_gain'),5),fmt(y.get('brier_gain'),5)])
    return GRID('行业 专属算法 九路结果日 34对8 直方32对8 直方34对32 专属对34 逻辑校准 GAM校准',rows)


def securities(groups):
    rows=[]
    for name,z in groups.items():
        if name in guide.SECTORS:
            continue
        q=tick(z)
        result=q['paired']
        top=sorted([r for r in z['positions'] if r['gross8'] is not None],key=lambda r:-r['gross8'])
        lead=top[0] if top and top[0]['gross8']>0 else None
        title=tag(name)
        if name in guide.THEMES:
            title='**'+title+'**'
        rows.append([title,q['anchor'],q['assets'],q['slots'],result,fmt(q['gain']),fmt(q['vsrs']),
             fmt(q['after']),fmt(q['peer']),fmt(q['minute']),
             (lead['ticker'] or lead['asset'])+' '+fmt(lead['gross8']) if lead else None])
    return GRID('分组 主题锚 证券数 共同日 结果日 34对8 34对强弱 剔除后 14对5 分钟修正 对8首位毛贡献',rows)


def semi(groups):
    rows=[]
    for n,z in groups.items():
        if z['parent']!='semiconductors' or not n.startswith('fund_'):
            continue
        q=tick(z)
        r=find(z['effects'],拆分项='scores')
        levels=[find(z['levels'],比较=a) for a in ('union','restricted','fund')]
        rows.append([tag(n),r['结果日'],*[fmt(v['高成本净差']) for v in levels],
            fmt(q['slate']),fmt(q['score']),q['top'],fmt(q['before']),fmt(q['after'])])
    return GRID('组 归因日 并集 限股票 单基金 候选贡献 评分贡献 对强弱首位 剔除前 剔除后',rows)


def threshold(z,represent):
    r=sorted((r for r in z['factors'] if r['arm']==represent and r['mode']!='标记与值联动' and
         r['status'] in ('误差改善','净差区间全正')),key=lambda a:-(a['mae'] or 0))
    return '、'.join(a['title'] for a in r) or '无'


def methods(groups):
    rows=[]
    for n,z in groups.items():
        for r in z['selections']:
            if r['channel']!='models' or r['status']!='区间全正':
                continue
            rows.append([tag(n),r['label'],r['arm'],r['reference'],r['days'],r['changed'],
                          fmt(r['high']),fmt(r['lo']),fmt(r['hi']),f"{r['good']}/{r['years']}"])
    return GRID('分组 方法 代码 比较基准 结果日 不同日 净差 下界 上界 正年',rows) if rows else '无满足描述条件的组合。'


def specialist(groups):
    selected=[]
    z=groups['XLK']
    for name in ('Tech_soxx_pairwise','Tech_compact_pairwise','Tech_compact_elastic_net','Tech_compact_shallow_gbr',
                 'Tech_rolling_pairwise','Tech_shrinkage_pairwise','Tech_dcc_pairwise'):
        for k in ('soxx','xsd','igv','all','correlation'):
            r=find(z['context_lags'],arm=name,field=k,lag=20)
            if not r:
                continue
            u=find(z['context_lags'],arm=name,field=k,lag=5)
            selected.append([r['label'],r['title'],fmt(u['high']),fmt(r['high']),fmt(r['mae']),r['high_days'],
                             r['changed'],fmt(r['lo']),fmt(r['hi'])])
    return GRID('科技模型 变更项 对旧5日净差 对旧20日净差 误差改善 结果日 改选日 下界 上界',selected)


def contents(obj,groups,meta):
    daily=meta['rows']
    tech=groups['XLK']
    paths=[original.link(obj.root,obj.jobs['daily-'+s].folder/'report.md') for s in ('sector','themes')]
    first='六个主行业有完整算法对照。日常消费只恢复短窗岭回归，与 20 日强弱比较。能源、公用事业没有加入。'
    r=find(tech['selections'],channel='models',arm='mlp')
    y=find(tech['factors'],arm='AB34',field='signal_realized_change')
    h=meta['reproduction']
    return '\n\n'.join([
        '# T3 个股研究  ·  日频特征、算法与科技 ETF 归因',
        '比较各组候选方法、对照及共同可评分范围。',
        '只使用 2013-08-16 至 2025-12-23 已暴露的开发决策日，按实际数据可用性分组起算。'
        '收盘后决策，次日开盘至第 5 个交易日收盘，每 20 日向前滚动。训练、变换、选列及校准只使用当折前已成熟信息。'
        '已完成 K 线按市场时间作历史代理，持仓按当时公开证据对齐。无 2026 年观测、目标、测试或 MOOMOO 输入。'
        '表内收益或误差按基点计，100 个基点等于 1 个百分点。5 日窗口重叠，不能求和或直接年化。'
        '净差为首选股相对参照的平均差，常规及高成本按 12 和 44 个基点、各自与 5 个交易日前首选比较。'
        '无成交账本、税后净值或最低实测资金。当前无建议使用金额。',
        '## 一　单列对排序、误差和首选股的影响',
        f"科技行业 34 列中，误差或选股有组内改善证据的原始量包括{threshold(tech,'AB34')}。"
        f"误差差值为 {fmt(y['mae'])}，分组差值为 {fmt(y['high'])}，区间为 {fmt(y['lo'])} 至 {fmt(y['hi'])}。",
        '下表列满科技 34 列。IC 为同日个股排序与未来超额收益排序的 Spearman 相关，负值可表示反转。'
        '在冻结模型内，同日同候选不看结果，沿固定随机顺序正反各轮换一次，比较原值与打乱后的输出。两只股票时两个方向重复。'
        '误差改善等于打乱后的绝对误差减原误差，净差为原首选减打乱后的首选。相关列可相互替代，本检验不能代替删列重训。'
        '34 列含 21 个值与 13 个可得性标记。原始量只在有值者中互换，标记行则带数值一起变动。标记列 IC 单测标记，联动净差不能算成第二条信号。',
        compare_inputs(groups),
        f"共 {daily['factors']:,} 条日频及背景字段记录。[逐列明细](factors.csv)含基础 8 项、增强 34 列、旧版 32 项、行业专属、"
        '个股 5 项、主题 10 项、同行 14 项及独立背景变量。背景列仅作直接 IC 时不推断模型边际贡献。'
        '无同日差异、缺结果、未改变首选和区间跨零分别标注。[分层汇总](summary.csv)按同名输入分组，每组等权，正向组数包括微小正值。',
        '## 二　算法比较',
        first+' 下面固定九种方法都能打分的股票，先选出各自第一名，按原日历计换股成本，再取九个首选均有结果的日子。'
        '每列依次为胜过 8 项的组数、组间净差中位数、原研究 15 项组内比较校正后最低下限大于零的组数。'
        '同一股票可以进入不同基金，组数不能解释为独立样本数。',
        GRID('对8项等权 行业正 行业中位 过线 主题正 主题中位 过线 基金正 基金中位 过线',table(groups,LABELS)),
        supporting(groups),
        '直方图树 8、32、34 使用三路共同输入和共同结果。行业专属对 34 按两路交集，日常消费此格按 20 日强弱。'
        '逻辑和 GAM 为校准前 Brier 减校准后 Brier，正值为概率更准。'
        f"对应误差差值为 {fmt(r['mae_gain'])}。",
        '### 需复核的局部结果',
        '以下按原输入模型相对行业 34 列、主题 14 项岭回归或日常消费相对强弱的成对结果。按本组该输出族校正后，'
        '区间全正且结果日不少于 120、首选不同不少于 30 日、至少两年各有 40 个结果日。数字基础设施与 DTCR 会有相同样本。'
        '这张表按事后结果筛选，组间、不同输入与历次试验未统一校正，不能用作独立检验。',
        methods(groups),
        f"[逐算法选股](selections.csv)共 {daily['selections']:,} 条可排序输出记录（含无可用结果的组合），"
        f"[三分类](probabilities.csv)共 {daily['probabilities']:,} 条。排序分数无收益单位，方向以 Brier、命中和分箱误差检查。"
        '[风险与分布](diagnostics.csv)中分位损失、CRPS 越低越好，中央区间目标覆盖率为 80%。'
        '[全输出与覆盖](outputs.csv)保留原始分类分数、风险辅助值和缺失。仅辅助输出不单独推断经济收益。'
        '[九路同样本](common.csv)与[逐年分项](annual.csv)可核对区间是否依赖单一年份。',
        '## 三　科技 ETF 在 XLK 预测中提供了什么',
        '历史分组按当时可得的资料与共同结果日比较。',
        specialist(groups),
        '[每只 ETF、期限及主题锚的滞后分解](context_lags.csv)还包括 5 日和 20 日时效差异。'
        '主题组和单基金组使用所属主题锚，滞后检验保持个股、同行及其他背景不变。',
        '## 四　九个科技主题和 27 个基金成分组',
        '仅使用当时已披露持仓与当期 13F 候选、科技行业及行情资格的交集，前 200 名可参与日频拟合，前 150 名可进入评分。'
        '证券数是历史期间出现过的合格证券数。补证但不满足原行业资格的证券隔离。单基金组仍用主题锚。'
        '旧 8、32、34 列在细分组取上一个连续收盘的可用行业特征，要求同行输入也完整。'
        '5、10、14 项按原主题时点构造。结果衡量基金成分内的个股排序，不是 ETF 本身收益或未来持仓。',
        '“剔除后”对应 34 列相对强弱，事后剔除该项最大贡献股后重新选股，样本会变。'
        '14 对 5 为 5、10、14 项共同结果的岭回归比较。分钟修正来自原先同钟点 34 列累计量修正对照。'
        '后二者有各自的共同日。末列按 34 对 8 的不同首选计算正向毛贡献，除以全部九路结果日。',
        securities(groups),
        '### 半导体的候选与评分拆分',
        '先在主题并集选股，再固定评分仅限该基金与并集的共同股票，最后在同一交集换成基金模型。'
        '三列均为各自 34 对 8 的高成本净差，取六个首选都有结果的日子。候选贡献和评分贡献为相邻两列的变化。'
        '末三列另用九路样本做强弱基准的集中度压力检验，两类比较的分母不同。',
        semi(groups),
        '结合各组的样本范围和区间解读差值。',
        '[全组比较](groups.csv) · [逐股贡献、入围和首选次数](positions.csv) · '
        f'[行业原报告]({paths[0]}) · [主题及基金原报告]({paths[1]}) · [回执](receipt.json)',
        '## 证据范围',
        '新检验采用按交易日同步的 5、20、40 日移动区块、各 2,000 次，取三个双侧 95% 区间的外包络。'
        '在组内按固定模型的字段或同一输入分支的算法及同一指标做 Bonferroni 校正。每年最少 40 日才统计正年。'
        '组合多时尾部分位数由很少的重抽样决定。原九路对照和原分钟研究继续使用各自的一侧校正下限。'
        '该组内证据不控制所有主题、窗口和历史探索。不要把部分类别胜率解释为未来胜率。',
        f"复现科技背景专用历史模型 {h['technology']:,} 次，核对现有折外预测，复现与日频置换基准最大差 {h['gap']:.3g}。"
        '复现没有新增候选或更改原预测。IGV 缺 2025 年 12 月补充分钟档。早期登记 311 曾显示两项超截止公告日期，'
        '未被用作 ASML 历史可得证据或模型信息。尚不具备严格时点与账户验收条件。'])+'\n'


def render(obj,groups,meta):
    rows=tabs.export(groups)
    del rows['minute_factors.csv']
    rows['summary.csv']=base.table('层级 类别 方案或分支 字段或方法 含义或参照或滞后 组数 IC正组 IC组 IC中位 误差指标 '
            '误差正组 误差组 误差改善中位 误差区间全正组 误差区间全负组 净差正组 净差组 净差中位 净差区间全正组 净差区间全负组',
            cohort_summary(groups))
    meta['sheets']={k:v for k,(_,v) in rows.items()}
    files={k:b for k,(b,_) in rows.items()}
    files['report.md']=contents(obj,groups,meta).encode('utf-8')
    return files


def source(ctx):
    return pub.source(ctx,'daily',[__file__])


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('run','verify'))
    for key in ('cash-supplement','industry','early','continuous-report','history-report'):
        p.add_argument('--'+key,type=li.digest_key,required=True)
    a=p.parse_args(argv)
    return pub.publish(source(parent.inputs(pipeline.LAYOUT,a)),render,a.action=='verify')


if __name__=='__main__':
    main()
