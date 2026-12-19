"""Direct tabulations of the registered evaluations. No training or model selection."""
from collections import Counter
import csv
from io import StringIO
import json
from math import isclose, isfinite

from . import t3_sector_plan as plan

NAMES={'XLK':'科技','XLF':'金融','XLY':'可选消费','XLP':'日常消费','XLV':'医疗','XLI':'工业','XLC':'通信'}
TITLES={'standard':'原区间一级行业','sector':'长区间一级行业','themes':'科技主题及成分组'}
BRANCHES=('compare-sector','compare-themes','steps-themes','same-sector','same-themes','funds-themes','numerics-sector','iterations-sector','models-standard','models-sector','models-themes','recovery-themes',
          'intraday-sector','intraday-themes')


def cell(v):
    if v is None:
        return ''
    if isinstance(v,float):
        if not isfinite(v):
            raise ValueError('Nonfinite report metric')
        return format(v,'.12g')
    if isinstance(v,(list,dict,tuple)):
        return json.dumps(v,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
    if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')):
        return "'"+v
    return v


def table(header,rows):
    buf=StringIO(newline='')
    header=header.split()
    out=csv.writer(buf,lineterminator='\n')
    out.writerow(header)
    n=0
    for row in rows:
        if len(row)!=len(header):
            raise ValueError('Invalid row width '+str(header[:4])+' '+str((len(row),len(header))))
        out.writerow(list(map(cell,row)))
        n+=1
    return buf.getvalue().encode('utf-8-sig'),n


def lower(row):
    d=row.get('lower',{})
    return [d.get(str(i)) for i in (5,20,40)]


def brief(r):
    err,top=r.get('error',{}),r.get('top',{})
    choices=top.get('ranking',{})
    return [err.get('rows'),err.get('days'),err.get('candidate_mae'),err.get('reference_mae'),err.get('gain'),
            *lower(err),top.get('possible'),top.get('slots'),top.get('missing'),top.get('days'),
            top.get('different'),top.get('first'),top.get('last'),top.get('gross'),top.get('normal'),
            top.get('high'),*lower(top),top.get('family_size'),choices.get('J',{}).get('rank_ic'),
            choices.get('control',{}).get('rank_ic')]


BRIEF=('误差行数 误差日数 候选MAE 基准MAE 误差改善 误差下限5 误差下限20 误差下限40 '
       '可排序日 共同选股日 结果缺失日 结果配对日 首选不同日 首个共同决策 末个共同决策 毛差 常规净差 高成本净差 '
       '净差下限5 净差下限20 净差下限40 同比较组数 候选RankIC 基准RankIC')


def components(top):
    """Amounts are daily gross bp on the paired denominator. Two signs can occur on one switch."""
    a=top.get('attribution',{})
    contributions=a.get('all',{}).get('gross_contributions',{})
    days=top.get('days')
    if not days or not contributions:
        return [None]*4
    amounts=[contributions[k]['sum_bps']/days*w for k,w in
             [('more_earned',1),('less_earned',-1),('loss_avoided',1),('more_lost',-1)]]
    if not isclose(sum(amounts),top['gross'],abs_tol=1.e-7):
        raise ValueError('Daily switch decomposition does not add up')
    return amounts


def stable(top):
    a=top.get('attribution',{})
    lo=a.get('leave_top_out') or {}
    years=[v['high'] for v in a.get('leave_year_out',{}).values() if v.get('high') is not None]
    phases=[v['high'] for v in a.get('phases',{}).values() if v.get('high') is not None]
    return [a.get('most_contributing'),lo.get('days'),lo.get('high'),min(years,default=None),
            max(years,default=None),len(phases),sum(v>0 for v in phases),
            a.get('volatility_matched',{}).get('high')]


def reason_counts(name,cv):
    counts=Counter()
    details=[]
    for reason,n in sorted(cv['main_missing_reasons'].items()):
        family,_,payload=reason.partition(': ')
        code,day='',''
        if family=='missing point-in-time price' and payload.count('/')==1:
            code,day=payload.split('/')
        if not isinstance(n,int) or n<0:
            raise ValueError('Invalid coverage tally')
        counts[family]+=n
        details.append([name,family,code,day,n,reason])
    if sum(counts.values())!=cv['rows']:
        raise ValueError('Coverage not reconciled')
    return dict(counts),details


def daily(groups):
    reasons=[]
    compare=[]; attribution=[]; periods=[]; features=[]; coverage=[]; splits=[]; shadows=[]
    for name,g in groups.items():
        cv=g['coverage']
        counts,items=reason_counts(name,cv)
        reasons.extend(items)
        coverage.append([name,*[cv.get(k) for k in ('target','first','last','fit_pool','days','rows','eligible_slots',
                      'own','relative','excluded_shadow')],counts])
        for label,r in g['contrasts'].items():
            t=r['top']
            compare.append([name,label,*brief(r)])
            if 'attribution' in t:
                a=t['attribution']
                attribution.append([name,label,t['days'],t['different'],*components(t),t['gross'],t['high'],
                    a['changed']['mean_delta_bps'],*stable(t)])
                for kind in ('years','leave_year_out','regimes_ex_post','phases'):
                    for sub,x in a[kind].items():
                        periods.append([name,label,kind,sub,x['days'],x['different'],x['gross'],x['normal'],x['high']])
            if 'decomposition' in t:
                d=t['decomposition']
                splits.append([name,cv['target'],label,*[d.get(k) for k in ('rows','stock_minus_fund',
                                                                  'fund_minus_parent','stock_minus_parent')]])
        if 'selection' in g:
            selected=g['selection']
            last=selected['terminal']
            for factor in dict.fromkeys([*plan.ENHANCED,*last.get('plus_names',[])]):
                features.append([name,factor,int(factor in plan.ENHANCED),selected['outer_counts'].get(factor,0),
                  selected['outer_combined'].get(factor,0),int(factor in last.get('selected',[])),
                  int(factor in last.get('plus_names',[]))])
        for asset,c in g.get('supplemental',{}).items():
            shadows.append([name,asset,*[c[k] for k in ('identified','eligible','features','scored','observed')]])
    return {
        'coverage':table('组别 基准 起始 末日 训练候选 评分日 评分候选 至少两名 自身标签 相对标签 隔离补证 候选原因',coverage),
        'reasons':table('组别 状态或原因 原证券标识 缺行情日期 评分候选行 原始记录',reasons),
        'daily':table('组别 候选减基准 '+BRIEF,compare),
        'attribution':table('组别 比较 配对日 不同日 多赚 少赚 避免损失 多亏 毛差 高成本净差 不同日毛差 '
            '贡献最多证券 去除后配对日 去除后净差 逐年剔除最小净差 逐年剔除最大净差 有效相位 正相位 波动可比净差',attribution),
        'periods':table('组别 比较 分层 分组 配对日 首选不同 毛差 常规净差 高成本净差',periods),
        'features':table('组别 列名 属于增强34 逐折入选次数 逐折组合入选次数 期末入选12 期末行业组合',features),
        **({'anchor':table('组别 基准 对比 样本 个股减主题 主题减XLK 个股减XLK',splits),
            'supplemental':table('组别 证券标识 识别行 具备评分资格 特征齐全 有预测 有预测及标签',shadows)} if splits else {})}


def intraday(groups):
    clocks=[]; totals=[]; observations=[]; yearly=[]
    for name,g in groups.items():
        for key,v in g['paired'].items():
            totals.append([name,g['anchor'],key,v['days'],v['clock_days'],v['mean'],*lower(v),v.get('family_size')])
            for year,s in v['years'].items():
                yearly.append([name,key,year,s['days'],s['mean']])
        for minute,slot in sorted(g['slots'].items(),key=lambda kv:int(kv[0])):
            c=slot['coverage']
            at=570+int(minute)
            label=f'{at//60:02d}:{at%60:02d}'
            observations.append([name,label,*[c[k] for k in ('possible','removed_before_score','forward','target',
              'minute','matched','complete_path','last_print_age_at_most_one','reasons')],
              slot.get('native_parity'),slot.get('warnings')])
            for key,r in slot['contrasts'].items():
                dense=r.get('dense_error',{})
                clocks.append([name,label,key,dense.get('rows'),dense.get('gain'),*brief(r)])
    return {'review':table('组别 基准 比较及指标 共同日 有效日及时点 平均改善 下限5 下限20 下限40 同比较组数',totals),
            'review_years':table('组别 比较及指标 年 共同日 平均改善',yearly),
            'clock':table('组别 纽约时间 比较 完整分钟样本 完整分钟误差改善 '+BRIEF,clocks),
            'clock_coverage':table('组别 纽约时间 初始候选 事前排除 向前候选 有标签 有分钟 有分钟及标签 完整分钟及标签 '
                '最近成交滞后至多一分钟 原因 旧版时点核对 告警',observations)}


def models(groups):
    forecasts=[]; scores=[]; selection=[]; diag=[]; changes=[]
    for name,g in groups.items():
        for branch,v in g['audit'].items():
            missing=Counter()
            for arm in v['missing'].values():
                missing.update(arm)
            diag.append([name,branch,v['fits'],v['terminal'],v['warnings'],dict(missing),v['manifest']])
        for origin in ('models','full'):
            if origin not in g:
                continue
            info=g[origin]
            for k,c in info['coverage'].items():
                p=info['points'].get(k,{})
                pair=p.get('paired',{})
                forecasts.append([name,origin,k,c['unit'],info['eligible']['rows'],c['scored'],c['shadow'],
                   *[p.get(x) for x in ('rows','days','first','last','mae','bias','rmse','versus')],
                   pair.get('rows'),pair.get('gain')])
            for kind in ('probabilities','tail','quantile','intervals','dispersion','fallback','comparisons'):
                for k,r in info[kind].items():
                    cal=r.get('confidence',r.get('calibration',{}))
                    scores.append([name,origin,kind,k,*[r.get(x) for x in ('rows','days','reference_rows','brier',
                       'brier_gain','logloss','hit')],*[cal.get(x) for x in ('expected','observed','ece')],
                       *[r.get(x) for x in ('q','pinball','covered','width','crossed','crps','crps_gain',
                              'coverage80','gain','mean','nonzero','ones')]])
            for kind in ('selection','actions'):
                for k,r in info[kind].items():
                    selection.append([name,origin,kind,k,r.get('decisions'),r.get('switches_issued'),r.get('alarms'),
                                      r.get('gap_mae'),*brief(dict(top=r))])
        for k,r in g.get('difference',{}).items():
            p=r.get('probability',{})
            changes.append([name,k,p.get('reference_rows'),p.get('brier_gain'),*brief(r)])
    return {
        'forecasts':table('组别 特征组 方法 量纲 具备资格 预测数 补证另列 有标签行数 有标签日数 起始 末日 MAE 偏差 RMSE 基准 共同误差行数 共同误差改善',forecasts),
        'diagnostics':table('组别 特征组 指标族 方法 行数 日数 基准共同行 Brier Brier改善 对数损失 命中率 预测均值 实际均值 分箱绝对误差 '
                '分位点 分位损失 覆盖率 区间宽 区间交叉 CRPS CRPS改善 中央八成覆盖率 误差改善 均值 非零数 触发数',scores),
        'selection':table('组别 特征组 类型 方法 决定数 触发换股 风险提示 差额MAE '+BRIEF,selection),
        'audit':table('组别 分支 估计器数 期末支持 告警 分输出合计缺失原因 回执摘要',diag),
        **({'expanded':table('组别 方法 方向共同行 Brier改善 '+BRIEF,changes)} if changes else {})}


def same(groups):
    metrics=[];periods=[]
    for n,g in groups.items():
        for label,record in g['delta'].items():
            arm,baseline=label.split('-')
            rank=g['ranks'].get(arm,{})
            metrics.append([n,g['target'],arm,baseline,g['possible'],g['days'],g['names'],g['missing'],g['paired'],
               g['first'],g['last'],record['different'],record['gross'],record['normal'],record['high'],
               *lower(record),record.get('family_size'),rank.get('rank_ic_days'),rank.get('rank_ic'),
               rank.get('first_own_bp'),rank.get('first_excess_bp'),rank.get('first_loss_rate'),rank.get('spread_bp')])
            for freq in ('years','phases'):
                for sub,r in record[freq].items():
                    periods.append([n,label,freq,sub,r['days'],r['different'],r['gross'],r['normal'],r['high']])
    return {'matched':table('组别 行业基准 候选 参照 可排名日 九路共同日 九路共同行 缺失结果日 '
               '共同结果日 首个共同日 末个共同日 不同日 毛差 常规净差 高成本净差 下限5 下限20 下限40 '
               '本组比较数 RankIC日 RankIC 首选自身 首选超额 首选亏损率 首末超额差',metrics),
            'periods':table('组别 对照 分期类别 分层 日期数 不同日 毛差 常规净差 高成本净差',periods)}


def numerics(groups):
    checks=[]
    for n,g in groups.items():
        for arm,v in g.items():
            checks.append([n,arm,*[v[k] for k in ('folds','scalers','warning_folds','sqrt_warning_folds',
                'negative_folds','negative_variance','minimum_variance','convergence_warning_folds','at_limit',
                'terminal_limit','compared_rows','compared_values','max_abs_gap')]])
    return {'checks':table('组别 方法 总计折数 含模型折数 告警折数 平方根告警折数 微小负方差折数 负方差列次 '
             '方差负值下界 收敛告警折数 达到上限折数 期末达到上限 重现行数 重现数值数 最大绝对差',checks)}


def iterations(groups):
    changes=[]
    scores=[]
    for n,g in groups.items():
        for label,log in g['log'].items():
            changes.append([n,label,*[log[k] for k in ('original','triggered','limit','max_steps',
                    'at_limit','terminal_retry','terminal_capped','updated_rows')]])
        risk,prior=g['direction'],g['prior']
        scores.append([n,*brief(g),risk['rows'],risk.get('brier'),prior.get('brier'),risk.get('brier_gain'),
                          risk.get('logloss'),prior.get('logloss')])
    return {'limits':table('组别 方法 原拟合数 重训数 新上限 实际最大步数 再次触顶数 期末重训 期末再触顶 更新预测行',changes),
            'effects':table('组别 '+BRIEF+' 分类行数 新Brier 原Brier Brier改善 新LogLoss 原LogLoss',scores)}


def steps(groups):
    data=[]
    for n,g in groups.items():
        for pair,v in g['delta'].items():
            check=g['removed'] or g
            alt=check['delta'][pair]
            data.append([n,g['anchor'],pair,g['days'],g['paired'],g['missing'],g['first_result'],g['last_result'],
                v['different'],v['gross'],v['normal'],v['high'],*lower(v),v['family_size'],
                v['years'],v['phase'],g['exposures'],check['days'],check['paired'],alt['gross'],alt['high']])
    return {'common':table('分组 主题基准 对照 决策日 共同结果日 结果缺失日 首个共同结果日 末个共同结果日 '
          '首选不同日 毛差 常规净差 高成本净差 下限5 下限20 下限40 同组比较数 分年净差 五个起点净差 '
          'NVDA可选日 剔除后决策日 剔除后结果日 剔除后毛差 剔除后高成本净差',data)}


def recovery(groups):
    checks={n:g['verification'] for n,g in groups.items()}
    proof=[[n,k,c['replication_gap'],c['terminal_gap']] for n,g in checks.items() for k,c in g.items()]
    return dict(**iterations(groups),**numerics(checks),
         equality=table('组别 方法 原版与重现预测最大差值 期末参数最大差值',proof))


def build(name,groups):
    if name not in BRANCHES:
        raise ValueError('Unregistered results')
    if name=='funds-themes':
        from . import t3_long_fund_tables
        return t3_long_fund_tables.summary(groups)
    writer={'recovery':recovery,'steps':steps,'compare':daily,'models':models,'intraday':intraday,'same':same,'numerics':numerics,'iterations':iterations}[name.split('-')[0]]
    return {name+'_'+suffix+'.csv':value for suffix,value in writer(groups).items()}
