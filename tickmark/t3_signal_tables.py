"""Typed, auditable summaries of feature and method comparisons, preserving missing observations."""

from . import storage,t3_long_tables as tables,t3_signal_guide as guide,t3_signal_study as parent
from .layout import safe_child

DEFINITIONS={}
def define(name,cols,headers):
    pairs=dict(zip(cols.split(),headers.split(),strict=True))
    if len(pairs)!=len(cols.split()) or len(pairs)!=len(set(pairs.values())):
        raise ValueError('Duplicate output field '+name)
    DEFINITIONS[name]=pairs


define('factors',
 'kind arm label number field title mode status raw_ic raw_days observed_rows ic ic_days ic_lo ic_hi residual_ic '
 'mae mae_days mae_lo mae_hi mae_good mae_total gross normal high high_days lo hi good years flip changed moved scores features realized unique',
 '频率 方法 方法说明 列号 字段 中文含义 检验方式 证据 全部可用IC 原始IC日 有值含标签行 折外IC 折外IC日 IC下界 IC上界 残差IC '
 '误差改善 误差日 误差下界 误差上界 误差正年 误差有效年 毛差 常规净差 高成本净差 净差日 净差下界 净差上界 净差正年 有效年 改选比例 改选涉及日 改分行 评分行 输入行 已实现行 原始不同值数')
define('selections',
 'channel arm label unit branch reference status eligible scored paired_rows possible slots days changed first last gross normal '
 'high lo hi good years first_excess first_excess_days base_excess own ic ic_days mae_reference mae_rows mae ref_mae mae_gain mae_lo mae_hi size',
 '输入 方法 中文说明 输出量纲 训练分支 排序参照 净差证据 合格行 评分行 共同评分行 可排序日 共同决策日 结果日 首选不同日 首个结果日 末个结果日 毛差 常规净差 '
 '高成本净差 下界 上界 正年 有效年 首选超额 超额日 参照超额 首选自身 RankIC IC日 误差参照 误差共同行 MAE 参照MAE 误差改善 误差下界 误差上界 净差校正数')
define('probabilities','channel arm label reference status rows days first last brier brier_gain lo hi logloss hit calibration good years size',
    '输入 方法 中文说明 参照 概率证据 共同样本 结果日 首日 末日 Brier Brier改善 下界 上界 对数损失 命中率 分箱误差 正年 有效年 比较数')
define('annual','kind channel arm field metric year days value',
    '类别 输入 方法 字段 指标 年份 结果日 数值')
define('minute_factors','arm field time rows observed days ic residual_ic mae high flip',
    '方法 字段 纽约时间 评分行 有标签行 结果日 原始目标IC 残差IC 误差改善 高成本净差 改选比例')
define('positions','asset ticker first last eligible shared picks34 picks8 picksRS realized34 realized8 realizedRS gross8 grossRS',
    '证券标识 末个合格日代码 首次合格 末次合格 合格日 共同候选日 首选34 首选8 首选强弱 有结果34 有结果8 有结果强弱 对8毛贡献 对强弱毛贡献')
define('groups','kind label parent anchor assets eligible available ranking_days singles dates first last slots paired lost different '
       'gross normal gain floor vsrs strength h32 h34 peer cut minute minute_days average size top before after score slate total',
       '层级 名称 所属主题 标的基准 候选证券 合格行 有标签行 可排序日 单股日 有候选日 首个共同日 末个共同日 九路共同日 共同结果日 缺结果日 首选不同日 '
       '34对8毛差 34对8常规净差 34对8高成本净差 该净差下限 34对强弱 8对强弱 32对8 34对32 同行14对个股5 去NVDA后14对5 分钟修正净差 分钟结果日 平均候选数 双股日 贡献最大股 去股前34对强弱 去股后34对强弱 评分变化 候选变化 合计变化')
define('outputs','channel arm label branch unit eligible scored shadow rows days first last mae bias rmse',
       '输入 输出 名称 分支 量纲 资格行 评分行 补证行 有标签行 有标签日 开始 结束 MAE 偏差 RMSE')
define('diagnostics','channel kind arm rows days n brier gain logloss hit pred obs ece q pinball cover width cross crps crps_gain coverage80 err mean nz trig',
       '输入 指标族 方法 行数 日数 基准共同行 Brier Brier改善 对数损失 命中率 预测均值 实际均值 分箱绝对误差 分位点 分位损失 覆盖率 区间宽 区间交叉 CRPS CRPS改善 中央八成覆盖率 误差改善 均值 非零数 触发数')
define('common','arm label reference possible slots paired lost different gross normal high floor ic own excess loss spread',
       '方法 方法说明 参照 可排名日 共同决策日 共同结果日 缺失日 不同日 毛差 常规净差 高成本净差 校正下限 RankIC 首选自身 首选超额 首选亏损率 首末超额差')


def pick(v,*fields):
    return {k:v.get(k) for k in fields}


def interval(v,k):
    return v.get(k+'_interval') or [None,None]


def stamp(slot):
    k=570+int(slot)
    return f'{k//60:02d}:{k%60:02d}'


def annual(z,kind,arm,field,key,x,channel=''):
    for y,(n,v) in sorted(x.items()):
        if n:
            if int(y)>=2026:
                raise ValueError('Unexpected report year')
            z['annual'].append(dict(kind=kind,channel=channel,arm=arm,field=field,metric=key,
                                   year=y,days=n,value=v))
    v=guide.years(x)
    return sum(m>0 for m in v),len(v)


def factors(z,n,kind,arm,r):
    if r.get('gap',0)>1.e-10:
        raise ValueError('Prediction mismatch')
    for j,f in enumerate(r['fields'],1):
        name=f['field']
        a,b=interval(f,'high')
        c,d=interval(f,'mae')
        e,h=interval(f,'ic')
        ma,ma_total=annual(z,'特征',arm,name,'误差改善',f.get('mae_years',{}))
        yes,total=annual(z,'特征',arm,name,'高成本净差',f.get('high_years',{}))
        annual(z,'特征',arm,name,'IC',f.get('ic_years',{}))
        row=pick(f,'raw_ic','raw_days','observed_rows','ic','ic_days','mae','mae_days','gross','normal',
                     'high','high_days','residual_ic','flip')
        row.update(kind=kind,arm=arm,label=guide.VIEWS[arm]+(' · '+guide.industry(n) if arm=='J' else ''),
             number=j,field=name,title=guide.field(name),mode=guide.MODES[f['mode']],status=guide.feature_status(f),
             lo=a,hi=b,mae_lo=c,mae_hi=d,mae_good=ma,mae_total=ma_total,ic_lo=e,ic_hi=h,good=yes,years=total,
             changed=f.get('affected_days'),moved=f.get('moved_scores'),scores=r.get('rows'),features=r.get('feature_rows'),
             realized=r.get('realized'),unique=f.get('raw_unique'))
        z['factors'].append(row)
        if 'slots' in f:
            for t,w in sorted(f['slots'].items(),key=lambda x:int(x[0])):
                z['minute_factors'].append(dict(arm=arm,field=name,time=stamp(t),**pick(w,
                        'rows','observed','days','ic','residual_ic','mae','high','flip')))


def evaluate(z,n,models,branch,x):
    for name,source in x['selection'].items():
        if branch=='full' and name in ('AB34','AB8','peer'):
            continue
        v=pick(source,*DEFINITIONS['selections'])
        year=source['years']
        lo,hi=ci=interval(source,'high')
        ml,mh=interval(source,'mae_gain')
        good,total=annual(z,'选股',name,'','高成本净差',year,branch)
        status='参照本身' if name==source['reference'] else guide.result(source['days'],year,ci,source['changed'])
        v.update(channel=branch,arm=name,label=guide.method(name,n),lo=lo,hi=hi,mae_lo=ml,mae_hi=mh,
                 status=status,good=good,years=total,size=source.get('high_family'))
        z['selections'].append(v)
    for key,source in x['probabilities'].items():
        v=pick(source,*DEFINITIONS['probabilities'])
        year=source['years']
        name=source['candidate']
        good,total=annual(z,'概率',key,'','Brier改善',year,branch)
        lo,hi=ci=interval(source,'brier_gain')
        status='参照本身' if name==source['reference'] else guide.result(source['days'],year,ci)
        v.update(channel=branch,arm=name,label=guide.method(name,n),status=status,lo=lo,hi=hi,good=good,years=total,
                 size=source.get('brier_gain_family'))
        z['probabilities'].append(v)
    for k,unit in x['units'].items():
        if branch=='full' and k in ('AB34','AB8','peer'):
            continue
        record=models.get((branch,k))
        if record is None and n!='XLP' or record and record['量纲']!=unit:
            raise ValueError('Unregistered unit '+n+' '+k)
        if not record:
            item=x['selection'][k]
            record={'具备资格':item['eligible'],'预测数':item['scored']}
        prop={b:record.get(a) for a,b in zip('具备资格 预测数 补证另列 有标签行数 有标签日数 起始 末日 MAE 偏差 RMSE'.split(),
                                      'eligible scored shadow rows days first last mae bias rmse'.split(),strict=True)}
        z['outputs'].append(dict(channel=branch,arm=k,label=guide.method(k,n),branch=x['branches'][k],unit=unit,**prop))


def run(z,n,daily,minute,methods,hold):
    for part,v in [('日频',daily),('盘中',minute)]:
        if v['anchor']!=daily['anchor']:
            raise ValueError('Different label anchor')
        for a in guide.VIEWS:
            if a in v['methods']:
                factors(z,n,part,a,v['methods'][a])
    if methods['mechanisms']:
        fields=[dict(r,mode='ic',ic=r['mean'],ic_days=r['days'],ic_years=r['years'],observed_rows=r['rows'])
                 for r in methods['mechanisms'].values()]
        factors(z,n,'背景','context',dict(fields=fields))
    models={(r['特征组'],r['方法']):r for r in z.pop('forecasts',[])}
    for branch in guide.CHANNEL:
        if branch in methods:
            evaluate(z,n,models,branch,methods[branch])
    for r in z.pop('detail',[]):
        if r['指标族']!='probabilities':
            v={k:r[h] for k,h in DEFINITIONS['diagnostics'].items() if k!='channel'}
            z['diagnostics'].append(dict(v,channel=r['特征组']))
    if hold:
        if len(hold['roster'])!=daily['assets'] or hold['anchor']!=daily['anchor']:
            raise ValueError('Different security roster')
        for r in hold['roster']:
            x=pick(r,'asset','ticker','first','last','eligible','shared')
            for tag in ('picks','realized'):
                for arm,k in [('J','34'),('AB8','8'),('control','RS')]:
                    x[tag+k]=r[tag][arm]
            z['positions'].append(dict(x,gross8=r['gross']['AB8'],grossRS=r['gross']['rs20']))
        z['stats']=dict(hold['stats'],breadth=hold['breadth'])
    for r in z['matched']:
        small=[r.get('下限'+k) for k in ['5','20','40']]
        v=dict(arm=r['候选'],label=guide.method(r['候选'],n),reference=r['参照'],possible=r['可排名日'],
               slots=r['九路共同日'],paired=r['共同结果日'],lost=r['缺失结果日'],different=r['不同日'],
               gross=r['毛差'],normal=r['常规净差'],high=r['高成本净差'],floor=min(small) if None not in small else None,
               ic=r['RankIC'],own=r['首选自身'],excess=r['首选超额'],loss=r['首选亏损率'],spread=r['首末超额差'])
        z['common'].append(v)
    z['replay']=minute.get('replay',{}).get('count',0)
    z['gap']=max([m['gap'] for x in [daily,minute] for m in x['methods'].values()],default=0)


def read(job,n):
    folder=safe_child(job.root,n)
    if parent.checked(job,n)!=job.summary['groups'][n]:
        raise ValueError('Source hash changed after registration')
    return storage.read(safe_child(folder,'metrics.json'))


def export(groups):
    out={}
    for k,info in DEFINITIONS.items():
        records=([n,*(r.get(c) for c in info)] for n,z in groups.items() for r in z[k])
        out[k+'.csv']=tables.table('组别 '+' '.join(info.values()),records)
    return out
