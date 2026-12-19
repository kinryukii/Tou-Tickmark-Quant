"""Immutable paired forecast scorecards and T3 route coverage for T2 technology."""
import csv
from collections import Counter
from time import perf_counter
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata
from . import pipeline, storage, study, t2_rank1 as blocks, t2_tech_aligned as job
from .t2_tech_aligned import f, fit, src, linkage, safe_child

REPORTS=['summary.json','report.md','coverage.csv']
FUND_PAIRS=(('lag8_matched','enhanced34'),('base8','enhanced34'),('enhanced34_long','adapted32'),
            ('zero','enhanced34'),('lag8','enhanced34'))
GROUP_PAIRS=(('anchor34','combined48'),('members14','combined48'))
PLAN=dict(target='T2',variant=job.VARIANT,primary='lag8_matched vs enhanced34, excess_xlk daily MSE',
          aggregate='equal dates then equal unique eligible ETFs, no mixing repeated T3 anchors',
          etf=FUND_PAIRS,context=GROUP_PAIRS,
          rank='at least 3 matched ETFs per date, Spearman and equally shared top-minus-bottom, ties averaged',
          calibration='five equal-count forecast bins, descriptive on common support',
          periods=['all','each calendar year','shared T3 calendar','from first 2023 session'],
          interval=dict(block=20,reps=blocks.N_BOOT,seed=blocks.PROTOCOL['inference']['seed']),
          limits='exposed development, no model selection, no formal testing, no live promotion')


def array(table,k):
    return np.asarray(table[k].to_numpy(),dtype=float)


def read_units(root,index):
    lab=pq.read_table(safe_child(root,'outcomes','labels.parquet'),use_threads=False)
    days=lab['session'].to_pylist()
    if (len(days)!=index['decisions'] or days!=sorted(set(days)) or days[-1]>=src.CUT):
        raise ValueError('Incorrect label calendar')
    out={}
    for key,item in index['units'].items():
        names=f.VIEWS if item['kind']=='etf' else f.CONTEXT
        sym=item['symbol']
        z=pq.read_table(safe_child(root,key,fit.OOF),use_threads=False)
        if (days!=z['session'].to_pylist() or set(z['target_etf'].to_pylist())!={sym}
                or set(z['unit'].to_pylist())!={fit.UNIT} or
                z['sample_id'].to_pylist()!=[key+'@'+d for d in days]):
            raise ValueError('OHLC and forecast identities differ: '+key)
        clock=z['decision_at'].to_pylist()
        entry=z['execution_start'].to_pylist()
        close=z['end_at'].to_pylist()
        pub=z['mature_at'].to_pylist()
        if (any(t[:10]!=d or t>=src.CUT for t,d in zip(clock,days,strict=True)) or
                any(not clock[i]<entry[i]<=close[i]<pub[i]==clock[i+f.MATURITY]<src.CUT
                    for i in range(len(days)-f.MATURITY)) or any(pub[-f.MATURITY:])):
            raise ValueError('Timing mismatch: '+key)
        views={k:np.column_stack([array(z,k+'_'+h) for h in fit.TARGETS]) for k in names}
        for name,x in views.items():
            record=item['views'][name]
            if (fit.checksum(x)!=record['prediction_digest'] or
                not np.array_equal(np.isfinite(x).all(axis=1),np.array(z[name+'_reason'].to_pylist())=='')):
                raise ValueError('Forecast reload mismatch: '+key+'/'+name)
        if item['kind']=='etf':
            views['rs20']=array(z,'rs20')
        y=np.column_stack([array(lab,sym+'_'+h) for h in fit.TARGETS])
        if np.isfinite(y[-f.MATURITY:]).any():
            raise ValueError('Unmatured ETF label')
        out[key]=dict(x=views,y=y)
    return days,out


def limits(days,counts):
    result=fit.bounds(days,counts>0)
    result['dates']=result.pop('n')
    result['rows']=int(counts.sum())
    return result


def avg_date(values,ok):
    return np.where(ok,values,0).sum(axis=1)/np.maximum(1,ok.sum(axis=1))


def interval(x,ok):
    ids=np.flatnonzero(ok)
    if len(ids)<40:
        return None
    span=slice(ids[0],ids[-1]+1)
    return blocks._interval(np.where(ok,x,0)[span],ok[span].astype(float),20)


def compare(days,y,a,b,*,detail=False):
    """Rows are sessions, columns unique instruments. Positive gain favors b."""
    ok=np.isfinite(y)&np.isfinite(a)&np.isfinite(b)
    dates=ok.any(axis=1)
    summary=limits(days,ok.sum(axis=1))
    if not dates.any():
        return summary
    errors=[(z-y)*1e4 for z in (a,b)]
    mae=[avg_date(np.abs(e),ok) for e in errors]
    mse=[avg_date(e**2,ok) for e in errors]
    def metrics(mask):
        if not mask.any():
            return {}
        t=[float(v[mask].mean()) for v in mae]
        u=[float(v[mask].mean()) for v in mse]
        return dict(mae_bp=t,mse_bp2=u,rmse_bp=np.sqrt(u).tolist(),
                    gain_mae_bp=t[0]-t[1],gain_mse_bp2=u[0]-u[1])
    summary.update(metrics(dates))
    if detail:
        summary['mae_gain_ci']=interval(mae[0]-mae[1],dates)
        summary['mse_gain_ci']=interval(mse[0]-mse[1],dates)
        years=np.asarray([d[:4] for d in days])
        summary['years']={yr:dict(dates=int((dates&(years==yr)).sum()),**metrics(dates&(years==yr)))
                          for yr in sorted(set(years[dates]))}
        summary['calibration']={}
        for name,values in [('a',a),('b',b)]:
            p=values[ok]*1e4
            obs=y[ok]*1e4
            groups=np.array_split(np.argsort(p,kind='stable'),5)
            summary['calibration'][name]=[dict(n=len(ids),predicted_bp=float(p[ids].mean()),
                         actual_bp=float(obs[ids].mean())) for ids in groups if len(ids)]
    return summary


def panel(records,keys,j,method):
    if method=='zero':
        return np.zeros((len(records[keys[0]]['y']),len(keys)))
    if method=='actual':
        return np.column_stack([records[k]['y'][:,j] for k in keys])
    if method=='rs20':
        return np.column_stack([records[k]['x'][method] for k in keys])
    return np.column_stack([records[k]['x'][method][:,j] for k in keys])


def ranking(days,records,keys):
    methods=['rs20','lag8_matched','enhanced34']
    y=panel(records,keys,1,'actual')
    x={k:panel(records,keys,1,k) for k in methods}
    common=np.isfinite(y)&np.logical_and.reduce([np.isfinite(v) for v in x.values()])
    count=common.sum(axis=1)
    valid=count>=3
    result=limits(days,count*valid)
    if not valid.any():
        return result
    def centered(a):
        z=rankdata(np.where(common,a,np.nan),axis=1,nan_policy='omit')
        z=np.where(common,z-(count[:,None]+1)/2,0)
        return z,np.linalg.norm(z,axis=1)
    z,zn=centered(y)
    for k,v in x.items():
        u,un=centered(v)
        ok=valid&(un>0)&(zn>0)
        top=common&(v==np.max(np.where(common,v,-np.inf),axis=1)[:,None])
        bottom=common&(v==np.min(np.where(common,v,np.inf),axis=1)[:,None])
        result[k]=dict(ic_dates=int(ok.sum()),
             mean_spearman=float(np.mean((z*u).sum(axis=1)[ok]/(zn*un)[ok])) if ok.any() else None,
             mean_high_low_bp=float(np.mean((avg_date(y,top)-avg_date(y,bottom))[valid])*1e4))
    return result


def compute(root,index):
    days,records=read_units(root,index)
    route=index['spec']['binding']['routing']
    symbols=sorted(v['symbol'] for k,v in route.items() if k.startswith('fund_'))
    anchors=[v['anchor'] for k,v in route.items() if k==v['theme']]
    def scores(keys,pairs,*,detail=False,when=None):
        mask=slice(None) if when is None else when
        cal=days if when is None else [d for d,use in zip(days,when,strict=True) if use]
        results={}
        for j,head in enumerate(fit.TARGETS):
            y=panel(records,keys,j,'actual')[mask]
            results[head]={a+'_vs_'+b:compare(cal,y,panel(records,keys,j,a)[mask],
                                panel(records,keys,j,b)[mask],detail=detail) for a,b in pairs}
        return results
    def scope(syms):
        keys=['etf_'+s for s in syms]
        shared=index['shared_calendar']
        t3=np.array([shared[0]<=d<=shared[1] for d in days])
        if t3.sum()!=shared[2]:
            raise ValueError('T3 day set mismatch')
        return dict(all=scores(keys,FUND_PAIRS,detail=True),t3=scores(keys,FUND_PAIRS,when=t3),
                    recent=scores(keys,FUND_PAIRS,when=np.array([d>=f.plan.OUTER for d in days])),
                    rank=ranking(days,records,keys))
    outcome=storage.read(safe_child(root,'outcomes','manifest.json'))['result']
    full=scope(symbols)
    themes=scope(anchors)
    units={}
    coverage=[]
    for key,info in index['units'].items():
        k=key[4:] if info['kind']=='etf' else key[6:]
        is_fund=info['kind']=='etf'
        target=info['symbol']
        mapping=route['fund_'+k] if is_fund else route[k]
        item=scores([key],FUND_PAIRS if is_fund else GROUP_PAIRS)
        units[key]=item
        for view,counts in info['views'].items():
            y=records[key]['y']
            a=records[key]['x'][view]
            valid=np.isfinite(y).all(axis=1)&np.isfinite(a).all(axis=1)
            scored=fit.bounds(days,valid)
            exposure=fit.bounds(days,np.isfinite(y).all(axis=1))
            coverage.append(dict(unit=key,theme=mapping['theme'],instrument=mapping['symbol'],
                t3_anchor=mapping['anchor'],target=target,view=view,
                price_first=outcome['price_history'][target]['first'],
                pricing_days=outcome['price_history'][target]['n'],known_labels=exposure['n'],
                beginning=counts['features']['first'],feature_dates=counts['features']['n'],
                mature_training_dates=counts['training']['n'],oof_folds=counts['oof_folds'],
                oof_forecasts=counts['predictions']['n'],scored_first=scored['first'],scored_last=scored['last'],
                scored_dates=scored['n'],terminal_fit=counts['terminal'],
                missing_members=counts['reasons'].get('fewer_than_two_visible_members',0),
                missing_features=counts['reasons'].get(f.MISSING,0),
                insufficient_training=counts['reasons'].get('insufficient_mature_dates',0),
                unscorable_forecasts=counts['predictions']['n']-scored['n']))
    def count(kind,k):
        rows=[v for v in coverage if v['view']==k and v['unit'].startswith(kind)]
        return dict(total=len(rows),fitted=sum(v['terminal_fit'] for v in rows),
                    scored=sum(v['scored_dates']>0 for v in rows),
                    unsupported=[v['unit'] for v in rows if not v['terminal_fit']],
                    no_validation=[v['unit'] for v in rows if not v['scored_dates']])
    link=storage.read(safe_child(root,'linkage','manifest.json'))['result']
    if set(symbols)!=set(link['symbols']):
        raise ValueError('DCC symbols changed')
    result=dict(funds=full,anchors=themes,units=units,prices=outcome,parity=index['parity'],
                coverage={**{v:count('etf_',v) for v in f.VIEWS},'context':count('group_','combined48')},
                routing=route,groups=index['members'],linkage=link,t3_clock=index['shared_calendar'],
                native_clocks_from=index['official_from'],predictions_root=str(root))
    return result,coverage


NAMES={'semiconductors':'半导体','software':'软件','cloud':'云计算','cybersecurity':'网络安全',
       'internet':'互联网','communications':'通信','gaming':'游戏','ai_and_robotics':'人工智能与机器人',
       'digital_infrastructure':'数字基础设施'}


def number(x,precision=2):
    return '—' if x is None else f'{x:.{precision}f}'


def write_report(dest,result,coverage):
    def pair(p,a='lag8_matched',b='enhanced34',head='excess_xlk'):
        return p[head][a+'_vs_'+b]
    r=result
    allf=r['funds']
    main=pair(allf['all'])
    groups=r['coverage']['context']
    first=min(v['first'] for v in r['prices']['price_history'].values())
    lines=['# T2 科技细分重训与 T3 对齐验收','',
        f"本次覆盖 **{r['coverage']['enhanced34']['scored']} 只 ETF、{len(r['parity'])} 个主题、{len(r['routing'])} 个 T3 分组**。"
        f"满足持仓增强模型训练门槛的组有 {groups['fitted']} 个，其中 {groups['scored']} 个有可评分的折外预测。",
        '',f"可用 ETF 日线最早为 {first}。五日标签最晚可评分决策日为 {r['prices']['last_eligible']}。"
        f"T3 共同日历为 {r['t3_clock'][0]} 至 {r['t3_clock'][1]}，共 {r['t3_clock'][2]} 个交易日。各基金按实际起始与策略分段计算。",
        '', '## 同日期的预测误差','',
        '主指标为相对 XLK 的五日收益均方误差。每个决策日先对可比 ETF 等权，再对日期等权。'
        '表中用均方根误差和平均绝对误差展示幅度，单位为基点。两列均为前者 → 后者，越小越好。'
        '34 项由 21 个数值和 13 个可得性标记组成。32 项是另一个长窗口方案。两者在共同支持上另行比较。',
        '', '| 范围 | 目标与对照 | 决策日 | 配对行 | 均方根误差 | 平均绝对误差 |',
        '|---|---|---:|---:|---:|---:|']
    for cohort,v in [('全部 ETF',allf),('9 个主题基准',r['anchors'])]:
        for period,desc in [('all','全部历史'),('t3','T3 共同日历'),('recent','2023 年起')]:
            for h,a,b,title in [('excess_xlk','lag8_matched','enhanced34','超额 · 滞后 8 → 34'),
                                ('excess_xlk','base8','enhanced34','超额 · 基础 8 → 34'),
                                ('excess_xlk','enhanced34_long','adapted32','超额 · 长窗 34 → 32'),
                                ('excess_xlk','zero','enhanced34','超额 · 零 → 34'),
                                ('total','lag8_matched','enhanced34','自身 · 滞后 8 → 34')]:
                z=pair(v[period],a,b,h)
                if z['rows']:
                    rmse,mae=[' → '.join(number(a) for a in z[k]) for k in ('rmse_bp','mae_bp')]
                    lines.append(f"| {cohort} · {desc} | {title} | {z['dates']} | {z['rows']} | {rmse} | {mae} |")
    ci=main['mse_gain_ci']
    lines+=['', f"全体 ETF 主比较有 {main['rows']} 个共同样本。滞后 8 项减 34 项的日均平方误差差值为 "
            f"{number(main['gain_mse_bp2'])} 基点²。20 日分块重抽样的描述性 95% 区间为 "
            f"[{number(ci[0])}, {number(ci[1])}] 基点²。正值表示 34 项误差较低。"
            '检验区间已用于历史开发，包含已暴露的 2025 年。所有分组和分年数字仅用作诊断。',
            '', '## 逐基金覆盖与超额误差','',
            '每个基金独立预测自身和相对 XLK 的五日收益。主题列给出 T3 比较个股时的基准。'
            '滞后 8 项与 34 项在相同可用训练日期和评分日期比较，末列正数表示 34 项平均绝对误差较低。','',
            '| 主题 | 基准 | ETF | 首个收盘价 | 首次折外评分 | 可评分日 | 滞后 8 MAE | 34 MAE | 改善 bp |',
            '|---|---|---|---|---|---:|---:|---:|---:|']
    rows={a['unit']:a for a in coverage if a['view'] in ('enhanced34','combined48')}
    for g,v in sorted(r['routing'].items(),key=lambda it:(it[1]['theme'],it[0])):
        if not g.startswith('fund_'):
            continue
        key='etf_'+v['symbol']
        z=pair(r['units'][key])
        old,new=z.get('mae_bp',(None,None))
        item=rows[key]
        lines.append(f"| {NAMES[v['theme']]} | {v['anchor']} | {v['symbol']} | {item['price_first']} | "
                     f"{z['first'] or '—'} | {z['dates']} | {number(old)} | {number(new)} | {number(z.get('gain_mae_bp'))} |")
    lines+=['','## 主题与单基金持仓分组','',
            '只用当日可见且符合 T3 条件的持仓。成员少于两只时不补值。每组使用对应主题基准作预测目标。'
            '48 项包含基准的 34 项及当时可见成员的 14 项均值。这里的 34 项基线在完全相同的持仓可用日期上重训。'
            '同一基准的不同成员组不合并计分，也不叠加到个股收益中。','',
            '| T3 分组 | 目标 | 成员可用日 | 成熟训练日 | 评分日 | 基准 34 MAE | 组合 48 MAE | 状态 |',
            '|---|---|---:|---:|---:|---:|---:|---|']
    for g,v in sorted(r['routing'].items(),key=lambda it:(it[1]['theme'],it[0].startswith('fund_'),it[0])):
        key='group_'+g
        item=rows[key]
        z=pair(r['units'][key],'anchor34','combined48')
        old,new=z.get('mae_bp',(None,None))
        tag='已验证' if z['dates'] else ('仅期末拟合' if item['terminal_fit'] else '未满训练门槛')
        group=NAMES[v['theme']]+(' · '+v['symbol'] if g.startswith('fund_') else ' · 合集')
        lines.append(f"| {group} | {v['anchor']} | {r['groups'][g]['n']} | {item['mature_training_dates']} | "
                     f"{z['dates']} | {number(old)} | {number(new)} | {tag} |")

    lines+=['','## 排序与联动','',
            '每天至少有三只共同可评价 ETF 时，对相对 XLK 的收益计算 Spearman 秩相关与最高减最低组的真实收益。'
            '同分等权，五日窗口重叠，未扣交易成本。','',
            '| 范围 | 方法 | 评分日 | 平均秩相关 | 头尾差 bp |','|---|---|---:|---:|---:|']
    for name,obs in [('全部 ETF',allf),('主题基准',r['anchors'])]:
        for m in ('rs20','lag8_matched','enhanced34'):
            z=obs['rank'][m]
            lines.append(f"| {name} | {m} | {z['ic_dates']} | {number(z['mean_spearman'],4)} | "
                         f"{number(z['mean_high_low_bp'])} |")
    lines+=['','联动模型以过去 60 个完整交易日估计对 XLK 的暴露，在未来 20 日相同 ETF 对上评价残差相关性。'
            '基金集合发生变化时重置 DCC，并等待 20 次有效更新。表中为每日相关系数平方误差的均值，越低越好。','',
            '| 范围 | 评分日 | 配对数 | 样本相关 | Ledoit–Wolf | DCC | EWMA | 等权 LW 与 DCC |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,name in [('common','当日可用基金'),('full','全部基金同时可用')]:
        z=r['linkage'][key]
        row=' | '.join(number(z['mean_pairwise_corr_mse'].get(k),6)
                       for k in ('sample','ledoit_wolf','dcc','ewma','equal_lw_dcc'))
        lines.append(f"| {name} | {z['dates']} | {z['pair_observations']} | {row} |")
    lines+=['','## 边界与复核','',
        f"- 9 个主题共逐条核对 {sum(v['matched'] for v in r['parity'].values())} 条 T3 有效基准标签。"
        f"另有 {sum(v.get('transition_excluded',0) for v in r['parity'].values())} 条因连续性规则排除。",
        '- 决策日收盘后发信号，ETF 特征用前一完整交易日及更早信息，持仓特征截至决策时刻。次日开盘至第五个交易日收盘，第六日发布。'
        '每 20 个交易日向前重训，只纳入在开折前已发布的标签。ETF 需 252 个成熟日期，持仓组需 120 个。',
        '- 各 ETF 上市前或策略变更后历史不足时留空。早期无官方时钟的部分只作交易日顺序代理。'
        '训练和开发验证严格早于 2026 年。没有启动正式测试、订单或账户回放。当前无建议使用金额。',
        '- 逐方法覆盖见 [coverage.csv](coverage.csv)，配对误差、年度统计和分箱校准见 [summary.json](summary.json)。',
        f"- 训练版本为 `{r['run']}`。结果根目录为 `{r['predictions_root']}`。"]
    (dest/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (dest/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(coverage)
    storage.write(dest/'summary.json',result)


def evaluate(project,spec,run,meter):
    start=perf_counter()
    t=job.scope(project,'training',run)
    root=job.scope(project,'results',run)
    index,digest=job.check(project,spec,run)
    identity=dict(target='T2',variant=job.VARIANT,run=run,index_sha256=digest,
            index=str(safe_child(t,'index','index.json')),units=len(index['units']),reload_verified=True,
            total_fits=sum(u['fits'] for u in index['units'].values()))
    design=dict(protocol=PLAN,fit_identity=identity,protocol_id=storage.digest(spec['protocol']),
                implementation=pipeline._implementation('t2_tech_scoring','t2_rank1'))
    with study.track(project.scope('training','development'),'evaluation',design,planned_fit=run) as trial:
        dest=job.scope(project,'analysis',trial.key)
        def build(folder):
            result,coverage=compute(root,index)
            result.update(run=run,evaluation=trial.key,plan=PLAN)
            write_report(folder,result,coverage)
            return dict(checks=len(coverage),groups=result['coverage']['context'],
                        funds=result['coverage']['enhanced34'])
        manifest,size=fit.publish(dest,design,REPORTS,build)
        added=Counter(analysis=size,training=0,results=0,fits=0)
        payload=dict(target='T2',variant=job.VARIANT,run=run,report=str(dest/'report.md'),
                     report_hash=storage.digest(manifest),**manifest['result'])
        return job.attempt(project,trial,meter,payload,added,dict(evaluation=perf_counter()-start))
