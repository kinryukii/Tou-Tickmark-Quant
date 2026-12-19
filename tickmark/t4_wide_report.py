"""Pool paired days once. Keep the pre-specified primary family separate from descriptive comparisons."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import csv
import gc
import math

import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_wide as w,t4_wide_book as book,t4_wide_stats as stats,
               t4_wide_frames as frames,t4_research_score as score,t4_wide_final as final108)
from .resources import JobMeter
from .t4_sector import single_writer

NAMES={'XLK':'信息技术','XLV':'医疗保健','XLY':'可选消费','XLF':'金融','XLI':'工业','XLC':'通信服务',
       'XLE':'能源','XLB':'原材料','XLP':'必需消费','XLRE':'房地产','XLU':'公用事业','ALL':'全部行业'}
SIDE={'buy':'买入','sell':'卖出','both':'合计'}
PRIMARY=dict(method=stats.ADAPT,baselines=stats.BOTH,scope='original historical policy including fallbacks',
      point='for both regimes and both benchmarks, mean cost saving >=1 bp and fill difference >=-0.005',
      adjusted='two-sided 95 percent centered studentized maximum over eligible sector x side x benchmark x scenario x endpoint. Same threshold at lower bound.',
      sample=dict(days=stats.MIN_DAYS,orders=stats.MIN_PLANS),
      extra='No adjustment for model exploration outside this family. Other confidence intervals descriptive.')


def number(v):
    if v is None or v=='':
        return None
    y=float(v)
    return y if np.isfinite(y) else None


def display(v,places=2,scale=1.,sign=False):
    v=number(v)
    if v is None:
        return '—'
    value=v*scale
    if abs(value)<.5*10**(-places):
        value=0.
    return format(value,('+' if sign else '')+'.'+str(places)+'f')


def pct(v):
    return '—' if number(v) is None else display(v,1,100)+'%'


def rowtext(sequence):
    return '| '+' | '.join(str(v) for v in sequence)+' |'


def mdtable(header,rows):
    return [rowtext(header),rowtext(['---']*len(header)),*map(rowtext,rows),'']


def verified_rows(folder,filename):
    with open(folder/filename,encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def check(book_dir,cat):
    # The ridge comparator is shared mathematically between the smooth and forest contests.
    values=np.load(book_dir/'index.npy',mmap_mode='r')
    for r in (1,2):
        first=cat.arms.index(f'smooth.r{r}_ridge')
        second=cat.arms.index(f'denseforest.r{r}_ridge')
        if not np.array_equal(values[:,first],values[:,second]):
            raise ValueError('Independent equal-input ridge controls diverged')


def gate(row,adjust=False):
    if int(row['orders'])<stats.MIN_PLANS or int(row['days'])<stats.MIN_DAYS:
        return None
    if adjust:
        names=[k+'_simultaneous_low' for k in stats.ROLL]
    else:
        names=['base_saved_bp','stress_saved_bp','base_fill_delta','stress_fill_delta']
    values=[number(row.get(k)) for k in names]
    if None in values:
        return None
    return min(values[:2])>=1. and min(values[2:])>=-.005


def simultaneous(entries):
    margins=[]
    base=[]
    for row,center,samples in entries:
        if gate(row) is None:
            continue
        ok=np.isfinite(samples).all(axis=0)
        if ok.sum()<score.MIN_VALID_DRAWS:
            continue
        scale=samples[:,ok].std(axis=1,ddof=1)
        z=np.divide(np.abs(samples-center[:,None]),scale[:,None],out=np.zeros_like(samples),
                    where=scale[:,None]>1.e-12)
        z[:,~ok]=np.nan
        margins.append(z)
        base.append((row,center,scale))
    critical=None
    if margins:
        pooled=np.vstack(margins)
        valid=np.isfinite(pooled).all(axis=0)
        if valid.sum()>=score.MIN_VALID_DRAWS:
            critical=float(np.quantile(pooled[:,valid].max(axis=0),score.CONFIDENCE))
            for row,center,scale in base:
                for label,mu,sig in zip(stats.ROLL,center,scale,strict=True):
                    row[label+'_simultaneous_low']=float(mu-critical*sig)
                    row[label+'_simultaneous_high']=float(mu+critical*sig)
    for row,_,_ in entries:
        row['point_gate']=gate(row)
        row['adjusted_gate']=gate(row,True)
    return dict(critical=critical,comparisons=len(base),coordinates=4*len(base))


def pool_rows(data,pairs,ndays):
    result=[]
    requests=[]
    for j,(a,ref,scope) in enumerate(pairs):
        for k,(side,q) in enumerate(stats.SUBGROUPS[:3]):
            row=dict(sector='ALL',arm=a,reference=ref,scope=scope,side=side,quantity=q,
                     **stats.paired_measures(data[j,k,0],data[j,k,1:]))
            result.append(row)
            requests.append((j,k,row))
    stats.intervals(data,requests,stats.blocks(ndays))
    return result


def legacy_table(folder,sector):
    totals={}
    for r in verified_rows(folder,'legacy_half_hour.csv'):
        key=(r['arm'],r['side'])
        t=totals.setdefault(key,Counter())
        t['plans']+=int(r['plans'])
        t['days']+=1
        for k in ('saved_vs_immediate_bp','saved_vs_wait10_bp','fill_delta_vs_immediate',
                  'fill_delta_vs_wait10','start_now'):
            t[k]+=float(r[k])
    return [dict(sector=sector,arm=k[0],side=k[1],days=t['days'],plans=t['plans'],
            **{a:v/t['days'] for a,v in t.items() if a not in ('days','plans')}) for k,t in totals.items()]


def coverage(cat,sector,ledger):
    n=ledger['coverage']
    row=dict(sector=sector,name=NAMES[sector],oof_stocks=n['days'],oof_plans=n['plans'],
             oof_prior34=n['prior34'],daily_ratio=stats.rate(n['prior34'],n['days']),
             first=n['first'],last=n['last'],unique_starts=n['distinct_events'])
    if not cat.pilot:
        a=storage.read(w.path('training','daily',cat.ref.tape['daily'],'manifest.json'))['counts'][sector]
        distribution=frames.source(cat.ref.id)[1]['sectors'][sector]
        row.update(roster=a['plans'],rank150=a['trade'],daily34=a['x34'],trade34=a['trade34'],
            supplementary=a['supplement'],minutes=distribution['days'],joined=distribution.get('prior34',0),
            priced=distribution.get('priced',0),legacy_rows=distribution.get('legacy_fit_rows',0),
            missing_archive=distribution.get('absent',0),no_print=distribution.get('no_eligible_print',0))
        row.update({k:v for k,v in a.items() if k.startswith('missing.')})
    return row


def pooled(cat,stats_id,pairs,sectors,stage,meter):
    output=defaultdict(list)
    entries=[]
    health={}
    dates=None
    total=None
    receipts={}
    for sector in sectors:
        source=stats.folder(stats_id,sector)
        results=book.where(cat,sector)
        m=w.verify(source,storage.digest([stats_id,sector]))
        ledger=w.verify(results,book.seal_identity(cat,sector))
        check(results,cat)
        if m['receipt']!=storage.file_hash(results/'manifest.json') or storage.digest(m['pairs'])!=storage.digest(pairs):
            raise ValueError('Misaligned industry evidence')
        receipts[sector]=storage.file_hash(source/'manifest.json')
        output['coverage'].append(coverage(cat,sector,ledger))
        output['legacy']+=legacy_table(results,sector)
        daily=np.load(source/'daily.npy',mmap_mode='r')
        if dates is None:
            dates=m['dates']
            total=np.zeros(daily.shape,dtype=np.float64)
            weights=stats.blocks(len(dates))
        elif dates!=m['dates']:
            raise ValueError('Sector calendar mismatch')
        if daily.shape!=(len(pairs),3,5,len(dates)):
            raise ValueError('Incorrect day and arm axes')
        total+=daily
        requests=[]
        for r in verified_rows(source,'contrasts.csv'):
            key=r['arm'],r['reference'],r['scope']
            if r['quantity']=='all':
                output['all_pairs'].append(r)
            elif r['arm']==stats.ADAPT and r['reference'] in stats.BOTH and r['scope']=='policy':
                output['sizes'].append(r)
            if r['arm']==stats.ADAPT and r['reference'] in stats.BOTH and r['scope']=='policy' and r['quantity']=='all' and r['side']!='both':
                requests.append((pairs.index(key),w.SIDES.index(r['side'])+1,r))
                output['primary'].append(r)
        entries+=stats.intervals(daily,requests,weights)
        for r in verified_rows(source,'absolute.csv'):
            if r['arm']==stats.ADAPT and r['quantity']=='all':
                output['execution'].append(r)
        for r in verified_rows(source,'years.csv'):
            if r['arm'] in (stats.ADAPT,stats.FULL,'context.ridge_all34','context.hist_all34') and r['reference'] in (
                  *stats.BOTH,stats.INTRA,stats.FULL,'context.ridge_minute','context.hist_minute','context.ridge_base8','context.hist_base8'):
                output['years'].append(r)
        for r in verified_rows(results,'selection.csv'):
            if r['origin']=='terminal':
                output['terminal'].append(r)
        groups=defaultdict(Counter)
        for r in verified_rows(results,'folds.csv'):
            group=groups[r['group']]
            group['origins']+=1
            group['scored_folds']+=int(int(r.get('stock_days') or 0)>0)
            group['work_seconds']+=float(r['seconds'])+float(r.get('score_seconds') or 0)
            group['days']+=int(r.get('stock_days') or 0)
            group['fit_origins']+=int(int(r['models'])>0)
            group['parameters_or_fits']+=int(r['models'])
            if r['origin']=='terminal':
                group['terminal']=1
                group['terminal_fits']=int(r['models'])
        if set(groups)!=set(cat.fits) or {g['terminal'] for g in groups.values()}!={1} or len({g['days'] for g in groups.values()})!=1:
            raise ValueError('Partial terminal training or inconsistent calendar')
        for group,g in groups.items():
            output['families'].append(dict(sector=sector,group=group,fit=cat.fits[group],**g))
        health[sector]=dict(chains=len(groups),ordered_dates=len(dates),ledger_plans=ledger['coverage']['plans'])
        del daily
        gc.collect()
        w.guard(meter)
    output['pooled']=pool_rows(total,pairs,len(dates))
    del total
    gate_info=simultaneous(entries)
    output['all_pairs'].extend(output['pooled'])
    if len(output['primary'])!=4*len(sectors) or len(output['terminal'])!=2*len(sectors):
        raise ValueError('Missing a sector, side or benchmark')
    return output,dict(receipts=receipts,gate=gate_info,coverage=health)


def evidence_rows(output):
    index={(r['sector'],r['side'],r['reference']):r for r in output['primary']}
    terminal={(r['sector'],r['side']):r for r in output['terminal']}
    execution={(r['sector'],r['side']):r for r in output['execution'] if r['scenario']=='base'}
    for (sector,side),r in terminal.items():
        a=index[sector,side,'immediate']
        b=index[sector,side,'wait_10m']
        e=execution[sector,side]
        if int(a['orders'])!=int(b['orders']):
            raise ValueError('Different benchmark sample')
        verdict='证据不足' if gate(a) is None or gate(b) is None else (
                 '通过历史门槛' if gate(a,True) and gate(b,True) else (
                 '仅点估计达标' if gate(a) and gate(b) else '未达标'))
        yield dict(sector=sector,name=NAMES[sector],direction=SIDE[side],orders=a['orders'],days=a['days'],
            direct34_share=e['direct_share'],vs_now_bp=a['base_saved_bp'],vs_wait10_bp=b['base_saved_bp'],
            stress_vs_now_bp=a['stress_saved_bp'],stress_vs_wait10_bp=b['stress_saved_bp'],
            fill_vs_now=a['base_fill_delta'],fill_vs_wait10=b['base_fill_delta'],
            stress_fill_vs_now=a['stress_fill_delta'],stress_fill_vs_wait10=b['stress_fill_delta'],
            confirmed_fill=e['fill'],average_wait=e['mean_wait'],conclusion=verdict,
            terminal_branch=r['chosen'] if r['selected_available']=='True' else 'no_34_fit',
            validation_days=r['preceding_validation_days'],local_inputs=r['local_daily_inputs'])


def delta(v):
    return display(v,2,sign=True)


def interval(r):
    return delta(r['base_saved_bp'])+' ['+delta(r['cost_base_lo95'])+', '+delta(r['cost_base_hi95'])+']'


def group_names(name):
    short={'ridge':'岭回归','hist':'提升树'}
    views={'minute':'仅盘中','all34':'完整 34','peer16':'同行 16','path26':'路径 26','local16':'行业 16','base8':'基础 8'}
    if name=='no_34_fit':
        return '无日频拟合'
    family,view=name.split('_',1)
    return short[family]+' · '+views[view]


def comparison_tables(output):
    # These rows illustrate every family using fixed rules, without choosing winners on observed scores.
    anchors=(
        ('十分钟二选一，10 股',stats.TEN),
        ('错开 15 分钟，第二轮实时','pilot15.r2_realtime'),
        ('逐分钟，第二轮实时',stats.R2),
        ('第二轮候选，STR','candidates.str'),
        ('平滑模型，第二轮 GAM','smooth.r2_gam'),
        ('树与岭回归，第二轮等权融合','denseforest.r2_fusion'),
        ('时序网络，第二轮 TCN','densesequence.r2_tcn'),
        ('配对模型，MARS','paired.mars'),
        ('配对时序，TCN','densepairedseq.tcn'),
        ('倒推，量价 MARS','backward.b_mars'),
        ('局部窗口，V 组 MARS','window.v_mars'),
        ('完整 34 岭回归及回退',stats.FULL),
        ('分行业和方向选择及回退',stats.ADAPT))
    by_key={(r['sector'],r['arm'],r['reference'],r['scope'],r['side']):r for r in output['all_pairs']}
    rows=[]
    for label,arm in anchors:
        a,v=(by_key['ALL',arm,b,'policy','both'] for b in stats.BOTH)
        if (a['orders'],a['days'])!=(v['orders'],v['days']):
            raise ValueError('Incomparable baselines in method table')
        rows.append([label,f"{int(a['orders']):,}",delta(a['base_saved_bp']),delta(v['base_saved_bp']),
                delta(a['stress_saved_bp']),delta(v['stress_saved_bp']),display(v['base_fill_delta'],3,100,True)])
    panels=mdtable(['固定分支','配对计划','对立即 bp','对等十分钟 bp','压力对立即 bp','压力对等十分钟 bp','对等十分钟成交变化百分点'],rows)
    sectors=[]
    for region in output['coverage']:
        s=region['sector']
        section=[NAMES[s]]
        for family in ('ridge','hist'):
            key=(s,'context.'+family+'_all34','context.'+family+'_minute','direct34','both')
            r=by_key[key]
            section.extend([f"{int(r['orders']):,}",interval(r) if int(r['orders']) else '—',delta(r['stress_saved_bp'])])
        sectors.append(section)
    features=mdtable(['行业','岭回归计划','岭回归 bp [95% 区间]','压力 bp','提升树计划','提升树 bp [95% 区间]','压力 bp'],sectors)
    return panels,features


def markdown(cat,stats_id,output,receipt,stage):
    pilot=cat.pilot
    panels,features=comparison_tables(output)
    results=output['industry']
    total=sum(x['oof_plans'] for x in output['coverage'])
    joined=sum(x['oof_prior34'] for x in output['coverage'])
    fitted=len(output['families'])
    passing=[r['name']+r['direction'] for r in results if r['conclusion']=='通过历史门槛']
    positive=[r for r in results if r['conclusion']=='仅点估计达标']
    pooled={(r['arm'],r['reference'],r['scope'],r['side']):r for r in output['pooled']}
    a=pooled[stats.ADAPT,'immediate','policy','both']
    v=pooled[stats.ADAPT,'wait_10m','policy','both']
    direct=sum(int(e['direct']) for e in output['execution'] if e['scenario']=='base' and e['side']=='both')
    early='流程试跑，不能用作完整研究结果' if pilot else '2013 年 8 月至 2025 年 12 月的开发期回放'
    lines=['# T4 分行业日内择时复训','',early,'',
        f"在 {int(a['orders']):,} 笔成交证据完整的折外计划上，按行业和买卖方向选择特征的策略，相对立即执行平均节省 **{delta(a['base_saved_bp'])} bp**，相对等十分钟节省 **{delta(v['base_saved_bp'])} bp**。正数表示成本降低，负数表示多花成本。1 bp 等于交易名义金额的 0.01%。",'',
        f"共 {len(results)} 个行业与方向组合，{len(passing)} 个通过同时置信下界门槛，{len(positive)} 个仅点估计达标。"+
        ('通过的组合为'+'、'.join(passing)+'。' if passing else '尚无同时满足成本和成交约束的稳健组合。'),'',
        f"可回放的折外计划共 {total:,} 笔，其中 {joined*4:,} 笔有 34 项日频输入，实际由匹配日频样本上的候选模型直接决定的有 {direct:,} 笔（{pct(stats.rate(direct,total))}）。下列全量结果包含日频信息不足时使用的纯盘中模型和容量规则。要判断日频特征本身的作用，请看第二节。",'',
        '## 1. 业务效果','',
        '同一证券、日期、方向和股数配对。先在每天内取各计划的均值，再对有证据的交易日等权平均。普通和压力条件、两个基准共用同一批可核验计划。括号中是按五个交易日分块抽样的 95% 区间。成交变化用百分点表示。','']
    pairs=[]
    for s in ('buy','sell','both'):
        for ref,label in [('immediate','立即执行'),('wait_10m','等十分钟')]:
            r=pooled[stats.ADAPT,ref,'policy',s]
            pairs.append([SIDE[s],label,f"{r['orders']:,}",r['days'],interval(r),delta(r['stress_saved_bp']),
                          display(r['base_fill_delta'],3,100,True),display(r['stress_fill_delta'],3,100,True)])
    lines+=mdtable(['方向','基准','计划','交易日','常规节省 bp [95% 区间]','压力节省 bp','成交变化','压力成交变化'],pairs)
    lines+=['### 分行业结果','',
       '“候选模型直接决策”列以行业内全部折外计划为分母。实际选到的模型可能只依赖盘中信号。期末分支代表最后一次拟合的规则，不代表全期表现，也不能用它改写之前的交易决定。','']
    lines+=mdtable(['行业','方向','配对计划','日频候选直接决策','对立即 bp','对等十分钟 bp','压力对立即 bp','压力对等十分钟 bp','期末分支','历史门槛'],
          [[r['name'],r['direction'],f"{int(r['orders']):,}",pct(r['direct34_share']),delta(r['vs_now_bp']),delta(r['vs_wait10_bp']),
            delta(r['stress_vs_now_bp']),delta(r['stress_vs_wait10_bp']),group_names(r['terminal_branch']),r['conclusion']] for r in results])
    lines+=['所有行业的分方向成交率、等待分钟、成交变化与入选字段见 [行业表](industry.csv)。已证实部分成交、零成交、缺失和未成交机会成本见 [执行表](execution.csv)。[分股数结果](sizes.csv) 保留 10 股与 1,000 股两个规模。','',
            '## 2. 同一批计划上多用特征是否划算','',
            '完整 34 项包括 8 项基础量、9 项价格路径信号、4 项同业信号和 13 项可用性标记。行业筛选保留 8 项基础量，再用本行业本方向前一折完整岭回归的标准化系数选 4 对信号与标记。第一折按冻结的列序初始化。所有对照都保留相同盘中输入。','']
    feature_rows=[]
    for family,label in [('ridge','岭回归'),('hist','提升树')]:
        for view,h in [('all34','完整 34'),('local16','行业 16'),('peer16','同业 16'),('path26','路径 26'),('base8','基础 8')]:
            for ref,other in [('minute','仅盘中'),('base8','基础 8')]:
                if view==ref:
                    continue
                r=pooled['context.'+family+'_'+view,'context.'+family+'_'+ref,'direct34','both']
                feature_rows.append([label,h,other,f"{r['orders']:,}",r['days'],interval(r),delta(r['stress_saved_bp']),
                                     display(r['base_fill_delta'],3,100,True)])
    lines+=mdtable(['算法','输入','对照','计划','交易日','常规节省 bp [95% 区间]','压力节省 bp','成交变化百分点'],feature_rows)
    lines+=['### 分行业增加完整 34 项的效果','',
        '下表合并买卖方向，各算法只比较同一批有直接预测的订单。正值表示加入日频输入节省成本。每个行业的样本量和可用交易日不同。区间仅描述这组比较，未对全部特征试验做多重校正。破折号表示没有可比样本或区间证据不足。','']
    lines+=features
    lines+=['每 20 个交易日向前更新。各方向用此前 120 个交易日已完成的折外记录做选择，要求至少 20 个可配对交易日。先要求常规和压力成交率相对等十分钟都不降低超过 0.5 个百分点，再以两种情景中较小的成本优势排序。证据不足时默认完整 34 项岭回归。缺少日频视图时依次使用本行业盘中模型和容量规则。','',
            '完整岭回归使用全部此前已成熟分钟的充分统计量。特征对照的提升树使用此前 120 个交易日，按日错开每 15 分钟取训练行并保留第 0 和第 10 分钟。两者在回放时均逐分钟决策。历史方法保留各自原生输入，34 项对照还包括原十分钟二选一模型。','',
            '## 3. 数据覆盖与缺口','']
    if not pilot:
        x=storage.read(w.path('training','daily',cat.ref.tape['daily'],'manifest.json'))['coverage']
        frame=frames.source(cat.ref.id)[1]['coverage']
        lines+=[f"公开持仓名单覆盖 {x['sessions']:,} 个交易日和 {x['plans']:,} 个候选股票交易日。按当时披露能确定行业的有 {x['classified']:,} 个，另有 {x['plans']-x['classified']:,} 个未确认行业。训练上限为当时前 200 名，评分上限为前 150 名。",'',
            f"补入有可核对时间和身份的历史记录后，行业已知样本里 {frame['days']:,} 个有盘中回放，{frame['priced']:,} 个有可用的参考价与终值，{frame['prior34']:,} 个同时有日频视图。{frame['absent']:,} 个缺合格分钟档案，{frame.get('no_eligible_print',0)} 个在规定时点缺少合格报价。补充的行业身份共 {x['supplement']:,} 个股票交易日。",'',
            '未用今天的行业归属补历史空白。连续复权收益不足、公司行动无法核实、当时可得价格缺失或行业变更会中断日频视图。原始分钟档案使用历史代理发布时间，无法还原各供应商首次向市场发布的全部版本。','']
    lines+=mdtable(['行业','折外股票交易日','其中有 34 项','比例','首个折外日','末个折外日'],
        [[f"{r['name']} {r['sector']}",f"{r['oof_stocks']:,}",f"{r['oof_prior34']:,}",pct(r['daily_ratio']),r['first'],r['last']] for r in output['coverage']])
    lines+=['[覆盖明细](coverage.csv) 按原因列出无法进入日频对照的样本。公用事业等稀疏行业即使有少量盘中计划，也可能始终无法独立拟合日频分支。','',
        '## 4. 重做范围与判断边界','',
        f"本次核验 {fitted} 条行业训练链，每条都包含向前预测和开发期截止时的期末回执。共记录 {len(cat.arms)} 个策略或基准列，包含相同岭回归对照的独立一致性检查，不能视作同等数量的独立发现。",'',
        '以下分支在读取全量评分前固定，每个系列列出一个代表，另列两种日频回退方案。各行与基准在同行内配对。原十分钟模型只覆盖合格的 10 股计划，其余系列包含各自的缺信号处理，因此不能直接将整张表作为排名。','']
    lines+=panels
    lines+=['十分钟二选一模型在此按共同收盘价比较，原半小时窗口结果另见复核入口。完整变体、成交变化和常规和压力情景下的成本对照见 [逐项比较](all_pairs.csv)。','',
        '- 复训原半小时十分钟二选一模型、历史与实时信息两轮模型、第二轮 14 个候选、四目标估计与时序网络、配对成本和成交模型、倒推与局部窗口五轮模型。所有行业独立训练，单行业内的行业偏差项无法再利用跨行业差异。',
        '- 四目标树模型和时序模型按原始逐分钟密度训练。旧试跑设定和 14 个候选沿用 15 分钟错开取样。第二轮的等待标签取自更早日期的第一轮折外决策。在滚动模型之外，另按原 108 规则将全历史合格分钟重新拟合并单独归档。这批期末权重不参与折外评分。',
        '- 倒推模型保留普通交易日 323 个整数剩余分钟状态和短日 143 个状态，使用此前全历史和最近 30 日对照。出于运算开销，每 252 个交易日重估一次。其他系列按 20 个交易日更新。历史模型编号代表方法来源，全部在新范围重新估计。',
        '- 每天开盘后 60 分钟开始，最迟收盘前 7 分钟决定。常规延迟 1 分钟、成交窗 5 分钟、参与率 1%、手续费 1 bp、滑点 5 bp。压力条件为延迟 2 分钟、参与率 0.5%、滑点 10 bp，手续费不变。收盘共同估值，未成交部分保留机会成本。',
        '- 每个行业和方向至少 60 个共同交易日且不少于 200 笔计划才评门槛。成本节省要求两种情景相对两个基准均至少 1 bp，成交变化均不低于负 0.5 个百分点。稳健判断使用 400 次连续五日分块重采样，对主比较全体行业、方向、基准、情景和指标作同时校正。其余模型比较为探索性，不能用事后赢家替换历史决策。',
        '- 全部观测、标签、筛选和拟合早于 2026 年 1 月 1 日。开发窗口已经暴露。本次未接触正式测试集，未连接交易账户，没有组合资金回放，不据此给出实盘资金配置。','',
        '## 5. 复核入口','',
        '- [逐项比较](all_pairs.csv) 含分行业和跨行业汇总。金额单位为名义金额基点，成交字段为比例，小数 0.01 表示 1 个百分点。',
        '- [主比较与同时区间](primary.csv)、[逐年结果](years.csv)、[独立半小时二选一回放](legacy.csv)。半小时表按原窗口共同终点计价，和全天收盘计价分开。',
        '- [108 全历史重估](full_history_108.csv) 按行业、方向和轮次记录实际训练行数、首末交易日和权重版本。没有早期决策支持的轮次保留零行记录。',
        '- [期末特征分支](terminal.csv) 和 [训练链与版本](families.csv)。期末回执为零新增拟合时，应结合既有参数、当期样本和回退记录理解。']
    for label,path in [('训练与期末模型',w.path('training','fits')),('折外决策',w.path('results','oof')),
                       ('原计划与去重执行明细',w.path('results','evaluation',cat.key)),('分行业统计',w.path('results','scores',stats_id))]:
        lines.append('- ['+label+']('+path.as_uri()+')')
    lines+=['','执行明细中每个股票交易日依次对应 10 股买入、10 股卖出、1,000 股买入、1,000 股卖出。索引和缺失码说明见所属行业的 manifest.json。预测输入和持仓身份通过 row_id 与上游记录连接。','']
    (stage/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def end_fits(cat,sectors,key):
    rows=[]
    for sector in sectors:
        folder=final108.target(key,sector)
        link=storage.read(folder/'complete.json')
        old_fit=cat.fits['intraday']
        previous=w.path('training','fits',old_fit,sector,'complete.json')
        if link['fit']!=key or link['original']!=old_fit or link['parent']!=storage.file_hash(previous):
            raise ValueError('Broken full-history 108 link')
        for name,detail in link['parts'].items():
            proof=w.verify(folder/name,storage.digest([key,sector,name,link['parent']]))
            if detail['sha256']!=storage.file_hash(folder/name/'manifest.json'):
                raise ValueError('Different terminal model')
            rows.append(dict(sector=sector,direction=name.split('_')[1],stage=name.split('_')[0],
                    parameters=proof['models'],fit=key,**detail))
    if len(rows)!=4*len(sectors):
        raise ValueError('Not every direction was covered')
    return rows


def execute(cat,sectors):
    meter=JobMeter()
    fit_spec,_,_=final108.contract(cat.spec['input']['tape'],cat.pilot)
    fit_key=storage.digest(dict(stage='fit',spec=fit_spec))
    _,stats_id,pairs=stats.specification(cat)
    spec=dict(protocol=dict(target='T4',stage='aggregate forward comparisons',design=w.NAME,scope=sectors,
                            assessment=PRIMARY,cutoff=w.END),fit_identity=cat.fits,
              protocol_id=storage.digest(PRIMARY),scores=stats_id,full_history=fit_key,weight=.5,
              code=w.pipeline._implementation('t4_wide_report','t4_wide_stats','t4_wide_book'))
    with study.track(w.scope(),'evaluation',spec,planned_fit=cat.fits['context'],weight=.5) as trial,threadpool_limits(limits=1):
        target=w.path('analysis','reports',trial.key)
        w.emit('summary_registered',attempt=trial.attempt,identity=trial.key)
        def create(stage):
            output,receipt=pooled(cat,stats_id,pairs,sectors,stage,meter)
            output['full_history_108']=end_fits(cat,sectors,fit_key)
            output['industry']=list(evidence_rows(output))
            for name in ('industry','primary','coverage','terminal','all_pairs','legacy','families','execution','years','sizes','full_history_108'):
                fields=None if output[name] else ['sector','arm','side','days','plans']
                book.csvfile(stage/(name+'.csv'),output[name],fields)
            markdown(cat,stats_id,output,receipt,stage)
            w.seal(stage,trial.key,assessment=PRIMARY,ledger=cat.key,summary=stats_id,fit=cat.fits,full_history=fit_key,
                   pilot=cat.pilot,sectors=sectors,**receipt)
        with single_writer(target.parent/('lock-'+trial.key)):
            added=storage.tree_bytes(target) if storage.publish(target,create) else 0
            m=w.verify(target,trial.key)
            for sector in sectors:
                if m['receipts'][sector]!=storage.file_hash(stats.folder(stats_id,sector)/'manifest.json'):
                    raise ValueError('A scored industry changed')
        trial.result=dict(report=trial.key,new_bytes=added,new_fits=0,resources=meter.snapshot())
        w.emit('report_complete',attempt=trial.attempt,location=str(target),bytes=added,resources=trial.result['resources'])


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    execute(book.catalog(args.tape,args.pilot),('XLC',) if args.pilot else w.SECTORS)


if __name__=='__main__':
    main()
