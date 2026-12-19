"""Join only the signed summaries for the exact two predecessor studies. No input-search fallback."""
from collections import defaultdict
import csv
from io import StringIO
import math
import re

from . import t3_signal_guide as guide,t3_signal_study as parent,t3_signal_tables as tabs,t3_long_tables as base

SOURCES={
    'coverage':'compare-@_coverage','daily':'compare-@_daily','three':'compare-@_three',
    'frequency':'compare-@_features','matched':'same-@_matched','periods':'same-@_periods',
    'forecasts':'models-@_forecasts','detail':'models-@_diagnostics','pairs':'models-@_selection',
    'audit':'models-@_audit','minutes':'intraday-@_review','clock':'intraday-@_clock',
    'bars':'intraday-@_clock_coverage'}
EXTRA={'sector':{'retry':'iterations-sector_effects','limits':'iterations-sector_limits'},
       'themes':{'anchor':'compare-themes_anchor','supplement':'compare-themes_supplemental',
             'steps':'steps-themes_common','effects':'funds-themes_effects','levels':'funds-themes_levels',
             'effectyear':'funds-themes_years','removal':'funds-themes_exclusion','expanded':'models-themes_expanded',
             'retry':'recovery-themes_effects','limits':'recovery-themes_limits'}}
IDS={'证券标识','贡献最大证券','贡献最多证券','组别','分组','方法','基准','纽约时间','主题','对照','分层','比较'}
LAGS=dict(rotation='主题对 XLK 的20日强弱',fund5='主题5日收益',fund20='主题20日收益',all='整组同步',
          soxx='SOXX 两期限',xsd='XSD 两期限',igv='IGV 两期限',correlation='共同相关性及交互')
tabs.define('context_lags',
 'arm label field title lag unit scored support moved days high_days changed gross normal high lo hi status mae mae_days mae_lo mae_hi good years',
 '方法 说明 字段 滞后变量 滞后日 量纲 评分行 同可用行 改分行 竞争日 配对日 改选日 毛差 常规净差 高成本净差 下界 上界 净差证据 误差改善 误差日 误差下界 误差上界 净差正年 有效年')


def convert(k,x):
    if not x:
        return None
    if k in IDS:
        return x
    if re.fullmatch(r'[+-]?[0-9]+',x):
        return int(x)
    if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',x):
        y=float(x)
        if not math.isfinite(y):
            raise ValueError('Invalid number')
        return y
    return x


def signed(job,cohorts):
    scope=job.scope
    tables=dict(SOURCES,**EXTRA[scope])
    for label,name in tables.items():
        source=parent.csv_text(job,name.replace('@',scope)+'.csv')
        rows=csv.DictReader(StringIO(source))
        col=rows.fieldnames[0]
        if col not in ('组别','分组'):
            raise ValueError('Unexpected identifier '+name)
        for raw in rows:
            g=raw.pop(col)
            if g not in job.mapping:
                raise ValueError('Unexpected group in '+name+' '+g)
            if label=='audit':
                raw={k:raw[k] for k in ('分支','估计器数','期末支持','告警')}
            if label=='bars':
                raw.pop('旧版时点核对',None)
                raw.pop('原因',None)
            if label=='periods' and raw['对照'] not in ('AB34-AB8','AB34-rs20','AB8-rs20'):
                continue
            if label=='clock' and raw['比较'] not in ('Cum34-AB34','Cum8-Last8','Peer14-AB34','Short-native'):
                continue
            cohorts[g][label].append({k:convert(k,x) for k,x in raw.items()})


def context(z,n,lag):
    for key,s in lag['methods'].items():
        for r in s:
            field=r['field']
            name=LAGS[field] if field in LAGS else guide.field(field)
            tag=field+' / '+str(r['lag'])
            w=r['high_years']
            good,total=tabs.annual(z,'滞后',key,tag,'高成本净差',w)
            tabs.annual(z,'滞后',key,tag,'误差改善',r.get('mae_years',{}))
            a,b=tabs.interval(r,'high')
            c,d=tabs.interval(r,'mae')
            t=tabs.pick(r,*tabs.DEFINITIONS['context_lags'])
            t.update(arm=key,label=guide.method(key,n),title=name,lo=a,hi=b,mae_lo=c,mae_hi=d,
                     status=guide.result(r['high_days'],w,(a,b),r['changed']),good=good,years=total)
            z['context_lags'].append(t)
            z['gap']=max(z['gap'],r['gap'])
    z['lag_replay']=lag.get('replay',{}).get('count',0)


def find(arr,**kw):
    out=[r for r in arr if all(r.get(k)==v for k,v in kw.items())]
    if len(out)>1:
        raise ValueError('Ambiguous pairing '+str(kw))
    return out[0] if out else {}


def ticker(z,asset):
    return find(z['positions'],asset=asset).get('ticker') or asset


def summarize(z,n,theme,daily):
    b=theme is None
    kind='一级行业' if b else 'ETF成分组' if n.startswith('fund_') else '主题并集'
    label=base.NAMES[n] if b else n[5:] if n.startswith('fund_') else guide.THEMES[n]
    c=find(z['matched'],候选='AB34',参照='AB8')
    def base_pair(arm,ref='rs20'):
        return find(z['common'],arm=arm,reference=ref)
    v=base_pair('AB34','AB8')
    def effects(k):
        return find(z['effects'],拆分项=k).get('净差')
    def triple(pair):
        return find(z['three'],比较=pair).get('高成本净差')
    p=find(z['steps'],对照='peer-local')
    m=find(z['minutes'],比较及指标='Cum34-AB34/top')
    t=find(z['removal'],比较强弱的输入='AB34')
    num=v.get('slots')
    if not b and (num!=z['stats']['days'] or v['paired']!=z['stats']['paired']):
        raise ValueError('Mismatched three-way inputs '+n)
    coverage=z['coverage'][0]
    if coverage['基准']!=daily['anchor']:
        raise ValueError('Anchor changed for '+n)
    row=dict(kind=kind,label=label,parent=guide.THEMES.get(theme),anchor=daily['anchor'],assets=daily['assets'],
        eligible=daily['eligible'],available=daily['available'],ranking_days=daily['ranking_days'],
        singles=daily['singletons'],dates=daily['days'],first=c.get('首个共同日'),last=c.get('末个共同日'),
        slots=num,paired=v.get('paired'),lost=v.get('lost'),different=v.get('different'),
        gross=v.get('gross'),normal=v.get('normal'),gain=v.get('high'),floor=v.get('floor'),
        vsrs=base_pair('AB34').get('high'),strength=base_pair('AB8').get('high'),
        h32=triple('H32-H8'),h34=triple('H34-H32'),peer=p.get('高成本净差'),cut=p.get('剔除后高成本净差'),
        minute=m.get('平均改善'),minute_days=m.get('共同日'),average=c.get('九路共同行')/num if num else None,
        size=z.get('stats',{}).get('breadth',{}).get('2',0) if not b else None,
        top=ticker(z,t.get('贡献最大证券')),before=t.get('高成本净差'),after=t.get('剔除后净差'),
        score=effects('scores'),slate=effects('slate'),total=effects('total'))
    if row['paired']:
        if not math.isclose(row['vsrs'],row['gain']+row['strength'],abs_tol=1.e-7):
            raise ValueError('Shared return does not reconcile')
        if not b and not math.isclose(row['before'],row['vsrs'],abs_tol=1.e-7):
            raise ValueError('Unmatched stock stress')
    if row['total'] is not None and not math.isclose(row['total'],row['score']+row['slate'],abs_tol=1.e-7):
        raise ValueError('Inconsistent score and pool effects')
    if z['gap']>1.e-10:
        raise ValueError('Wrong forecast reproduction')
    z['groups']=[row]
    z['parent']=theme
    del z['matched']


def order(jobs):
    groups=jobs['daily-themes'].mapping
    if set(groups.values())!=set(guide.THEMES):
        raise ValueError('Unexpected theme label')
    out=list(guide.SECTORS)
    for t in guide.THEMES:
        funds=sorted(k for k,v in groups.items() if v==t and k.startswith('fund_'))
        if t=='semiconductors':
            from .t3_long_fund_tables import SEMIS
            fixed=['fund_'+a for a in SEMIS]
            if sorted(fixed)!=funds:
                raise ValueError('Unexpected semiconductor groups')
            funds=fixed
        out.extend([t,*funds])
    return out


def assemble(jobs):
    groups={n:defaultdict(list) for n in order(jobs)}
    for scope in parent.SCOPES:
        key='daily-'+scope
        signed(jobs[key],groups)
        for n,theme in jobs[key].mapping.items():
            z=groups[n]
            d=tabs.read(jobs[key],n)
            minute=(tabs.read(jobs['minute-'+scope],n) if 'minute-'+scope in jobs else dict(anchor=d['anchor'],methods={}))
            alg=tabs.read(jobs['models-'+scope],n)
            hold=tabs.read(jobs['holdings-themes'],n) if scope=='themes' else None
            tabs.run(z,n,d,minute,alg,hold)
            if n in jobs['lag-'+scope].mapping:
                context(z,n,tabs.read(jobs['lag-'+scope],n))
            summarize(z,n,theme if scope=='themes' else None,d)
            for table in tabs.DEFINITIONS:
                z.setdefault(table,[])
    return groups
