"""Independent cross-check of the price-only T5 release, with inspectable review-level exceptions."""
import csv
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from decimal import Decimal as D
import argparse
from pathlib import Path

from . import t5_simple as simple, t5_simple_events as events, pipeline,storage
from .layout import safe_child


def check(ok):
    if not ok:
        raise ValueError('Price-only delivery verification failed')


def _manual(folder, events_by_id, calendar, signals, gaps):
    headings=['证券','CUSIP','事件日','原缺口','影响旧复核','涉及建仓','证据类型','核验结论','股息类别',
              '原股美元','登记日','支付日','入账方式','备注','证据网址','公告','证据摘要']
    with (folder/'公司行动核验.csv').open('x',encoding='utf-8-sig',newline='') as output:
        w=csv.writer(output)
        w.writerow(headings)
        for (a,d),x in sorted(events_by_id.items(),key=lambda kv:(kv[1]['ticker'],kv[0][1])):
            method={'regular_cash':'普通现金股息按10%模拟预扣','cash_unspecified':'类别未定，10%仅作假设，单列',
                    'special_cash':'金额已确认，税类待核，不用于跨事件标签'}
            name={'regular_cash':'普通','cash_unspecified':'类别未定','special_cash':'特别'}
            action=method.get(x['category'],'不改股数和现金，另查原价与在池状态' if x['status']=='neutral' else '暂不采用')
            if x['status']=='cash' and not x.get('pay_at'):
                action+='。支付日未证，仅记应收'
            w.writerow([x['ticker'],a,d,'新增持仓交界日' if x['original']=='new_position_boundary' else events.LABEL[x['original']],x['affected'],'是' if x['entry'] else '否',
                      x['tier'],{'neutral':'无对应公司行动','cash':'确认每股金额','unresolved':'待核'}[x['status']],
                      name.get(x['category'],''),x['amount'] if x['status']=='cash' else '',x.get('record_date'),
                      (x.get('pay_at') or '')[:10],action,x['reason'],x.get('source') or x.get('sec'),
                      x.get('announcement'),x['evidence']])
    with (folder/'时钟与期末核验.csv').open('x',encoding='utf-8-sig',newline='') as output:
        w=csv.writer(output)
        w.writerow(['原复核日','下一交易日','旧缺口次数','处理','新支持条数','说明'])
        for (day,target),c in sorted(calendar.items()):
            w.writerow([day,target,c['total'],'单列短市' if target else '开发期终点',c['ready'],
                        '次日13时收市，改用纽约12:30，不计入同钟点H2' if target else '仅保留当日输入及有依据的日内标签'])
    with (folder/'T2逐次补值.csv').open('x',encoding='utf-8-sig',newline='') as output:
        w=csv.writer(output)
        w.writerow(['CUSIP','行业','持仓键','复核UTC','原缺口','信号决策UTC','最早有效UTC','结束UTC','行业预测','SPY成熟均值','相对预测','H1标签','H2原因','补值版本'])
        for row in sorted(signals):
            w.writerow(row)
    with (folder/'旧缺口去向.csv').open('x',encoding='utf-8-sig',newline='') as output:
        w=csv.writer(output)
        w.writerow(['原批状态','原批次数','同钟点五档可用','短市单列可用','有两端但缺输入','出池停止或跨出池','其他未齐','明细'])
        for name,group in sorted(gaps.items()):
            g=Counter(group)
            n=sum(g.values())
            pool=g['pool_end_before_target']+sum(v for k,v in g.items() if k.startswith('omitted.pool'))
            rest=n-g['H2_ready']-g['short_ready']-g['pair_missing_input']-pool
            w.writerow([name,n,g['H2_ready'],g['short_ready'],g['pair_missing_input'],pool,rest,storage.encode(group).decode()])


def _check_event_clock(review, labels, position, history):
    """Audit all three label horizons against event evidence, including neutral checks."""
    entry = position['entry_session']
    at = datetime.fromisoformat(review['at'])
    for label in (labels, labels['H1'], labels['H3']):
        if label.get('pair_usd') is None:
            continue
        maturity = datetime.fromisoformat(label['available_at'])
        for day, known, event in history:
            if entry <= day <= label['terminal'][:10]:
                check(known <= maturity)
                if day > entry:
                    check(event['status'] != 'unresolved' and event.get('category') != 'special_cash')
    # The single-entry cohort has no intervening sales. Rights can enter either
    # cash or receivables only once, after both the ex-date and disclosure.
    if review['H'] is not None:
        shares, expected = D(position['shares']), D(0)
        for d, known, event in history:
            if not entry < d <= review['at'][:10]:
                continue
            if known > at:
                break
            if event['status']=='cash' and event['category']!='special_cash':
                expected += shares * D(event['amount']) * D('0.90')
            if event['status']=='split':
                shares *= D(event['ratio'])
        check(D(review['H'])==shares)
        check(D(review['cash']) + D(review['dividend_rights']) == D(position['cash']) + expected)


def verify(project,key):
    path=safe_child(project.data,'T5','reconstruction',key,'simple')
    scope=storage.read(project.path('training','development','t5','protocols',key,'protocol.json'))
    check(storage.digest(scope)==key and scope['parent']==simple.PARENT and scope['scope']=='development' and
          not scope['formal_test'] and not scope['fit'] and scope['cutoff']==simple.STOP and
          scope.get('event_clock')==simple.EVENT_CLOCK and scope['source']==storage.file_hash(simple.__file__))
    main=storage.read(path/'manifest.json')
    result=project.path('results','development','t5','preparation',key)
    c=storage.read(result/'coverage.json')
    c.pop('resources')
    check(c==main and main['protocol']==key and main.get('event_clock')==simple.EVENT_CLOCK
          and not main['formal_test'] and not main['fit'])
    prev=storage.read(safe_child(project.data,'T5','reconstruction',simple.PARENT,'v4','manifest.json'))
    check(prev['protocol']==simple.PARENT and not prev['formal_test'] and set(main['assets'])==set(prev['assets']))
    inputs=simple.verified_events(project,scope['event_key'])
    check(scope['events']==storage.digest([[a,d,x] for (a,d),x in sorted(inputs.items())]))
    event_history=defaultdict(list)
    for (a,d),event in inputs.items():
        stamps=[datetime.fromisoformat(event[k]) for k in ('known_at','available_at') if event.get(k)]
        check(stamps and all(t.utcoffset() is not None for t in stamps))
        event_history[a].append((d,max(stamps),event))
    for history in event_history.values():
        history.sort(key=lambda item: item[0])
    pool=simple.membership.load(project,scope['pool'])
    signals=[]
    calendar=defaultdict(Counter)
    audit=Counter()
    phase=Counter()
    without_vol=Counter()
    early=Counter()
    for a,digest in main['assets'].items():
        folder=safe_child(path,'assets',a)
        doc=storage.read(folder/'receipt.json')
        check(storage.digest(doc)==digest and doc['protocol']==key and doc['asset']==a)
        for n,sha in doc['files'].items():
            check(storage.file_hash(safe_child(folder,n))==sha)
        pos={}
        oldpos,old=simple._old(project,a,prev['assets'][a])
        read=simple.hz._read
        for x in read(folder,'holdings'):
            hid=x['holding']
            check(hid in oldpos)
            if x['reason']:
                continue
            pos[hid]=x
            audit['holdings']+=1
            check(x['entry_membership']['status']=='in')
            check(not any(u['type']=='fill' and (u.get('execution_model')!='price_only' or
                       'market_volume' in u) for u in x['events']))
            order=next(u for u in x['events'] if u['type']=='fill')
            check(D(order['price'])*D(x['shares'])+D(order['fee'])==D(x['basis']))
            if x['entry_session']<'2021-01-01':
                early[(a,x['entry_session'])]+=1
        seen=set()
        for x,y in zip(read(folder,'reviews'),read(folder,'labels'),strict=True):
            at=x['at']
            hid=x['holding']
            sm=x['sample']
            dt=datetime.fromisoformat(at)
            check(sm==y['sample']==storage.digest([hid,at]) and sm not in seen and hid in pos and at<simple.STOP
                  and pool.lookup(dt,a)==x['membership'] and x['membership']['status']=='in')
            seen.add(sm)
            _check_event_clock(x,y,pos[hid],event_history[a])
            oldreason=old.pop(sm,'new_entry')
            check(y['previous']==oldreason and 'price_only' in y['flags'] and 'capacity_ignored' in y['flags'])
            if x['mark']:
                check(x['mark']['known_at']<=at and 0<x['mark']['lag_from_end']<=30)
            audit['reviews']+=1
            sec=x['market_sector']
            if sec:
                check(sec['decision_at']<sec['available_at']<=at<sec['end_at']<simple.STOP)
                if sec['run_id']==main['t2']['supplement_run']:
                    check(oldreason=='no_next_session_in_delivery' and y['reason']=='development_end')
                    signals.append([a,x['sector'],hid,at,'T2',sec['decision_at'],sec['available_at'],sec['end_at'],
                           sec['sector_prediction'],sec['spy_prediction'],sec['prediction'],
                           '有' if 'pair_usd' in y['H1'] else '无',y['reason'],sec['run_id']])
                    audit['patched_H1_ready']+=int(not x['feature_gaps'] and 'pair_usd' in y['H1'])
            else:
                audit['t2_missing']+=1
            if oldreason in ('next_review_outside_session','no_next_session_in_delivery'):
                group=(at[:10],(y['requested_at'] or '')[:10])
                calendar[group]['total']+=1
                calendar[group]['ready']+=int(y['ready'])
            for h in ('H1','H3'):
                out=y[h]
                if 'pair_usd' in out:
                    check(at<out['terminal']<=out['available_at']<simple.STOP and
                          pool.lookup(datetime.fromisoformat(out['terminal']),a)['status']=='in')
                    audit[h+'_ready']+=int(not x['feature_gaps'])
            if y.get('pair_usd') is None:
                check(not y['ready'])
                continue
            audit['paired']+=1
            end=datetime.fromisoformat(y['terminal'])-simple.sim.MIN
            check(at<y['terminal']<=y['available_at']<simple.STOP and pool.lookup(end,a)['status']=='in')
            if y['rule']=='short_to_last':
                check(end.hour in (16,17) and end.minute==30 and end.isoformat()<y['requested_at'])
            else:
                check(end.isoformat()==y['requested_at'])
            for f,z in ((y['quote'],dt),(y['deferred_quote'],end)):
                if f['source']=='prior_mark_proxy':
                    check(f['known_at']<=z.isoformat() and 0<f['lag_from_end']<=30)
                else:
                    check(f['source']=='minute_open' and f['bar']==z.isoformat())
            acts=y['actions']
            check(len(acts)==5 and D(y['pair_usd'])==D(acts[4]['nav'])-D(acts[0]['nav']))
            if not y['ready']:
                continue
            check(not x['feature_gaps'] and x['stock_oof'] is not None and x['H']==x['Q'] and x['H'] is not None)
            if x['age']>5:
                check(x['t3_current']['available_at']<=at<x['t3_current']['end_at'])
            h=D(x['H'])
            n=D(y['nav_at_review'])
            for j,b in enumerate(acts):
                legs=[u for u in (b['first'],b['later']) if u]
                check(all(u['execution_model']=='price_only' for u in legs) and b['percent']==j*25)
                check(sum((D(u['quantity']) for u in legs),D(0))==h)
                v=(D(b['nav'])-D(acts[0]['nav']))*10000/n
                check(D(b['x_bp'])==v and D(b['d_bp2'])==min(D(0),v)**2 and
                    D(b['g_bp'])==(D(b['nav'])-D(acts[4]['nav']))*10000/n)
                e=y.get('event')
                if e and e['status']=='cash':
                    check(e['category']!='special_cash')
                    check(D(b['dividend_net'])-D(acts[0]['dividend_net'])==D(b['target'])*D(e['amount'])*D('.9'))
            audit['all_ready']+=1
            if y['rule']=='H2':
                audit['H2_ready']+=1
                phase[x['phase']]+=1
                without_vol['fallback_any']+=int(any('mark_proxy' in f for f in y['flags']))
                without_vol['cash_tax_proxy']+=int('unclassified_cash_tax_proxy' in y['flags'])
                without_vol['sensitive']+=int('unclassified_cash_tax_proxy' in y['flags'] or
                                               any('mark_proxy' in f for f in y['flags']))
                if (a,pos[hid]['entry_session']) in early:
                    without_vol['early_ready']+=1
            else:
                audit['short_ready']+=1
        for row in read(folder,'audit'):
            if row['event']=='omitted':
                check(old.pop(row['sample'])==row['previous'])
                if row['previous'] in ('next_review_outside_session','no_next_session_in_delivery'):
                    audit['omitted_edge']+=1
        check(not old)
    for field in ('H2_ready','H1_ready','H3_ready','all_ready','paired','short_ready','reviews','holdings','t2_missing'):
        check(audit[field]==main['counts'].get(field,0))
    check(len(signals)==prev['counts']['t2_missing']==main['counts']['t2_patched'])
    check(sum(r['total'] for r in calendar.values())+audit['omitted_edge']==
          prev['counts']['label_gap.next_review_outside_session']+prev['counts']['label_gap.no_next_session_in_delivery'])
    facts=dict(protocol=key,event_clock=simple.EVENT_CLOCK,verifier=storage.file_hash(__file__),counts=audit,phase=phase,flags=without_vol,
               t2_filled=len(signals),early=[list(k) for k in sorted(early)],fit=False,formal_test=False)
    dest=project.path('analysis','development','t5','simple',key,facts['verifier'])
    storage.publish(dest,lambda tmp:_manual(tmp,inputs,calendar,signals,main['transitions']))
    counts={}
    for p in dest.glob('*.csv'):
        with p.open(encoding='utf-8-sig') as f:
            counts[p.name]=sum(1 for _ in csv.DictReader(f))
    check(counts['公司行动核验.csv']==len(inputs) and counts['T2逐次补值.csv']==len(signals)
          and counts['时钟与期末核验.csv']==len(calendar) and counts['旧缺口去向.csv']==len(main['transitions']))
    facts['files']={p.name:storage.file_hash(p) for p in dest.glob('*.csv')}
    target=safe_child(result,'verification',facts['verifier'])
    storage.publish(target,lambda tmp:storage.write(tmp/'audit.json',facts))
    check(storage.read(target/'audit.json')==facts)
    print(storage.encode(facts).decode())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key',required=True)
    verify(pipeline.LAYOUT,parser.parse_args().key)
