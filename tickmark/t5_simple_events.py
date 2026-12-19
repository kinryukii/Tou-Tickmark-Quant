"""T5 small-account historical action evidence. Never overrides pool or price eligibility."""
from collections import Counter, defaultdict
import csv
from datetime import timedelta
from decimal import Decimal as D
import gzip
import io
import json
import shutil
import subprocess

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (data, pipeline, storage, t3_cash_supply as cs, t5_data, t5_v4_anchors as anchors,
               t5_v4_price_source as supplement, t5_v4_inputs as sources,
               t5_history_daily as history, t5_simple_pool as pool)
from .layout import safe_child

SCOPE = 'd61865051fc0e03c33e8ac7780a35263b48117cf374197216d1488798fff41ef'
MAIN = '71675b13aa242b1a4894d96399821a7d59f3db041d5f5496447fc47e37a9d3f6'
STOP = '2026-01-01'
REASONS = ('distribution_share_basis_or_event_unverified','no_native_action_source',
           'split_check_unavailable','unverified_identity_or_price_basis')
LABEL = dict(zip(REASONS, ('分红', '日线行动缺口', '拆股状态', '身份或价格口径')))
LABEL['opening_action_unverified'] = '仅建仓'
COLUMNS = set(cs.NATIVE) | {'quarter','holding_cusip','whole_day_membership_proven',
                            'dividend_ids_with_prior_explicit_ex_date'}
TERMS = set(cs.LEDGER) | {'record_date','pay_date','withholding_basis'}


def check(ok):
    if not ok:
        raise ValueError('T5 event audit identity, dates or ledger reconciliation failed')


def protocol(project,key):
    obj = storage.read(project.path('training','development','t5','protocols',key,'protocol.json'))
    check(storage.digest(obj)==key and obj['scope']=='development' and obj['cutoff']==STOP
          and not obj['fit'] and not obj['formal_test'])
    return obj


def locations(project,key):
    return safe_child(project.data,'T5','reconstruction',key,'events')


def _focus(src, info, successor):
    """Separate first failed transition per holding from all dependent reviews."""
    counts, entries, distinct = Counter(), set(), defaultdict(set)
    for asset, digest in info['assets'].items():
        folder = safe_child(src,'assets',asset)
        rec = storage.read(folder/'receipt.json')
        check(storage.digest(rec)==digest and rec['protocol']==MAIN)
        def path(kind):
            f = safe_child(folder,kind+'.jsonl.gz')
            check(storage.file_hash(f)==rec['files'][f.name])
            return f
        if rec['counts'].get('entry_gap.opening_action_unverified'):
            with gzip.open(path('holdings')) as stream:
                for row in map(json.loads,stream):
                    if row['reason']=='opening_action_unverified':
                        entries.add((asset,row['entry_session']))
        if not any(rec['counts'].get('label_gap.'+r) for r in REASONS):
            continue
        first = {}
        with gzip.open(path('reviews')) as stream:
            for line in stream:
                if b'"state_gap":""' not in line:
                    row = json.loads(line)
                    if row['state_gap']:
                        first.setdefault(row['holding'],row['at'][:10])
        with gzip.open(path('labels')) as stream:
            for line in stream:
                if b'"actions":[' in line:
                    continue
                row = json.loads(line)
                why = row.get('reason')
                if why not in REASONS:
                    continue
                hid, at = row['holding'],row['at'][:10]
                day = min(d for d in (first.get(hid),successor.get(at)) if d)
                check(day<STOP and at<STOP)
                counts[asset,day,why] += 1
                distinct[asset,day].add(hid)
    for why in REASONS:
        check(sum(n for (_,_,r),n in counts.items() if r==why)==info['counts']['label_gap.'+why])
    check(len(entries)==info['counts']['entry_gap.opening_action_unverified'])
    for a,day in entries:
        if (a,day) not in distinct:
            counts[a,day,'opening_action_unverified']=0
    check(len(counts)==len(set(distinct)|entries))
    return counts, entries, distinct


def _native(root, design, keys):
    records = defaultdict(list)
    for part in design['parts']:
        lo,hi = part['first'],part['last']
        assets = {a for a,d in keys if lo<=d<=hi}
        if not assets:
            continue
        check('2019-11-18'<=lo<=hi<STOP)
        f = safe_child(root,part['path'])
        check(anchors._bounded(f,'date',part['sha256'])==(lo,hi))
        pf = pq.ParquetFile(f)
        idx = 'holding_cusip' if part['kind']=='historical_extension' else 'cusip'
        for b in pf.iter_batches(columns=sorted(COLUMNS & set(pf.schema.names)),batch_size=4096,use_threads=False):
            b=b.filter(pc.is_in(b.column(idx),value_set=pa.array(sorted(assets))))
            for row in b.to_pylist():
                row['date']=str(row['date'])[:10]
                pair=row[idx],row['date']
                if pair in keys:
                    row.update(cusip=row[idx],source_kind=part['kind'],partition=part['sha256'])
                    records[pair].append(row)
    return records


def _cash(root, ids):
    # Same anchored ID lookup as t3_cash_supply, with payment/record fields
    # needed by the stock ledger. Never decode the mixed source as a whole.
    check(ids and all(cs.EVENT.fullmatch(i) for i in ids))
    path=cs.ledger(root)
    with path.open(encoding='utf-8-sig') as stream:
        fields=next(csv.reader(stream))
    check(fields[0]=='event_id' and len(fields)==len(set(fields)) and TERMS<=set(fields))
    rg=shutil.which('rg')
    check(rg)
    out=subprocess.run([rg,'--no-config','--no-heading','--no-filename','--no-line-number',
                        '--color','never','-f','-','--',str(path)],timeout=90,
                       input=''.join('^'+i+',\n' for i in sorted(ids)).encode('ascii'),
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    rows={}
    for row in csv.DictReader(io.StringIO(out.stdout.decode('utf-8')),fieldnames=fields):
        k=row['event_id']
        check(k in ids and k not in rows and None not in row and row[fields[-1]] is not None
              and '2021-01-01'<=row['ex_date']<STOP)
        rows[k]={name:row[name] for name in sorted(TERMS)}
    check(set(rows)==ids)
    return rows


def classify(asset,day,rows,raw,div,cleared,clock):
    initial=dict(status='unresolved',category=None,amount=None,ratio=None,tier='unresolved',
                 known_at=None,available_at=(clock[1]+timedelta(minutes=5)).isoformat(),
                 pay_at=None,announcement=None)
    def reject(reason):
        return dict(initial,reason=reason)
    if not rows or any(r['cusip']!=asset or r['traded_cusip']!=asset or r['date']!=day for r in rows):
        return reject('证券身份或日期未核准')
    if raw and (raw[0] is None or raw[3]!=1):
        return reject('未复权档案冲突或存在拆股')
    base = next((r for r in rows if r['source_kind']=='native'),rows[0])
    neutral=dict(initial,status='neutral',tier='neutral',ratio='1',amount='0')
    if base['source_kind']=='historical_extension':
        interval=cleared.get((base['quarter'],asset,asset))
        if not interval or not interval[0]<=day<=interval[1] or (raw and raw[2]):
            return reject('扩展档案未核实公司行动')
        return dict(neutral,reason='同股身份及当季多源无行动区间可核。Dolt 价格单位未证，禁止据此补原价')
    action,gap=history._observation(base,False,action_only=True)
    if not div:
        if not action or gap or action[2]!=1 or (raw and raw[2]):
            return reject('原生记录无法证明无公司行动')
        for r in rows:
            if (r['splitFactor']!=1 or r.get('official_new_per_old') not in (None,1) or r['divCash']!=0
                    or r['split_event_id'] or r['dividend_event_ids'] or r['traded_ticker']!=base['traded_ticker']):
                return reject('跨分区记录冲突')
        if len(rows)>1:
            return dict(neutral,reason='原生记录与交界补充同股、现金为零、拆股因子均为 1')
        return dict(neutral,reason='原生日线可核无行动。整日披露标记不足，资格按实际名单另查')
    if (len(rows)!=1 or div['holding_cusip']!=asset or div['traded_cusip']!=asset or
            div['event_id']!=base['dividend_event_ids'] or div['symbol']!=base['traded_ticker'] or
            div['ex_date']!=day or div['verification_status']!=base['dividend_verification_statuses']
            or base['splitFactor']!=1 or base['split_event_id'] or base['official_new_per_old'] not in (None,1)
            or base['split_day_status']!='no_split_observed_in_checked_sources'):
        return reject('除息日、股息身份或拆股状态未能交叉核对')
    amount=D(div['cash_per_share'])
    check(amount.is_finite() and amount>0)
    if div['distribution_type'] not in ('regular_cash','special_cash','cash_unspecified'):
        return reject('无法作为现金分配')
    source=json.loads(div['source_amounts_json'],parse_float=D)
    def aligned(k):
        return {D(str(v)) for v in source.get(k,[])}=={amount}
    if div['currency'] not in ('','USD'):
        return reject('分红币种冲突')
    # Never replace an issuer value. A rounded vendor value may be
    # superseded only by exact agreement of raw Tiingo and exchange terms.
    if raw and D(str(raw[2]))!=amount:
        direct=D(str(raw[2]))
        if not (direct>0 and div['verification_status']=='exchange_record'
                and div['amount_source']=='dolt' and div['currency']=='USD'
                and abs(direct-amount)<=D('0.0005')):
            return reject('原股金额冲突')
        amount=direct
        if not (aligned('nasdaq_calendar') and aligned('nasdaq_quote')):
            return reject('交易所金额无法核对')
    issuer=(div['verification_status'] in cs.ISSUER and div['amount_basis']==cs.ISSUER[div['verification_status']]
            and div['known_from_et'] and base['dividend_ids_with_prior_notice']==div['event_id']
            and (aligned('SEC_issuer_filing') or aligned('issuer')))
    announced=None
    if issuer:
        announced=data._stamp(div['known_from_et'])
        if div['verification_status']=='issuer_filing_confirmed':
            if not (div['sec_accession'] and div['sec_public_latest_et']
                    and div['sec_evidence_status']=='issuer_amount_and_record_or_ex_date_matched'):
                return reject('发行人公告时点或金额未核实')
            announced=max(announced,data._stamp(div['sec_public_latest_et']))
        if announced>=clock[0].isoformat():
            return reject('未验证除息日前公告')
    if not raw and not (issuer and div['currency']=='USD' and div['payment_basis']=='per US-listed equity unit as reported'):
        return reject('缺少当日原股美元分红凭证，不能用调整价金额替代')
    if amount!=D(str(base['divCash'])) or div['amounts_disagree']!='0':
        if not (raw and aligned('nasdaq_calendar') and aligned('nasdaq_quote')):
            return reject('原股金额与调整价存在未解释冲突')
        reason='采用未复权 Tiingo 与交易所一致的原股金额，排除 Yahoo 调整或舍入值 '+str(base['divCash'])
    elif issuer:
        reason='此前发行人公告与除息日交叉核对'
    else:
        reason='未复权 Tiingo 与当期股息记录一致。仅作历史分红权利代理'
    return dict(initial,status='cash',category=div['distribution_type'],tier='issuer' if issuer else 'historical_proxy',
                amount=str(amount),ratio='1',announcement=announced,reason=reason)


def bind(project):
    scope=protocol(project,SCOPE)
    check(scope['parent']==MAIN and pipeline.CONFIG['development_end_exclusive']==STOP)
    e=protocol(project,MAIN)
    p=protocol(project,e['parent'])
    src=safe_child(project.data,'T5','reconstruction',MAIN,'v4')
    check(storage.file_hash(src/'manifest.json')==scope['parent_manifest'])
    w=storage.read(src/'manifest.json')
    check(w['protocol']==MAIN and not w['formal_test'] and not w['training_started'])
    for m in (anchors,supplement):
        check(storage.file_hash(m.__file__)==e['sources'][m.__name__])
    for m in (sources,history,t5_data):
        check(storage.file_hash(m.__file__)==p['sources'][m.__name__])
    check(storage.file_hash(safe_child(project.data,'T5','price-source',e['raw'],'manifest.json'))==e['raw_digest'])
    spec=dict(scope='development',stage='t5-simple-event-audit',target='T5',fit=False,formal_test=False,
              parent=MAIN,review=SCOPE,cutoff=STOP,code=storage.file_hash(__file__),
              pool=pool.binding(project),ledger_reader=storage.file_hash(cs.__file__),
              archive='Historical proxy only. No trading admission, no pool override or price repairs.',
              resolution='First action break per position, separate entry audit. Cash needs raw USD witness or issuer USD share proof. No volume or price assumptions.',
              timing='Dividend right on ex-date before trades, not a predictive feature. Ex-session close plus five minutes for historical confirmation. Payment only with identified session.',
              withholding='No tax class inferred. Fees and tax must be handled separately by simulation.')
    uid=storage.digest(spec)
    dest=project.path('training','development','t5','protocols',uid)
    storage.publish(dest,lambda tmp:storage.write(tmp/'protocol.json',spec))
    check(storage.digest(protocol(project,uid))==uid)
    return uid,spec,src,w,p,e


def build(project,uid,spec,src,w,p,e,folder):
    cal=p['calendar']
    c,s=t5_data._calendar(t5_data.shared_calendar_parts(project.data,cal['shared_calendar'],STOP),cal['source_identity'])
    counts,entries,holds=_focus(src,w,s)
    design=sources.protocol(project.data,'historical-daily',p['daily'])
    check(design['policy']['cutoff_exclusive']==STOP)
    clear=history._coverage(project.data,design,design['parts'])
    records=_native(project.data,design,{(a,day) for a,day,_ in counts})
    panel=anchors.raw_panel(project,e['archives'],{a for a,day in records},supplement.records(project,e['raw']))
    roster=pool.load(project,expected=spec['pool'])
    ids={z['dividend_event_ids'] for ll in records.values() for z in ll if z.get('dividend_event_ids')}
    dividends=_cash(project.data,ids)
    rows=[]
    status,usage=Counter(),Counter()
    for (a,day,why),n in sorted(counts.items()):
        items=records[a,day]
        check(items and day in c)
        asset=items[0]
        raw=panel[a].get(day)
        div=dividends.get(asset.get('dividend_event_ids'))
        x=classify(a,day,items,raw,div,clear,c[day])
        x.update(known_at=x['available_at'],asset=a,session=day,ticker=asset['traded_ticker'],
                 pool=roster.lookup(c[day][0],a)['status'],original=why,affected=n,
                 entry=(a,day) in entries,holdings=len(holds[a,day]),basis=asset['price_basis'],
                 partitions=[r['partition'] for r in items],raw_sha256=raw[5] if raw else None)
        if div:
            x.update(event=div['event_id'],evidence_source=div['verification_status'],
                     sec=div['sec_accession'] or '',ledger_hash=storage.digest(div),
                     withholding_basis=div['withholding_basis'])
            pay=div['pay_date']
            if pay and pay in c and day<=pay<STOP and x['status']=='cash':
                x['pay_at']=c[pay][1].isoformat()
        check(x['available_at']<STOP and not (x['pay_at'] and x['pay_at']>=STOP))
        x['evidence']=storage.digest(x)
        rows.append(x)
        status[x['status']]+=1
        usage[x['status']]+=n
    storage.write_lines(folder/'rows.jsonl',rows)
    storage.write(folder/'receipt.json',dict(protocol=uid,parent=MAIN,cutoff=STOP,
                  sha256=storage.file_hash(folder/'rows.jsonl'),events=len(rows),status=status,
                  reviews=usage,entry_count=len(entries),fit=False,formal_test=False))


def load(project,key):
    spec=protocol(project,key)
    check(spec['stage']=='t5-simple-event-audit' and spec['parent']==MAIN and spec['review']==SCOPE
          and spec['code']==storage.file_hash(__file__))
    folder=locations(project,key)
    rc=storage.read(folder/'receipt.json')
    check(rc['protocol']==key and rc['parent']==MAIN and rc['cutoff']==STOP
          and not rc['fit'] and not rc['formal_test'] and storage.file_hash(folder/'rows.jsonl')==rc['sha256'])
    out={}
    for row in storage.read_lines(folder/'rows.jsonl'):
        identity=row['asset'],row['session']
        check(identity not in out and row['session']<row['available_at']<STOP
              and storage.digest({k:v for k,v in row.items() if k!='evidence'})==row['evidence'])
        out[identity]=row
    check(len(out)==rc['events'])
    return out


def table(rows,path):
    headers=['证券','CUSIP','事件日','原主因','受影响复核次数','持仓段数','建仓缺口','池状态','核定','分红类别',
             '每股美元','支付日','发行人信息时刻UTC','核验成熟时刻UTC','备注','事件编号','SEC备案','证据SHA256']
    status={'neutral':'行动中性','cash':'现金分红','unresolved':'暂不采用'}
    categories={'regular_cash':'普通','special_cash':'特别','cash_unspecified':'类别未定'}
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(headers)
        for x in rows.values():
            writer.writerow([x['ticker'],x['asset'],x['session'],LABEL[x['original']],x['affected'],x['holdings'],
                    '是' if x['entry'] else '否',dict(out='池外',unknown='未核',**{'in':'池内'})[x['pool']],
                    status[x['status']],categories.get(x['category'],''),x['amount'] if x['status']=='cash' else '',
                    (x.get('pay_at') or '')[:10],x['announcement'],x['available_at'],x['reason'],x.get('event',''),
                    x.get('sec',''),x['evidence']])


def run(project):
    uid,*args=bind(project)
    folder=locations(project,uid)
    print('event protocol',uid,flush=True)
    storage.publish(folder,lambda tmp:build(project,uid,*args,tmp))
    rows=load(project,uid)
    dest=project.path('analysis','development','t5','events',uid)
    name='T5_公司行动逐项核验.csv'
    storage.publish(dest,lambda tmp:table(rows,tmp/name))
    with (dest/name).open(encoding='utf-8-sig') as f:
        checks=list(csv.DictReader(f))
    check([x['证据SHA256'] for x in checks]==[x['evidence'] for x in rows.values()])
    print(storage.read(folder/'receipt.json'))
    print(Counter((x['tier'],x['category'],x['pool']) for x in rows.values()))
    print([(x['ticker'],x['session'],x['reason']) for x in rows.values() if x['status']=='unresolved'])


if __name__=='__main__':
    run(pipeline.LAYOUT)
