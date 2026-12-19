"""Reconcile a bounded V4 position release and its previous and price-only cohorts."""
from collections import Counter,defaultdict
from datetime import datetime
from decimal import Decimal as D
import argparse

from . import pipeline, storage, t5_v4_expand as ex, t5_v4_horizons as hz
from .layout import safe_child


def require(test):
    if not test:
        raise ValueError('Unreconciled T5 historical coverage')


def previous(project):
    src=safe_child(project.data,'T5','reconstruction',ex.BASE,'v4')
    ex.base.verify(src,ex.BASE)
    holds={r['holding']:r['reason'] for r in hz._read(src,'holdings')}
    ready={v['sample']:v['pair_usd'] for v in hz._read(src,'labels') if v.get('five_ready')}
    return holds,ready


def compare(project,key,relative):
    base=ex.base
    sub=safe_child(project.data,'T5','reconstruction',key,'v4')
    def fetch(k):
        path=project.path('training','development','t5','protocols',k,'protocol.json')
        p=storage.read(path)
        require(storage.digest(p)==k)
        return p
    p=fetch(key)
    require(p['parent']==ex.BASE and p['cutoff']==base.STOP and not p['fit'] and not p['formal_test'])
    m=storage.read(sub/'manifest.json')
    require(m['protocol']==key and not m['formal_test'] and not m['training_started'])
    met=storage.read(project.path('results','development','t5','preparation',key,'coverage.json'))
    met.pop('resources')
    require(m==met)
    plan=fetch(ex.BASE)
    require(plan['cutoff']==base.STOP and not plan['fit'] and not plan['formal_test'])
    old,match=previous(project)
    root=safe_child(project.data,'T5','reconstruction',relative,'v4')
    meta=storage.read(project.path('results','development','t5','preparation',relative,'coverage.json'))
    require(meta['parent']==ex.BASE and meta['protocol']==relative and not meta['fit'] and not meta['formal_test'])
    require(storage.file_hash(root/'relative.jsonl.gz')==meta['files']['relative.jsonl.gz']['sha256'])
    extra={(x['asset'],x['at']) for x in hz._read(root,'relative') if x['ready']}
    require(len(extra)==meta['counts']['ready'])
    t2=base.t5_sector_oof.load(project,plan['t12_plan'],expected_run=plan['sector_run'])
    t3=ex.refresh.load(project,plan['t3_plan'],m['assets'],expected=p['t3'])
    counts=Counter()
    sets=defaultdict(set)
    by=defaultdict(Counter)
    asset_results={}
    for asset,receipt in m['assets'].items():
        folder=safe_child(sub,'assets',asset)
        a=storage.read(folder/'receipt.json')
        require(storage.digest(a)==receipt and a['protocol']==key and a['asset']==asset)
        for f,digest in a['files'].items():
            require(storage.file_hash(safe_child(folder,f))==digest)
        pos={}
        for x in hz._read(folder,'holdings'):
            hid=x['holding']
            require(hid not in pos and x['asset']==asset and hid in old)
            prev=old.pop(hid)
            if not x['reason']:
                pos[hid]=x
                counts['filled_holdings']+=1
                counts['old_positions_retained' if not prev else 'new_positions']+=1
                sets['filled_assets'].add(asset)
                by['filled_sector'][x['sector']]+=1
                by['filled_year'][x['entry_session'][:4]]+=1
            else:
                counts['lost_old_positions']+=int(not prev)
                by['entry_gaps'][x['reason']]+=1
        local=Counter()
        seen=set()
        for v,l,z in zip(*(hz._read(folder,k) for k in ('reviews','labels','horizons')),strict=True):
            sm,at,hid=v['sample'],v['at'],v['holding']
            require(sm==l['sample']==z['sample']==storage.digest([hid,at]) and sm not in seen)
            seen.add(sm)
            require(v['asset']==asset and hid==l['holding'] and at<base.STOP and pos[hid]['events'][-1]['known_at']<at)
            dt=datetime.fromisoformat(at)
            require(t2.lookup(dt,v['sector'])==v['market_sector'])
            counts['t2_linked']+=int(bool(v['market_sector']))
            signal=t3.lookup(dt,asset,v['sector'])
            require(signal==v['t3_current'])
            if v['age']>5:
                if signal:
                    require(v['stock_source']=='renewal' and v['stock_oof']==signal['prediction']
                            and signal['decision_at']<signal['available_at']<=at<signal['end_at']<base.STOP)
                    counts['extension.renewal']+=1
                else:
                    require(v['stock_oof'] is None and 'T3_seed_expired' in v['feature_gaps'])
                    counts['extension.missing']+=1
                if not v['state_gap'] and v['stock_source']=='renewal':
                    counts['extension_valid_state']+=1
            else:
                require(v['stock_source']=='origin' and v['stock_oof']==v['t3_at_entry'])
            counts['reviews']+=1
            counts['complete_inputs']+=int(not v['feature_gaps'])
            for h in ('H1','H2','H3'):
                w=z.get(h,{})
                if 'r' in w:
                    require(at<w['end_at']<=w['available_at']<base.STOP)
                    require(h!='H3' or v['phase']=='early')
                if 'contrast_usd' in w:
                    require(D(w['exit']['nav'])-D(z['immediate']['nav'])==D(w['contrast_usd']))
                    if not v['feature_gaps']:
                        counts[h+'_paired_inputs']+=1
            if l.get('pair_usd') is None:
                require(sm not in match)
                continue
            counts['paired']+=1
            require(not v['state_gap'] and at<l['terminal']<=l['available_at']<base.STOP and
                    z['H2']['paired_reference']==sm and z['H2']['available_at']==l['available_at'])
            b=l['actions']
            zero,hold=D(b[0]['nav']),D(b[-1]['nav'])
            require(len(b)==5 and D(l['pair_usd'])==hold-zero and zero==D(z['immediate']['nav']))
            if not l.get('five_ready'):
                continue
            counts['five_ready']+=1
            counts['H2_paired_inputs']+=1
            local['five_ready']+=1
            require(v['stock_oof'] is not None and not v['feature_gaps'] and v['Q']==v['H']==pos[hid]['shares'])
            require(D(z['Y_normalized'])==(hold-zero)/(D(v['H'])*D(str(v['mark']))))
            nav=D(l['nav_at_review'])
            for j,y in enumerate(b):
                require(y['percent']==j*25 and y['complete'])
                require(sum((D(k['quantity']) for k in (y['first'],y['later']) if k),D(0))==D(v['H']))
                x=(D(y['nav'])-zero)*10000/nav
                require(D(y['x_bp'])==x and D(y['g_bp'])==(D(y['nav'])-hold)*10000/nav and
                        D(y['d_bp2'])==min(x,D(0))**2)
            if sm in match:
                counts['old_ready_retained']+=1
                counts['old_y_changed']+=int(D(match.pop(sm))!=D(l['pair_usd']))
            if v['age']>5:
                sets['extended_assets'].add(asset)
                sets['extended_holds'].add(hid)
                counts['extended_nonpositive_ready']+=int(v['stock_oof']<=0)
            sets['asset_at'].add((asset,at))
            sets['asset_days'].add((asset,at[:10]))
            sets['days'].add(at[:10])
            sets['ready_assets'].add(asset)
            sets['ready_holds'].add(hid)
            sets['tier_'+l['endpoint_tier']].add(asset)
            by['ready_sector'][v['sector']]+=1
            by['ready_phase'][v['phase']]+=1
            by['ready_year'][at[:4]]+=1
            by['source'][l['endpoint_tier']]+=1
            if l['endpoint_tier']=='direct':
                sets['direct_holds'].add(hid)
                sets['direct_days'].add(at[:10])
                by['direct_sector'][v['sector']]+=1
                by['direct_phase'][v['phase']]+=1
        require(local['five_ready']==a['counts'].get('five_ready',0))
        asset_results[asset]=dict(holdings=len(pos),reviews=len(seen),ready=local['five_ready'])
    require(not old)
    counts['old_ready_missing']=len(match)
    for k in ('filled_holdings','reviews','t2_linked','paired','complete_inputs','five_ready',
              'extension.renewal','extension.missing','H1_paired_inputs','H2_paired_inputs','H3_paired_inputs'):
        require(counts[k]==m['counts'].get(k,0))
    require(len(sets['days'])==m['ready_dates'] and by['ready_sector']==m['by_sector'])
    out=dict(protocol=key,relative=relative,implementation=storage.file_hash(__file__),
             counts=counts,distinct={k:len(v) for k,v in sets.items()},by=by,
             relative_common=len(extra&sets['asset_at']),relative_only=len(extra-sets['asset_at']),
             union_assets=len(sets['ready_assets']|{k[0] for k in extra}),
             per_asset=asset_results,formal_test=False,fit=False)
    dest=project.path('results','development','t5','preparation',key,'verification',out['implementation'])
    storage.publish(dest,lambda tmp:storage.write(tmp/'audit.json',out))
    require(storage.digest(out)==storage.digest(storage.read(dest/'audit.json')))
    print(storage.encode({k:v for k,v in out.items() if k!='per_asset'}).decode(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key',required=True)
    parser.add_argument('--relative',required=True)
    args=parser.parse_args()
    compare(pipeline.LAYOUT,args.key,args.relative)
