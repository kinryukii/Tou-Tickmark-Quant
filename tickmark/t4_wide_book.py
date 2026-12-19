"""Normalized T4 OOF execution ledger joined by immutable stock-day and original order."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import csv
import gc
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (storage,study,t4_wide as w,t4_wide_run as runner,t4_wide_bank as b,
               t4_wide_bars as feeds,t4_timing_report as old,t4_research_score as score)
from .resources import JobMeter
from .t4_sector import single_writer

GROUPS=('context','legacy','intraday','pilot15','candidates','smooth','denseforest',
        'densesequence','paired','densepairedseq','backward','window')
BASE=(*old.SIMPLE_RULES,'simple_frozen','wait_matched')
REGIMES=('base','stress')
METRICS=dict(evidence='pre-2026 development, prior T4 and T3 outcomes exposed, chronological OOF predictions',
    primary='sector-side adaptive timing vs immediate and wait_10m, fixed 0.5 weight in model fusions',
    separate='buy and sell, 10 and 1000 shares. same stock-day-plan, no capital or order netting',
    baselines=BASE,retrained=['legacy.ten_gbr','intraday.r2_realtime'],
    reconstruction='simple_frozen selects on prior completed 20-session blocks by sector and side. wait_matched uses earlier OOF b_mars by sector, side, deadline and reconstructed order/capacity bin.',
    support='all admitted rank <=150 orders post warm-up remain visible. no-fit decisions use the registered fallback. matched feature contrasts require both model decisions without fallback.',
    outcome='same projected counterfactual for all policies. signed residual cost = side * 1e4 * (terminal/reference-1) * unfilled',
    measure='primary cost and fill jointly evidenced under both scenarios on both policies; positive saves costs or improves fill. equal weight per session, equal plans within date.',
    rows='one plan per ordered quantity and side. t=0 is open plus 60 minutes. executions from t+1 or t+2 under stress. maturity at latest next minute after close.',
    cutoffs=w.PROTOCOL['threshold'],confidence=score.SCORE_PROTOCOL,
    family='simultaneous centered studentized maxima for adaptive vs immediate and wait_10m across industry, side and regime; minimum 60 paired days and 200 plans. others exploratory',
    variants='matched minute-only, 8, local 16, peer 16, path 26 and 34; other timing candidates and historical controls reported separately')


def catalog(tape,pilot,groups=GROUPS):
    from tools.t4_wide_batch import TABLE
    if len(set(groups))!=len(groups):
        raise ValueError('Duplicate timing family')
    ref=b.frames_for(tape,runner.PILOT if pilot else None)
    fits={}
    specs={}
    arms=list(BASE)
    for name in groups:
        module=runner.family_module(TABLE[name][0])
        spec=runner.design(module,name,ref,pilot)
        specs[name]=spec
        fits[name]=runner.key_for(spec)
        arms.extend(name+'.'+arm for arm in spec['protocol']['rule']['arms'])
    if len(set(arms))!=len(arms):
        raise ValueError('Duplicate action identity')
    spec=dict(protocol=dict(target='T4',design=w.NAME,stage='historical settlement',cutoff=w.END,
                            assessment=METRICS,weight=.5,pilot=pilot,arms=arms),
              input=dict(projection=ref.id,blocks=storage.digest(ref.hashes),tape=tape),
              fit_identity=fits,protocol_id=storage.digest(METRICS),
              code=w.pipeline._implementation('t4_wide_book','t4_wide_run','t4_wide_bank',
                    't4_timing_report','t4_research_score','t4_research_replay'))
    key=storage.digest(dict(stage='evaluation',spec=spec))
    return SimpleNamespace(ref=ref,spec=spec,key=key,arms=tuple(arms),fits=fits,specs=specs,pilot=pilot)


def csvfile(path,rows,fields=None):
    if not rows and not fields:
        raise ValueError('Empty table '+str(path))
    if fields is None:
        fields=list(dict.fromkeys(k for item in rows for k in item))
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def where(cat,sector):
    return w.path('results','evaluation',cat.key,sector)


def seal_identity(cat,sector):
    return storage.digest((cat.key,sector))


def table(path):
    with open(path,'r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def legacy_rows(out,bk,orders,indices,offset,forecast):
    rows=orders[indices]
    n=len(rows)
    if not n:
        return
    leg=bk.load(rows,('legacy',))['legacy']
    info=bk.meta
    for d in np.unique(info['day'][rows]):
        mask=info['day'][rows]==d
        day=bk.name(int(d))
        for side in range(2):
            actual=leg[mask,:,15+side]
            fill=leg[mask,:,17]-leg[mask,:,18]
            for j,name in enumerate(('ten_gbr','ten_34','ten_control')):
                x=forecast[indices[mask],:,side,j]
                paired=np.isfinite(x)&np.isfinite(actual)&np.isfinite(fill)
                n=int(paired.sum())
                if n:
                    delta=actual[paired]
                    now=x[paired]>=0
                    out.append(dict(sector=bk.sector,day=day,side=w.SIDES[side],arm=name,plans=n,
                            saved_vs_immediate_bp=float(np.where(now,0.,-delta).mean()),
                            saved_vs_wait10_bp=float(np.where(now,delta,0.).mean()),
                            fill_delta_vs_immediate=float(np.where(now,0.,-fill[paired]).mean()),
                            fill_delta_vs_wait10=float(np.where(now,fill[paired],0.).mean()),
                            start_now=float(now.mean())))


def collect(cat,bk,rows,stage):
    n=len(rows)
    order=np.full(len(bk.meta['day']),-1,np.int32)
    order[rows]=np.arange(n,dtype=np.int32)
    acts=np.full((n,2,2,len(cat.arms)),-1,np.int16)
    code=np.full(acts.shape,6,np.int8)
    fits=[]
    legacy=[]
    links={}
    selection=[]
    digest=storage.digest(bk.commits)
    for name,key in cat.fits.items():
        training,oof=runner.locations(key,bk.sector)
        complete=training/'complete.json'
        m=storage.read(complete)
        links[name]=storage.file_hash(complete)
        rule=cat.specs[name]['protocol']['rule']
        origins=bk.folds(step=rule['step'],first=rule['first'])
        if (m['design']!=key or m['source']!=digest or m['sector']!=bk.sector
            or list(m['arms'])!=list(rule['arms']) or len(m['folds'])!=len(origins)):
            raise ValueError('Changed OOF series '+name)
        left=cat.arms.index(name+'.'+m['arms'][0])
        cols=slice(left,left+len(m['arms']))
        prev=None
        seen=0
        for f,entry in enumerate(m['folds']):
            day=entry[0]
            root=training/day
            fold=storage.read(root/'manifest.json')
            record=fold['info']
            if (storage.file_hash(root/'manifest.json')!=entry[1] or record['study']!=key or
                    record['inputs']!=digest or record['origin']!=origins[f] or
                    record['cutoff_ns']!=bk.cutoff(origins[f]) or record['previous']!=prev):
                raise ValueError('Broken fitted model chain')
            prev=storage.digest(entry)
            entry_info=dict(sector=bk.sector,group=name,origin=day,cutoff_ns=record['cutoff_ns'],
                        end_exclusive=record['end_exclusive'],fit=key,models=fold['models'],
                        model_hash=fold['files']['models.joblib'],fit_receipt=entry[1],seconds=fold['seconds'])
            fits.append(entry_info)
            if name=='context':
                for side,local in enumerate(fold['details']['by_side']):
                    selection.append(dict(sector=bk.sector,origin=day,side=w.SIDES[side],chosen=local['chosen'],
                            preceding_validation_days=local['past_days'],selected_available=local['chosen'] in local['active'],
                            history_paired_days=local['matched']['days'],history_plans=local['matched']['plans'],
                            history_rows=local['matched']['rows'],recent_tree_rows=local['hist']['rows'],
                            local_daily_inputs='|'.join(local['local'])))
            if f==len(origins)-1:
                if day!='terminal':
                    raise ValueError('Missing terminal training receipt')
                break
            target=oof/day
            manifest=storage.read(target/'manifest.json')
            part=bk.dates(origins[f],origins[f+1])
            if (storage.file_hash(target/'manifest.json')!=entry[2] or manifest['fit']!=entry[1]
                    or manifest['arms']!=m['arms'] or manifest['rows']!=len(part) or manifest['id']!=fold['id']):
                raise ValueError('OOF order set changed')
            entry_info.update(oof_receipt=entry[2],stock_days=len(part),score_seconds=manifest['seconds'])
            if not len(part):
                continue
            fields=['row','day','start','reason']
            if name=='legacy':
                fields.append('half_hour')
            output=runner.read_output(target,fields)
            if not (np.array_equal(output['row'],bk.meta['row'][part]) and np.array_equal(output['day'],bk.meta['day'][part])):
                raise ValueError('Original order misalignment')
            valid=np.flatnonzero(order[part]>=0)
            ix=order[part[valid]]
            if not np.array_equal(ix,np.arange(seen,seen+len(ix))):
                raise ValueError('Forward scoring order changed')
            seen+=len(ix)
            acts[ix,:,:,cols]=output['start'][valid]
            code[ix,:,:,cols]=output['reason'][valid]
            if name=='legacy':
                legacy_rows(legacy,bk,part,valid,seen,output['half_hour'])
        if seen!=n:
            raise ValueError('Incomplete sector forecast '+name)
    csvfile(stage/'folds.csv',fits)
    csvfile(stage/'selection.csv',selection)
    csvfile(stage/'legacy_half_hour.csv',legacy,['sector','day','side','arm','plans','saved_vs_immediate_bp',
              'saved_vs_wait10_bp','fill_delta_vs_immediate','fill_delta_vs_wait10','start_now'])
    return acts.reshape(4*n,-1),code.reshape(4*n,-1),links


class Controls:
    def __init__(self,cat,bk):
        self.bk=bk
        self.match=old.WaitMatch()
        self.match_i=cat.arms.index('backward.b_mars')
        self.screen=[old._SimpleSelection(),old._SimpleSelection()]
        self.fold=None
        self.frozen=None

    def update(self,a,acts,code):
        n=len(a['row'])
        end=np.repeat(a['width']-1,4)
        sched=np.repeat(a['schedule'][:,:,0].reshape(-1),2)
        h=a['history'][:,:,0]
        ratio=np.where(h[:,:,4]>0,np.inf,np.where(h[:,:,3]>0,np.nan,np.expm1(h[:,:,2]))).reshape(-1)
        base=len(old.SIMPLE_RULES)
        acts[:,:base]=np.column_stack((np.zeros(len(end)),np.full(len(end),10),end,sched))
        code[:,:len(BASE)]=0
        p=a['paths'].reshape(4*n,2,b.WIDTH,2)
        for d in np.unique(a['day']):
            day=self.bk.name(int(d))
            fold=(int(d)-self.bk.day0-b.FIRST)//20
            if self.fold!=fold:
                self.frozen=[old.SIMPLE_RULES.index(screen.choose()) for screen in self.screen]
                self.fold=fold
            orders=np.flatnonzero(np.repeat(a['day']==d,4))
            for side in (0,1):
                use=orders[side::2]
                acts[use,base]=acts[use,self.frozen[side]]
                raw=p[use[:,None],0,acts[use,:base]]
                valid=np.isfinite(raw).all(axis=(1,2))&(raw[:,:,1]>=0).all(axis=1)
                summary=old._SimpleMeans()
                summary.rows=int(valid.sum())
                if summary.rows:
                    sums=(raw[valid]-raw[valid,:1]).sum(axis=0)
                    for k,name in enumerate(old.SIMPLE_RULES):
                        summary.costs[name]=sums[k,0]
                        summary.fills[name]=sums[k,1]
                    self.screen[side].add(summary)
                for i in use:
                    name=w.SIDES[side]
                    cap=ratio[i//2]
                    v=self.match.choose(day,str(a['asset'][i//4]),name,cap,int(end[i]),int(sched[i]),
                                      quantity=str(w.SHARES[(i//2)%2]))
                    acts[i,base+1]=v['start']
                    code[i,base+1]=0 if v['fallback_at'] is None else 3
                    self.match.observe(day,name,cap,int(end[i]),int(acts[i,self.match_i]))
        return ratio.reshape(n,2)


def rows_aligned(bk,ids):
    days=bk.meta['day'][ids]
    # Never cut a date in half in the baseline selector.
    for left in np.unique(days//12):
        a,c=np.searchsorted(days,(left*12,left*12+12))
        yield a,c


def lookup(actions,p):
    n=len(actions)
    if p.shape!=(n,2,b.WIDTH,2):
        raise ValueError('Inconsistent scenario dimensions')
    unique,index=np.unique(np.where(actions>=0,actions+np.arange(n)[:,None]*b.WIDTH,-1),
                           return_inverse=True)
    index=index.reshape(actions.shape)
    if unique[0]==-1:
        unique=unique[1:]
        index-=1
    plan,minute=np.divmod(unique,b.WIDTH)
    result=p[plan,:,minute,:]
    if np.any((result[:,:,1]>1)|(result[:,:,1]<-2)):
        raise ValueError('Out-of-range fill evidence')
    return plan,minute,result,index


def label_times(bk,day):
    d=bk.name(int(day))
    op,close,_=bk.ref.calendar[d]
    op=datetime.fromisoformat(op)
    end=datetime.fromisoformat(close)
    return dict(day=d,decision_from=(op+timedelta(minutes=60)).isoformat(),
        earliest_execution=(op+timedelta(minutes=61)).isoformat(),deadline=(end-timedelta(minutes=7)).isoformat(),
        terminal=close,mature_by=(end+timedelta(minutes=1)).isoformat())


def source_info(cat,bk,ids):
    # The dated prior contains no labels. Re-link only the public roster and input clocks.
    folder,commit=feeds.daily.source()
    if folder.name!=cat.ref.tape['daily']:
        raise ValueError('Changed prior identity')
    key=bk.meta['row'][ids]
    order=np.argsort(key)
    sorted_id=key[order]
    data=[]
    offset=0
    columns=['asset','day','rank','sector','quarter','published','prior_at','reason','basis']
    for batch in pq.ParquetFile(folder/'prior.parquet').iter_batches(columns=columns,batch_size=16384,use_threads=False):
        end=offset+len(batch)
        first,last=np.searchsorted(sorted_id,(offset,end))
        if first<last:
            data.append(batch.take(pa.array(sorted_id[first:last]-offset)))
        offset=end
        if last==len(sorted_id):
            break
    raw=pa.Table.from_batches(data).take(pa.array(np.argsort(order)))
    if (not np.array_equal(raw['asset'].to_numpy(),bk.meta['asset'][ids]) or
        not np.array_equal(raw['rank'].to_numpy(),bk.meta['rank'][ids]) or
        set(raw['sector'].to_pylist())!={bk.sector}):
        raise ValueError('Changed public classification')
    sessions=np.array([bk.name(int(d)) for d in bk.meta['day'][ids]])
    if not np.array_equal(raw['day'].to_numpy(),sessions):
        raise ValueError('Wrong daily linkage')
    return raw


def output_sheet(cat,bk,stage,meter):
    m=bk.meta
    rows=np.flatnonzero((m['rank']<=150)&(m['day']>=bk.day0+b.FIRST))
    if not len(rows):
        raise ValueError('No eligible evaluation dates in sector')
    info=source_info(cat,bk,rows)
    acts,codes,links=collect(cat,bk,rows,stage)
    control=Controls(cat,bk)
    records=0
    n=len(rows)
    refs=np.empty((n,2))
    capacity=np.empty((n,2))
    ratios=np.empty((n,2))
    signals=np.empty((n,2))
    maps=np.lib.format.open_memmap(stage/'index.npy',mode='w+',dtype='<i4',shape=(4*n,len(cat.arms)))
    schema=pa.schema([('plan',pa.int32()),('minute',pa.int16()),('base_cost_bp',pa.float64()),
        ('base_fill',pa.float64()),('stress_cost_bp',pa.float64()),('stress_fill',pa.float64())])
    with pq.ParquetWriter(stage/'events.parquet',schema,compression='zstd',use_dictionary=False) as writer:
        for i,j in rows_aligned(bk,rows):
            w.guard(meter)
            a=bk.load(rows[i:j],fields=('history','schedule','paths','prices'))
            sl=slice(i*4,j*4)
            positions=acts[sl]
            reason=codes[sl]
            ratios[i:j]=control.update(a,positions,reason)
            refs[i:j]=a['prices']
            capacity[i:j]=a['history'][:,:,0,0]
            signals[i:j]=a['history'][:,:,0,1]
            if (np.any((positions<0)!=(reason==6)) or
                np.any(positions>=np.repeat(a['width'],4)[:,None])):
                raise ValueError('Mismatched T4 order bounds')
            p=a['paths'].reshape(-1,2,b.WIDTH,2)
            plan,minute,events,index=lookup(positions,p)
            values=events.reshape(-1,4)
            writer.write_table(pa.Table.from_arrays([pa.array(plan+4*i,type=pa.int32()),
                      pa.array(minute,type=pa.int16()),*[pa.array(column) for column in values.T]],schema=schema))
            # Codes are packed with the many-to-one action reference, code 6 has no event.
            if (len(plan)+records+1)*8>=2**31:
                raise OverflowError('Sector ledger too large')
            maps[sl]=np.where(index>=0,(1+records+index)*8+reason,6)
            records+=len(plan)
    maps.flush()
    del maps
    extra=dict(row_id=m['row'][rows],day_index=m['day'][rows],width=m['width'][rows],
       vendor=[feeds.VENDORS[i] for i in m['feed'][rows]],supplement=m['supplementary'][rows],
       prior34=np.isfinite(m['daily'][rows]).all(axis=1),reference=refs[:,0],terminal_price=refs[:,1],
       legacy_source=m['prior'][rows])
    for i,q in enumerate(w.SHARES):
        extra.update({'capacity_frac_'+str(q):capacity[:,i],'history_'+str(q):signals[:,i],
                      'order_to_capacity_'+str(q):ratios[:,i]})
    clock={int(d):label_times(bk,d) for d in np.unique(extra['day_index'])}
    for name in ('decision_from','earliest_execution','deadline','terminal','mature_by'):
        extra[name]=[clock[int(d)][name] for d in extra['day_index']]
    for k,column in extra.items():
        info=info.append_column(k,pa.array(column))
    pq.write_table(info,stage/'stock_days.parquet',compression='zstd')
    if records<4*n:
        raise ValueError('Lost execution paths')
    coverage=dict(days=n,prior34=int(extra['prior34'].sum()),plans=n*4,
              distinct_events=records,first=info['day'][0].as_py(),last=info['day'][-1].as_py())
    w.seal(stage,seal_identity(cat,bk.sector),catalog=cat.key,sector=bk.sector,
           cutoff_study=cat.spec['protocol'],arms=cat.arms,source=links,identities=cat.fits,
           codes=runner.CODES,coverage=coverage,calendar=[bk.name(i) for i in range(bk.day0+b.FIRST,bk.stop)],
           format=dict(plan='4 * stock_days row + [10 buy, 10 sell, 1000 buy, 1000 sell] zero based',
               index='one column per arm in manifest. value % 8 = reason; (value // 8) - 1 = event row or -1 for missing',
               fill='[0,1] = complete, <=-1 means prefix known only, lower bound = -1-value, NaN unknown',
               event='minute = commitment minutes after decision_from; base execution +1, stress +2; costs in bp'))


def execute(cat,sectors):
    meter=JobMeter()
    with study.track(w.scope(),'evaluation',cat.spec,planned_fit=cat.fits['context'],weight=.5) as trial:
        if trial.key!=cat.key:
            raise ValueError('Incorrect evaluation version')
        w.emit('evaluation',attempt=trial.attempt,identity=trial.key,pilot=cat.pilot)
        sizes=0
        manifest={}
        for sector in sectors:
            target=where(cat,sector)
            with single_writer(target.parent/('lock-'+sector)):
                if not target.exists():
                    bk=b.Bank(cat.ref,sector)
                    if storage.publish(target,lambda temp:output_sheet(cat,bk,temp,meter)):
                        sizes+=storage.tree_bytes(target)
                    del bk
                result=w.verify(target,seal_identity(cat,sector))
                for group,sha in result['source'].items():
                    fit,_=runner.locations(cat.fits[group],sector)
                    if storage.file_hash(fit/'complete.json')!=sha:
                        raise ValueError('A parent series has changed')
                manifest[sector]=storage.file_hash(target/'manifest.json')
                w.emit('settled',sector=sector,coverage=result['coverage'],bytes=sizes)
                gc.collect()
        trial.result=dict(ledger=cat.key,commits=manifest,new_bytes=sizes,new_fits=0,resources=meter.snapshot())
        w.emit('settlement_end',attempt=trial.attempt,bytes=sizes,resources=trial.result['resources'])


def main():
    parser=ArgumentParser()
    parser.add_argument('tape')
    parser.add_argument('sectors',nargs='+')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    sectors=w.SECTORS if args.sectors==['all'] else args.sectors
    if set(sectors)-set(w.SECTORS) or len(set(sectors))!=len(sectors):
        raise ValueError('Unexpected sector')
    execute(catalog(args.tape,args.pilot),sectors)


if __name__=='__main__':
    main()
