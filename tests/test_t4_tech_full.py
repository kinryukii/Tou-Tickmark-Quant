"""Synthetic checks for T4 order timing, lossless storage, cohort isolation and restart safety."""
from datetime import datetime,timedelta,timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import pyarrow as pa
import joblib
from tickmark import (t4_tech_etf_path as etf,t4_tech_etf_history as daily,t4_tech_views as view,
    t4_tech_stock as stocks,t4_tech_blocks as blocks,t4_tech_time_rules as rules,t4_tech_fast as fast,
    t4_tech_scores as summary,t4_tech_store as compact,t4_tech_binary as binary,
    t4_wide_bank as bank,t4_wide_context as ctx,t4_wide_run as run,t4_tech_universe as universe,
    t4_wide as w,t4_wide_two as two,t4_tech_open_bank as opened)
from tools import t4_tech_full as full,t4_tech_recover as recover
from collections import Counter,OrderedDict


def synthetic(n):
    rng=np.random.default_rng(7)
    length=355
    m=np.arange(n)
    x=dict(history=rng.standard_normal((n,2,length,5)).astype('f'),
           live=rng.standard_normal((n,length,9)).astype('f'),
           schedule=np.tile(np.arange(length,dtype='i2'),(n,2,1)),
           paths=rng.standard_normal((n,2,2,2,length,2)),daily=rng.standard_normal((n,34)),
           width=np.where(m%5==1,175,355).astype('i2'),day=(m//2).astype('i2'),row=m,idx=m,
           asset=np.where(m%2,'AAA','BBB'),ticker_id=np.where(m%2,101,202),rank=np.full(n,4))
    x['live'][:,:2,6:]=np.nan
    x['live'][::4,19,0]=np.nan
    x['paths'][::8,:,:,0,25,0]=np.nan
    x['daily'][::6]=np.nan
    x['schedule'][x['width']==175,:,175:]=174
    return x


class Example:
    def __init__(self,n=60):
        self.meta=synthetic(n)
        self.day0=0

    def load(self,ids,fields=bank.NORMAL,side=None,stress=None):
        out={k:z[ids] for k,z in self.meta.items() if k not in blocks.GRID or k in fields}
        if 'paths' in out:
            out['paths']=view.path_subset(out['paths'],side,stress)
        return out

    def name(self,i):
        return (datetime(2020,1,1)+timedelta(days=int(i))).date().isoformat()


class OpeningKernels(unittest.TestCase):
    def test_clock_and_warm_release(self):
        self.assertEqual((bank.WIDTH,w.PROTOCOL['orders']['first_minute']),(324,60))
        with rules.activate():
            T=bank.WIDTH
            x=synthetic(10)
            ends=bank.deadline(x['width'])
            rng=np.random.default_rng(44)
            values=rng.standard_normal((20,T))
            values[:2,:]=-.2
            values[1,6]=np.nan
            values[2,0]=np.nan
            values[:,:2]=np.nan
            controls=x['schedule'].reshape(-1,T)
            for p in (values,values.view(rules.AwaitFullWindow)):
                for waits in (True,False):
                    orig=bank.choose(p,controls,ends,waits=waits)
                    opt=rules.aligned_choice(fast.choose)(p,controls,ends,waits=waits)
                    for a,b in zip(orig,opt,strict=True):
                        np.testing.assert_array_equal(a,b)
            for side in (0,1):
                np.testing.assert_array_equal(bank.fixed(x,T,side),fast.fixed(x,T,side))
                shrunk=rules.trim({k:v for k,v in x.items() if k!='paths'})
                np.testing.assert_array_equal(bank.fixed(shrunk,T-2,side),fast.fixed(shrunk,T-2,side))
        self.assertEqual(bank.WIDTH,324)

    def test_training_parity(self):
        source=Example()
        ids=np.arange(60)
        with rules.activate():
            for side in (0,1):
                a=ctx.train_rows(source,ids,side,sampled=True)
                b=fast.train_rows(source,ids,side,sampled=True)
                for old,new in zip(a,b,strict=True):
                    np.testing.assert_array_equal(old,new)
                for step in (1,15):
                    engine=SimpleNamespace(bk=source)
                    args=(engine,ids,side,None,step,150)
                    for base,opt in zip(two.rows(*args),fast.stage_rows(*args),strict=True):
                        for old,new in zip(base,opt,strict=True):
                            np.testing.assert_array_equal(old,new)

    def test_stock_fits_are_disjoint(self):
        source=Example()
        ids=np.arange(60)
        with rules.activate():
            results={}
            stocks.accumulate(results,source,ids,lambda:None)
            self.assertEqual(set(results),{'AAA','BBB'})
            head=stocks.fit_one(results['AAA'][0],ctx.COLS['local16'])
            self.assertIn('ridge_all34',head['pred'])
            self.assertEqual(head['counts']['unrestricted'][0],30)
            source.meta['paths'][::2]*=1000
            other={}
            stocks.accumulate(other,source,ids,lambda:None)
            for side in (0,1):
                for kind in ('unrestricted','matched'):
                    np.testing.assert_array_equal(results['AAA'][side][kind]['gram'],other['AAA'][side][kind]['gram'])
            self.assertFalse(np.array_equal(results['BBB'][0]['matched']['gram'],other['BBB'][0]['matched']['gram']))
            out=run.Output(source,ids,stocks.ARMS)
            dummy=SimpleNamespace(bk=source,guard=lambda:None)
            stocks.predict(dummy,{'AAA':[head,head]},None,out)
            value=out.save()
            self.assertTrue(np.all(value['reason'][::2,:,:,out.where[stocks.ALL]]==3))
            self.assertTrue(np.all(value['start'][:,:,:,[out.where[stocks.LOCAL],out.where[stocks.ALL]]]>=0))
            self.assertTrue(np.all(value['start']<source.meta['width'][:,None,None,None]))

    def test_membership_evidence(self):
        a=np.zeros(3,view.SCHEMA)
        a['row']=[0,2,4]
        a['day']=[0,0,2]
        a['which']=[0,1,1]
        a['rank']=5
        a['funds']=[0,2,1]
        a['sector']=['XLK','unknown','XLI']
        table=a.copy()
        table['funds'][0]=3
        view.align(a,table)
        self.assertEqual(view.group_mask(a,'hold_ABC',['ABC','XYZ']).tolist(),[True,False,True])
        self.assertEqual(view.group_mask(a,'hold_XYZ',['ABC','XYZ']).tolist(),[True,True,False])
        self.assertEqual(view.group_mask(a,'XLI',['ABC','XYZ']).tolist(),[False,False,True])
        a['funds'][2]=3
        with self.assertRaises(ValueError):
            view.align(a,table)


class Receipts(unittest.TestCase):
    def test_envelopes_restore_through_normal_load(self):
        x={'arms':('a','b'),'m':np.arange(100,dtype='<f8').reshape(10,10)}
        for fmt in (compact.Packed,binary.Packed):
            f=BytesIO()
            fmt.dump(x,f,protocol=5,compress=('zlib',2))
            f.seek(0)
            self.assertEqual(compact.data(joblib.load(f)),compact.data(x))
        with self.assertRaises(ValueError):
            binary.restore(3,b'fake',compact.CODEC.compress(b'345'))

    def test_daily_compression(self):
        with TemporaryDirectory(dir=w.LAYOUT.scope('training','engineering'),prefix='.t4-test-') as temp:
            f=Path(temp)/'series.npy'
            out=f.parent/summary.FILE
            np.save(f,np.arange(1000,dtype='<f8'))
            result=summary.pack(f,out)
            with pa.input_stream(str(out),compression='zstd') as z:
                self.assertEqual(f.read_bytes(),z.read())
            self.assertEqual(result['daily_bytes'],f.stat().st_size)

    def test_day_grid_cache_is_bounded(self):
        dtype=np.dtype([('x','<f8',(13,)),('y','<i2',(2,))])
        a=np.zeros(16,dtype)
        a['x'][:]=np.arange(16)[:,None]
        stream=BytesIO()
        offset=[0]
        for row in a:
            stream.write(blocks.CODEC.compress(row.tobytes()))
            offset.append(stream.tell())
        cache=OrderedDict()
        pos=np.array([0,5,7,8,8,10,12,14,15])
        got=view.read_grid(stream,dtype,np.asarray(offset),pos,cache,2,budget=2*dtype.itemsize)
        np.testing.assert_array_equal(got,a[pos])
        self.assertLessEqual(len(cache),2)

    def test_price_day_and_prior(self):
        op=datetime(2025,3,5,14,30,tzinfo=timezone.utc)
        seq=int(op.timestamp()*1e6)+np.arange(-1,391)*60_000_000
        prices=np.tile([10.,12.,9.,10.,50.],(len(seq),1))
        x=etf.project_day(seq,prices,op.isoformat(),(op+timedelta(minutes=390)).isoformat(),Counter())
        self.assertEqual(x.shape,(390,5))
        self.assertEqual(etf.source.classify(x)[0],28)
        x[:28]=np.nan
        self.assertEqual(etf.source.classify(x)[0],0)
        days=['2025-03-03','2025-03-04','2025-03-05']
        panel=dict(sessions=days,decision_at=[d+'T21:05:00+00:00' for d in days],adjusted_close=np.ones((3,1)))
        z=np.ones((3,1,34))
        spans=[(days[0],days[0]),(days[1],days[2])]
        self.assertEqual(daily.previous_view(panel,z,spans,1,0,days[1])[3],'new_segment')
        self.assertEqual(daily.previous_view(panel,z,spans,2,0,days[2])[2],z[2,0].tolist())
        panel['decision_at'][1]=days[2]
        with self.assertRaises(ValueError):
            daily.previous_view(panel,z,spans,2,0,days[2])
        with self.assertRaises(ValueError):
            recover.allowed_upper('2025-12')

    def test_empty_month_from_receipt_only(self):
        from contextlib import nullcontext
        m='2019-10'
        ready={'months':{m:'verified'}}
        setup=({'input':{'source':'dummy'}},'grid',None,None,None,ready)
        receipt=dict(coverage=dict(roster=1))
        event=SimpleNamespace()
        outcome=[]
        original=lambda *args: iter([('2019-09',{1:3}),('2019-11',{2:4})])
        def export(binding):
            outcome.extend(blocks.daily_batches(None,None,{'2019-09',m,'2019-11'}))
        with (TemporaryDirectory(dir=w.LAYOUT.scope('training','engineering'),prefix='.t4-test-') as temp,
              patch.object(w,'path',side_effect=lambda *p:Path(temp).joinpath(*p)),
              patch.object(blocks,'configuration',return_value=setup),
              patch.object(view.opened.sources,'location',return_value=Path(temp)),
              patch.object(view.storage,'file_hash',return_value='verified'),
              patch.object(w,'verify',return_value=receipt),
              patch.object(w.pipeline,'_implementation',return_value={}),
              patch.object(view.study,'track',return_value=nullcontext(event)) as register,
              patch.object(blocks,'daily_batches',original),
              patch.object(blocks,'export',side_effect=export)):
            with self.assertRaisesRegex(ValueError,'contains orders'):
                view.complete_calendar('input','grid')
            receipt['coverage']=dict(roster=0,eligible_at_decision=1)
            with self.assertRaisesRegex(ValueError,'contains orders'):
                view.complete_calendar('input','grid')
            register.assert_not_called()
            receipt['coverage']=dict(roster=0)
            view.complete_calendar('input','grid')
            self.assertEqual(outcome,[('2019-09',{1:3}),(m,{}),('2019-11',{2:4})])
            self.assertEqual(event.result['included'],[m])
            self.assertIs(blocks.daily_batches,original)

    def test_unavailable_etf_month_preserves_roster(self):
        months=['2019-09','2019-10']
        info=dict(calendar={'2019-09-03':[],'2019-10-01':[]},symbols=['ABC'],counts={'ABC':dict(plans=2)})
        def receipt(directory,key):
            n=dict(roster=1,days=1) if directory.name==months[0] else dict(roster=1,absent=1)
            return dict(month=directory.name,clock=etf.clock.POLICY,coverage=n)
        with (TemporaryDirectory(dir=w.LAYOUT.scope('training','engineering'),prefix='.t4-test-') as temp,
              patch.object(w,'path',side_effect=lambda *p:Path(temp)/p[-1]),
              patch.object(view.storage,'file_hash',return_value='verified'),
              patch.object(w,'verify',side_effect=receipt),
              patch.object(w,'seal') as seal):
            dest=Path(temp)
            (dest/months[0]).mkdir()
            np.savez(dest/months[0]/'index.npz',row=[0],day=[0],rank=[1],daily=np.ones((1,34)),
                     original_sector=['etf_ABC'],asset=['ABC'])
            etf.index(dest,'key',{'input':dict(months=months)},info,{m:'verified' for m in months})
            extra=seal.call_args.kwargs
            self.assertEqual(extra['rows'],1)
            self.assertEqual(extra['total'],dict(roster=2,days=1,absent=1))
            self.assertEqual(extra['coverage']['etf_ABC']['days'],1)
            self.assertEqual(np.load(dest/'order.npy')['month'].tolist(),[0])

    def test_task_graph(self):
        all_names=[*w.SECTORS,view.ALL,*['hold_X'+str(i) for i in range(27)]]
        counts={k:dict(days=10,score=0 if k=='XLU' else 5) for k in all_names}
        report=dict(symbols=['X'+str(i) for i in range(27)],coverage=counts)
        with patch.object(full.plan,'root',return_value=Path('unused')),patch.object(w,'verify',return_value=report):
            items,_,omitted=full.queue(SimpleNamespace(mode='stocks',key='demo'))
        self.assertFalse(omitted)
        self.assertEqual(len(items),37*18+1-2)
        self.assertNotIn(('XLU','score'),items)
        self.assertIn(('XLU','terminal'),items)
        self.assertIn((view.ALL,stocks.GROUP),items)
        self.assertFalse(any(name=='XLK' for name,phase in items))
        for item in items:
            self.assertTrue(set(full.depends(item))<=set(items))
        self.assertEqual(len(universe.FAMILIES),15)
        self.assertEqual(set(opened.UNIVERSES),{'XLK',*view.inputs.THEMES})
        self.assertEqual(len(full.EXTRA),3)


class ExtendedProof(unittest.TestCase):
    def test_fund_baselines_keep_observed_zero_and_both_scenarios(self):
        from tickmark import t4_tech_fund_supply as fs
        with fs.rules.activate():
            p=np.zeros((2,2,2,2,fs.bank.WIDTH,2))
            p[0,0,0,1,10,0]=np.nan
            p[1,1,1,0,0,1]=-1
            p[1,0,0,:,1:9,:]=np.nan
            evidence=fs.support(p)
            idx=np.array([(True,),(False,)],dtype=[('has_daily','?')])
            rows=fs.summarize('FAKE',np.ones(2,bool),idx,evidence)
            self.assertEqual([r['both'] for r in rows],[1,2,2,1])
            self.assertEqual([r['both34'] for r in rows],[0,1,1,1])
            self.assertEqual([r['normal'] for r in rows],[2,2,2,1])
            self.assertEqual([r['stress'] for r in rows],[1,2,2,2])
            self.assertEqual([r['delay10'] for r in rows],[1,2,2,2])
            self.assertEqual([r['immediate'] for r in rows],[2,2,2,1])

    def test_fund_evidence_rejects_old_clock_and_invalid_sizes(self):
        from tickmark import t4_tech_fund_supply as fs
        with self.assertRaises(ValueError):
            fs.support(np.zeros((1,2,2,2,fs.bank.WIDTH,2)))
        with fs.rules.activate():
            with self.assertRaises(ValueError):
                fs.support(np.zeros((1,2,1,2,fs.bank.WIDTH,2)))
            with self.assertRaises(ValueError):
                fs.support(np.zeros((1,2,2,2,324,2)))

    def test_resources_distinguish_kernel_and_process_time(self):
        from tickmark import t4_tech_application as a
        sample=lambda wall,elapsed,peak:dict(wall=wall,resources=dict(elapsed_s=elapsed,
                    process_peak_working_set_bytes=peak*a.MIB))
        x,y=sample(2,8,100),sample(1,7,103)
        self.assertEqual(a.differences(11,'check',x,y)['time_saved'],.125)
        self.assertEqual(a.differences(12,'cache',x,y)['time_saved'],.5)
        self.assertAlmostEqual(a.differences(12,'cache',x,y)['peak_saved'],-.03)

    def test_resource_report_requires_the_same_timing_results(self):
        from tickmark import t4_tech_application as a
        x=dict(input=dict(links={'A':'h'}),fit_identity={'intraday':'k'})
        conf=dict(protocol=dict(block=a.fills.BATCH),code={'app':'v'})
        y=dict(x,**conf,input=dict(x['input'],baseline='r'))
        r=dict(report='r',plans=12,subject='XLK',group='intraday',aggregates=[2,3])
        t=dict(r,report='new',reference='r')
        c=(conf,dict(subject=a.view.ALL,group='individual'))
        a.verify_timings((x,r),(y,t),c)
        for change in (dict(reference='s'),dict(plans=11),dict(aggregates=[3,2])):
            with self.assertRaises(ValueError):
                a.verify_timings((x,r),(y,dict(t,**change)),c)

    def test_application_distinguishes_terminal_and_cache_scope(self):
        from tickmark import t4_tech_application as a
        cfg=dict(receipt='x',limit=6)
        opt=dict(compute=dict(profile='p',opening=[1,2,3,4,6]),
                 storage=dict(bin_profile='s',use_bins=True),grid_cache=cfg)
        proj=dict(name='etf_Z',opening=a.clock.POLICY,optimizer=opt)
        spec=dict(protocol=dict(family='intraday',opening=a.clock.POLICY),input=dict(scope='full',projection=proj))
        key=a.run.key_for(spec)
        obj=dict(sector='etf_Z',design=key,fits=1,folds=[['2024-02-28','ok'],['terminal','end']])
        r=dict(fit=key,new_fits=1,new_bytes=2,resources=dict(process_peak_working_set_bytes=a.MIB,elapsed_s=.1),
               by_sector={'etf_Z':dict(saved_fits=1,origins=2,new_training_blocks=2)})
        with patch.object(a.run,'locations',return_value=(Path('mock'),None)),patch.object(a.storage,'read',return_value=obj),patch.object(a.storage,'file_hash',return_value='ok'):
            f=lambda g:a.verify_fit('fund',spec,r,'p','s',g)
            self.assertEqual(f(cfg)['peak_mib'],1)
            with self.assertRaises(ValueError):
                f(None)
            for bad in ([['2024-02-28','x'],['2024-03-01','y']],[[a.w.END,'x'],['terminal','y']]):
                obj['folds']=bad
                with self.assertRaises(ValueError):
                    f(cfg)

    def test_tournament_and_duplicate_peer_view(self):
        from tickmark import t4_tech_bins as bins
        source=Example(44)
        with rules.activate():
            for local in (ctx.COLS['local16'],ctx.COLS['peer16']):
                columns=dict(ctx.COLS,local16=local)
                old,counts=ctx.trees(source,np.arange(44),0,columns)
                with bins.activate(True):
                    new,checks=ctx.trees(source,np.arange(44),0,columns)
                self.assertEqual(counts,checks)
                self.assertEqual(list(old),list(new))
                self.assertEqual(len(old),6)
                for name in old:
                    self.assertEqual(compact.data(old[name]),compact.data(new[name]))
                if np.array_equal(local,ctx.COLS['peer16']):
                    self.assertIs(new['hist_peer16'],new['hist_local16'])

    def test_fixed_policy_identical_pair_denominator(self):
        from tickmark import t4_tech_cards as report
        bk=Example(44)
        bk.meta['day']+=bank.FIRST
        bk.stop=bank.FIRST+22
        bk.ref=SimpleNamespace(days=[bk.name(i) for i in range(bk.stop)])
        score=np.ones((44,2,2,3,4))
        score[:,:,:,0,:2]=2.
        score[:,:,:,1,:2]=3.
        score[:,:,:,2,:2]=6.
        score[0,0,0,2,3]=-1.
        score[1,1,0,1,0]=np.nan
        times=np.zeros((44,2,2,1),np.int16)
        rows,assets,years=report.aggregate(bk,np.arange(44),score,times,times,'intraday','XLK')
        take=[r for r in rows if r['side']=='buy' and r['quantity']=='all']
        self.assertEqual([r['orders'] for r in take],[86,86])
        self.assertEqual([r['base_saved_bp'] for r in take],[1.,4.])
        self.assertEqual(take[0]['base_fill_delta'],0.)
        self.assertEqual(take[0]['days'],22)
        self.assertFalse(take[0]['enough'])
        self.assertEqual(len(assets),8)
        self.assertEqual(len(years),4)

    def test_joint_feature_support_and_stride_contrasts(self):
        from tickmark import t4_tech_groups as groups
        self.assertEqual(len(groups.ARMS[groups.ADDED]),18)
        self.assertEqual(len(groups.ARMS[groups.LOCAL]),6)
        self.assertEqual(len(groups.pairs(groups.ADDED)),9)
        bk=Example(44)
        bk.meta['day']+=bank.FIRST
        bk.stop=bank.FIRST+22
        policies=groups.ARMS[groups.LOCAL]
        n=len(policies)
        values=np.ones((44,2,2,n+2,4))
        values[...,policies.index('ridge_minute'),:2]=2.
        starts=np.zeros((44,2,2,n),dtype=np.int16)
        codes=np.zeros_like(starts,dtype=np.int8)
        codes[0,0,0,1]=6
        starts[0,0,0,1]=-1
        codes[1,0,0,0]=2
        values[2,0,0,-2,3]=-1.2
        values[3,0,0,2,0]=np.nan
        untouched=values.copy()
        meta=groups.common(values,starts,codes,groups.LOCAL)
        self.assertEqual(meta['paired_common_direct'],172)
        self.assertEqual(meta['common_direct'],174)
        self.assertTrue(np.isnan(values[:4,0,0]).all())
        self.assertTrue(np.isfinite(values[:,1]).all())
        rows=list(groups.deltas(bk,np.arange(44),values,groups.LOCAL,'dummy'))
        self.assertEqual(len(rows),30)
        self.assertEqual({z['orders'] for z in rows if z['side']=='buy' and z['quantity']=='all'},{84})
        self.assertEqual({z['base_saved_bp'] for z in rows},{1.0})
        repeated=np.tile(untouched[...,:1,:],(1,1,1,20,1))
        copy=repeated.copy()
        reason=np.zeros(repeated.shape[:-2]+(18,),np.int8)
        reason[0,0,0,0]=3
        groups.common(repeated,reason,reason,groups.ADDED)
        np.testing.assert_array_equal(repeated,copy)

    def test_same_order_cross_scope(self):
        from tickmark import t4_tech_relative as rel
        a=SimpleNamespace(calendar='same',keys=dict(row=np.array([11,13]),feed=np.array([1,2]),daily=np.array([np.nan,3.])))
        z=SimpleNamespace(calendar='same',keys=dict(row=np.array([9,13,11]),feed=np.array([1,2,1]),daily=np.array([2.,3.,np.nan])))
        i,j=rel.align(a,z,True)
        self.assertEqual(i.tolist(),[0,1])
        self.assertEqual(j.tolist(),[2,1])
        z.keys['feed'][1]=1
        with self.assertRaisesRegex(ValueError,'supply changed'):
            rel.align(a,z,True)
        z.keys['row'][1]=20
        with self.assertRaisesRegex(ValueError,'drop a group member'):
            rel.align(a,z,True)
        i,j=rel.align(a,z,False)
        self.assertEqual(i.tolist(),[0])
        bk=Example(44)
        bk.meta['day']+=bank.FIRST
        bk.stop=bank.FIRST+22
        n=len(rel.METHODS)
        values=np.ones((44,2,2,2*n+2,4))
        values[...,n:2*n,:2]=3.
        values[0,0,0,-1,3]=-1.
        times=np.zeros((44,2,2,2*n),np.int16)
        reasons=np.zeros_like(times,dtype=np.int8)
        reasons[1,0,0,0]=4
        reasons[2,0,0,3]=2
        reasons[3,0,0,n+3]=6
        times[3,0,0,n+3]=-1
        rows=rel.compare(bk,np.arange(44),times,reasons,values,'stock','industry')
        self.assertEqual(len(rows),48)
        buys=[r for r in rows if r['side']=='buy' and r['quantity']=='all']
        self.assertEqual([r['orders'] for r in buys],[87,87]+[85]*6)
        self.assertEqual(buys[0]['focal_direct'],86)
        self.assertEqual({r['base_saved_bp'] for r in buys},{2.})

    def test_stock_input_coverage_overlap(self):
        from tickmark import t4_tech_supply as supply
        x=np.zeros(4,view.SCHEMA)
        x['sector']=['XLK','XLK','XLV','unknown']
        x['funds']=[1,3,2,1]
        x['groups']=[1,3,2,1]
        x['has_daily']=[1,0,1,0]
        x['rank']=1
        selected={k:mask for _,k,_,mask in supply.selections(x,['A','B'])}
        self.assertEqual(selected['any_theme'].sum(),2)
        self.assertEqual(selected['any_etf'].sum(),4)
        self.assertEqual(selected['hold_A'].sum()+selected['hold_B'].sum(),5)
        a,m=supply.record('hold_A','holdings','A',selected['hold_A'],np.ones(4,bool),x,
                 np.array(['A','B','C','D']),np.array(['','lag','','lag']),['2021-02-12'])
        self.assertEqual((a['n_assets'],a['plans'],a['prior34'],a['unclassified']),(3,12,1,1))
        self.assertEqual([(y['reason'],y['days']) for y in m],[('lag',2)])
        x['funds'][1]=0
        with self.assertRaisesRegex(ValueError,'dated holding'):
            list(supply.selections(x,['A','B']))

    def test_digest_no_unmatched_baseline(self):
        from tickmark import t4_tech_digest as digest
        records=[]
        for side in w.SIDES:
            for r in digest.stats.BOTH:
                records.append(dict(quantity='all',arm='r2_realtime',name='XLK',side=side,reference=r,
                      days='60',plans='240',orders='200',prior34='34',direct='210',paired_direct='160',
                      first_decision='20',base_saved_bp='1.',stress_saved_bp='1.01',base_fill_delta='-0.005',
                      stress_fill_delta='-0.004'))
        def rows():
            return list(digest.combined('intraday','XLK',records))
        self.assertEqual([r['screen'] for r in rows()],['均达标','均达标'])
        records[1]['stress_fill_delta']='-0.0051'
        self.assertEqual(rows()[0]['screen'],'成交不足')
        records[1]['base_saved_bp']='0.99'
        self.assertEqual(rows()[0]['screen'],'两项不足')
        records[1]['orders']='199'
        with self.assertRaisesRegex(ValueError,'Denominator'):
            rows()
        records[0]['orders']='199'
        self.assertEqual(rows()[0]['screen'],'样本不足')
        records.append(records[0])
        with self.assertRaisesRegex(ValueError,'repeated'):
            rows()

    def test_verified_early_fill_views(self):
        from tickmark import t4_tech_fills as ff
        bk=SimpleNamespace(meta=dict(width=np.array([355,175])))
        timing=np.zeros((2,2,2,1),np.int16)
        values=np.ones((2,2,2,3,4))
        values[0,1,0,0,2]=.5
        values[1,0,1,0,3]=-1.2
        values[0,0,0,0,2]=0.
        with patch.object(ff,'tick_support',return_value=np.ones((2,390),np.int8)),patch.object(w,'guard'):
            report=ff.sheet(bk,np.arange(2),timing,values,('r2_realtime',),'XLK',None)
        r=[v for v in report['first_fill'] if v['side']=='both' and v['arm']=='r2_realtime']
        self.assertEqual(len(r),2)
        self.assertEqual((r[0]['positive'],r[0]['partial'],r[1]['unproved']),(7,1,1))
        self.assertEqual((r[0]['p50'],r[1]['p50']),(30,31))
        self.assertTrue(any(x['arm']=='wait_10m' and x['elapsed']==41 for x in report['minute_counts']))
        self.assertIn('10:00',ff.document(report['first_fill']))

    def test_bounded_first_fill_equal_with_cause_split(self):
        from tickmark import t4_tech_fills as ff,t4_tech_cards as cards
        ids=np.arange(17)
        bk=SimpleNamespace(meta=dict(width=np.where(ids%3,355,175),row=ids),
                           raw=lambda x:np.ones((len(x),390,5)))
        starts=np.zeros((17,2,2,2),np.int16)
        starts[::2,:,:,0]=2
        reason=np.zeros_like(starts,dtype=np.int8)
        reason[1,:,:,0]=3
        reason[4,:,:,1]=4
        methods=('ridge_unrestricted','all34_with_fallback')
        values=np.ones((len(ids),2,2,len(methods)+2,4))
        values[::3,0,1,0,2]=0
        values[3,1,1,0,3]=-1.1
        values[4,1,0,1,2]=np.nan
        values[::5,0,1,1,2]=.4
        with (patch.object(cards,'outcomes',side_effect=lambda bk,ix,s,g:values[ix]),
              patch.object(w,'guard')):
            a=ff.sheet(bk,ids,starts,values,methods,'test',None)
            b=ff.bounded(bk,ids,starts,reason,methods,'test',None,batch=5)
            for name in ('first_fill','minute_counts'):
                self.assertEqual(a[name],b[name])
            first=[r for r in b['reasons'] if r['side']=='both' and r['quantity']=='all' and r['code']==3]
            self.assertEqual((first[0]['started_first'],first[0]['earliest_base']),(4,4))
            self.assertIn('容量',ff.explanation(b['reasons']))
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                ff.bounded(bk,ids,starts,reason,methods,'test',None,batch=0)

    def test_instrument_cache_never_alters_order_bytes(self):
        from tickmark import t4_tech_cache as cache
        self.assertEqual(len(cache.MONTHS),30)
        self.assertEqual(cache.MONTHS[-1],'2016-01')
        rows=[(d,'m',d) for d in range(120)]
        layout=np.dtype([('marks','<f8',(4096,)),('minute','<i2')])
        with TemporaryDirectory(dir=w.LAYOUT.scope('training','engineering'),prefix='.t4-cache-') as folder:
            f=Path(folder)/'grid.bin'
            starts=[0]
            with f.open('wb') as fp:
                for d,m,pos in rows:
                    a=np.zeros(1,dtype=layout)
                    a['minute']=d
                    fp.write(blocks.CODEC.compress(a.tobytes()))
                    starts.append(fp.tell())
            plan=list(cache.windows(rows))
            groups={'m':(f,layout,np.asarray(starts))}
            base=cache.once(plan,groups,view.BUDGET)[0]
            compact=cache.once(plan,groups,64*layout.itemsize)[0]
            self.assertLess(compact['cache_bytes'],base['cache_bytes'])
            for k in ('signature','reads','rows'):
                self.assertEqual(base[k],compact[k])
            self.assertEqual(compact['reads'],120)
        a=dict(base,asset='F',days=618,cache_bytes=40*cache.MIB,wall=1,cpu=1,
               resources=dict(process_peak_working_set_bytes=220*cache.MIB))
        z=dict(a,cache_bytes=6*cache.MIB,resources=dict(process_peak_working_set_bytes=190*cache.MIB))
        self.assertTrue(cache.compare(a,z))
        self.assertFalse(cache.compare(a,dict(z,signature='changed')))
        self.assertFalse(cache.compare(a,dict(z,reads=121)))
        self.assertFalse(cache.compare(a,dict(z,cpu=1.11)))

    def test_certified_fund_worker_identity(self):
        from tickmark import t4_tech_fund_run as entry
        from contextlib import contextmanager
        from unittest.mock import patch
        import subprocess
        cfg=SimpleNamespace(key='index',profile='cost',serial='combined',mode='instruments')
        routed=entry.FundProcess(cfg)
        launcher=full.Launcher(cfg)
        argv=['python','-B','-u','-m','tickmark.t4_tech_open','index','etf_A','intraday']
        with patch.object(full,'subprocess',routed),patch.object(subprocess,'Popen') as popen:
            launcher.Popen(argv)
            self.assertEqual(popen.call_args.args[0][4:],[entry.MODULE,'index','cost','combined','etf_A','intraday'])
            with self.assertRaisesRegex(ValueError,'Unexpected ETF worker'):
                launcher.Popen([*argv[:6],'hold_A','context'])
            self.assertEqual(popen.call_count,1)
        original=view.read_grid
        @contextmanager
        def fake(base,support,key,name,optimizer,extra_code=()):
            yield optimizer,extra_code
        with patch.object(entry,'validate',return_value='standard'),patch.object(view,'provider',fake):
            choices=[]
            for phase in ('intraday','context','ledger'):
                with entry.resource('index','cost','combined',phase) as serial:
                    self.assertEqual(serial,'standard')
                    with view.provider(None,{'coverage':{'etf_A':1}},'index','etf_A',{}) as opts:
                        choices.append(opts)
                    if phase=='intraday':
                        self.assertEqual(view.read_grid.keywords['budget'],entry.cache.LIMIT)
                    else:
                        self.assertIs(view.read_grid,original)
                    with self.assertRaises(ValueError):
                        with view.provider(None,{'coverage':{'hold_A':1}},'index','hold_A',{}):
                            pass
            self.assertEqual(choices[0],choices[1])
            self.assertEqual(choices[1],choices[2])
            self.assertIs(view.read_grid,original)

    def test_registry_contains_approved_coverage(self):
        from tickmark import registry
        r=registry.component('T4')
        plan=r['opening_retrain']
        self.assertEqual(tuple(plan['families']),universe.FAMILIES)
        self.assertEqual(plan['individual']['minimum'],dict(days=10,plans=20))
        self.assertEqual(plan['active_clock']['earliest_execution'],30)
        self.assertEqual(plan['active_clock']['first_decision'],29)
        self.assertEqual(len(plan['sectors']),11)
        self.assertEqual(len(plan['themes']),9)
        self.assertEqual(plan['measurement']['combined'],'tickmark.t4_tech_speed')
        self.assertEqual(plan['evidence']['same_order'],'tickmark.t4_tech_relative')
        self.assertEqual(plan['evidence']['reader'],'tickmark.t4_tech_digest')

    def test_temporary_contrast_io(self):
        from tickmark import t4_wide_stats as stats
        with TemporaryDirectory(dir=w.LAYOUT.scope('training','engineering'),prefix='.t4-proof-') as base:
            stage=Path(base)/'scored'
            stage.mkdir()
            def fake(cat,sector,key,pairs,stage,meter):
                mapped=stats.np.lib.format.open_memmap(stage/'daily.npy',mode='w+',shape=(2,3,5,2),dtype='f8')
                mapped[:]=19.25
                mapped.flush()
                del mapped
                sample=stats.np.load(stage/'daily.npy',mmap_mode='r')
                self.assertEqual(sample[0,2,1,1],19.25)
                del sample
                stats.w.seal(stage,key,n=1)
            with patch.object(w,'path',return_value=Path(base)):
                summary.wrapper(fake)(None,'X','key',None,stage,None)
            checks=w.verify(stage,'key')
            self.assertIn(summary.FILE,checks['files'])
            self.assertNotIn('daily.npy',checks['files'])
            self.assertEqual(list(Path(base).iterdir()),[stage])


if __name__=='__main__':
    unittest.main()
