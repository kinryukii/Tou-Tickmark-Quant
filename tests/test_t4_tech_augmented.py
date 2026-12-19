"""Pre-cutoff synthetic tests for supplemental ETF identity, comparison and worker separation."""
import os,subprocess
from datetime import datetime,timezone
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tools import t4_tech_alpaca as archive
from tickmark import t4_tech_cards as cards
from tickmark import t4_tech_augmented as grid,t4_tech_augmented_report as report,t4_tech_augmented_run as jobs


class Alternative(TestCase):
    def test_complete_time_symbol_name_and_count_are_required(self):
        schema=dict(timestamp=pa.array([datetime(2022,2,4,15,tzinfo=timezone.utc)],type=pa.timestamp('us',tz='UTC')),
                    ticker=['PSI'],name=[archive.NAMES['PSI']])
        out=BytesIO()
        pq.write_table(pa.table(schema),out)
        source=pq.ParquetFile(out)
        obj=SimpleNamespace(meta=source.metadata,fields=source.schema.names,time='timestamp',ticker='ticker',admit={})
        row=['PSI',0,1,'2022-02-04','2022-02-04',archive.NAMES['PSI']]
        archive.Archive.select(obj,row,'PSI')
        self.assertIn(0,obj.admit)
        for k,new in [(0,'XSD'),(2,0),(3,'2022-02-03'),(4,archive.w.END),(5,'different fund')]:
            altered=row.copy()
            altered[k]=new
            obj.admit={}
            with self.assertRaises(ValueError):
                archive.Archive.select(obj,altered,'PSI')
            self.assertFalse(obj.admit)

    def test_session_never_combines_two_archive_revisions(self):
        a,b,c=archive.REVISIONS
        def source(lo,hi,i):
            return dict(detail=[['PSI',i,10,'2019-12-'+lo,'2019-12-'+hi,archive.NAMES['PSI']]])
        origin=dict(footers={a:source('03','08',7),b:source('01','10',12),c:source('05','07',2)})
        first,second=list(archive.segments(origin,'PSI'))
        self.assertEqual(first[1],{'2019-12-04','2019-12-05','2019-12-06','2019-12-07'})
        self.assertEqual(second[1],{'2019-12-02','2019-12-03','2019-12-08','2019-12-09'})
        self.assertFalse(first[1]&second[1])
        origin['footers'][a]['detail']+=source('09','12',9)['detail']
        with self.assertRaises(ValueError):
            list(archive.segments(origin,'PSI'))

    def test_subset_preserves_row_keys_and_does_not_reindex(self):
        def raw(folder,months):
            yield '2019-02',{77:{'asset':'PSI'},81:{'asset':'XSW'},83:{'asset':'XSD'}}
        month,day=next(grid.subset(raw,None,None))
        self.assertEqual(month,'2019-02')
        self.assertEqual(list(day),[77,83])

    def test_displaced_and_added_comparisons_are_not_netted_away(self):
        old=dict(dates={1:(1,True),2:(2,False)},paired={(1,0,0),(2,1,0)})
        new=dict(chosen=2,dates={**old['dates'],3:(3,True)},paired={(1,0,0),(1,0,1),(3,0,0)})
        x=report.difference('PSI',old,new)
        self.assertEqual([x[k] for k in ('before','after','same','gained','lost','delta','both34')],[2,3,1,2,1,1,3])
        new['dates'][1]=(2,True)
        with self.assertRaises(ValueError):
            report.difference('PSI',old,new)

    def test_separate_single_worker_and_all_phases(self):
        cli=SimpleNamespace(subject='batch',phase=None,key='key',profile='profile',serial='receipt',reserve=1390)
        expected=[(s,g) for s in jobs.SUBJECTS for g in jobs.train.PHASES]
        def controller(args):
            self.assertEqual(args.workers,1)
            self.assertEqual(args.slots,16)
            self.assertEqual(args.mode,'supplement')
            self.assertNotIn(args.mode,jobs.queue.TASKS)
            op=jobs.queue.Launcher(args)
            op.Popen(['python','-B','-u','-m','tickmark.t4_tech_open','key','etf_PSI','context'])
        with (patch.object(jobs,'validate'),patch.object(jobs.queue,'queue',return_value=(expected,dict.fromkeys(jobs.SUBJECTS,4),{})),
              patch.object(jobs.queue,'main_run',side_effect=controller),patch.object(jobs.original.subprocess,'Popen') as child):
            jobs.execute(cli)
        self.assertEqual(child.call_args.args[0][4:],[jobs.MODULE,'key','profile','receipt','etf_PSI','context'])
        if os.name=='nt':
            self.assertTrue(child.call_args.kwargs['creationflags']&subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        self.assertEqual(jobs.original.MODULE,'tickmark.t4_tech_fund_run')
        cli.subject='etf_FDN'
        cli.phase='intraday'
        with self.assertRaises(ValueError):
            jobs.execute(cli)

    def test_supplement_does_not_claim_a_replacement_gap(self):
        c=jobs.queue.Capacity()
        args=SimpleNamespace(mode='supplement',slots=16)
        self.assertEqual(jobs.queue.ACTIVE.count(args.mode),1)
        with patch.object(jobs.queue,'observed_workers',return_value=tuple(range(15))) as active:
            self.assertFalse(c.available(args,0,0))
            self.assertFalse(c.available(args,0,89))
            active.return_value=tuple(range(1,16))
            self.assertFalse(c.available(args,0,90))
            self.assertTrue(c.available(args,0,180))
            self.assertFalse(c.available(args,1,181))
            self.assertFalse(c.available(args,0,182))
            active.return_value=tuple(range(16))
            self.assertFalse(c.available(args,0,280))
            args.mode='instruments'
            self.assertFalse(c.available(args,0,281))
            active.return_value=tuple(range(15))
            self.assertTrue(c.available(args,0,282))

    def test_no_joint_coverage_has_no_point_estimate_or_interval(self):
        day=np.empty(0,np.int64)
        record,count,sums=cards.row_summary({},day,np.empty((0,4)),91,cards.stats.blocks(91))
        self.assertEqual(count.sum(),0)
        self.assertEqual(sums.dtype,np.float64)
        self.assertEqual((record['days'],record['orders'],record['enough']),(0,0,False))
        for metric in ('base_saved_bp','stress_saved_bp','base_fill_delta','stress_fill_delta'):
            self.assertIsNone(record[metric])
        for metric in ('cost_base','cost_stress','fill_base','fill_stress'):
            self.assertIsNone(record[metric+'_lo95'])
            self.assertIsNone(record[metric+'_hi95'])

    def test_unchanged_supported_intervals_and_dates(self):
        day=np.repeat(np.arange(101),3)
        delta=np.arange(4*len(day),dtype=float).reshape(-1,4)/19
        weights=cards.stats.blocks(101)
        count,sums=cards.stats.combine(day,delta,101)
        expected=cards.stats.paired_measures(count,sums)
        expected['enough']=True
        _,samples=cards.stats.bootstrap(np.vstack((count,sums))[None],weights)
        cards.stats.bounds(expected,samples[0])
        actual,n,v=cards.row_summary({},day,delta,101,weights)
        self.assertEqual(expected,actual)
        self.assertTrue(np.array_equal(count,n))
        self.assertTrue(np.array_equal(sums,v))
