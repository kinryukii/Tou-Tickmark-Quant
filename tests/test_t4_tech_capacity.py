"""Finite worker monitoring. Exercise synthetic checkpoints without running any fit."""
from datetime import datetime,timezone,timedelta
from unittest import TestCase
from unittest.mock import patch
import os
from pathlib import Path
from tools import t4_tech_batch as batch,t4_tech_full as dispatch


class Monitor(TestCase):
    def setUp(self):
        self.now=datetime(2025,6,3,13,30,tzinfo=timezone.utc)
        self.snap=dict(phase='running',binding='k',check=False,updated=(self.now-timedelta(seconds=311)).isoformat(),
                       live={'XLK/backward':dict(attempt=7,design='d',pid=39)})
        self.job=(('XLK','backward'),'k','started',dict(design='d'))

    def test_link_to_verified_assignments_only(self):
        with patch.object(batch,'entry',return_value=self.job) as lookup:
            self.assertEqual(batch.linked_jobs(self.snap,'k',[7],self.now),[('XLK','backward')])
            for numbers in ([],[8],[7,7]):
                with self.assertRaises(ValueError):
                    batch.linked_jobs(self.snap,'k',numbers,self.now)
            lookup.return_value=(*self.job[:3],dict(design='mismatch'))
            with self.assertRaises(ValueError):
                batch.linked_jobs(self.snap,'k',[7],self.now)
            self.assertEqual(lookup.call_count,2)

    def test_never_double_count_a_fresh_heartbeat(self):
        with patch.object(batch,'entry') as lookup,self.assertRaises(ValueError):
            batch.linked_jobs(self.snap,'k',[7],self.now-timedelta(seconds=105))
        lookup.assert_not_called()

    def test_require_sealed_ahead_and_no_launching(self):
        original=[('XLK','intraday')]
        extra=original+[('XLK','backward')]
        state=dict(phase='complete',items=['XLK/intraday'],live={},failed={},queued=[],completed={'XLK/intraday':{}})
        batch.follow_restore(state,original,extra)
        with self.assertRaises(ValueError):
            batch.follow_restore(dict(state,queued=['XLK/backward']),original,extra)
        continued=dict(state,phase='running',observe_only=True,items=list(map(batch.slug,extra)),live=self.snap['live'])
        batch.follow_restore(continued,original,extra)
        with self.assertRaises(ValueError):
            batch.follow_restore(dict(continued,completed={}),original,extra)

    def test_brief_lock_retries_only_the_identical_checkpoint(self):
        with patch.object(batch.storage,'atomic_write',side_effect=[PermissionError(),None]) as write,patch.object(batch,'sleep') as pause:
            batch.status_write('checkpoint',self.snap)
            self.assertEqual(write.call_count,2)
            self.assertEqual(write.call_args_list[0],write.call_args_list[1])
            pause.assert_called_once()
        with patch.object(batch.storage,'atomic_write',side_effect=OSError('disk full')) as write,self.assertRaises(OSError):
            batch.status_write('checkpoint',self.snap)
        write.assert_called_once()

    def test_stale_workers_remain_reserved_and_linked_process_is_not_counted_twice(self):
        primary=Path('resume.json')
        mirror=Path('ahead.json')
        linked=dict(self.snap,updated=self.now.isoformat())
        with (patch.object(Path,'is_file',return_value=True),
              patch.object(batch,'read_status',side_effect=lambda p:self.snap if p==primary else linked),
              patch.object(batch,'finished_workers',return_value=set()) as finished,
              patch.object(dispatch,'process_running',return_value=True) as exists):
            self.assertEqual(dispatch.measured_slots([primary,mirror],self.now),(('resume','XLK/backward',39),))
            exists.assert_called_once_with(39)
            finished.return_value={7}
            self.assertEqual(dispatch.measured_slots([primary],self.now),())
            exists.assert_called_once_with(39)
            finished.return_value=set()
            exists.return_value=False
            self.assertEqual(dispatch.measured_slots([primary],self.now),())
            self.assertEqual(dispatch.measured_slots([primary,mirror],self.now),(('ahead','XLK/backward',39),))

    def test_status_reader_returns_original_json(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'queue.json'
            batch.status_write(p,self.snap)
            self.assertEqual(batch.read_status(p),self.snap)

    def test_own_process_is_detected_without_signalling(self):
        self.assertFalse(dispatch.process_running(None))
        self.assertTrue(dispatch.process_running(os.getpid()))

    def test_terminal_reads_the_committed_meter_after_success(self):
        from io import StringIO
        import json
        records=[dict(event='all_history',attempt=57,key='key'),
                 dict(event='all_history_done',attempt=57,added=480,new_fits=16)]
        output=StringIO(''.join(json.dumps(e)+'\n' for e in records))
        proof=dict(attempt=57,design='key',new_fits=16,new_bytes=480,resources={'elapsed_s':4},parameters=16)
        with patch.object(batch.subprocess,'Popen') as launch,patch.object(batch,'terminal_receipt',return_value=proof) as saved:
            proc=launch.return_value.__enter__.return_value
            proc.pid=252
            proc.stdout=output
            proc.wait.return_value=0
            info={}
            self.assertEqual(batch.child('ref',('etf_PSI','terminal'),False,info,True),'completed')
            saved.assert_called_once_with(57,'key','ref','etf_PSI')
            self.assertEqual(info,dict(proof,pid=252))

    def test_mismatched_terminal_counts_fail(self):
        from io import StringIO
        with patch.object(batch.subprocess,'Popen') as launch,patch.object(batch,'terminal_receipt',return_value=dict(new_fits=8,new_bytes=10)):
            proc=launch.return_value.__enter__.return_value
            proc.stdout=StringIO('{"event":"all_history","attempt":80,"key":"fit"}\n'
                                 '{"event":"all_history_done","new_fits":0,"added":10}\n')
            proc.wait.return_value=0
            with self.assertRaisesRegex(ValueError,'differs'):
                batch.child('ref',('XLK','terminal'),False,{},True)

    def test_other_queue_reserves_unallocated_peak_once(self):
        tech=Path('resume.json')
        mirror=Path('ahead.json')
        xlk=batch.estimate(('XLK','terminal'),{'XLK':62568},False)
        skyy=dispatch.estimate(('hold_SKYY','terminal'),{'hold_SKYY':29259})
        state=dict(self.snap,updated=self.now.isoformat(),live={'XLK/terminal':dict(pid=39,need=xlk)})
        ramps=[]
        with patch.object(Path,'is_file',return_value=True),patch.object(batch,'read_status',return_value=state):
            active=dispatch.measured_slots([tech,mirror],self.now,ramps=ramps)
        self.assertEqual(active,(('resume','XLK/terminal',39),))
        self.assertEqual(ramps,[xlk-240])
        # At the XLK launch threshold the separate stock queue could formerly
        # launch SKYY even though the combined peak was not covered.
        free=1408+xlk
        self.assertGreaterEqual(free,1408+skyy)
        self.assertLess(free,1408+skyy+sum(ramps))

    def test_cross_queue_growth_resets_and_finished_jobs_do_not_reserve(self):
        from types import SimpleNamespace
        args=SimpleNamespace(mode='resume',slots=16)
        c=dispatch.Capacity()
        state=dict(self.snap,updated=datetime.now(timezone.utc).isoformat(),live={
            'XLC/terminal':dict(pid=11,need=1600),
            'XLY/sequence':dict(pid=12,need=1030,peak=521),
            'XLV/pairedseq':dict(pid=13,need=960,peak=1000)})
        with (patch.object(batch,'directory',return_value=Path('.')),
              patch.object(dispatch,'path',side_effect=lambda name:Path(name+'.json')),
              patch.object(Path,'is_file',lambda p:p.name=='stocks.json'),
              patch.object(batch,'read_status',return_value=state)):
            self.assertTrue(c.available(args,1,0))
            self.assertEqual(c.pending_mib,1600-300+1030-521)
            del state['live']['XLC/terminal']['need']
            self.assertTrue(c.available(args,1,1))
            self.assertEqual(c.pending_mib,float('inf'))
            state['phase']='completed'
            self.assertTrue(c.available(args,1,2))
            self.assertEqual(c.pending_mib,0)
            self.assertEqual(c.observed,())

    def test_pending_memory_and_other_queue_sequences_are_budgeted(self):
        local={('etf_SMH','sequence'):{'need':960},('etf_PSI','intraday'):{'need':450}}
        workers=(('sample','cloud/pairedseq',117),('stocks','XLF/backward',118))
        self.assertEqual(dispatch.sequence_extra('terminal',local,workers),960)
        self.assertEqual(dispatch.sequence_extra('densepairedseq',local,workers),1920)
        local[('etf_SMH','sequence')]['peak']=825
        self.assertEqual(dispatch.sequence_extra('intraday',local,workers),135)
        self.assertEqual(dispatch.sequence_extra('sequence',local,()),135)
        local[('etf_SMH','sequence')]['peak']=991
        self.assertEqual(dispatch.sequence_extra('pairedseq',local,workers),960)
        self.assertEqual(dispatch.sequence_extra('smooth',local,()),0)
        for phase in dispatch.SEQUENTIAL:
            self.assertGreaterEqual(dispatch.estimate(('etf_IGV',phase),{'etf_IGV':3000}),960)
