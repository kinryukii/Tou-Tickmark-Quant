import unittest,io,tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
from tickmark import t4_tech_fund_report as audit,t4_tech_runtime_report as speed


class Proof(unittest.TestCase):
    def test_stream_exact_and_corrupt(self):
        grid=np.random.default_rng(877).normal(size=(6,3,5,100))
        source=io.BytesIO()
        np.save(source,grid)
        raw=source.getvalue()
        compressed=audit.pa.compress(raw,codec='zstd')
        dates=['2025-05-01']*100
        meta=dict(dates=dates,daily_format=audit.packed.LABEL,pairs=list(range(6)),
                  strata=[list(x) for x in audit.stats.SUBGROUPS[:3]],columns=['orders',*audit.stats.ROLL],
                  daily_bytes=len(raw),daily_sha=audit.sha256(raw).hexdigest())
        with tempfile.TemporaryDirectory(dir=audit.w.LAYOUT.scope('training','engineering'),prefix='.t4-scorecheck-') as directory:
            root=Path(directory)
            (root/audit.packed.FILE).write_bytes(compressed)
            requested=[(0,1,{}),(0,2,{}),(5,1,{})]
            data=audit.primary_grid(root,meta,requested)
            self.assertEqual(len(data),3)
            for k,v in data.items():
                np.testing.assert_array_equal(grid[k],v)
            for change in (dict(daily_bytes=20),dict(daily_sha='bad'),dict(dates=dates+['2026-01-01']),
                           dict(columns=['time']),dict(pairs=list(range(2)))):
                with self.assertRaises(ValueError):
                    audit.primary_grid(root,dict(meta,**change),requested)

    def test_access(self):
        with patch.object(audit.jobs.batch,'read_status',return_value=dict(mode='instruments',check=False,phase='running')):
            with self.assertRaises(ValueError):
                audit.checkpoint('instruments','index','profile','cache')
        with self.assertRaises(ValueError):
            speed.prior_report('../untrusted')

    def test_point_adjustment(self):
        records=[]
        rng=np.random.default_rng(117)
        center=np.array([1.3,1.7,0.,0.])
        for n in (0,300):
            row=dict(orders=n,days=100,base_saved_bp=1.3,stress_saved_bp=1.7,base_fill_delta=0.,stress_fill_delta=0.)
            records.append((row,center,center[:,None]+rng.normal(size=(4,400))*.01))
        out=audit.prior.simultaneous(records)
        self.assertEqual(out['comparisons'],1)
        self.assertIsNone(records[0][0]['point_gate'])
        self.assertTrue(records[1][0]['point_gate'])
        self.assertFalse(records[1][0]['adjusted_gate'])


if __name__=='__main__':
    unittest.main()
