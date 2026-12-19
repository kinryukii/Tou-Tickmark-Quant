import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tickmark import t4_tech_effort as gate,t4_tech_compute as compute
from tickmark import t4_tech_geometry as geometry


def sample(seconds=10,cpu=10,rss=256,commit=270):
    return dict(wall=seconds,cpu=cpu,resources=dict(process_peak_working_set_bytes=rss*gate.MIB,
                                      job_peak_commit_bytes=commit*gate.MIB))


class FullFoldGate(unittest.TestCase):
    def accepted(self,test):
        return gate.compare([sample()]*2,[test]*2)['approved']

    def test_fast(self):
        self.assertTrue(self.accepted(sample(9,8)))
        self.assertFalse(self.accepted(sample(12,8)))
        self.assertFalse(self.accepted(sample(10,10)))
        self.assertFalse(self.accepted(sample(9,8,rss=274)))
        self.assertFalse(self.accepted(sample(9,8,commit=290)))

    def test_memory(self):
        self.assertTrue(self.accepted(sample(10,10,220,271)))
        self.assertFalse(self.accepted(sample(10.3,10,220,271)))
        self.assertFalse(self.accepted(sample(10,10.3,256,200)))

    def test_no_single_timing(self):
        with self.assertRaises(ValueError):
            gate.compare([sample()]*2,[sample(7,7)])
        with self.assertRaises(ValueError):
            gate.rows_for([101,108,101])

    def test_intervention_locality(self):
        with self.assertRaises(ValueError):
            compute.components([17],'backward')
        with self.assertRaises(ValueError):
            compute.components([28],'backward')
        with self.assertRaises(ValueError):
            compute.components([18],'forest')
        with self.assertRaises(ValueError):
            compute.components([18,18],'backward')
        geometry0=geometry.sm._MarsGeometry
        with compute.apply(compute.components([18],'backward')):
            self.assertIs(geometry.sm._MarsGeometry,geometry.Geometry)
        self.assertIs(geometry.sm._MarsGeometry,geometry0)

    def test_multiple_baselines(self):
        # A method that wins only against a regressed incumbent must not be selected.
        def read(db,number,mode):
            cpu={'before':20,'after':17,'original':15}[mode]
            seq=(18,) if mode=='after' else ()
            return ('hold_SRVR','backward'),seq,[1,2,3,4],'reference',sample(cpu,cpu)
        with (patch.object(gate,'read',side_effect=read),patch.object(gate.scope,'roster',return_value={}),
              patch.object(gate.sqlite3,'connect',return_value=SimpleNamespace(close=lambda:None))):
            record=gate.assess(18,[3,4],[5,6],[1,2])
            self.assertFalse(record['approved'])
            one=record['decisions']['hold_SRVR/backward']
            self.assertTrue(one['current']['approved'])
            self.assertFalse(one['original']['approved'])


if __name__=='__main__':
    unittest.main()
