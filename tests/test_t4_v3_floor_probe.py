import json,sqlite3,unittest
from contextlib import closing
from tools import t4_v3_floor_probe as probe
class TimingInput(unittest.TestCase):
    def test_reject_invalid_and_empty_inputs(self):
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('create table fit (i integer primary key, item blob)')
            valid=dict(key='a',fits=1,forward=3,terminal=False,oof='saved',label='a')
            for i,change in enumerate([{},dict(fits=0),dict(forward=0),dict(oof=None),dict(terminal=True),dict(label='b'),{}]):
                db.execute('insert into fit values (?,?)',(i,json.dumps(dict(valid,**change))))
            self.assertEqual(probe.check_input(db,'window','a',0),('a',1,3))
            for i in (1,2,3,4,5,7,-1):
                with self.assertRaises(ValueError):
                    probe.check_input(db,'forest','a',i)
            self.assertEqual(probe.check_input(db,'forest','a',6),('a',1,3))
            for k in ('window','context'):
                with self.assertRaises(ValueError):
                    probe.check_input(db,k,'a',6)

    def test_repeated_same_input_budget(self):
        m=1<<20
        small=[(264*m,282*m)]*4
        self.assertEqual(probe.startup_mib(small),1450)
        self.assertEqual(probe.startup_mib(small[:3]),1760)
        self.assertEqual(probe.startup_mib(small+[(None,12)]),1760)
        self.assertEqual(probe.startup_mib(small+[(400*m,410*m+1)]),1563)
        self.assertEqual(probe.startup_mib(small+[(703*m,600*m)]),1855)
