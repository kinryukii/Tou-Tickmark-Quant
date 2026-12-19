import unittest,sqlite3,json
from contextlib import closing
from tickmark import t4_v3_catalog as c

class Catalog(unittest.TestCase):
    def test_units(self):
        roster={f'g{i}' for i in range(83)}|{'per_security'}
        jobs=list(c.units(roster))
        self.assertEqual(len(jobs),1412)
        self.assertEqual(len(set(jobs)),1412)
        self.assertEqual(sum(u[0]=='classic' for u in jobs),1246)
        self.assertEqual([u for u in jobs if u[1]=='per_security'],[('classic','per_security','individual')])
        with self.assertRaises(ValueError):
            list(c.units(roster-{'g0'}))
    def test_identity(self):
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('create table designs (id,stage,classification,spec)')
            db.execute('create table attempts (id,design_id,status,result)')
            def put(i,mode,owner='cohort',cutoff=c.w.END,digest='file'):
                k='step' if mode=='classic' else None
                key=mode+'-v'
                source=dict(design='source')
                protocol=dict(cohort='cohort',stage=c.STAGES[mode],target='T4',design=c.v.NAME,cutoff_exclusive=cutoff)
                if k:
                    protocol.update(release=source,family=k)
                else:
                    protocol.update(releases=[source],mode=mode)
                spec=dict(protocol=protocol,plan='plan',fit_identity='source')
                if not db.execute('select id from designs where id=?',(key,)).fetchone():
                    db.execute('insert into designs values (?,?,?,?)',(key,'evaluation',c.CLASS,json.dumps(spec)))
                result=dict(attempt=i,key=key,digest=digest,rows=9,eligible=8,days=4,files=4,
                    mode=mode,cohort=owner,phase=k)
                db.execute('insert into attempts values (?,?,?,?)',(i,key,'completed',json.dumps(result)))
            put(1,'classic')
            put(2,'batch')
            put(3,'conditional',cutoff='2099-01-01')
            put(4,'classic')
            r=c.receipts(db,'plan')
            self.assertEqual(len(r),2)
            for i,row in r.values():
                self.assertEqual(row['releases'],[dict(design='source')])
            self.assertEqual(r['classic','cohort','step'][0],1)
            put(5,'batch',digest='changed')
            with self.assertRaises(ValueError):
                c.receipts(db,'plan')
            db.execute('delete from attempts where id=5')
            put(6,'batch',owner='other')
            with self.assertRaises(ValueError):
                c.receipts(db,'plan')
    def test_file_counts(self):
        self.assertEqual(len(c.expected_files('classic',['10','1000'])),4)
        self.assertEqual(len(c.expected_files('batch',list(map(str,c.v.SHARES)))),17)
