import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tickmark import t4_tech_overview as cover


class ClockInventory(unittest.TestCase):
    def setUp(self):
        self.scope=dict(main={'group','fund'},supplement={'fund'})
        locations=[(study,n) for study,names in self.scope.items() for n in names]
        self.rows=[dict(study=study,subject=n,method=m,fit='.'.join((study,n,m))) for study,n in locations for m in cover.PHASES]
        self.rows.append(dict(study='main',subject=cover.view.ALL,method='individual',fit='issuers'))
        self.orders=[dict(source='supplement' if study=='supplement' else 'other',subject=n,direction=d)
                     for study,n in locations for d in ('买入','卖出')]

    def test_no_reused_fits_or_missing_sides(self):
        self.assertEqual(cover.full_inventory(self.rows,self.orders,self.scope),46)
        for bad in [self.rows[:-1],self.rows[1:],self.rows+self.rows[:1],[dict(self.rows[0],fit=self.rows[1]['fit']),*self.rows[1:]]]:
            with self.assertRaises(ValueError):
                cover.full_inventory(bad,self.orders,self.scope)
        for bad in (self.orders[:-1],self.orders+self.orders[:1]):
            with self.assertRaises(ValueError):
                cover.full_inventory(self.rows,bad,self.scope)

    def test_keep_supplement_separate(self):
        for i,x in enumerate(self.rows):
            x.update(fits=0 if not i else 10,origins=3,eligible=0 if not i else 2,operations='25' if i==1 else '',
                     training_bytes=2,result_bytes=3)
        for row in self.orders:
            row.update(conclusion='证据不足')
        m=cover.findings(self.rows,self.orders)
        self.assertEqual((m['main']['empty'],m['main']['methods'],m['main']['changed']),(1,31,1))
        self.assertEqual((m['supplement']['empty'],m['supplement']['methods'],m['supplement']['changed']),(0,15,0))
        self.assertEqual(m['verdicts']['supplement'],{'证据不足':2})

    def test_same_identity_prefix_is_not_a_complete_series(self):
        import json,sqlite3
        from contextlib import closing
        spec=dict(protocol=dict(target='T4',family='intraday',stage=cover.dispatch.FIT_STAGE,
                      cutoff_exclusive=cover.w.END,opening=dict(first_decision=29)),
                  input=dict(scope='full',projection=dict(binding='tech',theme='topic')))
        prefix=dict(fit='f',new_fits=40,phase='prefix only')
        counts=dict(saved_fits=1240,origins=2,has_fit=2,forward_stock_days=52,training_bytes=9,result_bytes=6)
        proof=dict(fit='f',by_sector={cover.view.P:counts},resources=dict(elapsed_s=8,
                   process_peak_working_set_bytes=64,job_peak_commit_bytes=32))
        series=dict(design='f',sector=cover.view.P,folds=[['2025-01-06'],['terminal']],days=52,fits=1240,eligible=2)
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript('CREATE TABLE designs(id,stage,spec); CREATE TABLE attempts(id,design_id,status,result);')
            db.execute("INSERT INTO designs VALUES ('f','fit',?)",(json.dumps(spec),))
            insert="INSERT INTO attempts VALUES (?,'f','completed',?)"
            db.execute(insert,(1,json.dumps(prefix)))
            args=(db,'main','technology','topic','intraday','f',1240,'tech')
            with self.assertRaisesRegex(ValueError,'Missing original model'):
                cover.record(*args)
            db.executemany(insert,[(2,json.dumps(proof)),(3,json.dumps(proof))])
            with (patch.object(cover.run,'locations',return_value=(cover.Path('.'),)),
                  patch.object(cover.storage,'read',return_value=series),
                  patch.object(cover.storage,'file_hash',return_value='hash')):
                row=cover.record(*args)
            self.assertEqual((row['attempt'],row['fits']),(2,1240))

    def test_distinct_generations_count_tasks_once(self):
        rows=[dict(study='main',fits=1,origins=1,eligible=1,operations=ops,training_bytes=2,result_bytes=3)
              for ops in ('18,21,24,27','25,26','28,29,30','31','32','')]
        counts=cover.findings(rows,[])['main']
        self.assertEqual((counts['changed'],counts['prior_changed'],counts['extra_changed']),(5,2,3))

    def test_extension_links_inputs_and_actual_fits(self):
        from tickmark import t4_tech_rounds_report as extra
        prior=SimpleNamespace(data={'keys':['a']},link={'first':12})
        report=SimpleNamespace(data=dict(keys=['a'],previous=prior.link,links={'a':'b'}),
            spec=dict(protocol=extra.RULE,protocol_id=cover.storage.digest(extra.RULE),fit_identity={'s/smooth':'model'}),
            meta=dict(summary={'rounds':5},links={'a':'b'}),folder=None)
        row=dict(study='main',source='equity',operations='28,29,30',method='smooth',subject='s',fit='model')
        with patch.object(cover.prior,'verified_rows',return_value=[dict(phase='smooth',steps='28,29,30')]):
            cover.extension_evidence(report,prior,[row])
            for change in [dict(operations='28,30'),dict(fit='other'),dict(study='supplement'),dict(method='paired')]:
                with self.assertRaises(ValueError):
                    cover.extension_evidence(report,prior,[dict(row,**change)])
            report.data['previous']={'first':13}
            with self.assertRaises(ValueError):
                cover.extension_evidence(report,prior,[row])

    def test_parent_and_theme_keep_distinct_labels(self):
        mock=SimpleNamespace(role='technology',folder='dummy')
        def evidence(path,filename):
            return [dict(sector=cover.view.P,theme='sub',name='Theme',direction='买入')] if filename=='industry.csv' else [
                dict(sector=cover.view.P,name='Parent',direction='买入')]
        with patch.object(cover.prior,'verified_rows',evidence):
            self.assertEqual([d['subject'] for d in cover.decisions(mock)],[cover.view.P,'sub'])
