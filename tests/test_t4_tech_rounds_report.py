import unittest
from tickmark import t4_tech_rounds_report as cost


def data():
    rows=[]
    runs={}
    for i,phase in enumerate(('smooth','smooth','smooth','paired','candidates')):
        lo=(0,2,4,8,12)[i]
        before,after=10-i,9-i
        rows.append(dict(subject='group',phase=phase,baseline='current',accepted=True,activated=True,
            step=i+28,before=f'{lo},{lo+1}',after=f'{lo+2},{lo+3}',cpu_before=before,cpu_after=after,
            wall_before=before,wall_after=after,working_before_mib=before,working_after_mib=after,
            commit_before_mib=before,commit_after_mib=after))
        for n in range(lo,lo+4):
            runs[n]=dict(attempt=n,subject='group',phase=phase,original=False,signature='fixed-'+phase)
    return rows,list(runs.values())


class IncrementalReport(unittest.TestCase):
    def test_archive_requires_full_evidence(self):
        old=dict(input={'tables':{'models':'one'}},code={'t4_tech_compute_report':'v1','model':'fixed'})
        now=dict(old,code=dict(old['code'],t4_tech_compute_report='v2'))
        self.assertTrue(cost.prior.equivalent(old,now))
        self.assertFalse(cost.prior.equivalent(old,dict(now,code=dict(now['code'],model='other'))))
        self.assertFalse(cost.prior.equivalent(old,dict(now,input={'tables':{'models':'two'}})))
        self.assertFalse(cost.prior.equivalent(old,dict(now,weight=.1)))
        self.assertFalse(set(cost.NAMES)&set(cost.prior.TITLE))

    def test_connected_changes(self):
        rows,runs=data()
        out=cost.summarize(rows[::-1],runs)
        self.assertEqual(len(out),3)
        smooth=next(x for x in out if x['phase']=='smooth')
        self.assertAlmostEqual(smooth['wall_saved_pct'],30.)
        self.assertEqual(smooth['peak_saved_mib'],3.)
        self.assertEqual(smooth['steps'],'28,29,30')

    def test_reject_different_evidence(self):
        for field,value in [('phase','other'),('signature','other'),('original',True)]:
            rows,runs=data()
            runs[1][field]=value
            with self.assertRaises(ValueError):
                cost.summarize(rows,runs)

    def test_missing_or_repeated(self):
        rows,runs=data()
        for selected,timing in ((rows[:-1],runs),(rows,runs+[runs[0]])):
            with self.assertRaises(ValueError):
                cost.summarize(selected,timing)
        rows[1]['before']='0,1'
        with self.assertRaises(ValueError):
            cost.summarize(rows,runs)
        rows[1]['before']='2,2'
        with self.assertRaises(ValueError):
            cost.summarize(rows,runs)
