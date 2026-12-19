"""New stock workers must preserve the release and first-registration rules."""
import unittest
from unittest.mock import patch
from tickmark import t4_tech_rounds as rounds,t4_tech_dispatch as dispatch
from tickmark import t4_tech_compute as compute


class OpeningRounds(unittest.TestCase):
    def test_generation_and_scope(self):
        self.assertEqual(compute.BUDGET,rounds.SUPPORTED)
        rounds.register()
        self.assertEqual(compute.BUDGET,rounds.SUPPORTED)
        with patch.object(compute,'BUDGET',(21,28)):
            with self.assertRaises(ValueError):
                rounds.register()
        for step,phase in zip(rounds.ADDITIONAL,('smooth','smooth','smooth','paired','candidates'),strict=True):
            self.assertEqual(list(compute.components([step],phase)),[step])
            with self.assertRaises(ValueError):
                compute.components([step],'forest')
        with self.assertRaises(ValueError):
            compute.components([max(rounds.SUPPORTED)+1],'paired')

    def test_release_and_reopen(self):
        p=dict(approved=True,methods=['smooth'],step=28,prefix=[])
        original={'input':{'scope':'full'},'code':{'earlier':'proof'}}
        release={}
        self.assertEqual(dispatch.choose(release,{},'smooth'),{})
        with self.assertRaises(ValueError):
            dispatch.add(release,dict(p,approved=False),'unverified')
        dispatch.add(release,p,'one')
        first=dispatch.annotate(original,'smooth',dispatch.choose(release,{},'smooth'))
        old=dispatch.run.key_for(first)
        dispatch.add(release,dict(p,step=29,prefix=[28]),'two')
        new=dispatch.annotate(original,'smooth',dispatch.choose(release,{},'smooth'))
        self.assertNotEqual(dispatch.run.key_for(new),old)
        saved={'smooth':(old,{28:'one'})}
        again=dispatch.annotate(original,'smooth',dispatch.choose(release,saved,'smooth'))
        self.assertEqual(dispatch.run.key_for(again),old)
        self.assertIn('t4_tech_r29',new['code'])
        self.assertEqual(dispatch.choose(release,{'smooth':('unmodified',{})},'smooth'),{})
        self.assertEqual(dispatch.choose(release,{},'candidates'),{})
        with self.assertRaises(ValueError):
            dispatch.add(release,dict(p,step=30,prefix=[28]),'three')
