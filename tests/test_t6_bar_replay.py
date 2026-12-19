"""Synthetic T6 threshold, causality, state, accounting and calendar checks only."""
import unittest
import numpy as np
from tickmark import t6_bar_daily as daily,t6_bar_tape as tape,t6_bar_rules as rules
from tickmark.t6_bar_protocol import require,root,WATCH


def stock(n=21):
    x=dict(day=np.arange(n),asset_id=np.zeros(n,dtype=int),rms=np.full(n,.02),q10=np.full(n,-.08),
           line_E=np.tile([-.04,.07,.04],(n,1)),line_D=np.tile([-.05,.06,.03],(n,1)),
           next_gap=np.zeros(n),term=np.ones((n,3)),p_P=np.full(n,.08),
           sector=np.ones(n,dtype=int),industry_std=np.full(n,.014),spy_std=np.full(n,.011))
    b=tape.empty(n)
    b["now"][:]=1.;b["whole"][:]=True
    b["at11"][:]=b["at31"][:]=1.
    b["release"][:]=1;b["paid"][:]=1.
    return x,b


def bars(n=390):
    y=np.ones((n,5))*100.
    y[:,1]=102.;y[:,2]=97.;y[:,-1]=10.
    return y


class TestProjection(unittest.TestCase):
    def test_mature_extreme_and_constant_vol(self):
        c=np.ones((2,65));l=c.copy();l[0,-63:]=.78;l[1,:-1]=np.nan
        sigma,legacy=daily.backward(c,l)
        np.testing.assert_allclose(sigma,0)
        self.assertAlmostEqual(legacy[0],-.22)
        self.assertTrue(np.isnan(legacy[1]))
        with self.assertRaises(ValueError):
            daily.backward(c[:,:64],l[:,:64])

    def test_short_session_and_preposted_cap(self):
        z=tape.empty(2)
        m=bars(210);m[5,0]=90.;m[3,2]=86.
        limits=((.10,.02),(.08,.03))
        tape.compact(z,0,m,.10,limits)
        self.assertEqual(list(z["release"][0]),[1,5])
        self.assertAlmostEqual(z["paid"][0,1],.99)
        m[6:,0]*=1.6
        tape.compact(z,1,m,.10,limits)
        np.testing.assert_array_equal(z["release"][0],z["release"][1])
        self.assertEqual(z["length"][0],210)

    def test_open_equal_cap_and_expired(self):
        z=tape.empty(2)
        m=bars()
        m[-1,0]=80.
        tape.compact(z,0,m,.25,((.1,0.),(.1,0.)))
        self.assertEqual(z["release"][0,1],389)
        m[-1,0]=120.
        tape.compact(z,1,m,.25,((.1,0.),(.1,0.)))
        self.assertEqual(z["release"][1,1],-1)
        self.assertTrue(np.isnan(z["paid"][1,1]))

    def test_missing_not_expired(self):
        z=tape.empty(1)
        m=bars();m[18]=np.nan
        tape.compact(z,0,m,.10,((.10,.02),(.08,.03)))
        self.assertFalse(z["whole"][0])
        self.assertTrue(np.isfinite(z["now"][0]))
        self.assertEqual(z["release"][0,0],-2)
        m[1]=np.nan
        w=tape.empty(1)
        tape.compact(w,0,m,.1,((.1,.02),(.08,.03)))
        self.assertTrue(np.isnan(w["now"][0]))
        with self.assertRaises(ValueError):
            tape.compact(w,0,m[:100],.1,((.1,.02),(.08,.03)))

    def test_block_invalid_keys(self):
        for role,k in (("formal","0"*64),("training","../escape")):
            with self.assertRaises(ValueError):
                root(role,"paths",k)


class TestActions(unittest.TestCase):
    def test_down_boundary_and_gap_through(self):
        x,b=stock()
        x["next_gap"][:2]=[-.05,-.20];b["now"][:2]=[.93,.77]
        z=rules.stop(x,b)
        self.assertEqual(z["hit"][0].tolist(),[False,True,True,True,True,False])
        self.assertAlmostEqual(z["gross"][1,4,2],-.23)
        self.assertAlmostEqual(z["turnover"][1,4],.77)
        self.assertAlmostEqual(z["overshoot"][1,4],.15)
        self.assertEqual(z["gross"][1,0,0],0.)

    def test_missed_rally_and_limited_fills(self):
        x,b=stock()
        x["next_gap"][0]=.1;x["term"][0,0]=1.2
        tape.compact(b,0,bars(),.1,(x["line_E"][0,1:],x["line_D"][0,1:]))
        z=rules.buy(x,b)
        self.assertEqual(z["starts"][0].tolist(),[1,11,31,-1,-1,-1])
        self.assertAlmostEqual(z["cost"][0,4],.1/1.1)
        self.assertEqual(z["turnover"][0,4],0.)
        self.assertAlmostEqual(z["cost"][0,0],0.)

    def test_immediate_and_waits(self):
        x,b=stock()
        x["next_gap"][0]=-.1;b["now"][0]=.90
        x["p_P"][2]=.05
        g=rules.align(x,b)
        z=rules.recover(x,b,g["idx"])
        self.assertEqual(z["first"][0].tolist(),[1,2,4,6,1,2,1])
        np.testing.assert_allclose(z["gross"][0,-1],-.1)
        np.testing.assert_allclose(z["turnover"][0,-1],1.9)
        self.assertTrue(z["holding"][0,-1].all())

    def test_new_shock_without_duplicate_order(self):
        x,b=stock()
        x["next_gap"][[0,1,3,10,11]]=-.12
        g=rules.align(x,b)
        self.assertEqual(g["origin"].tolist(),[0,11])
        self.assertEqual(g["eligible"].tolist(),[True,False])
        z=rules.recover(x,b,g["idx"][g["eligible"]])
        self.assertTrue(z["cancel"][0,1,0])
        self.assertFalse(z["sold"][0,1].any())
        self.assertTrue(z["sold"][0,3,0])
        self.assertFalse(z["sold"][0,3,3])
        b["now"][2]=np.nan
        self.assertFalse(rules.align(x,b)["eligible"].any())
        self.assertEqual(rules.origins(x).tolist(),[0,11])

    def test_future_changes_cannot_change_prior_actions(self):
        x,b=stock()
        x["next_gap"][0]=-.1
        j=rules.align(x,b)["idx"]
        a=rules.recover(x,b,j)
        x["next_gap"][6:]=-.32
        x["sector"][6:]=2
        x["p_P"][6:]=.45
        x["term"][6:]=.63
        b["now"][6:]=.62
        z=rules.recover(x,b,j)
        for field in ("bought","sold","holding","gross","turnover"):
            np.testing.assert_array_equal(a[field][:,:6],z[field][:,:6])
        self.assertTrue(a["common"].all());self.assertFalse(z["common"].any())

    def test_industry_missing_blocks_only_joint(self):
        x,b=stock()
        x["next_gap"][0]=-.1;x["industry_std"][:]=np.nan
        z=rules.recover(x,b,rules.align(x,b)["idx"])
        self.assertTrue(z["blocked"][0,:-1,6].all())
        self.assertFalse(z["bought"][0,:,6].any())
        self.assertTrue(z["bought"][0,:,4].any())
        self.assertEqual(z["first"][0,5],-1)


class TestInference(unittest.TestCase):
    def test_paired_tail_vs_brute_force(self):
        from tickmark import t6_bar_stats as m
        rng=np.random.default_rng(43)
        dates=np.repeat(np.arange(55),1+np.arange(55)%4)
        dates=dates[dates%6!=2]
        x=rng.normal(0.,30.,size=(len(dates),2))
        draws=m.es_draws(dates,x)
        length=dates[-1]-dates[0]+1
        starts=m.paired.starts(length,10)
        for num in range(10):
            selection=((starts[num,:,None]+np.arange(10)).ravel()[:length]+dates[0])%length
            ids=[];w=[]
            for day in selection:
                hit=np.flatnonzero(dates==day)
                if len(hit):
                    ids.extend(hit)
                    w.extend([1./len(hit)]*len(hit))
            w=np.array(w);w/=w.sum()
            for j in range(2):
                self.assertAlmostEqual(m.tail(x[ids,j],w),draws[num,j],places=10)
        self.assertAlmostEqual(m.tail(np.array([-10.,-2.,3.]),np.array([.01,.5,.49])),3.6)

    def test_fixed_cost_and_same_path(self):
        from tickmark import t6_bar_stats as m
        d=np.arange(120)
        r=np.column_stack((np.zeros(120),np.ones(120)*3))
        a=m.summarize(d,d,r,("a","b"),"a",primary=True)
        t=a["arms"]["b"]
        self.assertAlmostEqual(t["gain"],3.)
        self.assertAlmostEqual(t["tail_gain"],3.)
        np.testing.assert_allclose(t["comparisons"]["a"]["tail_ci"],[3.,3.])
        np.testing.assert_allclose(t["comparisons"]["a"]["ci"]["10"],[3.,3.])
        self.assertAlmostEqual(m.weights(np.array([0,0,0,1]))[-1],.5)

    def test_score_module_and_broken_cover(self):
        from tickmark import t6_bar_score as s
        x,b=stock(21)
        x.update(basis=np.ones(21,bool),row=np.arange(21))
        b["now"][2]=np.nan
        b["whole"][2]=False
        meta={"days":["2018-01-%02d"%(k+1) for k in range(22)],"assets":["abc"]}
        obj=s.Stats(x,b,meta)
        self.assertEqual(obj.count(np.isfinite(b["now"]))["rows"],20)
        self.assertFalse(rules.stop(x,b)["eligible"][2])
        self.assertFalse(rules.buy(x,b)["eligible"][2])
