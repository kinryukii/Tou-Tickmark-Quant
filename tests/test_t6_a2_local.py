"""Synthetic tests only for independent fits and tier selection."""
from types import SimpleNamespace
from unittest import TestCase
import json
import numpy as np
from threadpoolctl import threadpool_limits
from tickmark import storage, t6_a2_local_models as models, t6_a2_local_data as local


def example():
    rng=np.random.default_rng(7)
    dates=np.arange(900,dtype=int)
    n=len(dates)
    days=np.arange("2017-01-01","2019-06-20",dtype="datetime64[D]").astype(str).tolist()[:n]
    cal=np.arange(n,dtype=np.int64)*86400000000000
    g=rng.normal(0,.03,n)
    first=np.where(rng.uniform(size=n)>.8,rng.integers(1,6,n),0)
    adverse=np.where(first>0,.06,.02)
    p=SimpleNamespace(days=days,clock=cal,d=dates,a=np.zeros(n,int),anchor=np.tile([-.03,.02,.03],(n,1)),
                      gap=g,y=adverse,event=(first>0).astype(float),first=first,landmark=(dates%6==0),
                      x=rng.normal(size=(n,len(models.original.COLS))))
    p.x[::5,-1]=np.nan
    context=SimpleNamespace(rows=lambda k:np.arange(n),p=p,groups={"stock_A":{"rows":n}},
        edges=[0,120,260,300,560,600,900],sec=np.ones(n,int),z=dict(extra_rows=np.array([],int),extra_values=np.empty((0,9))),
        cols={k:[models.original.COLS.index(col) for col in v] for k,v in models.FIELDS.items() if k!="F7"})
    return models.Unit(context,"stock_A")


class Independent(TestCase):
    def test_windows(self):
        u=example()
        self.assertEqual(u.mature(250,1)[-1],248)
        self.assertEqual(u.mature(250,5)[-1],244)
        self.assertEqual(u.mature(800,5,window=504)[0],296)
        self.assertTrue(u.support(u.mature(300,1),1)["admit"])
        self.assertFalse(u.support(u.mature(40,5),5)["admit"])
        u.event[:]=0.
        self.assertFalse(u.support(u.mature(800,5),5)["admit"])
        grid=models.grid(u.p.days)
        self.assertTrue(0 in grid and 900 in grid and u.p.days.index("2018-01-01") in grid)
        self.assertTrue(max(np.diff(grid))<=20)

    def test_no_future_fit(self):
        u=example()
        blocks=[(260,300)]
        with threadpool_limits(limits=1):
            first,_=models.train_unit(u,blocks)
            u.gap[259:]=.8
            u.event[255:]=0.
            u.first[255:]=0
            u.y[255:]=0.
            u.x["F3"][260:]=1000.
            second,_=models.train_unit(u,blocks)
        for key in ("q","p"):
            for x in (first,second):
                node=x["260"][key]
                for k in ("seconds","elapsed"):
                    node.pop(k,None)
        self.assertEqual(storage.digest(first),storage.digest(second))

    def test_roundtrip_and_calibration(self):
        u=example()
        with threadpool_limits(limits=1):
            weights,counts=models.train_unit(u)
            loaded=json.loads(storage.encode(weights))
            raw=models.forecast_unit(u,loaded)
            select=models.decisions(u,loaded,raw)
            delivered=models.apply_decisions(u,raw,select)
        self.assertTrue(counts["q_tree"]>0)
        self.assertTrue(counts["p_elastic"]>0)
        self.assertTrue(np.isfinite(delivered["q"][600:800,0]).all())
        self.assertTrue(np.isnan(delivered["q"][:120]).all())
        self.assertTrue(np.isfinite(delivered["p"][600:800,-1]).all())
        self.assertTrue(np.isfinite(models.selected_values(delivered,"p")[600:]).all())
        self.assertEqual(select["600"]["calibration"]["latest_label_maturity_ns"],int(u.p.clock[599]))
        before=storage.digest(select["600"])
        u.event[595:]=1.-u.event[595:]
        u.gap[599:]=.44
        self.assertEqual(storage.digest(models.decisions(u,loaded,raw)["600"]),before)
        self.assertLessEqual(max(v["duality_gap"] for v in loaded["900"]["q"]["heads"]["F3"]["checks"]),2.e-6)

    def test_prior_matched(self):
        dates=np.arange(100)
        l=np.ones((100,3))
        l[:,1]=.7
        l[:,2]=.1
        l[:65,2]=np.nan
        self.assertEqual(models.choose(dates,l,0,[0,1,2])[0],1)
        self.assertEqual(models.choose(dates[:50],l[:50],0,[0,1,2])[0],0)


class LocalAttribution(TestCase):
    def test_circular_block_equivalence(self):
        from tickmark import t6_a2_local_metrics as met
        d=np.repeat(np.arange(150),2)
        mask=(d%7)!=0
        d=d[mask]
        rng=np.random.default_rng(2)
        num=rng.normal(0,.02,size=len(d))
        den=(rng.random(len(d))>.75).astype(float)
        for denominator in (None,den):
            a=met.ci(d,num,denominator)
            b=met.base.interval(d,num,denominator)
            for w in ("5","10","20"):
                np.testing.assert_allclose(a[w],b[w],atol=2.e-7,rtol=2.e-6)

    def test_prior_route(self):
        from tickmark import t6_a2_local_selection as select
        n=140
        idx=np.arange(n)
        p=SimpleNamespace(days=np.arange(n),d=idx,a=np.zeros(n,int),gap=np.zeros(n),event=np.zeros(n))
        data=SimpleNamespace(p=p,active=idx,edges=[0,60,80,100,120,n],units=["only"])
        base=dict(q_D=np.ones((n,3))*.03,p_D=np.full(n,.20),q_E=np.tile([-.05,.025,.08],(n,1)))
        rows={1:(idx,np.zeros((n,3)),np.full(n,.10))}
        route,_=select.select(data,base,rows)
        self.assertFalse(route["unit"][:80].any())
        self.assertTrue((route["unit"][80:]==1).all())
        self.assertEqual(route["n"][80].tolist(),[79,75])
        result=select.predict(data,base,rows,route)
        self.assertAlmostEqual(result["p_blend"][80],.2-.1*75/195)
        p.gap[79:]=.03
        p.event[75:]=1.
        moved,_=select.select(data,base,rows)
        np.testing.assert_array_equal(route["unit"][:100],moved["unit"][:100])

    def test_direct_peer_disclosure_and_ties(self):
        from tickmark import t6_a2_local_selection as select
        n=200
        t=np.arange(n)
        y=np.zeros(n)
        score=np.full(n,.02)
        score[:50]=np.nan
        prior,gain=select.pair_history(t,t,y,score,np.full(n,.05),5)
        self.assertEqual(int(prior[115]),60)
        self.assertLess(gain[115],0.)
        with self.assertRaises(ValueError):
            select.pair_history(t*0,t,y,score,np.full(n,.05),5)


class MatchedResults(TestCase):
    def test_overlapping_theme_pairs(self):
        from tickmark import t6_a2_local_evaluate as ev
        n=3
        bucket=models.new_forecasts(n)
        pairs={k:np.full_like(bucket[k],np.nan) for k in ("q","p","rate")}
        bucket.update(q_selected=np.full((n,3),np.nan),p_selected=np.full(n,np.nan))
        for i in (1,2):
            z=models.new_forecasts(n)
            z.update(q_choice=np.ones(n,int),p_choice=np.ones(n,int))
            z["q"][:,1]=[0.,i*.1,i*.11]
            z["p"][:,1]=i*.1
            if i==2:
                z["q"][:,6]=[0.,.01,.02]
                z["p"][:,6]=.3
                z["rate"][:]=.31
                z["cross"][:,6]=True
            ev.add_unique(bucket,pairs,np.arange(n),z)
        np.testing.assert_allclose(bucket["q_selected"][:,1],.1)
        np.testing.assert_allclose(bucket["p_selected"],.1)
        np.testing.assert_allclose(pairs["q"][:,6,1],.2)
        np.testing.assert_allclose(pairs["p"][:,6],.2)
        np.testing.assert_allclose(pairs["rate"],.2)
        self.assertTrue(bucket["cross"][:,6].all())
        self.assertTrue(np.isnan(pairs["q"][:,5]).all())

    def test_no_line_imputed_from_missing_head(self):
        from tickmark import t6_a2_local_evaluate as ev
        from io import StringIO
        import csv
        s=StringIO()
        x=SimpleNamespace(p=SimpleNamespace(days=["a","b","c"],a=np.zeros(3,int),d=np.arange(3),
                           anchor=np.tile([-.1,.08,.12],(3,1))),names=["cusip"])
        q=np.full((3,3),np.nan)
        q[1]=[-.05,.07,.09]
        ev.export_lines(csv.writer(s),x,np.arange(3),q,np.array([.12,np.nan,np.nan]),"a")
        r=list(csv.reader(StringIO(s.getvalue())))
        self.assertEqual(len(r),2)
        self.assertEqual(r[0][3:],["","","","0.12",""])
        self.assertEqual(r[1][3:],["-0.05","0.09","0.07","","0"])

    def test_audit_rejects_corrupt_row(self):
        from tickmark import t6_a2_local_verify as v
        with self.assertRaises(AssertionError):
            v.assert_values({"x":np.array([.2,.3])},{"x":np.array([.2,.31])})
        v.assert_values({"x":np.array([.3,np.nan])},{"x":np.array([.3,np.nan])})
