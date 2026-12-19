"""Synthetic verification only. No historical stock rows or external results."""
from unittest import TestCase
import numpy as np
from threadpoolctl import threadpool_limits

from tickmark import t6_a2_data as data, t6_a2_fit as fit, t6_a2_engine as eng
from tickmark import storage, t3_sector_inputs
from tickmark.t6_a2_plan import A2, FEATURES, RECIPES, T


class ProjectedInputs(TestCase):
    def test_legacy(self):
        rng=np.random.default_rng(612)
        x=np.exp(rng.normal(0,.02,200).cumsum())
        v=rng.integers(1,10000,200)
        c,b=[np.lib.stride_tricks.sliding_window_view(z,121) for z in (x,v)]
        y=data.legacy(c,b,scale=False)
        self.assertEqual(y.shape,(80,32))
        self.assertEqual(len(A2),32)
        cross=t3_sector_inputs.indicators(c[0],b[0],b[0]*c[0])
        self.assertAlmostEqual(y[0,7],cross["total_ret_120"])
        self.assertAlmostEqual(y[0,25],-cross["drawdown20"])
        self.assertAlmostEqual(y[0,31],np.mean(c[0,-20:]*b[0,-20:]))
        np.testing.assert_allclose(data.legacy(c,b),data.legacy(c/7.,b*7.),atol=1.e-12)
        before=data.legacy(c,b).copy()
        x[160:]*=1.2
        np.testing.assert_array_equal(data.legacy(c,b)[:40],before[:40])
        with self.assertRaises(ValueError):
            data.legacy(c[:,:120],b[:,:120])
        with self.assertRaises(ValueError):
            data.legacy(c,b*0)

    def test_bridges_and_maturity(self):
        stock=dict(cl=np.full((1,10),100.),op=np.full((1,10),95.),clean=np.ones((1,10),bool),
                   unit=np.ones((1,10)),status=np.full((1,10),6))
        stock["clean"][0,6]=False
        stock["unit"][0,9]=2
        bridged,g=data.gap_series(stock)
        self.assertEqual(np.flatnonzero(~bridged[0]).tolist(),[0,6,9])
        gap,sev,first=data.labels(g,np.zeros(10,int),np.arange(10))
        self.assertAlmostEqual(sev[0],.05)
        self.assertEqual(first[0],1)
        self.assertTrue(np.isnan(sev[1:]).all() and np.isnan(gap[9]))
        self.assertEqual(eng.eligible(np.arange(6),np.ones(6),6,5).tolist(),[True]+[False]*5)
        self.assertEqual(np.flatnonzero(data.landmarks(np.zeros(10),np.arange(10),g[0])).tolist(),[1,7])
        with self.assertRaises(ValueError):
            eng.splits(["2025-12-31","2026-01-01"])

    def test_exposure(self):
        z=np.random.default_rng(71).normal(0,.01,(3,12,120))
        z[0,1,:15]=np.nan
        z[1,2,:61]=np.nan
        ex=data.exposures(*z)
        for k,row in enumerate(zip(*z)):
            ref=data.proxy._exposures(*[[v if np.isfinite(v) else None for v in u] for u in row])
            if ref is None:
                self.assertTrue(np.isnan(ex[k]).all())
            else:
                np.testing.assert_allclose(ex[k],ref,atol=1.e-12)

    def test_lines_and_reordering(self):
        anchor=np.array([[-.05,.03,.05],[-.04,.03,.05]])
        q=np.array([[-.035,.025,.04],[.02,.04,.08]])
        s,b=fit.lines(q,anchor)
        np.testing.assert_allclose((s+1)*100,[[96.5,104,102.5],[96,105,103]])
        self.assertEqual(b.tolist(),[False,True])
        self.assertFalse(.04>s[0,1])
        self.assertTrue(-.035<=s[0,0])

    def test_estimation_and_no_future_dependence(self):
        p=object.__new__(eng.Panel)
        n=2400
        p.days=np.arange("2010-01-01","2010-08-29",dtype="datetime64[D]").astype(str).tolist()
        p.d=np.arange(n)//10
        p.a=np.arange(n)%10
        rng=np.random.default_rng(4)
        p.x=rng.normal(size=(n,len(data.COLS)))
        p.cols={k:np.array([data.COLS.index(c) for c in cols]) for k,cols in FEATURES.items()}
        p.ok={k:np.ones(n,bool) for k in FEATURES}
        p.gap=rng.normal(0,.02,n)
        p.anchor=np.tile([-.025,.02,.025],(n,1))
        p.y=np.abs(rng.normal(0,.045,n))
        p.event=(p.y>=.05).astype(float)
        p.first=np.where(p.event>0,rng.integers(1,6,n),0)
        p.scale=np.ones((n,5))
        p.freq=np.full(n,.3)
        p.landmark=np.arange(n)%7==0
        fold=eng.partition(p.days,188,208)
        r=eng.choices_for(RECIPES[0])
        val=p.at(fold)
        with threadpool_limits(limits=1):
            model=eng.train(p,fold,r,[])
            out=eng.predict(p,val,model)
            self.assertTrue(np.isfinite(out["tree_P"]).all())
            self.assertTrue(np.isfinite(out["hazard"][p.landmark[val]]).all())
            self.assertTrue((np.diff(out["hazard"][p.landmark[val]],axis=1)>=0).all())
            self.assertTrue(np.all(np.diff(out["q_tree_P"],axis=1)>=0))
            self.assertGreater(len(storage.encode(model)),0)
            for h in model["heads"].values():
                self.assertTrue(max(k["duality_gap"] for k in h["q"]["checks"])<=2.e-6)
            p.event[p.d+5>=188]=0
            p.first[p.d+5>=188]=0
            p.y[p.d+5>=188]=0.
            p.gap[p.d+1>=188]=-10
            p.x[p.d>=208]=1.e6
            changed=eng.train(p,fold,r,[])
            self.assertEqual(storage.digest(model),storage.digest(changed))
            p.ok["C"][val]=False
            after=eng.delivered(eng.predict(p,val,changed))
            self.assertEqual(set(after["cascade_source"]),{2})
            for key in ("q_P","elastic_P","calibrated","tree_P","severity","q_tree_G"):
                np.testing.assert_allclose(out[key],after[key],atol=1e-12)

    def test_calibration_and_small_groups(self):
        d=np.arange(100)
        ev=(d%5==0).astype(float)
        hist=[(d,np.zeros(100),ev,d+5)]
        rec=fit.calibration(hist,70)
        self.assertEqual(rec["fit_rows"],65)
        self.assertEqual(rec["latest_label_maturity_ns"],69)
        self.assertAlmostEqual(fit.expit(rec["intercept"]),.2)
        self.assertFalse(fit.support(d[:59],ev[:59])[0])
        self.assertFalse(fit.support(d,np.zeros(100))[0])
        self.assertIn("reason",fit.survival(np.zeros((100,2)),np.zeros(100),d,.01))


class MatchedEvidence(TestCase):
    def test_missing_future_does_not_rerank(self):
        from tickmark import t6_a2_metrics as stats
        t=np.repeat(np.arange(2),11)
        a=np.tile(np.arange(11),2)
        p=np.full(len(t),.1)
        hit,u=stats.top(t,a,p)
        self.assertEqual(np.flatnonzero(hit).tolist(),[0,1,11,12])
        np.testing.assert_allclose(u,np.full(len(t),2/11))
        y=np.zeros_like(p)
        y[0]=np.nan
        y[2]=1.
        r=stats.alerts(t,a,y,p,p,{(2,3)})
        self.assertEqual(r["recall"],0.)
        self.assertEqual(r["unscored_alerts"],1)
        self.assertEqual(r["distinct"]["events"],1)

    def test_weighting_and_paired_uncertainty(self):
        from tickmark import t6_a2_metrics as stats
        d=np.repeat(np.arange(80),[2,8]*40)
        y=(d%2).astype(float)
        out=stats.gain(d,y,y+.25)
        self.assertAlmostEqual(out["loss"],.5)
        np.testing.assert_allclose(out["ci95"]["10"],[-.25,-.25])
        np.testing.assert_allclose([k["delta"] for k in out["phases"]],[-.25]*5)
        v=np.tile([-.05,.03,.07],(len(d),1))
        q=stats.q_scores(d,np.arange(len(d)),y,v,v,v,np.zeros(len(d),bool))
        self.assertEqual(q["delta"],0.)
        self.assertEqual(q["defer_hits"],320)

    def test_metrics_smoke(self):
        from tickmark import t6_a2_metrics as stats
        n=1200
        rng=np.random.default_rng(17)
        p=object.__new__(eng.Panel)
        p.days=np.arange("2018-01-01","2018-05-01",dtype="datetime64[D]").astype(str).tolist()
        p.index=dict(symbols=["unknown","sector"])
        p.d=np.arange(n)//10
        p.a=np.arange(n)%10
        p.sector=p.a%2
        p.gap=rng.normal(0,.03,n)
        p.y=rng.uniform(0,.06,n)
        p.first=(p.y>.05).astype(int)
        p.event=p.first.astype(float)
        p.x=rng.normal(size=(n,len(data.COLS)))
        v=np.tile([-.05,.03,.07],(n,1))
        score=np.full(n,.2)
        fake=dict(row=np.arange(n),q_E=v,q_EWMA=v,stock=score,average=score,calibrated=score,
                  severity=v[:,1:],sev_base=v[:,1:],hazard=abs(v)*0+[.02,.05,.1],
                  hazard_base=abs(v)*0+[.02,.05,.1])
        for group in FEATURES:
            fake["q_"+group]=v
            fake["p_"+group]=score
            if group in ("P","F","G"):
                fake["tree_"+group]=score
                fake["elastic_"+group]=score
                fake["q_tree_"+group]=v
        report=stats.analyze(p,eng.delivered(fake),set(),dict(probability_reference="average",
                                                             price_reference="E"))
        self.assertTrue(len(storage.encode(report))>0)
        self.assertEqual(report["probability"]["calibrated"]["delta"],0)
        self.assertEqual(report["cascade_rows"]["C"],n)
