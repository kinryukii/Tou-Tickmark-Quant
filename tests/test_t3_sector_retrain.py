"""Synthetic checks for sector support, timestamp boundaries and incremental evaluation."""
from datetime import date,timedelta
import unittest

import numpy as np
import pyarrow as pa

from tickmark import (registry, t3_sector_plan as plan, t3_sector_estimators as models,
                      t3_sector_inputs as inputs, t3_sector_compare as comparison,
                      t3_sector_supply as supply, t3_history as history)


class SectorTrainingTests(unittest.TestCase):
    def test_research_registry_and_paused(self):
        desc=registry.component("T3")["industry_retrain"]
        self.assertEqual(tuple(desc["primary"]),plan.PRIMARY)
        self.assertEqual(len(desc["features"]["industry"][plan.SHORT]),4)
        self.assertEqual(set(plan.arms(plan.SHORT)),{"J"})
        self.assertEqual((len(plan.BASE),len(plan.ENHANCED),len(set(plan.ADAPTED))),(8,34,32))
        self.assertEqual(plan.ENHANCED[:8],plan.BASE)
        for s in ("XLE","XLU","XLB","XLRE"):
            self.assertNotIn(s,desc["arms"])
            with self.assertRaises(ValueError):
                plan.feature_names(s,"base")
        desc["parameters"]["tree"]["min_samples_leaf"]=999
        self.assertNotEqual(plan.PARAMS["tree"]["min_samples_leaf"],999)

    def test_volume_and_unit_changes(self):
        level=np.arange(1.,122.)
        vol=np.arange(10.,131.)
        x=inputs.indicators(level,vol,level*vol)
        self.assertEqual(set(x),set(plan.ADAPTED))
        self.assertAlmostEqual(x["total_ret_120"],120.)
        self.assertAlmostEqual(x["volume_change60"],vol[-60:].mean()/vol[-120:-60].mean()-1.)
        self.assertAlmostEqual(x["high60"],0.)
        other=inputs.indicators(level*3,vol/3,level*vol)
        np.testing.assert_allclose([other[k] for k in x],[x[k] for k in x],atol=1e-13)
        y=inputs.indicators(level,np.zeros(121),np.zeros(121))
        self.assertNotIn("volume_change60",y)
        self.assertNotIn("turnover_change20",y)
        self.assertNotIn("total_ret_120",inputs.indicators(level[1:],vol[1:],level[1:]*vol[1:]))

    def test_legacy_named_permutation_and_signed_drawdowns(self):
        from tickmark import t3_sector_a2 as a2
        source=np.arange(1.,33.).reshape(1,-1)
        z=a2.aligned(source)
        self.assertEqual(sorted(a2.SEQUENCE),list(range(32)))
        self.assertEqual(a2.NAMES[21:27],("high20","high60","low20","low60","signed_drawdown20","signed_drawdown60"))
        for i,j in enumerate(a2.SEQUENCE):
            self.assertEqual(z[0,i],(-1 if i in (25,26) else 1)*source[0,j])
        source[0,plan.ADAPTED.index("drawdown20")]=-.05
        with self.assertRaises(ValueError):
            a2.aligned(source)

    def test_calendar_and_membership_boundaries_in_technology_patch(self):
        class FakePrices:
            legacy=None
            days=index=sessions=()
            def get(self,key,default):
                return ({"tri_segment":1},)
        left=FakePrices()
        class Raw:
            def get(self,key):
                return ({"tri_segment":1},) if key[1]=="2021-01-04" else None
        overlay=supply.HistoricalOverlay(left,Raw(),"2021-01-04")
        self.assertEqual(overlay.get(("XLK","2020-12-31"))[0]["tri_segment"],1)
        self.assertNotEqual(overlay.get(("XLK","2021-01-04"))[0]["tri_segment"],1)
        self.assertIsNone(overlay.get(("XLK","2021-01-05")))
        self.assertEqual(overlay.get(("XLI","2021-01-04"))[0]["tri_segment"],1)

    def test_gap_never_spliced_and_split_conversion(self):
        days=[(date(2020,1,1)+timedelta(days=i)).isoformat() for i in range(125)]
        sessions={d:(d+"T13:30:00+00:00",d+"T20:00:00+00:00",d+"T20:05:00+00:00") for d in days}
        panel=history.PricePanel(sessions)
        panel.legacy=panel
        for i,d in enumerate(days):
            factor=2 if i>=90 else 1
            panel.put("A",d,50/factor,50/factor,100*factor,0,2 if i==90 else 1,2)
            if i!=87:
                panel.put("B",d,20,20,100,0,1,2)
        panel.finish()
        a,code=inputs.window(panel,"A",days[-1],sessions[days[-1]][2],121)
        self.assertIsNone(code)
        self.assertAlmostEqual(a["volume_change60"],0.)
        self.assertAlmostEqual(a["total_ret_120"],0.)
        _,why=inputs.window(panel,"B",days[-1],sessions[days[-1]][2],121)
        self.assertEqual(why,"short_segment")
        overlay=supply.HistoricalOverlay(panel,panel,days[80])
        self.assertIsNone(overlay.get(("XLK",days[81])))

    def test_release_is_inclusive_and_exit_exclusive(self):
        days=["2021-01-04","2021-01-05","2021-01-06"]
        times=[d+"T21:05:00+00:00" for d in days]
        self.assertEqual(supply.session_span(days,times,times[0],times[2]),(days[0],days[1]))
        self.assertEqual(supply.session_span(days,times,"2021-01-04T21:06:00+00:00",times[2]),(days[1],days[1]))
        self.assertIsNone(supply.session_span(days,times,times[1],times[1]))

    def test_gate_and_date_weights(self):
        days=[1,1,1,2]
        sect=[0,0,1,1]
        np.testing.assert_allclose(models.weights(days,sect),[.5,.5,1,2])
        self.assertFalse(models.support([1]*400)[1])
        self.assertFalse(models.support([*range(200),*range(39),0])[1])
        self.assertTrue(models.support([*range(120)]*2)[1])

    @staticmethod
    def short(perturb):
        base=date(2022,8,1)
        days=[(base+timedelta(days=i)).isoformat() for i in range(170)]
        calendar={d:d+"T21:05:00+00:00" for d in days}
        rows=[]
        for i,d in enumerate(days):
            for j in range(2):
                maturity=calendar[days[min(i+5,169)]]
                offset=perturb if maturity>=calendar["2023-01-01"] else 0.
                rows.append(dict(benchmark=plan.SHORT,rank=j+1,trade_eligible=True,decision_at=calendar[d],
                    y=(i%7-j)*.0001+offset,label_available_at=maturity,
                    extra=[.02,i*.001,j*.01,.003+(perturb if d>"2023-01-01" else 0.)]))
        return models.Panel(pa.Table.from_pylist(rows,schema=inputs.SCHEMA),dict(calendar=calendar))

    def test_maturity_and_future_perturbation(self):
        a,b=self.short(0.),self.short(5.)
        i=a.start
        self.assertEqual(a.days[i],"2023-01-01")
        self.assertFalse(a.fit_mask(i)[a.maturity==a.origin(i)].any())
        fits=a.train(i)
        self.assertEqual(set(fits["bindings"]),{("XLP","J")})
        x,scores=a.predictions(i,fits)
        _,altered=b.predictions(i,b.train(i))
        self.assertTrue(np.isfinite(scores["J"]).all())
        self.assertTrue(np.isnan(scores["H32"]).all())
        np.testing.assert_allclose(scores["J"][a.day[x]==i],altered["J"][b.day[x]==i],rtol=0,atol=0)
        with self.assertRaises(ValueError):
            a.predictions(i+1,fits)

    def test_controls_and_hinge_use_training_only(self):
        gen=np.random.default_rng(37)
        for s in plan.PRIMARY:
            cols=plan.feature_names(s,"custom")
            x=gen.standard_normal((128,len(cols)))
            y=.05*x[:,0]+.01*gen.standard_normal(128)
            obj=models.fit(plan.CHALLENGE[s],cols,x,y,np.ones(len(x)))
            pred=models.predict(obj,x[:9])
            self.assertTrue(np.isfinite(pred).all())
            self.assertEqual(len(obj["models"]),2 if s=="XLY" else 1)
            if s=="XLV":
                self.assertIn("knots",obj)

    def test_calendar_and_missing_winner(self):
        cal=[f"2024-01-{i:02d}" for i in range(1,12)]
        def group(d,first,late=False):
            return [dict(asset=name,rank=i+1,benchmark="XLI",fixed=1-i,J=(1-i if first else i),
                         y=None if late and i==1 else .01*i,own_return=None if late and i==1 else .01*i)
                    for i,name in enumerate(("A","B"))]
        dates={cal[0]:group(cal[0],True),cal[5]:group(cal[5],False),cal[-1]:group(cal[-1],False,True)}
        dates[cal[1]]=group(cal[1],True)[:1]
        common=comparison.support(dates,("J","fixed"))
        self.assertNotIn(cal[1],common)
        result,paths,picks,used=comparison.compare(cal,common,("J","fixed"),[("J","fixed")])
        self.assertEqual(result["paired"],2)
        self.assertEqual(picks["J"][cal[-1]].asset,"B")
        self.assertNotIn(cal[-1],used)
        self.assertEqual(paths["J-fixed"][5]["net_bps"]["high"],56)
        self.assertEqual(paths["J-fixed"][5]["net_bps"]["normal"],88)
        dates[cal[5]][1]["J"]=None
        result,*_=comparison.compare(cal,comparison.support(dates,["fixed"]),("J","fixed"),
                                      [("J","fixed")],fallback=True)
        self.assertEqual(result["fallback"],1)

    def test_simultaneous_family_and_unsupported_path(self):
        rng=np.random.default_rng(19)
        values={s+"/"+a:rng.standard_normal(127) for s in plan.PRIMARY for a in comparison.PRICE_KEYS}
        check=comparison.simultaneous(values,100)
        self.assertEqual(check["20"]["n_paths"],12)
        self.assertTrue(check["20"]["critical"]>0.)
        values["XLK/fixed"]=[None]*127
        weak=comparison.simultaneous(values,100)
        self.assertIsNone(weak["20"]["critical"])
        self.assertTrue(all(row["lower"] is None for row in weak["20"]["comparisons"].values()))
        values.pop("XLK/fixed")
        with self.assertRaises(ValueError):
            comparison.simultaneous(values,100)


if __name__=="__main__":
    unittest.main()
