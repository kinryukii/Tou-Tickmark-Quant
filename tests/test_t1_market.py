"""Time-bound synthetic T1 market state validation."""
from datetime import date, timedelta
from unittest import TestCase

import numpy as np

from tickmark import t1_market as market


def synthetic(n=850):
    sessions = tuple((date(2000,1,1)+timedelta(days=i)).isoformat() for i in range(n))
    phase = np.arange(n)
    changes = .00065 + .012*np.sin(phase/5.) + .022*np.sin(phase/3.)*(phase%180 > 150)
    close = np.column_stack((100*np.cumprod(1+changes),120*np.cumprod(1+1.2*changes)))
    breadth = np.tile((.5 + .2*np.sin(phase/9))[:,None],(1,2))
    return dict(days=sessions, decision_at=[d+"T21:05:00+00:00" for d in sessions],
                known_calendar=np.ones(n,dtype=bool),close=close,adjusted_open=close*.999,raw_close=close,
                volume=100+20*breadth,volume_source=np.ones((n,2),dtype=int),breadth=breadth,
                dispersion=breadth*.02,breadth_coverage=np.ones((n,2)))


class T1MarketTest(TestCase):
    def test_support_causality_and_bootstrap(self):
        source=synthetic()
        original=[]
        report,folds=market.evaluate(source,original.append)
        altered={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in source.items()}
        altered["close"][650:] *= 5
        altered["breadth"][650:] *= 0
        compared=[]
        market.evaluate(altered,compared.append)
        self.assertEqual([r for r in original if r["session"]<source["days"][650]],
                         [r for r in compared if r["session"]<source["days"][650]])
        self.assertEqual(report["SPY"]["state_rows"],len(source["days"])-1)
        self.assertGreater(report["SPY"]["features"]["index_only"]["analog_used"],0)
        self.assertGreater(report["SPY"]["paired_scores"]["index_only"]["time_blocks"],2)
        self.assertGreater(report["SPY"]["stress_states"]["common_rows"],0)
        self.assertGreater(len(folds["SPY"]),2)
        day_index={d:i for i,d in enumerate(source["days"])}
        for row in original:
            neighbors = [day_index[p["session"]] for p in row["nearest"]["index_only"]["neighbors"]]
            self.assertTrue(all(day_index[row["session"]]-v>=7 for v in neighbors))
            self.assertTrue(all(b-a>=market.SEPARATION for a,b in zip(sorted(neighbors),sorted(neighbors)[1:])))

    def test_label_is_released_only_after_the_sixth_decision(self):
        y=np.array([.2,.3,.4,.5,.6,.7,.8,.9])
        mean,freq=market._baseline(y)
        self.assertTrue(np.isnan(mean[6]))
        self.assertEqual(mean[7],.2)
        self.assertEqual(freq[7],0)
