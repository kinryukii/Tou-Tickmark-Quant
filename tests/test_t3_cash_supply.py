"""Synthetic same-unit action checks for T3 development only."""
from datetime import date, timedelta
import unittest

import numpy as np

from tickmark import t3_cash_supply as cash, t3_history as history


def sample():
    key = 'DIV-' + 'a' * 20
    d = '2024-01-03'
    native = dict(cusip='A', traded_cusip='A', traded_ticker='AAA', date=d, open=99., close=99.,
                  price_basis='vendor_split_adjusted',source='Yahoo Finance',
                  full_session_within_disclosure_window=True, splitFactor=1,
                  split_event_id='', split_day_status='no_split_observed_in_checked_sources',
                  official_new_per_old=None, dividend_event_ids=key,
                  dividend_verification_statuses='issuer_filing_confirmed',
                  dividend_ids_with_prior_notice=key,divCash=1.)
    event = dict(event_id=key, holding_cusip='A',traded_cusip='A',symbol='AAA',ex_date=d,
                 distribution_type='regular_cash',currency='USD',cash_per_share='1.00',
                 payment_basis='per US-listed equity unit as reported',
                 amount_source='SEC_issuer_filing', amount_basis='issuer_per_share_in_contemporaneous_SEC_filing',
                 verification_status='issuer_filing_confirmed',amounts_disagree='0',
                 source_amounts_json='{"yahoo":[1.00]}', known_from_et='2023-12-15T09:30:00-05:00',
                 sec_public_latest_et='2023-12-15T09:31:00-05:00',sec_accession='test',
                 sec_evidence_status='issuer_amount_and_record_or_ex_date_matched')
    return native, event, d+'T21:05:00+00:00'


def chart(gap=False, source=False):
    days = [str(date(2024,1,2)+timedelta(days=i)) for i in range(7)]
    panel = history.PricePanel({day:('','',day+'T21:05:00+00:00') for day in days})
    for i,d in enumerate(days):
        if gap and i == 0:
            continue
        panel.put('A',d,100.-i,100.-i,1000,0,1,2 if (source and i==0) else 1,i in (1,4))
    panel.finish()
    return panel


class CashSupply(unittest.TestCase):
    def test_prior_notice_never_activates_early(self):
        row, event, clock = sample()
        evidence = cash.assess(row,event,clock)
        self.assertLess(evidence['announced_at'],clock)
        self.assertEqual(evidence['available_at'],clock)
        self.assertEqual(cash.assess(row,dict(event,sec_public_latest_et=clock),clock),'late_announcement')
        with self.assertRaises(ValueError):
            cash.assess(row,event,'2026-01-01T00:00:00+00:00')

    def test_fail_closed(self):
        row, event, clock = sample()
        for change in (dict(currency='CAD'),dict(currency=''),dict(payment_basis='ADR'),dict(amounts_disagree='1'),
                       dict(source_amounts_json='{"yahoo":[0.1]}'),dict(cash_per_share='.1'),dict(symbol='BBB'),
                       dict(traded_cusip='different'),dict(distribution_type='special_cash'),
                       dict(ex_date='2024-01-05'),dict(known_from_et=''),dict(sec_accession='')):
            self.assertIsInstance(cash.assess(row,dict(event,**change),clock),str)
        for change in (dict(split_event_id='id'),dict(splitFactor=2),dict(full_session_within_disclosure_window=False),
                       dict(traded_cusip='B'),dict(dividend_ids_with_prior_notice=''),dict(price_basis='as_traded')):
            self.assertIsInstance(cash.assess(dict(row,**change),event,clock),str)

    def test_reinvestment_protected_gaps_and_no_mutation(self):
        bridge = cash.assess(*sample())
        old = chart()
        before = old.assets['A'].copy()
        new = cash.repair(old,[bridge])
        np.testing.assert_equal(before,old.assets['A'])
        np.testing.assert_equal(before[:,:3],new.assets['A'][:,:3])
        np.testing.assert_equal(before[:1],new.assets['A'][:1])
        np.testing.assert_equal(before[4:],new.assets['A'][4:])
        self.assertAlmostEqual(new.assets['A'][1,6],100.)
        self.assertEqual(new.assets['A'][3,8],0.)
        self.assertEqual(new.assets['A'][4,8],4.)
        for p in (chart(gap=True),chart(source=True)):
            with self.assertRaises(ValueError):
                cash.repair(p,[bridge])
        with self.assertRaises(ValueError):
            cash.repair(old,[bridge,bridge])
        with self.assertRaises(ValueError):
            cash.repair(new,[bridge])

    def test_empty_rows_stay_missing(self):
        p = chart()
        p.assets['A'][5:,:] = np.nan
        new = cash.repair(p,[cash.assess(*sample())])
        self.assertTrue(np.isnan(new.assets['A'][5:,:]).all())
        self.assertIsNone(new.get(('A',p.days[-1])))

    def test_future_event_invariance(self):
        event = cash.assess(*sample())
        later = dict(event,day='2024-01-06',available_at='2024-01-06T21:05:00+00:00',cash=2)
        p = chart()
        x,y = cash.repair(p,[event]),cash.repair(p,[event,later])
        np.testing.assert_array_equal(x.assets['A'][:4],y.assets['A'][:4])
        self.assertNotEqual(x.assets['A'][4,7],y.assets['A'][4,7])
