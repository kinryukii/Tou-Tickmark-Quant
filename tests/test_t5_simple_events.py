from datetime import datetime, timezone
import unittest

from tickmark.t5_simple_events import classify


class CorporateEvents(unittest.TestCase):
    def setUp(self):
        self.clock=tuple(datetime(2025,6,9,h,m,tzinfo=timezone.utc) for h,m in ((13,30),(20,0)))
        self.r=dict(cusip='A',traded_cusip='A',traded_ticker='TEST',date='2025-06-09',source_kind='native',
                    source='Yahoo Finance',price_basis='vendor_split_adjusted',
                    split_event_id='',split_day_status='no_split_observed_in_checked_sources',splitFactor=1,
                    official_new_per_old=None,dividend_event_ids='event',divCash=.3,
                    dividend_verification_statuses='exchange_record')
        self.e=dict(holding_cusip='A',traded_cusip='A',symbol='TEST',event_id='event',ex_date='2025-06-09',
                    distribution_type='cash_unspecified',cash_per_share='0.30',currency='USD',
                    verification_status='exchange_record',source_amounts_json='{}',amounts_disagree='0')
        self.raw=(100,101,.3,1,'t5_raw','receipt')

    def check_day(self,rs,raw,div):
        return classify('A','2025-06-09',rs,raw,div,{},self.clock)

    def test_cash_needs_witness_and_different_unit_needs_two_feeds(self):
        self.assertEqual(self.check_day([self.r],None,self.e)['status'],'unresolved')
        self.assertEqual(self.check_day([self.r],self.raw,self.e)['status'],'cash')
        self.r.update(divCash=.23)
        self.assertEqual(self.check_day([self.r],self.raw,self.e)['status'],'unresolved')
        self.e.update(source_amounts_json='{"nasdaq_calendar":[0.3],"nasdaq_quote":[0.3]}')
        report=self.check_day([self.r],self.raw,self.e)
        self.assertEqual(report['amount'],'0.30')
        self.assertEqual(report['available_at'],'2025-06-09T20:05:00+00:00')
        self.assertEqual(report['tier'],'historical_proxy')

    def test_wrong_identity_must_fail(self):
        self.r['traded_cusip']='B'
        self.assertEqual(self.check_day([self.r],self.raw,self.e)['status'],'unresolved')

    def test_boundary_has_to_be_neutral_on_both_rows(self):
        self.r.update(dividend_event_ids='',divCash=0)
        boundary=dict(self.r,source_kind='disclosure_boundary')
        self.assertEqual(self.check_day([self.r,boundary],None,None)['status'],'neutral')
        boundary.update(splitFactor=3)
        self.assertEqual(self.check_day([self.r,boundary],None,None)['status'],'unresolved')

    def test_unknown_price_does_not_prove_neutrality(self):
        self.r.update(source_kind='historical_extension',quarter='2025Q1',price_basis='source_ohlcv_basis_unconfirmed')
        self.assertEqual(self.check_day([self.r],None,None)['status'],'unresolved')

    def test_rounding_conflict_requires_raw_and_both_exchange_witnesses(self):
        self.r['divCash']=.563
        self.e.update(amount_source='dolt',cash_per_share='0.563',
                      source_amounts_json='{"nasdaq_calendar":[0.5625],"nasdaq_quote":[0.5625]}')
        raw=(100,101,.5625,1,'t3_raw','receipt')
        self.assertEqual(self.check_day([self.r],raw,self.e)['amount'],'0.5625')
        self.e['source_amounts_json']='{"nasdaq_calendar":[0.5625]}'
        self.assertEqual(self.check_day([self.r],raw,self.e)['status'],'unresolved')
