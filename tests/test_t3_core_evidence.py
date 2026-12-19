"""Boundary, identity and negative controls. No financial source or external network is used here."""
from copy import deepcopy
from datetime import date
from unittest import TestCase

from tickmark import t3_peer_groups as groups
from tools import (t3_action_evidence as notices, t3_action_links as cash, t3_core_evidence as review,
                   t3_core_issuers as sec, t3_core_sources as filings, t3_foreign_cash as foreign,
                   t3_sector_schedule as schedule)

ASSET='000000018'
EX='2024-02-12'
CLOCK=EX+'T21:05:00+00:00'


def ordinary():
    key='DIV-'+'b'*20
    record='2024-02-13'
    x=dict(ticker='QCOM',day=EX,asset=ASSET,event=key,record=record,
           witness=dict(unit='USD/common',amount='1.23',kind='quarterly_USD_per_common_share',
                        record=record,published='2024-02-09',public_bound=notices.conservative('2024-02-09')))
    native=dict(dividend_event_ids=key,cusip=ASSET,traded_cusip=ASSET,traded_ticker=x['ticker'],
                date=date.fromisoformat(EX),source='Yahoo Finance',price_basis='vendor_split_adjusted',
                splitFactor=1,split_event_id=None,official_new_per_old=None,
                split_day_status='no_split_observed_in_checked_sources',full_session_within_disclosure_window=True,
                divCash=1.23,dividend_verification_statuses='exchange_record')
    archive=dict(holding_cusip=ASSET,traded_cusip=ASSET,event_id=key,symbol=x['ticker'],ex_date=EX,
                 payment_basis='per US-listed equity unit as reported',currency='USD',
                 distribution_type='cash_unspecified',verification_status='exchange_record',amounts_disagree='0',
                 sec_accession='',cash_per_share='1.23',source_amounts_json='{"yahoo":[1.23]}')
    return native,archive,x


class SupplementaryCash(TestCase):
    def test_release_date_and_distinct_units(self):
        body=('Qualcomm Incorporated today announced a quarterly cash dividend of $1.23 per common share, '
              'payable to stockholders of record at the close of business on February 13, 2024.')
        p=notices.parse_release('QCOM',body,'2024-02-09')
        self.assertEqual((p['record'],p['amount']),('2024-02-13','1.23'))
        for bad in ('special quarterly','annual','extraordinary quarterly'):
            with self.assertRaises(ValueError):
                notices.parse_release('QCOM',body.replace('quarterly',bad),'2024-02-09')
        for bad in (body.replace('share','ADR'),body.replace('Qualcomm','Another'),body+body):
            with self.assertRaises(ValueError):
                notices.parse_release('QCOM',bad,'2024-02-09')

    def test_sec_formatted_quarterly_declaration(self):
        p=notices.parse_release('MPWR','Monolithic Power Systems Inc. declared a first quarter dividend '
                                      'of $1.23 per common share to all stockholders of record as of '
                                      'the close of business on Feb. 13, 2024.', '2024-02-09')
        self.assertEqual(p['record'],'2024-02-13')
        with self.assertRaises(ValueError):
            notices.conservative('2025-12-31')

    def test_verified_separate_release_never_rewrites_flags(self):
        rows=ordinary()
        before=deepcopy(rows)
        self.assertIsNone(cash.eligibility(*rows,CLOCK))
        self.assertEqual(rows,before)
        self.assertTrue(cash.eligibility(*rows,'2024-02-09T21:05:00+00:00'))

    def test_distinct_causes_do_not_become_cash(self):
        for n,k,v in [(0,'splitFactor',3),(0,'split_event_id','x'),(0,'price_basis','raw'),
                      (0,'divCash',1.24),(0,'full_session_within_disclosure_window',False),
                      (0,'traded_ticker','OTHER'),(0,'dividend_verification_statuses','other'),
                      (1,'holding_cusip','A'),(1,'amounts_disagree','1'),(1,'currency','EUR'),
                      (1,'distribution_type','special_cash'),(1,'sec_accession','x'),
                      (1,'source_amounts_json','{}'),(1,'source_amounts_json','{"yahoo":[1.23,2.34]}'),
                      (1,'cash_per_share','NaN'),(2,'record',EX),(2,'day','2024-02-13')]:
            with self.subTest(k=k):
                rows=ordinary()
                rows[n][k]=v
                self.assertTrue(cash.eligibility(*rows,CLOCK))

    def test_late_receipt_and_currency_are_rejected(self):
        for change in (dict(unit='USD/ADR'),dict(amount='1.25'),dict(bridge=False),
                       dict(published=EX,public_bound=notices.conservative(EX)),
                       dict(public_bound='2024-01-01T00:00:00+00:00')):
            rows=ordinary()
            rows[2]['witness'].update(change)
            self.assertTrue(cash.eligibility(*rows,CLOCK))

    def test_final_adr_arithmetic_does_not_activate_an_early_trade(self):
        p=dict(cusip=ASSET,ex=EX,record=EX,notice_day='2024-03-07',gross='0.5',ordinary='3',
               ratio=5,final=True,net='0.4',fx='30',withheld='0.1',fee='0',relief='0')
        self.assertFalse(foreign.compare_adr(p,ASSET,EX,EX,'3','0.5','0.4'))
        self.assertIn('gross',foreign.compare_adr(p,ASSET,EX,EX,'3','0.4','0.4'))
        for bad in (dict(ratio=1),dict(cusip='B'),dict(final=False),dict(notice_day='2026-01-02')):
            with self.assertRaises(ValueError):
                foreign.compare_adr({**p,**bad},ASSET,EX,EX,'3','0.5','0.4')
        n,e,x=ordinary()
        n['traded_ticker']=e['symbol']=x['ticker']='TSM'
        self.assertTrue(cash.eligibility(n,e,x,CLOCK))


def isin(prefix):
    return next(prefix+digit for digit in '0123456789' if schedule.isin_ok(prefix+digit))


class SectorSchedule(TestCase):
    def test_security_match_requires_valid_precise_identifiers(self):
        us=isin('US'+ASSET)
        local=isin('IL000000019')
        cross=dict(holding=dict(cusip=ASSET,isin=local))
        x=dict(issuer='Camtek Example',title='',cusip='N/A',isin=local)
        self.assertEqual(schedule.match('CAMT',ASSET,x,cross),'filing_pair')
        self.assertIsNone(schedule.match('CAMT',ASSET,dict(x,isin=''),cross))
        self.assertIsNone(schedule.match('CAMT',ASSET,dict(x,cusip='DIFFERENT'),cross))
        self.assertIsNone(schedule.match('ARM',ASSET,x,cross))
        self.assertEqual(schedule.match('CAMT',ASSET,dict(x,isin=us),cross),'US_ISIN')
        self.assertFalse(schedule.isin_ok(us[:-1]+str((int(us[-1])+1)%10)))
        with self.assertRaises(ValueError):
            schedule.match('CAMT',ASSET,dict(x,isin=isin('US000000019'),cusip=ASSET),cross)

    def test_remain_unmatched_on_ambiguous_or_unequal_positions(self):
        body=('<table><tr><td>Information Technology - 32%</td></tr>'
              '<tr><td>Semiconductors &amp; Semiconductor Equipment - 16%</td></tr>'
              '<tr><td>ASML Holding test</td><td>10</td><td>$</td><td>10,123</td></tr></table>')
        rows=schedule.lines(body)
        x=dict(shares=10,value='10122.9')
        self.assertEqual(schedule.reconcile('ASML',x,rows)['heading'],'Information Technology')
        self.assertIsNone(schedule.reconcile('ASML',x,rows*2))
        self.assertIsNone(schedule.reconcile('ASML',dict(x,shares=11),rows))
        self.assertIsNone(schedule.reconcile('ASML',dict(x,value=10121),rows))

    def test_fund_name_or_semiconductor_etf_cannot_override_parent(self):
        t=dict(sector='XLK')
        self.assertEqual(review.resolve(ASSET,[],[],None),('unresolved',None,None))
        self.assertEqual(review.resolve(ASSET,[],[],t),('schedule','XLK',None))
        self.assertEqual(review.resolve(ASSET,[],['VGT'],t),('paired_and_schedule','XLK','VGT'))
        self.assertEqual(review.resolve(ASSET,['XLK'],['VGT'],None),('paired','XLK','XLK'))
        for primary,extra,tag in [(['XLF'],['VGT'],None),([],['VHT'],t)]:
            self.assertEqual(review.resolve(ASSET,primary,extra,tag),('conflict',None,None))

    def test_evidence_time_replacement_and_expiry(self):
        t=dict(known=CLOCK,sector='XLK')
        old=dict(visible='2024-02-09T05:00:00+00:00',report='2023-12-31',targets={'A':t})
        later=dict(visible='2024-05-01T04:00:00+00:00',report='2024-03-31',targets={})
        self.assertIsNone(review.schedule_at([old],'A',EX,EX+'T21:04:59+00:00'))
        self.assertIs(review.schedule_at([old,later],'A',EX,CLOCK),t)
        self.assertIsNone(review.schedule_at([old,later],'A','2024-05-01',later['visible']))
        self.assertIsNone(review.schedule_at([old],'A','2024-08-01','2024-08-01T20:05:00+00:00'))

    def test_country_or_secondary_or_sic_cannot_infer_parent(self):
        group=dict(sources={},members={})
        tech=dict(sources={'ABC':'a'},members={ASSET:['ABC']})
        s=dict(cik='1',accession='test',sic='1234',filed='2024-01-01',known=CLOCK)
        stamp=review.evidence_asof(ASSET,'A',EX,CLOCK,{'old':group},{'parents':group,'technology':tech},
                                    {'A':[s]},[])
        self.assertEqual(stamp['grade'],'unresolved')
        self.assertEqual(stamp['issuer']['sic'],'1234')

    def test_interval_gaps_and_leakage(self):
        row=dict(ticker='A',schedule=None,issuer=None)
        records=[]
        review.append_interval(records,0,EX,CLOCK,row)
        review.append_interval(records,1,'2024-02-13','2024-02-13T21:05:00+00:00',row)
        self.assertEqual(len(records),1)
        review.verify_intervals({'A':records},2)
        with self.assertRaises(ValueError):
            review.verify_intervals({'A':records},3)
        row['issuer']=dict(known='2024-04-01')
        with self.assertRaises(ValueError):
            review.verify_intervals({'A':records},2)

    def test_no_url_redirect_or_false_index(self):
        with self.assertRaises(ValueError):
            notices.get('https://example.com/news')
        with self.assertRaises(ValueError):
            sec.fetch('https://example.com/Archives/edgar/data/a/b/c')
        with self.assertRaises(ValueError):
            sec.header(b'<title>Wrong</title>','1','0000000001-24-000001')
        self.assertEqual(groups.release_clock('2024-07-11')[:19],'2024-07-12T04:00:00')
        self.assertEqual(groups.release_clock('2024-01-11')[:19],'2024-01-12T05:00:00')
        self.assertTrue(set(filings.VANGUARD).isdisjoint(filings.TECH))
