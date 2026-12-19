"""Synthetic contracts. No historical stock rows are used by these tests."""
from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa

from tickmark import (registry, t3_peer_groups as g, t3_peer_inputs as inputs, t3_peer_train as train,
                      t3_peer_evaluate as results)
from tools import t3_fund_archive as archive, t3_fund_holdings as funds


def clock(d):
    return d + 'T21:05:00+00:00'


def filing(ticker, tag, reported, filed, stocks, form='NPORT-P'):
    return dict(ticker=ticker, accession=tag, series=ticker+'-series', cik='test', report_date=reported,
                filed=filed, form=form, published_at=g.release_clock(filed), holdings=stocks,
                unknown=0, reported=len(stocks), equity=len(stocks))


def book(rows, starts=None):
    return g.Book(rows, {'test': ['F1', 'F2']}, starts or {'F1': ['2010-01-01'], 'F2': ['2011-01-01']})


def day(offset, year=2022):
    return (date(year, 1, 1) + timedelta(days=offset)).isoformat()


def stock_rows():
    rows = []
    for i in range(151):
        d = day(i) if i < 130 else day(i - 130, 2023)
        after = str(date.fromisoformat(d) + timedelta(days=1))
        ending = str(date.fromisoformat(d) + timedelta(days=5))
        for j, a in enumerate(['A', 'B', 'C']):
            x = np.sin(np.arange(len(g.STOCK + g.CONTEXT))*0.35+i*0.3+j).tolist()
            y = (x[1] * .02 - x[-1] * .01)
            rows.append(dict(panel_row=len(rows), sample_id=d+a, asset=a, theme=g.PILOTS[0], day=d, rank=j+1,
                        score=True, decision_at=clock(d), feature_at=clock(d), available_at=clock(after),
                        end_at=clock(ending), x=x, reason=None, peer_y=y, own_return=y+.01, y=y+.014,
                        rotation=.014, J=x[2], etfs=['F1'], mature=clock(str(date.fromisoformat(d)+timedelta(days=6)))))
    return rows, {r['day']: r['decision_at'] for r in rows}


class PeerGroups(unittest.TestCase):
    def test_disclosure_cut_and_retroactive_amendment(self):
        first = filing('F1', 'a', '2023-03-31', '2023-05-20', ['A', 'B'])
        amended = filing('F1', 'b', '2023-03-31', '2023-05-23', ['C'], 'NPORT-P/A')
        stale = filing('F1', 'c', '2022-12-31', '2023-05-25', ['D'], 'NPORT-P/A')
        b = book([amended, stale, first])
        self.assertFalse(b.at('2023-05-20', clock('2023-05-20'))['test']['members'])
        self.assertEqual(set(b.at('2023-05-23', clock('2023-05-23'))['test']['members']), {'A', 'B'})
        self.assertEqual(set(b.at('2023-05-24', clock('2023-05-24'))['test']['members']), {'C'})
        self.assertEqual(set(b.at('2023-05-26', clock('2023-05-26'))['test']['members']), {'C'})
        self.assertEqual(b.at('2023-11-01', clock('2023-11-01'))['test']['unavailable']['F1'], 'expired')
        with self.assertRaises(ValueError):
            b.at('2023-05-26', clock('2023-05-26'))

    def test_future_membership_and_ambiguous_release(self):
        old = filing('F1', 'a', '2023-03-31', '2023-05-20', ['A'])
        new = filing('F1', 'b', '2023-06-30', '2023-08-25', ['B'])
        self.assertEqual(book([old, new]).at('2023-06-01', clock('2023-06-01')),
                         book([old]).at('2023-06-01', clock('2023-06-01')))
        same = dict(old, accession='c', holdings=['Z'])
        self.assertFalse(book([old, same]).at('2023-06-01', clock('2023-06-01'))['test']['members'])
        changed = book([old], {'F1': ['2023-01-01', '2023-04-01'], 'F2': []})
        self.assertEqual(changed.at('2023-06-01', clock('2023-06-01'))['test']['unavailable']['F1'], 'strategy_changed')

    def test_pools_deduplicate_and_never_reassign_parent(self):
        rows = [filing('F1', 'a', '2023-03-31', '2023-05-20', ['A', 'B']),
                filing('F2', 'b', '2023-03-31', '2023-05-21', ['A', 'C', 'D'])]
        snapshot = book(rows).at('2023-06-01', clock('2023-06-01'))
        snapshot['other'] = snapshot['test']
        roster = {'A': dict(rank=1, benchmark='XLK'), 'B': dict(rank=2, benchmark=None),
                  'C': dict(rank=160, benchmark='XLC'), 'E': dict(rank=4, benchmark='XLK')}
        counts = g.pools(snapshot, roster)
        self.assertEqual((counts['test']['unique'], counts['test']['repeated'], counts['test']['parent_trade']),
                         (4, 1, 1))
        self.assertEqual((counts['all']['overlap'], counts['all']['primary_only'], counts['all']['etf_only'],
                          counts['all']['multi_theme']), (3, 1, 1, 4))
        self.assertIsNone(roster['B']['benchmark'])

    def test_evidence_and_cutoff_rejected(self):
        with self.assertRaises(ValueError):
            archive.bounds('2026Q1')
        with self.assertRaises(ValueError):
            book([]).at('2026-01-01', clock('2026-01-01'))
        ids = {'F1-series': ('test', 'F1')}
        row = filing('F1', 'id', '2024-03-31', '2024-05-01', [])
        g.validate([row], ids, '2026-01-01')
        for change in (dict(published_at=clock('2024-03-31')), dict(cik='wrong'),
                       dict(holdings=['000000000'], reported=1, equity=1)):
            with self.assertRaises(ValueError):
                g.validate([{**row, **change}], ids, '2026-01-01')

    def test_archive_long_equity_projection_and_reserve(self):
        code = next('TESTDATA'+str(i) for i in range(10) if g.cusip_ok('TESTDATA'+str(i)))
        table = pa.table({'ACCESSION_NUMBER': ['x']*6+['ignored'], 'ISSUER_CUSIP': [code, code, 'bad', code, code, code, code],
                          'BALANCE': [1, 1, 1, -1, 1, 1, 1], 'PAYOFF_PROFILE': ['Long']*4+['Short', 'Long', 'Long'],
                          'ASSET_CAT': ['EC']*5+['DBT','EC']})
        class Fixture:
            meta = type('Meta', (), {'num_row_groups': 1})
            footer = 'synthetic'
            def col(self, i, name):
                return type('Col', (), {'statistics': None})
            def group(self, i, cols):
                return table.select(cols)
        observed, _ = funds.positions(Fixture(), {'x': {}}, '2024Q1')
        self.assertEqual((observed[0]['equity'], observed[0]['unknown'], observed[0]['holdings']), (3, 1, [code]))

    def test_missing_peer_or_anchor_and_leave_self_out(self):
        parent = {k: dict(sample_id=k, decision_at=clock('2023-01-01'), score=k!='C') for k in 'ABC'}
        group = dict(members={k: ['F'] for k in parent})
        inputs_x = {a: ((0., x, x, .03, .01), None) for a, x in zip('ABC', (.1, -.1, .7))}
        def make(past=(.01, .02, .03)):
            return list(inputs.build_rows('test', group, parent, inputs_x, past))
        rows = make()
        self.assertAlmostEqual(rows[0]['x'][-3], .2)
        self.assertEqual(rows[0]['x'][-2], 0)
        self.assertEqual(rows[2]['peers'], 2)
        self.assertTrue(all(r['reason']=='fund_context_unavailable' for r in make((None, 0, 0))))
        inputs_x['B'] = (None, 'missing_bar')
        self.assertEqual(make()[0]['reason'], 'insufficient_peers')

    def test_segment_and_lag(self):
        days = [day(i) for i in range(30)]
        chart = {d: dict(adj_open=100., adj_close=100.+i, strategy_segment=0) for i, d in enumerate(days)}
        sessions = {d: (None, None, clock(d)) for d in days}
        state = {'SOXX': {'return_5': 120/115-1, 'return_20': .2}, 'XLK': {'return_20': .03}}
        past, y = inputs.anchor_state('semiconductors', state, chart, days, sessions, 21)
        self.assertEqual(y['published_at'], clock(days[27]))
        chart[days[23]]['strategy_segment'] = 1
        later, y = inputs.anchor_state('semiconductors', state, chart, days, sessions, 21)
        self.assertEqual(past, later)
        self.assertIsNone(y['fund_return'])
        chart[days[9]]['strategy_segment'] = 1
        self.assertIsNone(g.fund_gain(chart, days, 0, 20))
        del chart[days[18]]
        self.assertIsNone(g.fund_gain(chart, days, 15, 20))

    def test_label_maturity_and_future_perturbation(self):
        rows, calendar = stock_rows()
        window = train.slices(calendar)[0]
        origin = clock(window[0])
        rows[0]['mature'] = origin
        a = train.fit(rows, origin)
        self.assertEqual(a['support'][g.PILOTS[0]]['rows'], 389)
        self.assertNotIn('software', a['models'])
        self.assertEqual({len(v['columns']) for v in a['models'][g.PILOTS[0]].values()}, {5, 10, 14})
        changed = [dict(r, peer_y=-999.) if r['mature'] >= origin else r for r in rows]
        b = train.fit(changed, origin)
        self.assertTrue(train.forecast(rows, a, window).equals(train.forecast(changed, b, window)))

    def test_checkpoint_resume_replay_and_unobserved_pick(self):
        rows, calendar = stock_rows()
        window = train.slices(calendar)[0]
        with tempfile.TemporaryDirectory() as temp:
            roots = {s: Path(temp)/s for s in ('training','results')}
            first, made, scored = train.checkpoint(roots, 'unit', calendar, window, rows)
            self.assertEqual((made, scored), (4, 1))
            self.assertEqual(train.checkpoint(roots, 'unit', calendar, window, rows), (first, 0, 0))
            calendar = {d: t for d, t in calendar.items() if d <= window[-1]}
            rows = [r for r in rows if r['day'] in calendar]
            groups = results.read_oof(rows, calendar, {'folds': [first], 'fit': 'unit'}, roots)
            main = groups[g.PILOTS[0]]
            report, _, picks = results.difference(window, main, 'peer', 'local')
            self.assertEqual(report['compared'], 20)
            chosen = picks[0]['candidate']
            for r in main[window[0]]:
                if r['asset'] == chosen:
                    r.update(y=None, own_return=None)
            revised, _, new = results.difference(window, main, 'peer', 'local')
            self.assertEqual(new[0]['candidate'], chosen)
            self.assertEqual(revised['missing'], 1)
            bundle, _ = results.analyze(window, groups, dict(totals={theme: {'outer_comparison_days': 20} for theme in g.PILOTS}))
            self.assertFalse(bundle['software']['checks']['paired'])
            with (roots['results']/window[0]/'oof.parquet').open('ab') as handle:
                handle.write(b'DAMAGED')
            with self.assertRaises(ValueError):
                train.checkpoint(roots, 'unit', calendar, window, rows)

    def test_index_conflict_suppresses_the_old_membership(self):
        old = filing('F1', 'a', '2023-03-31', '2023-05-20', ['A'])
        latest = filing('F1', 'b', '2023-06-30', '2023-08-20', ['B'])
        index = {'a': old, 'b': dict(latest, filed='2023-08-21')}
        audit = inputs.verify_clocks([old, latest], index)
        self.assertEqual(audit['stats'], {'matched': 1, 'conflict': 1})
        snap = book([old, latest]).at('2023-08-25', clock('2023-08-25'))['test']
        self.assertFalse(snap['members'])
        self.assertEqual(snap['unavailable']['F1'], 'index_conflict')
        missing = filing('F1', 'c', '2023-06-30', '2023-08-20', ['Z'])
        self.assertEqual(inputs.verify_clocks([missing], index)['stats'], {'absent': 1})
        self.assertFalse(book([missing]).at('2023-08-25', clock('2023-08-25'))['test']['members'])

    def test_registry_and_frozen_parent_guards(self):
        reg = registry.component('T3')
        item = reg['hierarchy']
        self.assertEqual(len(item['anchors']), 9)
        self.assertEqual(item['parent'], 'XLK')
        self.assertIn('semiconductors', item['pilots'])
        self.assertFalse(item['promotion'])
        self.assertFalse(item['strict_admission'])
        self.assertEqual(set(item['active']), set(reg['industry_retrain']['primary']))
        self.assertTrue(any('t3-hierarchy run' in cmd for cmd in reg['research_entry_options']))
        item['anchors']['semiconductors'] = 'changed'
        self.assertEqual(g.ANCHORS['semiconductors'], 'SOXX')
        with self.assertRaises(ValueError):
            inputs.bound_parent(None, '../reference', 'a'*64)
        with self.assertRaises(ValueError):
            train.run(None, {'membership': {'missing': ['2024Q1']}}, None, None)

    def test_calendar_interval_includes_missing_periods(self):
        calendar = [day(i) for i in range(100)]
        summary, picks = results.analyze(calendar, {k:{} for k in g.PILOTS},
                                {'totals': {k: {'outer_comparison_days': 5} for k in g.PILOTS}})
        self.assertEqual(picks, [])
        for leaf in summary.values():
            self.assertIsNone(leaf['high_cost_intervals']['20']['central_95pct_familywise_bps'])
            self.assertFalse(leaf['checks']['uncertainty'])
            self.assertEqual(leaf['coverage'], 0)

    def test_attribution_reconciles_only_on_the_same_observed_days(self):
        from tickmark.t3_hierarchy import aligned_comparisons
        calendar = [day(0), day(1)]
        rows = []
        for d in calendar:
            for key, src, dst, delta in [('fund-local','A','B',3), ('peer-fund','B','C',-2),
                                          ('peer-local','A','C',1)]:
                if d == calendar[1] and key != 'peer-local':
                    delta = None
                rows.append(dict(theme=g.PILOTS[0], comparison=key, date=d, candidate=dst, control=src,
                                 eligible=3, gross=delta, normal=delta, high=delta))
        blank = {name: dict(comparisons={}) for name in g.PILOTS}
        outputs = aligned_comparisons(calendar, rows, blank)['on_common_days'][g.PILOTS[0]]
        self.assertEqual(outputs, dict(dates=1, high={'fund-local': 3, 'peer-fund': -2, 'peer-local': 1}))
        rows[0]['high'] = 7
        with self.assertRaises(ValueError):
            aligned_comparisons(calendar, rows, blank)

    def test_independent_new_theme_admission_and_all_nine_receipts(self):
        from tickmark import t3_core_expansion as expanded
        rows, calendar = stock_rows()
        window = train.slices(calendar)[0]
        calendar = {d: t for d, t in calendar.items() if d <= window[-1]}
        rows = [dict(r, theme='cloud') for r in rows if r['day'] in calendar]
        # A second theme has many scored names but no mature outcomes at the first origin.
        origin = calendar[window[0]]
        for r in list(rows):
            rows.append(dict(r, panel_row=len(rows), theme='gaming', mature=origin))
        with tempfile.TemporaryDirectory() as tmp:
            roots = {s: Path(tmp)/s for s in ('training','results')}
            rec, made, n = train.checkpoint(roots, 'test', calendar, window, rows, expanded.THEMES)
            self.assertEqual((made, n), (4,1))
            self.assertEqual(list(rec['support'].keys()), sorted(expanded.THEMES))
            self.assertEqual([k for k,s in rec['support'].items() if s['eligible']], ['cloud'])
            m = dict(fit='test', folds=[rec], spec=dict(protocol=dict(pilots=expanded.THEMES)))
            by_theme = results.read_oof(rows, calendar, m, roots)
            self.assertEqual(set(by_theme), set(g.ANCHORS))
            self.assertTrue(all(r['reason']=='fit_support' and r['peer'] is None
                                for r in by_theme['gaming'][window[0]]))
            self.assertEqual(len(by_theme['cloud']), 20)
            self.assertEqual(len(by_theme['gaming']), 20)
            self.assertTrue(all(r['peer'] is not None for r in by_theme['cloud'][window[0]]))
            self.assertEqual(train.checkpoint(roots,'test',calendar,window,rows,expanded.THEMES), (rec,0,0))

    def test_cash_parent_projection_rejects_stale_or_different_version(self):
        from tickmark import storage
        import pyarrow.parquet as pq
        rows, calendar = stock_rows()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checked = []
            for r,market in zip(rows[:2],('XLK','XLF')):
                checked.append(dict(r, benchmark=market, trade_eligible=True, own_label_available_at=r['mature'],
                                     label_available_at=r['mature']))
            file = folder/'panel.parquet'
            pq.write_table(pa.Table.from_pylist(checked), file)
            sha = storage.file_hash(file)
            meta = dict(sha256=sha, id='p', version='v', calendar=calendar)
            manifest = dict(input='p',version='v',spec=dict(cash='c',panel=sha))
            proof = dict(mode='confirmed_cash',key='c')
            bundle = (folder,meta,proof,{},manifest)
            self.assertEqual(set(inputs.baseline(bundle)[rows[0]['day']]), {'A'})
            proof['key']='another'
            with self.assertRaises(ValueError):
                inputs.baseline(bundle)
            proof['key']='c'
            file.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                inputs.baseline(bundle)

    def test_expansion_registry_does_not_overwrite_the_initial_pilots(self):
        reg = registry.component('T3')
        scope = reg['verified_core']
        self.assertEqual(len(reg['hierarchy']['pilots']), 2)
        self.assertEqual(tuple(scope['themes']['pilots']), tuple(g.ANCHORS))
        self.assertFalse(scope['themes']['strict_admission'])
        self.assertEqual(scope['themes']['broad_reference'], scope['sectors']['design'])
        self.assertNotIn('XLE', scope['sectors']['primary'])
        self.assertIn('no training', scope['industry_review']['purpose'])
        self.assertTrue(any('t3-hierarchy run --cash-evidence' in cmd for cmd in reg['research_entry_options']))
