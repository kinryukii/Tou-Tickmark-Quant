"""T3 development routing. Fund membership is evidence, never a portfolio or parent reassignment."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import isfinite
from statistics import fmean, pstdev

from . import data, labels, t3_sector_plan as sectors, t3_rff_evaluation as intervals
from tools.t3_sector_membership import latest, local_time, cusip_ok
from tools.build_t2_membership import MAX_REPORT_AGE

NAME = 'historical-peer-hierarchy-v1'
PARENT = 'XLK'
# T2 names the cohort. Only the lead ETF sets a leaf's five-session comparison return.
ANCHORS = dict(semiconductors='SOXX', software='IGV', cloud='SKYY', cybersecurity='CIBR',
               internet='FDN', communications='NXTG', gaming='HERO', ai_and_robotics='AIQ',
               digital_infrastructure='DTCR')
PILOTS = ('semiconductors', 'software')
STOCK = ('ret_1', 'ret_5', 'ret_20', 'vol_20', 'overnight_gap')
CONTEXT = ('vs_fund_5', 'vs_fund_20', 'fund_vs_parent_20', 'relative_strength_interaction',
           'holding_count', 'vs_other_5', 'vs_other_20', 'other_up_20', 'other_dispersion_20')
ARMS = {'local': ('ridge', STOCK), 'fund': ('ridge', STOCK + CONTEXT[:5]),
        'peer': ('ridge', STOCK + CONTEXT), 'tree': ('hist', STOCK + CONTEXT)}
PLAN = dict(target='T3', design=NAME, cutoff=data.HARD_STOP, classification='exposed_development_proxy',
            strict_admission=False, promotion=False, broad_reference=sectors.NAME, active=list(sectors.PRIMARY),
            short_only=sectors.SHORT, parent=PARENT, anchors=ANCHORS, pilots=PILOTS, primary=PILOTS[0],
            gates=sectors.GATE, max_report_age=MAX_REPORT_AGE, minimum=sectors.MINIMUM,
            pools='13F primary; SEC fund union shadow; intersection only for leaf. Never overwrite the parent.',
            readiness='all nine themes: mature support before outer and development cutoff; no fits outside pilots',
            eligibility='per parent and leaf, unique CUSIP, retain cross-tags without stacking predictions',
            train_rank=sectors.direction.TRAIN_RANK, trade_rank=sectors.direction.TRADE_RANK,
            membership='N-PORT + EDGAR master cross-check, latest report then revision; missing, conflict, expired and prior segments suppressed',
            clock='fund reports next NY midnight; prices through previous full session; mature strictly before origin',
            feature_spec='20 prior one-session TRI changes. ETF 20d excess times stock vs ETF 20d. Other names exclude self.',
            peer_set='rank <=150 usable other stocks only, >=2 eligible for scoring; no label-based filtering',
            label='own total return minus anchor ETF, next regular open to fifth close, same segment only',
            decomposition='own minus parent = own minus fund + fund minus parent; diagnostics only',
            algorithms=ARMS, params={k: sectors.PARAMS[k] for k in ('ridge', 'hist')},
            outer=sectors.OUTER, step=sectors.BLOCK, weights='equal dates then equal stock weight',
            tests='paired peer vs local matched ridge; fund-only ablation, tree and RS20 diagnostics; previous sector J on matched subset',
            costs=dict(sectors.ROUND_TRIP_BPS), bootstrap=dict(blocks=intervals.BLOCK_DAYS,
            draws=intervals.REPLICATES, seed=intervals.EVALUATION_PROTOCOL['bootstrap_seed']),
            uncertainty='high cost familywise paired calendar moving-block intervals across two leaves; secondary comparisons descriptive',
            fallback='no leaf score if unusable; existing broad path unchanged; no automatic allocation')


def release_clock(filed):
    return data._stamp(local_time((date.fromisoformat(filed) + timedelta(days=1)).isoformat()))


def validate(rows, identity, cutoff):
    """Fail closed for broken payloads. An unresolved long equity is not evidence of absence."""
    seen = set()
    for r in rows:
        holdings = r['holdings']
        if (r['accession'] in seen or identity.get(r['series']) != (r['cik'], r['ticker'])
                or r['form'] not in ('NPORT-P', 'NPORT-P/A')
                or not '2019-08-31' < r['report_date'] <= r['filed'] < cutoff
                or not release_clock(r['filed']) == data._stamp(r['published_at']) < cutoff
                or not 0 <= r['unknown'] <= r['equity'] <= r['reported']
                or len(holdings) > r['equity'] - r['unknown'] or sorted(set(holdings)) != holdings
                or any(not cusip_ok(s) or s == '000000000' for s in holdings)):
            raise ValueError('Incompatible SEC fund record ' + r['accession'])
        seen.add(r['accession'])


class Book:
    """One chronological cursor, replacement rather than cumulative holdings across reports."""
    def __init__(self, rows, groups, starts):
        self.groups = groups
        self.starts = starts
        self.queue = sorted(rows, key=lambda r: (data._stamp(r['published_at']), r['accession']))
        self.i, self.clock, self.active = 0, '', {}
        self.lookup = {}

    def at(self, day, clock):
        clock = data._stamp(clock)
        if not self.clock <= clock < data.HARD_STOP or day != clock[:10]:
            raise ValueError('Fund book requires chronological development decisions')
        self.clock = clock
        while self.i < len(self.queue):
            r = self.queue[self.i]
            if data._stamp(r['published_at']) > clock:
                break
            latest(self.active, r)
            self.i += 1
        oldest = (date.fromisoformat(day) - timedelta(days=MAX_REPORT_AGE)).isoformat()
        result = {}
        for theme, funds in self.groups.items():
            reasons, sources, reserve = {}, {}, 0
            for f in funds:
                versions = self.active.get(f)
                passed = [d for d in self.starts[f] if d <= day]
                if not versions or not passed:
                    reasons[f] = 'not_yet_disclosed'
                elif len(versions) != 1:
                    reasons[f] = 'simultaneous_versions'
                elif versions[0]['report_date'] < oldest:
                    reasons[f] = 'expired'
                elif versions[0]['report_date'] < max(passed):
                    reasons[f] = 'strategy_changed'
                elif versions[0].get('blocked'):
                    reasons[f] = versions[0]['blocked']
                elif not versions[0]['holdings']:
                    reasons[f] = 'no_resolved_equities'
                else:
                    r = versions[0]
                    sources[f] = r['accession']
                    reserve += r['unknown']
            key = tuple(sorted(sources.items()))
            if key not in self.lookup:
                members = defaultdict(list)
                for f in sorted(sources):
                    for s in self.active[f][0]['holdings']:
                        members[s].append(f)
                self.lookup[key] = {s: tuple(fs) for s, fs in members.items()}
            result[theme] = dict(members=self.lookup[key], sources=sources, unavailable=reasons,
                                 unresolved_positions=reserve)
        return result


def pools(snapshot, roster):
    """Inclusive multi-theme evidence. Count one name per leaf and one in the overall union."""
    main = set(roster)
    trade = {a for a in main if roster[a]['rank'] <= PLAN['trade_rank']}
    counts, union, themes = {}, set(), Counter()
    for name, leaf in snapshot.items():
        mapping = leaf['members']
        stocks = set(mapping)
        union.update(stocks)
        themes.update(stocks)
        both = stocks & main
        pilot = {a for a in both if roster[a]['benchmark'] == PARENT}
        counts[name] = dict(funds=len(leaf['sources']), unique=len(stocks), overlap=len(both),
                            etf_only=len(stocks - main), related_trade=len(stocks & trade),
                            repeated=sum(len(v)-1 for v in mapping.values()),
                            unclassified=sum(not roster[a]['benchmark'] for a in both),
                            parent=len(pilot), parent_trade=len(pilot & trade),
                            other_parent=sum(bool(roster[a]['benchmark']) for a in both - pilot),
                            unresolved=leaf['unresolved_positions'])
    counts['all'] = dict(primary=len(main), primary_only=len(main-union), unique=len(union),
                         overlap=len(main & union), etf_only=len(union-main), related_trade=len(union & trade),
                         multi_theme=sum(n > 1 for n in themes.values()))
    return counts


def stats(prices, asset, days, i, clock):
    """Prior 21 consecutive closes only, anchored at the previous completed session."""
    if i < 21:
        return None, 'short_history'
    bars = [sectors.paths._maybe_bar(prices, asset, d, clock) for d in days[i-21:i]]
    if any(b is None for b in bars):
        return None, 'missing_bar'
    if len({b.get('tri_segment') for b in bars}) != 1 or bars[-1].get('tri_segment') is None:
        return None, 'discontinuous_stock'
    gain = sectors.paths._gain
    changes = [gain(a, b) for a, b in zip(bars, bars[1:])]
    gap = gain(bars[-2], bars[-1], end='tri_open')
    if None in changes or gap is None:
        return None, 'invalid_history'
    values = (changes[-1], gain(bars[-6], bars[-1]), gain(bars[0], bars[-1]), pstdev(changes), gap)
    return (values, None) if None not in values else (None, 'invalid_history')


def fund_gain(series, days, first, last, *, future=False):
    if first < 0 or last >= len(days) or first > last:
        return None
    bars = [series.get(d) for d in days[first:last + 1]]
    if any(b is None for b in bars) or len({b['strategy_segment'] for b in bars}) != 1:
        return None
    try:
        value = labels.total_return(bars[0]['adj_open' if future else 'adj_close'], bars[-1]['adj_close'])
    except (TypeError, ValueError, KeyError):
        return None
    return value if isfinite(value) else None


def context(stock, others, fund5, fund20, parent20, holding_count):
    """No realized labels enter the group or inputs."""
    if not others or None in (fund5, fund20, parent20):
        return None
    returns = [s[2] for s in others]
    relative = stock[2] - fund20
    rotation = fund20 - parent20
    values = (*stock, stock[1] - fund5, relative, rotation, relative * rotation, float(holding_count),
              stock[1] - fmean(s[1] for s in others), stock[2] - fmean(returns),
              fmean(x > 0 for x in returns), pstdev(returns))
    if len(values) != len(STOCK) + len(CONTEXT) or not all(map(isfinite, values)):
        raise ValueError('Incomplete peer vector')
    return values
