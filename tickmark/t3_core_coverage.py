"""Same-roster continuity audit before any expanded T3 fit. No label-based eligibility."""
from collections import Counter, defaultdict
import inspect

import numpy as np

from . import (data, storage, t3_cash_supply as cash, t3_challenger, t3_expanded_input as extension,
               t3_peer_groups as groups, t3_peer_inputs as funds, t3_sector_plan as plan,
               t3_sector_supply as supply)


def identity(layout, key):
    receipt = cash.verified(layout, key)
    inventory = funds.fund_inventory(layout)
    if inventory['missing'] or inventory['master']['missing']:
        raise ValueError('Missing development holdings or EDGAR checks')
    return dict(cutoff=data.HARD_STOP, inventory=extension.inventory(layout.data, data.HARD_STOP),
                cash=key, accepted=receipt['accepted'], membership=inventory,
                raw_xlk=[storage.file_hash(p) for p in supply.source_files(layout.data)],
                readers=[storage.file_hash(p) for p in
                         (__file__, cash.__file__, data.__file__, plan.paths.__file__, plan.__file__,
                          t3_challenger.__file__, supply.__file__, groups.__file__,
                          funds.funds.__file__, funds.master.__file__, funds.archive.__file__)],
                holdings_api=storage.digest([inspect.getsource(f) for f in
                    (funds.fund_inventory, funds.fund_book, funds.verify_clocks, funds.roster_at, funds.last_example)]))


def check_links(before, after, expected):
    if before.days != after.days or before.assets.keys() != after.assets.keys():
        raise ValueError('Changed price universe')
    gained = 0
    for a, original in before.assets.items():
        repaired = after.assets[a]
        cols = [0, 1, 2, 4, 5]
        if not np.array_equal(original[:, cols], repaired[:, cols], equal_nan=True):
            raise ValueError('Changed OHLCV, split or basis')
        old = original[1:, 8] == original[:-1, 8]
        new = repaired[1:, 8] == repaired[:-1, 8]
        if np.any(old & ~new):
            raise ValueError('Lost a previously connected return')
        for col in (6, 7):
            prior = original[1:, col][old] / original[:-1, 7][old]
            revised = repaired[1:, col][old] / repaired[:-1, 7][old]
            if not np.allclose(prior, revised, rtol=1e-11, atol=1e-13, equal_nan=False):
                raise ValueError('Cash changed previously usable returns')
        gained += int((new & ~old).sum())
    if gained != expected or not gained:
        raise ValueError('Event and link totals differ')
    return gained


def comparable(before, after):
    if before is not None and (after is None or not np.allclose(before, after, rtol=1e-9, atol=1e-11)):
        raise ValueError('Previously eligible stock features dropped or changed')
    return before is None and after is not None


def audit(layout, spec, original, patched):
    meta, _, sessions, _, before = original
    after = patched[4]
    links = check_links(before.legacy, after.legacy, spec['accepted'])
    book, summary, review = funds.fund_book(layout, spec['membership'])
    select = t3_challenger._member_items(original)
    days = sorted(sessions)
    totals, sectors, yearly = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    final = None
    last = meta['last_decision']
    for i, day in enumerate(days):
        if not meta['first_decision'] <= day <= last:
            continue
        clock = sessions[day][2]
        if not day <= clock < data.HARD_STOP or i + 5 >= len(days):
            raise ValueError('Out of bounds decision day')
        roster = funds.roster_at(select, day, clock)
        snapshot = book.at(day, clock)
        old_new = {}
        for a, row in roster.items():
            s = row['benchmark']
            if s not in plan.ACTIVE or row['rank'] > plan.direction.TRADE_RANK:
                continue
            b, old_reason = groups.stats(before, a, days, i, clock)
            p, new_reason = groups.stats(after, a, days, i, clock)
            gain = comparable(b, p)
            sectors[s].update(dict(eligible=1, before=int(b is not None), after=int(p is not None),
                                   gained=int(gain)))
            old_new[a] = old_reason, new_reason
        for theme, group in snapshot.items():
            shared = group['members'].keys() & roster.keys()
            eligible = {a: old_new[a] for a in shared if roster[a]['benchmark'] == groups.PARENT and a in old_new}
            n = sum(x[0] is None for x in eligible.values())
            m = sum(x[1] is None for x in eligible.values())
            stats = dict(sessions=1, resolved=len(group['members']), overlap=len(shared),
                         unclassified=sum(not roster[a]['benchmark'] for a in shared),
                         eligible=len(eligible), before=n, after=m, gained=m-n,
                         two_before=int(n >= 2), two_after=int(m >= 2))
            totals[theme].update(stats)
            if theme == groups.PLAN['primary']:
                yearly[day[:4]].update(stats)
                if day == last:
                    panel = [dict(asset=a, day=day, theme=theme, reason=r[1]) for a, r in eligible.items()]
                    final = funds.last_example(layout.data, day, roster, snapshot, panel)
                    for r in final['examples']:
                        r['previous_reason'] = eligible[r['asset']][0] if r['asset'] in eligible else r['reason']
                    final['counts'] = stats
    primary = totals[groups.PLAN['primary']]
    if not final or not primary['gained'] or primary['two_after'] < primary['two_before']:
        raise ValueError('Core continuity gain not established')
    return dict(links=links, first=meta['first_decision'], last=last,
                scope='20d stock features only, previous session, disclosed 13F rank <=150, XLK within each ETF theme',
                sectors=sectors, themes=totals, primary_by_year=yearly, example=final,
                funds=len(summary), filings=sum(s['reports'] for s in summary.values()), clock_review=review)


def market(layout, spec, *, check=False):
    original, receipt = extension.load(layout.data, data.HARD_STOP, expected_inventory=spec['inventory'],
                                       include_unclassified=True)
    patched = cash.corrected(layout, spec['cash'], original)
    scope, cutoff, sessions, members, prices = patched
    if cutoff != data.HARD_STOP or max(sessions) >= cutoff:
        raise ValueError('Unexpected calendar')
    report = audit(layout, spec, original, patched) if check else None
    raw, proof = supply.raw_technology(layout.data, sessions, cutoff)
    if [p['source'] for p in proof['packages']] != spec['raw_xlk']:
        raise ValueError('Changed XLK source')
    version = storage.digest(dict(base=scope['version'], cash=spec['cash'], raw_xlk=proof))
    receipt = dict(receipt, delivery_id=version, cash=spec['cash'], raw_xlk=proof, strict_admission=False)
    return ((dict(scope, version=version), cutoff, sessions, members,
             supply.HistoricalOverlay(prices, raw, proof['first'])), receipt, report)
