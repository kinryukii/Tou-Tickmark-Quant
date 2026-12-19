"""T5 small-account universe. Only an already effective 13F roster changes eligibility."""
from bisect import bisect_right
from datetime import datetime, timezone

from tools import t3_sector_membership as membership
from . import pipeline, storage, t3_backtest, t3_backtest_rules, t5_data
from .layout import safe_child

PARENT = '71675b13aa242b1a4894d96399821a7d59f3db041d5f5496447fc47e37a9d3f6'
STOP = '2026-01-01'


def _instant(at):
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError('Expected a timezone-aware timestamp')
    value = at.astimezone(timezone.utc)
    if value.date().isoformat() >= STOP:
        raise ValueError('Outside T5 development')
    return value


class Panel:
    """One state per session. A missing proof is distinct from a verified removal."""

    def __init__(self, sessions, rosters, score_rank):
        self.score_rank = score_rank
        if not 1 <= score_rank <= 300:
            raise ValueError('Unexpected 13F cutoff')
        self.opens = []
        self.daily = {}
        for day, (op, cl) in sorted(sessions.items()):
            op, cl = _instant(op), _instant(cl)
            if not op < cl or str(op.date()) != day or str(cl.date()) != day:
                raise ValueError('Unaligned calendar')
            self.opens.append(op)
            active = [r for r in rosters if r[1] <= op < r[2] and r[3] <= op]
            if len(active) > 1:
                raise ValueError('Overlapping effective rosters')
            self.daily[day] = op, active[0] if active else None

    def lookup(self, at, asset):
        at = _instant(at)
        day = self.daily.get(str(at.date()))
        if day is None or at < day[0] or day[1] is None:
            return dict(status='unknown', quarter=None, rank=None, published_at=None,
                        effective_at=None, reason='no_effective_roster')
        quarter, op, _, released, ranks, _ = day[1]
        rank = ranks.get(asset)
        eligible = rank is not None and 1 <= rank <= self.score_rank
        reason = '' if eligible else ('absent_from_roster' if rank is None else 'outside_score_rank')
        return dict(status='in' if eligible else 'out', quarter=quarter, rank=rank,
                    published_at=released.isoformat(), effective_at=op.isoformat(), reason=reason)

    def span(self, start, end, asset):
        """First ineligible/missing state in [start, end]. Use future spans on labels only."""
        start, end = _instant(start), _instant(end)
        if end < start:
            raise ValueError('Backward 13F interval')
        lo, hi = bisect_right(self.opens, start), bisect_right(self.opens, end)
        for clock in (start, *self.opens[lo:hi], end):
            info = self.lookup(clock, asset)
            if info['status'] != 'in':
                return dict(info, at=clock.isoformat())
        return None


def _source(project):
    def protocol(key):
        v = storage.read(project.path('training','development','t5','protocols',key,'protocol.json'))
        if (storage.digest(v) != key or v['scope'] != 'development' or v['formal_test'] is not False
                or v['cutoff'] != STOP or v['fit'] is not False or pipeline.CUTOFF != STOP):
            raise ValueError('Unrecognized T5 data freeze')
        return v

    parent = protocol(PARENT)
    base = protocol(parent['parent'])
    plan = base['t3_plan']
    source = storage.read(safe_child(t3_backtest.plan_root(project, plan), 'plan.json'))
    policy = source['policy']
    if (storage.digest(source) != plan or plan != parent['t3']['plan']
            or storage.digest(policy) != storage.digest(t3_backtest_rules.policy())
            or policy['scope'] != 'development' or policy['cutoff_exclusive'] != STOP
            or policy['formal_test'] is not False or policy['live'] is not False):
        raise ValueError('T3 nomination scope changed')
    score_rank = policy['population']['score_rank']
    cal = base['calendar']
    sessions, _ = t5_data._calendar(t5_data.shared_calendar_parts(project.data,cal['shared_calendar'],STOP),
                                    cal['source_identity'])
    # Use the existing bounded Q3 2025 projection, not the mixed-period CSV.
    completed, excluded = membership.load_rosters(project.data,STOP)
    rows, proofs = [], []
    for q, start, end, released, ranks, sha in completed:
        if end <= min(sessions):
            continue
        start, end, released = map(datetime.fromisoformat, (start, end, released))
        if (not released <= start < end or end > datetime.fromisoformat(STOP+'T00:00:00+00:00')
                or sorted(ranks.values()) != list(range(1,301))):
            raise ValueError('Unverified roster clock or ranks')
        rows.append((q,start,end,released,ranks,sha))
        proofs.append([q,start.isoformat(),end.isoformat(),released.isoformat(),sha,storage.digest(ranks)])
    spec = dict(parent=PARENT, version='t5-effective-13f-score-universe-v1', cutoff=STOP,
                source=plan, score_rank=score_rank, calendar=cal['source_identity'],
                rule='next effective regular open; stop permanently at first loss of eligibility in the episode',
                rosters=proofs, excluded=excluded, reader=storage.file_hash(membership.__file__),
                module=storage.file_hash(__file__))
    return spec, sessions, rows


def binding(project):
    return _source(project)[0]


def load(project, expected=None):
    spec, sessions, rows = _source(project)
    if expected is not None and storage.digest(expected) != storage.digest(spec):
        raise ValueError('T5 pool inputs changed')
    return Panel(sessions, rows, spec['score_rank'])
