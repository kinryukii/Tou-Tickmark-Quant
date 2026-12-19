"""Compare daily T3 stock selections on matching development cross-sections."""

from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import groupby
from statistics import mean

from . import data, methods, t3_challenger, t3_expanded_input, t3_history
from .t3_dual_label_evaluation import Candidate, _comparison, _finite, _gross, _select
from .t3_nomination import TRADE_RANK
from .t3_peer_rank_two_day import CUTOFF, _bindings
from .t3_rff_evaluation import REPLICATES, ROUND_TRIP_BPS, _block_confidence


def _score_panel(loaded, binding):
    manifest, limit, sessions, _, _ = loaded
    run, result_store, plan, meta = binding
    if manifest["version"] != meta["data_version"]:
        raise ValueError("Rebuilt panel does not match the registered A/B delivery")
    calendar = {day for day in sessions if manifest["first_decision"] <= day <= manifest["last_decision"]}
    cutoff = methods._utc(limit, cutoff=True)
    member_items = t3_challenger._member_items(loaded)
    score_panel, identities = {}, {}
    audit = Counter()

    @lru_cache(maxsize=1024)
    def clock(value):
        return methods._utc(value) if value is not None else None

    def predictions():
        for fold in methods.iter_evaluation_folds(run, result_store=result_store):
            yield from fold["predictions"]["equal"]

    day_key = lambda row: row["decision_at"][:10]
    scored = iter(groupby(predictions(), day_key))
    next_scores = next(scored, None)
    raw_rows = data._iter_loaded(loaded, 32, member_items=member_items)
    for day, rows in groupby(raw_rows, day_key):
        if day not in calendar:
            raise ValueError("Rebuilt observations are outside the registered A/B calendar")
        eligible = {row["sample_id"]: row for row in rows
                    if row["benchmark"] and row["trade_eligible"] and 1 <= row["rank"] <= TRADE_RANK}
        audit["eligible_stock_days"] += len(eligible)
        if next_scores is not None and next_scores[0] < day:
            raise ValueError("A/B scores precede their rebuilt observation date")
        if next_scores is None or next_scores[0] != day:
            if eligible:
                raise ValueError("Missing A/B scores for the eligible cut on " + day)
            continue
        seen = set()
        for score in next_scores[1]:
            sample = score["sample_id"]
            if sample not in eligible:
                continue
            row = eligible[sample]
            timing = tuple(clock(row[field]) for field in ("decision_at", "available_at", "end_at"))
            score_timing = tuple(clock(score[field]) for field in ("decision_at", "available_at", "end_at"))
            outcome = row["y"]
            maturity = clock(row["label_available_at"]) if outcome is not None else None
            decision, entry, end = timing
            if (sample in seen or timing != score_timing or
                    not decision <= entry < end < cutoff or row["asset"] != score["asset"] or
                    row["benchmark"] != score["benchmark"] or row["unit"] != score["unit"] or
                    row["target"] != score["target"] or outcome != score["y"] or
                    maturity != clock(score["label_available_at"]) or
                    (maturity is not None and not end <= maturity < cutoff)):
                raise ValueError("Outcome, clock or identity mismatch for registered A/B row " + sample)
            seen.add(sample)
            value = score["prediction"]
            if not _finite(value):
                audit["without_finite_score"] += 1
                continue
            audit["finite_score_stock_days"] += 1
            if score["coverage"] != "paired":
                audit["single_head_stock_days"] += 1
                continue
            feature_clock = clock(row["features_available_at"])
            if feature_clock is None or feature_clock > decision or row["missing_reason"]:
                raise ValueError("Scored A/B row does not have point-in-time features: " + sample)
            key = (row["benchmark"], row["asset"])
            identity = (sample, *timing, maturity, row["unit"], row["target"], row["own_return"], outcome)
            if (day, key) in identities:
                raise ValueError("Duplicate A/B security in the daily cross-section")
            identities[day, key] = identity
            score_panel.setdefault(day, {})[key] = Candidate(
                row["asset"], row["rank"], row["benchmark"], value, None, None, row["own_return"], outcome)
        if seen != eligible.keys():
            raise ValueError("Missing A/B prediction rows for the eligible cut on " + day)
        next_scores = next(scored, None)
    if next_scores is not None:
        raise ValueError("A/B scores extend past the registered decision calendar")
    if not identities:
        raise ValueError("No paired A/B scores in the registered development panel")
    return score_panel, identities, {
        **audit, "score_stock_days": len(identities), "score_dates": len(score_panel),
        "score_stocks": len({key[1] for _, key in identities}), "run": run.name, "dataset": plan["dataset"],
    }


def bound_inputs(layout, expanded):
    """Load verified prediction-only A/B arms and their development coverage."""
    bindings = _bindings(layout)
    native_id, native = t3_history._manifest(layout.data, CUTOFF)
    if native["cutoff"] != CUTOFF or native_id != bindings["frozen"][3]["data_version"]:
        raise ValueError("The original A/B predictions do not use the admitted native delivery")
    panel = expanded[-1].legacy
    days = [day for day in panel.days if t3_expanded_input.OLDER_THAN <= day < CUTOFF]
    native_manifest = dict(expanded[0], version=native_id, first_decision=days[0], last_decision=days[-6])
    native_loaded = (native_manifest, *expanded[1:4], panel)
    old, old_id, old_audit = _score_panel(native_loaded, bindings["frozen"])
    new, new_id, new_audit = _score_panel(expanded, bindings["expanded"])
    shared = old_id.keys() & new_id.keys()
    if not shared:
        raise ValueError("The registered A/B versions have no shared scored observations")
    for key in shared:
        if old_id[key] != new_id[key]:
            raise ValueError(f"The registered A/B outcomes or clocks disagree on {key}")
    old_only = old_id.keys() - new_id.keys()
    new_only = new_id.keys() - old_id.keys()
    return old, new, {
        "original": old_audit, "expanded": new_audit,
        "common_stock_days": len(shared), "common_dates": len({day for day, _ in shared}),
        "common_stocks": len({key[1] for _, key in shared}),
        "original_only_stock_days": len(old_only), "expanded_only_stock_days": len(new_only),
        "original_only_stocks": len({key[1] for _, key in old_only}),
        "expanded_only_stocks": len({key[1] for _, key in new_only}),
    }


def common(reference, challenger):
    """Restrict both versions to the same finite-scored names before sorting."""
    left, right = {}, {}
    for day in reference.keys() & challenger.keys():
        a, b = reference[day], challenger[day]
        keys = a.keys() & b.keys()
        if keys:
            left[day] = {key: a[key] for key in keys}
            right[day] = {key: b[key] for key in keys}
    return left, right


def _groups(rows):
    by_industry = defaultdict(list)
    for (industry, _), row in rows.items():
        if _finite(row.baseline):
            by_industry[industry].append(row)
    return by_industry


def _paired_gross(challenger, reference):
    if challenger.asset == reference.asset:
        # A zero score difference still requires an observable selected outcome.
        observed = ((_finite(challenger.own) and _finite(reference.own)) or
                    (_finite(challenger.relative) and _finite(reference.relative)))
        if not observed:
            return None
    return _gross(challenger, reference)


def compare(calendar, reference, challenger, *, identical_slots=True, score_start=None, intervals=False):
    """Score one matching sleeve per industry against each arm's t-5 holdings."""
    calendar = list(calendar)
    if calendar != sorted(set(calendar)) or (reference.keys() | challenger.keys()) - set(calendar):
        raise ValueError("Comparison needs the full ordered market-session calendar")
    history = deque(maxlen=5)
    daily = []
    for day in calendar:
        left = _groups(reference.get(day, {}))
        right = _groups(challenger.get(day, {}))
        if identical_slots and left.keys() != right.keys():
            raise ValueError("Differing industry slots on " + day)
        choices, values = {}, []
        for industry in sorted(left.keys() & right.keys()):
            a = _select(left[industry], [row.baseline for row in left[industry]])
            b = _select(right[industry], [row.baseline for row in right[industry]])
            choices[industry] = (a.asset, b.asset)
            values.append(_paired_gross(b, a))
        last = history[0] if len(history) == 5 else {}
        switches = [sum(pair[i] != last[industry][i] for industry, pair in choices.items() if industry in last)
                    for i in range(2)]
        history.append(choices)
        if score_start is not None and day < score_start:
            continue
        gross = mean(values) if values and all(value is not None for value in values) else None
        diff_picks = sum(a != b for a, b in choices.values())
        metrics = _comparison(gross, switches[1] - switches[0], diff_picks, len(values))
        daily.append({"date": day, "picks": choices, "slots": len(values),
                      "switches": dict(zip(("reference", "challenger"), switches, strict=True)),
                      "reference_only_industries": len(left.keys() - right.keys()),
                      "challenger_only_industries": len(right.keys() - left.keys()),
                      "different_picks": diff_picks, **metrics})
    paired = [row for row in daily if row["gross_bps"] is not None]
    summary = {
        "decision_dates": len(daily), "paired_dates": len(paired),
        "slots": sum(row["slots"] for row in daily), "paired_slots": sum(row["slots"] for row in paired),
        "gross_bps": mean(row["gross_bps"] for row in paired) if paired else None,
        **{field: {cost: mean(row[field][cost] for row in paired) if paired else None
                   for cost in ROUND_TRIP_BPS} for field in ("cost_delta_bps", "net_bps")},
        "switches": {name: sum(row["switches"][name] for row in paired)
                     for name in ("reference", "challenger")},
        **{field: sum(row[field] for row in daily) for field in
           ("reference_only_industries", "challenger_only_industries", "different_picks")},
    }
    if intervals:
        rets = [[row["net_bps"]["high"]] for row in daily]
        summary["block_bounds"] = _block_confidence(rets, ["challenger_minus_reference"], REPLICATES)
    return summary, daily
