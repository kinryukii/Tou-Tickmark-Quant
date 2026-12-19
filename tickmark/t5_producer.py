"""Produce a T5 review from an admitted calendar clock and a confirmed opening holding."""
from . import t5_data, t5_features, t5_replay


def reconstruct_review(clock, opening, *, asset, sector, market, sources, sessions, prices, bars,
                       oof, fixed_exit, terms, now_quote=None, next_quote=None, events=(),
                       marks=None, coverage=None, session_days=None, historical_replay=False,
                       historical_features=None):
    """Return one producer row. Supply clock_pairs output, in order for the shared OOFJoin.

    The ledger must be confirmed through this review. Calendar and prices are admitted
    daily inputs; bars are normalized PIT minutes for this security/session. A last
    session without a known successor remains a coverage record with no mature label.
    """
    mode, label_version, _ = t5_data.label_contract(historical_replay)
    if historical_features is not None and (not historical_replay or bars is not None
            or prices is not None or historical_features.limit > opening.cutoff):
        raise ValueError("Historical T5 feature adapter requires compatible historical inputs")
    day, decision, end, clock_reason = clock
    if (day != decision.date().isoformat() or day >= opening.cutoff or day not in sessions
            or opening.source != sources["account"] or (end is None and not clock_reason)):
        raise ValueError("invalid T5 reconstruction clock or opening account")
    for subject in (asset, sector, market):
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("missing frozen asset, sector or market identity")
    opened, closed = sessions[day][:2]
    fixed_exit = ({"baseline_missing_reason": "fixed_exit_not_recorded_by_frozen_policy"}
                  if fixed_exit is None else fixed_exit)
    if clock_reason or terms is None:
        paired = dict(state=opening.state(asset, fixed_exit, decision), paths=None,
                      label_missing_reason=clock_reason or "missing_frozen_execution_terms")
    else:
        paired = t5_replay.review_pair(
            opening, asset=asset, decision_at=decision, end_at=end, fixed_exit=fixed_exit,
            sources=sources, terms=terms, now_quote=now_quote, next_quote=next_quote,
            events=events, marks={} if marks is None else marks, coverage=coverage,
            historical_replay=historical_replay)
    row = dict(session=day, decision_at=decision.isoformat(), asset=asset, sector=sector, market=market,
               daily=None, minute=None, oof={}, **paired)
    row.update(evidence_mode=mode, label_version=label_version)
    if historical_features is None:
        missing = _quote_features(row, sources, sessions, prices, bars, decision, opened, closed,
                                  session_days, opening.cutoff)
    else:
        row["daily"], row["minute"], missing = historical_features.lookup(asset, decision, sources)
    if oof is not None:
        if oof.limit.date().isoformat() > opening.cutoff:
            raise ValueError("upstream OOF reader exceeds ledger cutoff")
        row["oof"] = oof.lookup(decision, market=market, sector=sector, asset=asset)
    missing.extend("missing_" + target + "_oof" for target in t5_data.TARGETS if target not in row["oof"])
    row["missing_reason"] = ", ".join(missing)
    return row


def _quote_features(row, sources, sessions, prices, bars, decision, opened, closed, session_days, cutoff):
    asset = row["asset"]
    missing = []
    if prices is None:
        missing.append("missing_daily_delivery")
    else:
        try:
            row["daily"] = t5_features.daily_projection(
                asset=asset, decision_at=decision, sessions=sessions, prices=prices, source=sources["daily"],
                session_days=session_days, cutoff=cutoff)
        except KeyError:
            raise  # A malformed certified row is an input error, not a coverage gap.
        except LookupError as exc:
            missing.append("daily: " + str(exc))
    if bars is None:
        missing.append("missing_minute_delivery")
    else:
        try:
            row["minute"] = t5_features.minute_projection(
                asset=asset, decision_at=decision, session_open=opened, session_close=closed,
                bars=bars, source=sources["minute"], clock_evidence=sources["minute_clock"],
                vintage_evidence=sources["minute_vintage"], cutoff=cutoff)
        except KeyError:
            raise
        except LookupError as exc:
            missing.append("minute: " + str(exc))
    return missing
