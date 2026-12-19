"""Frozen daily-price projection for scheduled theoretical T7 accounts.

T3 supplies nominations, never execution prices. The evidence below supports a
historical proxy only, with no capacity or historical dissemination claim.
"""
from collections import Counter, defaultdict
from datetime import timedelta, timezone
from itertools import chain
from math import isfinite
from types import SimpleNamespace

from . import (account, data, replay, storage, t5_data, t5_execution_supply as supply,
               t5_history_build as history, t5_history_daily, t5_v4_anchors as anchors,
               t5_v4_expand, t5_v4_inputs as inputs, t5_v4_price_source as extra)
from .layout import safe_child


ACTION_PLAN = "05339954f5627dc97aecb5dce63ff60aee38d458a0c882a68727a9c86d34876e"


def _protocol(project, key, cutoff):
    plan = storage.read(project.path("training", "development", "t5", "protocols", key, "protocol.json"))
    if (storage.digest(plan) != key or plan["target"] != "T5" or plan["cutoff"] != cutoff
            or plan["fit"] is not False or plan.get("formal_test", False) is not False):
        raise ValueError("Invalid T5 development protocol for historical prices")
    return plan


def _sources(project, cutoff):
    if cutoff != data.HARD_STOP:
        raise ValueError("Daily price sources require the exact registered development cutoff")
    base = _protocol(project, t5_v4_expand.BASE, cutoff)
    cash = _protocol(project, ACTION_PLAN, cutoff)
    daily = inputs.protocol(project.data, "historical-daily", base["daily"])
    native = [p for p in daily["parts"] if p["kind"] == "native"]
    if (base["scope"] != "development" or base["calendar"]["exclusive_cutoff"] != cutoff
            or cash["research_only"] is not True or daily["policy"]["cutoff_exclusive"] != cutoff
            or not native or any(not "2021-01-01" <= p["first"] <= p["last"] < cutoff for p in native)):
        raise ValueError("Unbounded historical stock or calendar source")
    return base, cash, native


def _supplement(project, key, *, rows=False):
    if key.startswith("rename-"):
        from . import t7_day_quotes as q
        return (q.renamed_records if rows else q.describe_renamed)(project,key[7:])
    from . import t7_supplement
    return (t7_supplement.records if rows else t7_supplement.describe)(project,key)


def _keys(supplemental):
    if supplemental is None:
        return []
    keys = [supplemental] if isinstance(supplemental, str) else supplemental
    if not keys or keys != sorted(set(keys)):
        raise ValueError("Supplemental identities must be unique and ordered")
    return keys


def provenance(project, cutoff, *, supplemental=None, repair=False, day_quotes=None, minute_quotes=None):
    """Read only protocols, archive receipts and implementation identities."""
    base, _, parts = _sources(project, cutoff)
    price = safe_child(project.data, "T5", "price-source", t5_v4_expand.NEW, "manifest.json")
    archives = anchors.archives(project.data)
    result = dict(schema="t7-theory-eod-v2", scope="development", cutoff=cutoff,
                start_day=min(p["first"] for p in parts), last_day=max(p["last"] for p in parts),
                coverage="Outer native session bounds. Individual observations may be unavailable.",
                calendar=base["calendar"]["source_identity"], daily=base["daily"],
                parent=t5_v4_expand.BASE, action_plan=ACTION_PLAN, archive_count=len(archives),
                archive_digest=storage.digest(archives), price_source=t5_v4_expand.NEW,
                price_sha256=storage.file_hash(price), execution_model="price_only",
                execution_admission=False, original_publication_verified=False,
                carry="After membership, independently identified neutral raw quotes may only mark or sell.",
                opening="Scheduled open confirmed two minutes later, close available after five minutes.",
                settlement=supply.POLICY["settlement"],
                basis="USD unadjusted native quotes or matched independent raw USD witnesses only.",
                actions="Verified splits and issuer-confirmed ordinary cash only. Flag unresolved holdings.",
                implementation={m.__name__: storage.file_hash(m.__file__) for m in
                                (inputs, anchors, extra, t5_data, t5_history_daily, history, supply)})
    if supplemental is not None:
        result["supplemental"] = [_supplement(project, key) for key in _keys(supplemental)]
    if day_quotes:
        from . import t7_day_quotes
        if not repair:
            raise ValueError("Additional day quotes require a registered repair study")
        plan, receipt = t7_day_quotes.describe(project, day_quotes, base["daily"])
        result["additional_quotes"] = dict(source=day_quotes, provider=plan["provider"],
                                           files=len(receipt["quotes"]), missing=receipt["missing"])
    if minute_quotes:
        from . import t7_open_volume
        if not repair:
            raise ValueError("Minute evidence requires repair mode")
        result["minute_quotes"] = t7_open_volume.supplement(project, minute_quotes, base["daily"])
    if repair:
        from . import t7_action_repair, t7_open_volume
        result.update(schema="t7-theory-repair-v1", execution_model=account.VOLUME_CAPPED,
                      actions=t7_action_repair.provenance(project, cutoff),
                      volume=t7_open_volume.provenance(project, cutoff))
    return result


def _schedule(sessions, requests, source):
    days = sorted(sessions)
    index = {day: i for i, day in enumerate(days)}
    settlements = supply.settlement_clocks(sessions)
    nominations, opens, excluded = {}, {}, {}
    prior = None
    for row in requests:
        stamp = replay._utc(row["as_of"])
        day = stamp.date().isoformat()
        if (day not in index or not source["start_day"] <= day <= source["last_day"]
                or stamp != sessions[day][1] + timedelta(minutes=5)
                or prior is not None and day <= prior):
            raise ValueError("Decision outside the registered daily calendar or out of order")
        prior = day
        i = index[day]
        if i + 1 >= len(days) or days[i + 1] not in settlements:
            excluded[day] = "no_next_open_with_development_settlement"
            continue
        opens[day] = sessions[days[i + 1]][0].isoformat()
        for asset, value in row["scores"].items():
            if value is not None and value > 0:
                nominations.setdefault(asset, day)
    if not opens:
        raise ValueError("No scheduled opening within the development settlement horizon")
    start = index[min(opens)]
    end = min(index[max(opens)] + 5, index[source["last_day"]])
    return days[start:end + 1], nominations, opens, excluded, settlements


def _quote(item, native, witness, action, dividend, *, carry=False, original=None):
    """Separate opening evidence from later closing prices and preserve action gaps."""
    if carry and witness:
        # Prior membership authenticates the security, never the current buy side.
        # A conflicting close invalidates that mark alone. The opening must stand
        # on its own, with explicit neutral distribution and split observations.
        op, cl, cash, split, origin, _ = witness
        if (not op or not isfinite(op) or op <= 0 or origin == "conflict"
                or cash != 0 or split != 1 or dividend or (action and action[0] != 1)
                or (item and item[3])):
            return None, None, None, "unverified_carry_action_or_quote"
        return op, cl, 1, "carry_" + origin
    if not item:
        return None, None, None, "no_native_identity"
    _, opening, _, gap, full = item
    if gap == "conflicting_identity":
        return None, None, None, gap
    ratio = action[0] if action else None
    if not gap:
        # T5's action-only check still works on a day with a missing close.
        ratio = 1
    if gap == "split_scale_or_event_unverified" and ratio and ratio != 1:
        from .t7_action_repair import CHECKED_SPLIT
        if str(action[1]).startswith(CHECKED_SPLIT):
            gap = "non_neutral_split"
    if gap == "split_check_unavailable" and ratio == 1:
        from .t7_action_repair import NEUTRAL
        if str(action[1]).startswith(NEUTRAL):
            gap = ""
    if gap and not dividend and not (gap == "non_neutral_split" and ratio and ratio != 1):
        return None, native[1] if native else None, None, gap
    if not full:
        return None, None, ratio, "disclosure_boundary"
    if native:
        return native[0], native[1], ratio, "native"
    if opening is not None:
        return opening, None, ratio, "native_open"
    if original and witness is None and ratio:
        return original[0], original[1], ratio, "additional_original"
    if not witness or not witness[0]:
        return None, None, ratio, "no_raw_witness"
    op, cl, cash, split, origin, _ = witness
    if split != ratio or cash != float(dividend["amount"] if dividend else 0):
        return None, None, None, "witness_action_conflict"
    return op, cl, ratio, origin


def _project(sessions, requests, source, panel, native, actions, distributions, raw, originals=None):
    days, nominations, opens, excluded, settlement = _schedule(sessions, requests, source)
    routes, missing, gaps, timeline = Counter(), Counter(), defaultdict(list), []
    observed, carry_only = set(), defaultdict(list)
    assets = sorted(nominations.items())
    for day in days:
        op, cl = sessions[day]
        op_time, cl_time = op.isoformat(), cl.isoformat()
        op_known = (op + timedelta(minutes=2)).isoformat()
        cl_known = (cl + timedelta(minutes=5)).isoformat()
        settle_at = settlement[day].isoformat() if day in settlement else None
        for asset, first in assets:
            if day < first:
                continue
            item = panel.get(asset, {}).get(day)
            anchor = native.get((int(day[:4]), item[0], asset), {}).get(day) if item else None
            dividend = distributions.get((asset, day))
            if item and item[4] and item[3] != "conflicting_identity":
                observed.add(asset)
            carry = asset in observed and (not item or not item[4])
            opening, closing, ratio, route = _quote(
                item, anchor, raw.get(asset, {}).get(day), actions.get((asset, day)), dividend, carry=carry,
                original=originals.get((asset, day)) if originals else None)
            routes[route] += 1
            if ratio is None and day > first:
                gaps[day].append(asset)
            fields = dict(asset=asset, price_basis="as_traded", currency="USD", volume=None)
            if carry and (opening or closing):
                fields["carry_only"] = True
                carry_only[day].append(asset)
            if day > first:
                if not settle_at or not opening or not isfinite(opening) or opening <= 0 or not ratio:
                    missing["settlement" if not settle_at else "open"] += 1
                    opening = None
                if opening or (ratio and ratio != 1) or dividend:
                    event = dict(fields, at=op_time, known_at=op_known, kind="open", price=opening,
                                 settle_at=settle_at, split_ratio=ratio, ex_at=op_time)
                    if dividend:
                        event.update(dividend_per_share=dividend["amount"],
                                     dividend_category=dividend.get("category","us_ordinary_treaty"),
                                     pay_at=dividend["pay_at"])
                        if "withholding_rate" in dividend:
                            event.update(withholding_rate=dividend["withholding_rate"],
                                         action_evidence=dividend["evidence"])
                    timeline.append(event)
            if closing and isfinite(closing) and closing > 0:
                timeline.append(dict(fields, at=cl_time, known_at=cl_known, kind="close", price=closing))
            else:
                missing["close"] += 1
    timeline.sort(key=lambda x: (x["at"], x["asset"]))
    return timeline, dict(opens=opens, end_at=sessions[days[-1]][1].isoformat(), excluded=excluded,
                          carry_only=dict(carry_only), action_gaps=dict(gaps), missing_prices=dict(missing), routes=dict(routes),
                          nominated_assets=len(nominations), sessions=len(days), events=len(timeline))


def _witnesses(project, registrations, selected, base, additional):
    # The shared T5 conflict resolver assigns its own label to all external rows.
    # Preserve the identity of an additional archive through that same resolver.
    extra_rows = (dict(r, evidence=("supplemental", r["evidence"])) for r in additional)
    raw = anchors.raw_panel(project, registrations, selected, chain(base, extra_rows))
    for rows in raw.values():
        for day, row in rows.items():
            proof = row[-1]
            if isinstance(proof, tuple) and proof[0] == "supplemental":
                rows[day] = (*row[:4], "supplemental_raw", proof[1])
    return raw


def build(project, cutoff, requests, *, supplemental=None, repair=False, day_quotes=None, minute_quotes=None):
    """Project only already nominated assets. No future quote changes the slate."""
    options = dict(supplemental=supplemental, repair=repair, day_quotes=day_quotes, minute_quotes=minute_quotes)
    source = provenance(project, cutoff, **options)
    base, cash, _ = _sources(project, cutoff)
    ref = base["calendar"]
    parts = t5_data.shared_calendar_parts(project.data, ref["shared_calendar"], cutoff)
    sessions, _ = t5_data._calendar(parts, ref["source_identity"])
    sessions = {d: (op.astimezone(timezone.utc), cl.astimezone(timezone.utc)) for d, (op, cl) in sessions.items()}
    _, nominees, *_ = _schedule(sessions, requests, source)
    selected = set(nominees)
    registrations = anchors.archives(project.data)
    if storage.digest(registrations) != source["archive_digest"]:
        raise ValueError("Raw witness registrations changed during price preparation")
    additional = ()
    if supplemental is not None:
        additional = chain.from_iterable(_supplement(project, k, rows=True) for k in _keys(supplemental))
    raw = _witnesses(project, registrations, selected, extra.records(project, source["price_source"]), additional)
    features = SimpleNamespace(sessions=sessions, limit=cutoff, source_ids={"daily": base["daily"]})
    supplements = cash["action_supplements"]
    distributions = history._cash_distributions(project.data, features, cash["distribution_evidence"], supplements)
    # The account authority verifies payments and splits. Identity and action-only
    # checks for independently witnessed prices come from the T5 nomination panel.
    native, actions = history._daily_inputs(project.data, features, supplements, distributions)
    panel = inputs.daily_panel(project.data, base, selected)
    originals = None
    if day_quotes:
        from . import t7_day_quotes
        originals, matched = t7_day_quotes.join(project, day_quotes, base, selected, raw)
    if repair:
        from . import t7_action_repair, t7_open_volume
        actions, distributions, evidence = t7_action_repair.resolve(
            project, base, sessions, panel, raw, actions, distributions)
    tape, coverage = _project(sessions, requests, source, panel, native, actions, distributions, raw, originals)
    if day_quotes:
        coverage["day_quotes"] = matched
    if repair:
        for day, assets in evidence.pop("residual_gaps").items():
            # An unclassified withholding rate may still be booked as a proxy.
            # Keep the uncertainty separate from the journal's reconciliation.
            unresolved = {a for a in assets if a in nominees and day > nominees[a] and day <= coverage["end_at"][:10]}
            if unresolved:
                old = coverage["action_gaps"].get(day, [])
                coverage["action_gaps"][day] = sorted(unresolved.union(old))
        coverage["corporate_actions"] = evidence
        tape, coverage["volume"] = t7_open_volume.attach(
            project, cutoff, sessions, tape, panel, archive=source.get("minute_quotes"))
        print("opening windows", coverage["volume"]["covered"], "missing", coverage["volume"]["missing"], flush=True)
    if provenance(project, cutoff, **options) != source:
        raise ValueError("Development source changed while projecting scheduled prices")
    return tape, coverage
