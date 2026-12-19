"""Registered sources and point-in-time samples for T7 three-layer allocation."""
from datetime import datetime, time
from zoneinfo import ZoneInfo

from . import data, methods, storage, t2_history, t3_history, t5_oof, t7_position
from .layout import safe_child


SCOPE = "development"
MARKET = "SPY"
CASH_BASIS = "USD_zero_interest_proxy"
DECISION_TIME = time(10, 30)
NEW_YORK = ZoneInfo("America/New_York")


def _cash_binding(project, run_id, dataset_id):
    folder = project.path("training", SCOPE, "t1", "output-bindings")
    for directory in sorted(folder.iterdir()):
        if len(directory.name) != 64 or any(c not in "0123456789abcdef" for c in directory.name):
            continue
        alias = storage.read(safe_child(folder, directory.name, "binding.json"))
        if (
            alias.get("source_run") == run_id
            and alias.get("source_dataset") == dataset_id
            and alias.get("output") == "cash_relative"
            and alias.get("source_output") == "own_return"
            and alias.get("label_version") == "t1-historical-5d-cash_relative-v1"
            and alias.get("benchmark") == CASH_BASIS
            and alias.get("same_training_and_scoring_values_verified", 0) > 0
        ):
            if storage.digest(alias) != directory.name:
                raise ValueError("Frozen T1 cash-relative output binding failed integrity verification")
            return directory.name
    raise ValueError("The frozen T1 OOF run has no verified cash-relative output binding")


def freeze(project, cutoff):
    """Resolve registered delivery, calendar and output identities without opening observations."""
    cutoff = data._day(cutoff)
    limit = methods._utc(cutoff, cutoff=True)
    if cutoff > data.HARD_STOP:
        raise ValueError("T7 hierarchy training cannot cross the development cutoff")
    reference = storage.read(safe_child(project.data, t7_position.MANIFEST))
    if reference["schema"] != "t7-position-v1" or reference["kind"] != "real":
        raise ValueError("T7 hierarchy study requires the admitted development baseline reference")
    if reference["exclusive_cutoff"] > cutoff:
        raise ValueError("Frozen T7 upstream evidence exceeds the requested cutoff")
    runs = {target: reference["sources"][target] for target in t5_oof.LABELS}
    deliveries = reference["development_study"]["T1_T2_T3_deliveries"]
    sources = t5_oof._sources(project, SCOPE, runs, deliveries, limit, historical_replay=True)
    cash_alias = _cash_binding(project, runs["T1"], sources["T1"][2]["dataset"])
    t2 = t2_history.preflight(project, cutoff, snapshot=deliveries["T1"])
    if not t2["ready"] or t2["delivery_id"] != deliveries["T2"]:
        raise ValueError("Frozen T2 industry forecast does not match its registered hierarchy")
    hierarchy, effective, sectors = t2_history._hierarchy(project, cutoff)
    t3_id, manifest = t3_history._manifest(project.data, cutoff)
    if t3_id != deliveries["T3"]:
        raise ValueError("Frozen T3 price and point-in-time universe delivery does not match OOF")
    return {
        "schema": "t7-hierarchy-historical-sources-v1",
        "cutoff": cutoff,
        "evidence_mode": reference["development_study"]["evidence_mode"],
        "runs": runs,
        "deliveries": deliveries,
        "market": MARKET,
        "cash_basis": CASH_BASIS,
        "t1_cash_binding": cash_alias,
        "t1_method": "ridge",
        "t2_hierarchy": hierarchy,
        "t2_hierarchy_effective_at": effective,
        "sectors": sectors,
        "t3_daily_manifest": t3_id,
        "calendar": manifest["calendar"],
        "decision_timezone": NEW_YORK.key,
        "decision_time": DECISION_TIME.isoformat(timespec="minutes"),
        "outcome_rule": "next_session_open_to_fifth_session_close_stock_total_return",
        "outcome_maturity_rule": "fifth_session_close_plus_five_minutes_from_frozen_t3_calendar",
    }


def _returns(prices, universe, day, clock, first, last, limit):
    observed = {}
    for asset in universe:
        outcome = {"own_return": None}
        data._own_stock_outcome(prices, asset, day, clock, first, last, limit, outcome)
        if outcome["own_return"] is not None:
            observed[asset] = outcome["own_return"]
    return observed


def read_sessions(project, cutoff, binding):
    """Yield all effective cross-sections of the registered vintage in decision order."""
    if freeze(project, cutoff) != binding:
        raise ValueError("T7 hierarchy source binding changed after registration")
    manifest, limit, sessions, members, prices = t3_history.load(project.data, cutoff, include_unclassified=True)
    if manifest["version"] != binding["t3_daily_manifest"]:
        raise ValueError("T7 historical price delivery changed after registration")
    days = sorted(sessions)
    member_items = sorted(members.items())
    sectors_allowed = set(binding["sectors"])
    started = False
    pending = []
    with t5_oof.OOFJoin(
        project, SCOPE, run_ids=binding["runs"], delivery_ids=binding["deliveries"],
        cutoff=cutoff, historical_replay=True,
    ) as forecasts:
        for i, day in enumerate(days[:-5]):
            if day < manifest["first_decision"]:
                continue
            first, last = days[i + 1], days[i + 5]
            decision = datetime.combine(datetime.fromisoformat(day).date(), DECISION_TIME, NEW_YORK)
            decision = methods._utc(decision)
            if not methods._utc(sessions[day][0]) <= decision < methods._utc(sessions[day][1]):
                continue
            clock = decision.isoformat()
            entry_at = methods._utc(sessions[first][0]).isoformat()
            valuation_at = methods._utc(sessions[last][1]).isoformat()
            maturity = methods._utc(sessions[last][2]).isoformat()
            if maturity >= binding["cutoff"] + "T00:00:00+00:00":
                continue
            universe = {}
            for asset, intervals in member_items:
                membership = data._membership(intervals, day, clock)
                if membership is not None and membership["trade_eligible"]:
                    sector = membership["sector"]
                    universe[asset] = sector if sector in sectors_allowed else None
            if not universe:
                continue
            numeric = forecasts.lookup(clock, market=MARKET, sector=None, asset=None).get("T1")
            market = numeric["prediction"] if numeric is not None else None
            sectors = {}
            if clock >= binding["t2_hierarchy_effective_at"]:
                for sector in binding["sectors"]:
                    forecast = forecasts.lookup(clock, market=MARKET, sector=sector, asset=None).get("T2")
                    if forecast is not None and forecast["benchmark"] == MARKET:
                        sectors[sector] = forecast["prediction"]
            scores = {}
            for asset, sector in universe.items():
                if sector is not None:
                    forecast = forecasts.lookup(clock, market=MARKET, sector=sector, asset=asset).get("T3")
                    if forecast is not None:
                        scores[asset] = forecast["prediction"]
            joint = market is not None and any(universe[asset] in sectors for asset in scores)
            if not started and not joint:
                continue
            row = {
                "decision_at": clock,
                "entry_at": entry_at,
                "valuation_at": valuation_at,
                "end_at": maturity,
                "market": market,
                "sectors": sectors,
                "universe": universe,
                "scores": scores,
                "returns": _returns(prices, universe, day, clock, first, last, limit),
                "joint_signal": joint,
            }
            if joint:
                yield from pending
                pending.clear()
                yield row
                started = True
            else:
                pending.append(row)
