"""One fixed, long-only T3 development preset. T3 emits scores, never share counts."""
from dataclasses import dataclass
from math import isfinite

from . import account, storage, t3_long_steps as steps, t3_sector_plan as plan, t7_position

NAME = "daily-industry-v1"
PORTFOLIOS = ("candidate", "base8", "strength20")
TOP = 3
MIN_NAMES = 2
# (decision score, independent monitors). J always means the registered industry-specific estimator.
FUNDED = {
    "XLK": ("AB34", ("H32", "extra")),
    "XLC": ("AB34", ("J",)),
    "XLI": ("AB34", ("J",)),
    "XLP": ("J", ()),
}
WATCH = {
    "XLY": ("rs20", ("H32",)), "XLF": ("rs20", ("J",)), "XLV": ("rs20", ("J",)),
}
SEMIS = ("fund_SOXQ", "fund_SOXX", "fund_XSD", "fund_PSI", "fund_SMH")
THEMES = {
    **{n: ("AB34", ("AB8", "rs20")) for n in ("semiconductors", *SEMIS, "fund_FDN")},
    **{n: ("fund", ("local", "peer")) for n in
       ("ai_and_robotics", "fund_AIQ", "fund_ARTY", "fund_ROBO", "fund_ROBT")},
    **{n: ("rs20", ("extra",)) for n in ("software", "fund_IGV", "fund_XSW", "cloud", "fund_SKYY")},
    "communications": ("peer", ("local", "fund")),
    "fund_NXTG": ("peer", ("local", "fund")),
}
MONITORS = {"fund_WCLD": ("dollar_volume_change_20", "signal_direction")}
PAUSED = ("XLE", "XLU", "XLB", "XLRE", "cybersecurity", "gaming", "digital_infrastructure")


def routes():
    """A group has exactly one role. A second ETF appearance never creates an account signal."""
    groups = {}
    for role, rules in (("primary", FUNDED), ("observe", WATCH), ("theme_only", THEMES)):
        for group, (leader, arms) in rules.items():
            if group in groups:
                raise ValueError("Repeated T3 group")
            choices = {}
            if role == "primary":
                choices = dict(candidate=leader, base8="rs20" if group == plan.SHORT else "AB8",
                               strength20="rs20")
            groups[group] = dict(role=role, leader=leader, accounts=choices, compare=list(arms),
                                 fields=list(dict.fromkeys((leader, *choices.values(), *arms))))
    for group in THEMES:
        if groups[group]["leader"] == "fund":
            groups[group]["stress_exclude"] = steps.EXCLUDE
    for group, names in MONITORS.items():
        groups[group] = dict(role="features_only", leader=None, accounts={}, fields=[], compare=[],
                             observe=list(names))
    return groups


def describe():
    return dict(preset=NAME, command="t3-backtest", target="T3", cutoff_exclusive=plan.RULES["cutoff_exclusive"],
                scope="development", history="exposed", mode="saved_forward_predictions",
                accounts=list(PORTFOLIOS), groups=routes(), paused=list(PAUSED),
                unlisted="inactive", formal_test=False, live=False)


def policy():
    from . import t3_long_bank as bank, t3_long_rank as rank, t3_review_replay as clock
    if (set(FUNDED) | set(WATCH) != set(plan.ACTIVE) or set(FUNDED) & set(WATCH)
            or set(MONITORS) & set(THEMES) or any(x not in plan.ENHANCED for x in MONITORS["fund_WCLD"])):
        raise ValueError("The sector or feature registry changed")
    groups = routes()
    methods = {s: plan.arms(s)["J"][0] for s in (*FUNDED, *WATCH) if "J" in groups[s]["fields"]}
    if methods != dict(XLC="en", XLI="huber", XLP="ridge", XLF="ridge", XLV="hinge"):
        raise ValueError("Unexpected specialist mapping")
    configs = {n: dict(algorithm=m, columns=plan.feature_names(n, "custom")) for n, m in methods.items()}
    costs = {n: 2 * sum(float(v) for v in account.COST_SCENARIOS[n].values()) for n in ("normal", "high")}
    if costs != plan.ROUND_TRIP_BPS or costs != {"normal": 12, "high": 44}:
        raise ValueError("T3 research costs do not match the shared ledger")
    return dict(describe(), calendar="market_sessions", decision="after_close_when_daily_bar_available",
                entry="next_session_open", end="session_5_close_including_entry",
                target_unit="decimal_stock_total_return_minus_same_horizon_group_total_return",
                population=dict(train_rank=plan.direction.TRAIN_RANK, score_rank=plan.direction.TRADE_RANK,
                                historical_membership=True, supplemental=False, moomoo=False,
                                minimum_scored=MIN_NAMES, eligible_without_labels=True),
                fits=dict(fold_sessions=plan.BLOCK, expanding=True, mature_before_origin=True,
                          refit=False, terminal_for_history=False, adaptive_weights=False, thresholds=plan.MINIMUM),
                inputs=dict(base=plan.BASE, enhanced=plan.ENHANCED, adapted32=plan.ADAPTED, specialists=configs,
                            local=bank.PEER[:5], fund=bank.PEER[:10], peer=bank.PEER,
                            leaves="previous continuous parent features and point-in-time theme context"),
                models=dict(AB34={"EN34": .5, "Tree34": .5}, AB8={"EN8": .5, "Tree8": .5},
                            H32="hist", rs20="20-session relative strength", fund="ridge",
                            peer="ridge", local="ridge", parameters=plan.PARAMS, extra=rank.SPEC["trees"]["extra_trees"]),
                order=dict(per_sector=1, display=TOP, sort="descending_score_then_permanent_asset",
                           missing="no substitution", cost_switch="diagnostic_only", ties="asset_ascending",
                           score_owner="sector_only", portfolio="T7", long_only_positive=True,
                           ai_check="remove NVDA from ranking only, no refit or change to peer features"),
                review=dict(minutes_from_open=list(clock.bars.SLOTS), calendar="New York regular session only",
                            completed_bars_only=True, change_daily_selection=False, weight=0,
                            models=list(clock.CORRECTIONS), source="registered review outputs only"),
                comparisons=dict(main="candidate", controls=list(PORTFOLIOS[1:]),
                                weighting="same T7 policy and budgets across paths", report_common_support=True,
                                full_universe=True, variant="fixed_equal", costs=account.COST_SCENARIOS,
                                round_trip_bps=costs, cost_application="ledger_only",
                                execution_model=account.VOLUME_CAPPED, paired_component="T3",
                                scope="T8 with the same frozen T1 T2 T4 T5 T6 T7 and execution clocks"))


@dataclass(frozen=True, slots=True)
class Score:
    """Eligible prediction at one fixed group and clock. No target, price outcome or label field."""
    asset: str
    values: dict


def select(group, rules, slate):
    """Missing forecasts remain in coverage. Each arm ranks on its own eligible slate."""
    if len(set(x.asset for x in slate)) != len(slate) or any(not x.asset for x in slate):
        raise ValueError("Repeated or empty T3 security in " + group)
    fields = rules["fields"]
    required = set(fields)
    if any(x.values.keys() != required for x in slate):
        raise ValueError("Score columns differ from registered arm set")
    result = {}
    for key in fields:
        available = [(x.asset, x.values[key]) for x in slate if x.values[key] is not None]
        if any(isinstance(v, bool) or not isfinite(v) for _, v in available):
            raise ValueError("Non-finite decision score")
        available.sort(key=lambda x: (-x[1], x[0]))
        enough = len(available) >= MIN_NAMES
        result[key] = dict(scored=len(available), top=available[:TOP] if enough else [],
                           status="ranked" if enough else "insufficient_peers")
    return dict(eligible=len(slate), arms=result)


def targets(day, rules, outcome, book):
    """Create T7 score inputs with all eligible names, including abstentions. No ETF votes."""
    if book not in PORTFOLIOS:
        raise ValueError("Unknown T3 comparison arm")
    sectors, scores = {}, {}
    for group in FUNDED:
        s = outcome[group]
        members = s["universe"]
        ids = set(members)
        if len(members) != len(ids) or len(ids) != s["eligible"] or sectors.keys() & ids:
            raise ValueError("Conflicting permanent security in primary sectors on " + day)
        sectors.update(dict.fromkeys(members, group))
        scores.update(dict.fromkeys(members))
        ordered = s["arms"][rules[group]["accounts"][book]]
        if ordered["top"]:
            name, value = ordered["top"][0]
            if name not in members or ordered["scored"] < MIN_NAMES:
                raise ValueError("Ineligible winner")
            scores[name] = value
    return dict(as_of=day, available_at=day, sectors=sectors, scores=scores)


def source_id(plan_id, book):
    if book not in PORTFOLIOS:
        raise ValueError("Unknown T3 book")
    return storage.digest(dict(plan=plan_id, path=book))


def t7_request(record, book, *, account_id, equity_budget):
    """Preview the exact T7 target with the caller's budget. No account state or order is changed."""
    x = targets(record["as_of"], routes(), record["groups"], book)
    return t7_position.make_target(account_id, x["as_of"], x["scores"], equity_budget=equity_budget,
                                   method="equal", sectors=x["sectors"])
