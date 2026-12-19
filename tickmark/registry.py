"""Expose the registered estimators and target comparisons to CLI and training."""
from . import labels, methods


def describe(target):
    """Return a JSON-ready snapshot of the specification used to register a trial."""
    spec = {
        "target": target,
        "methods": {name: methods.PARAMS[name].copy() for name in methods.list_methods(target)},
    }
    if target in labels.TARGETS:
        horizon, label, unit, reference = labels.TARGETS[target]
        spec.update(horizon=horizon, label=label, unit=unit, reference=reference)
    if target == "T2":
        from .t2_constant_corr import PROTOCOL as constant_corr_protocol
        from .t2_daynight import PROTOCOL as daynight_protocol, model as daynight_model
        from .t2_etf import DESIGN as observation_design
        from .t2_etf_legacy import DESIGN as legacy_daily_design
        from .t2_pool import DESIGN
        from .t2_tech_aligned import DESIGN as aligned_technology_design
        from .t2_tech_vtwo import DESIGN as shared_technology_design
        from .t2_structure import designs as structure_designs
        spec.update(
            industry_observation=observation_design, legacy_etf_daily_bridge=legacy_daily_design,
            technology_aligned=aligned_technology_design,
            technology_v2=shared_technology_design,
            etf_daynight_ridge={**daynight_protocol, "round_candidates": daynight_model.ROUNDS,
                                "entry": "python -B -m tickmark.t2_daynight train --snapshot ID --reference-run ID"},
            sector_structure=structure_designs(), pool_sector=DESIGN,
            sector_constant_correlation={**constant_corr_protocol,
                                         "entry": "python -B -m tickmark.t2_constant_corr train"},
            fit_scope="shared_across_industries", feature_inputs=["daily", "one_minute"],
            baselines=["relative_strength_20_sessions", "t1_oof_own_return_difference"],
            baseline_contracts={
                "relative_strength_20_sessions": {
                    "score_field": "simple_baseline",
                    "score": "trailing_20_session_industry_total_return_minus_parent_total_return",
                    "rank_within": ["decision_at", "benchmark"],
                },
                "t1_oof_own_return_difference": {
                    "score": "industry_T1_own_return_OOF_minus_parent_T1_own_return_OOF",
                    "require_same": ["decision_at", "execution_start", "end_at", "currency",
                                     "return_basis"],
                    "available": "when_both_out_of_fold_predictions_are_available_by_decision",
                    "required_for_fit": False,
                },
            },
        )
    if target == "T1":
        from .t1_anchor import DESIGN
        from .t1_fit import PRIMARY, PRIMARY_VERSION
        from .t1_samples import CASH_BASIS, FEATURES, OUTPUTS
        spec.update(outputs=dict.fromkeys(OUTPUTS, PRIMARY),
                    primary_forecast={"method": PRIMARY, "version": PRIMARY_VERSION,
                                      "uses": "object-specific outcomes strictly mature before each decision"},
                    ridge_comparator=methods.list_methods(target)[0],
                    fit_scope="shared_across_objects_per_output", reporting="by_object_and_period",
                    feature_inputs=["daily", "one_minute"], features=list(FEATURES),
                    cash_basis=CASH_BASIS, baselines=["mature_history_by_object", "simple_trend"],
                    decision_clock="session_close_plus_five_minutes",
                    execution_horizon="next_open_to_fifth_session_close",
                    preprocessing="StandardScaler fit on each training prefix",
                    contract="docs/target-contracts.md", optional_mean_adjustment=dict(DESIGN))
    if target == "T3":
        from .data import FEATURES
        from . import t3_rff_kernel

        spec["daily_rff_ridge_experiment"] = {
            "methods": list(t3_rff_kernel.METHODS),
            "ridge_penalties": list(t3_rff_kernel.LAMBDAS),
            "rff": {
                "dimensions": t3_rff_kernel.FEATURES_RFF,
                "gamma": t3_rff_kernel.GAMMA,
                "seed": t3_rff_kernel.SEED,
            },
            "baselines": ["equal_oof", "mature_history_weighted_oof"],
            "entry": "python -B -m tickmark.t3_rff train --baseline-run ID --benchmark ID",
            "scope": "frozen_historical_daily_development",
        }
        spec["challenger_experiment"] = {
            "method": methods.T3_CHALLENGER, "params": methods.T3_CHALLENGER_PARAMS,
            "factors": ["include_mlp_in_fixed_blend", "include_asof_industry_environment"],
            "entry": "train --target T3 --historical-replay --challenger",
        }
        spec.update(features=list(FEATURES), feature_inputs=["daily"],
                    execution_horizon="next_open_to_fifth_session_close",
                    comparisons=["elastic_net", "shallow_gbr", "equal_oof", "mature_history_weighted_oof"])
    if target == "T3_INTRADAY":
        from .t3_intraday import BASE_METHODS, FEATURES
        spec.update(features=list(FEATURES), feature_inputs=["daily", "one_minute"],
                    review_step_minutes=30, execution_horizon="review_to_fifth_session_close",
                    label="realized_stock_minus_sector_return_minus_same_interval_daily_oof",
                    baseline_methods=list(BASE_METHODS), baseline_weights=[0.5, 0.5],
                    reference="same_asset_benchmark_execution_start_and_end")
    if target == "T4":
        spec.update(fit_by=["buy", "sell"], baselines=["always_immediate", "fixed_time"],
                    positive_means="immediate_execution_has_higher_net_wealth")
    if target == "T5":
        spec.update(baselines=["fixed_horizon_exit"],
                    positive_means="holding_to_next_review_has_higher_after_tax_wealth")
    if target == "T6":
        from . import t6_samples, t6_vintage
        down, up = methods.list_methods(target)
        spec.update(outputs={"downside": down, "upside": up},
                    feature_inputs=["daily", "one_minute"], features=list(t6_samples.FEATURES),
                    feature_version=t6_samples.FEATURE_VERSION,
                    min_observed_session_minutes=t6_samples.MIN_MINUTE_BARS,
                    as_published={"input_clock": "as_published", "features": list(t6_vintage.FEATURES),
                                  "feature_version": t6_vintage.FEATURE_VERSION,
                                  "label_version": t6_vintage.LABEL_VERSION,
                                  "reference": "last actually published stock close at the decision time",
                                  "minute_input": "released historical regular-session windows",
                                  "label_maturity": "known at actual source revision after the five-session endpoint"},
                    rolling_baseline={"origin_sessions": t6_samples.BASELINE_LOOKBACK,
                                      "minimum_mature_labels": t6_samples.MIN_BASELINE_LABELS},
                    baselines=["historical_rolling_quantile_by_asset_and_tail"],
                    next_open_proxy_challenger={
                        "method": "t6-next-open-shallow-quantile-trees-v1",
                        "entry": "python -B -m tickmark.t6_overnight_tree --benchmark BENCHMARK_KEY",
                        "benchmark": "python -B tools/t6_overnight_tree_benchmark.py --publish",
                        "quantiles": [.05, .90, .95], "layers": ["A", "B", "C"],
                        "scope": "exposed_development_daily_bar_proxy",
                    },
                    scoring=["pinball_loss", "breach_frequency", "breach_magnitude",
                             "persistent_underestimation_in_stress"],
                    portfolio_risk={"methods": ["historical_joint_scenarios", "shrinkage_covariance"],
                                    "requires": ["portfolio_weights", "point_in_time_etf_lookthrough"],
                                    "stage": "portfolio_evaluation"})
    if target == "T7":
        from . import t7_plan, t7_position
        spec.update(method_kind="allocation_rule", allocation_rules=list(t7_position.METHODS),
                    budget_rules=[t7_position.PROVIDED_BUDGET, t7_position.STRESS_BUDGET, t7_position.DIRECTION_BUDGET],
                    variants=list(t7_position.VARIANTS),
                    theory=dict(modes=list(t7_position.THEORY_MODES), method="equal",
                                exit="scheduled", scoring="allocation_distance",
                                costs=list(t7_position.POSITION_COSTS)),
                    schema=t7_position.SCHEMA, plan_schema=t7_plan.SCHEMA, manifest=t7_position.MANIFEST,
                    outputs=["equity_weight", "cash_weight", "asset_weights", "target_shares", "order_plan"],
                    comparisons=["fixed_vs_dynamic_equity_budget", "equal_vs_active_stock_weights"],
                    contract="docs/target-contracts.md")
    if target == "T7_CAPACITY":
        horizon, label, unit, reference = labels.LEGACY_CAPACITY_LABEL
        spec.update(horizon=horizon, label=label, unit=unit, reference=reference)
        spec.update(feature_inputs=["daily", "one_minute"],
                    baselines=["historical_same_clock_rolling_q20_by_asset"],
                    volume_states=["observed", "zero", "halt", "missing"],
                    decision_clock="30 minutes after regular open, then every 30 minutes",
                    capacity="predicted_market_shares_times_frozen_participation",
                    scoring=["pinball_loss", "capacity_overestimation_frequency",
                             "paired_baseline_comparison", "stress_periods"],
                    contract="docs/target-contracts.md")
    if target == "T8":
        from . import t8_portfolio
        spec.update(method_kind="portfolio_evaluation", schema=t8_portfolio.SCHEMA,
                    manifest=t8_portfolio.MANIFEST, upstream_targets=list(labels.TARGETS)[:-1],
                    outputs=["portfolio_comparison", "component_attribution", "decision_cases"],
                    comparisons=["baseline_vs_full_portfolio", "one_component_replacement"],
                    contract="docs/target-contracts.md")
    if target in ("T8_ACTION_V3", "T8_CAPACITY_V2"):
        from . import t8_data
        legacy = target == "T8_CAPACITY_V2"
        horizon, label, unit, reference = labels.LEGACY_ACTION_LABEL
        spec.update(horizon=horizon, label=label, unit=unit, reference=reference)
        spec.update(feature_inputs=["daily", "one_minute", "account_state", "upstream_oof"],
                    features=list(t8_data.LEGACY_FEATURES if legacy else t8_data.FEATURES),
                    feature_version=t8_data.LEGACY_FEATURE_VERSION if legacy else t8_data.FEATURE_VERSION,
                    label_version=t8_data.LEGACY_LABEL_VERSION if legacy else t8_data.LABEL_VERSION,
                    upstream_targets=list(t8_data.LEGACY_TARGETS if legacy else t8_data.TARGETS),
                    upstream_outputs=dict(t8_data.LEGACY_OUTPUTS if legacy else t8_data.OUTPUTS),
                    preprocessing="StandardScaler fitted on mature training rows in each forward fold",
                    actions=list(t8_data.KINDS),
                    constraints=["long_only", "unlevered", "cash", "risk", "capacity"],
                    comparisons=[["fixed_allocation", "active_allocation"], ["switching", "no_switching"],
                                 ["tradable_etfs", "benchmark_only_etfs"]],
                    contract="docs/target-contracts.md")
        if not legacy:
            spec["feature_inputs"].append("account_position_target")
            spec["comparisons"][0] = ["maintain", "partial_or_full_adjustment_toward_target"]
    return spec


def frozen_legacy_spec(target):
    """Keep the original target identity inside versioned legacy research receipts."""
    original = _LEGACY_TARGETS[target]
    return {**describe(target), "target": original}


_LEGACY_TARGETS = {"T7_CAPACITY": "T7", "T8_ACTION_V3": "T8", "T8_CAPACITY_V2": "T8"}

# Public navigation stays outside fitted model specifications and their identities.
_ROLES = {
    "T1": "market environment and cash-relative opportunity",
    "T2": "industry environment and relative opportunity",
    "T3": "stock opportunity and within-industry selection",
    "T4": "estimate execution costs, then time each ordinary batch released by T7",
    "T5": "value remaining inventory and suggest an exit, with a one-session holding control",
    "T6": "extreme risk and pre-authorized protection, observation and recovery",
    "T7": "set equity and direction budgets, allocate names, approve and coordinate net orders",
    "T8": "portfolio comparison and attribution using frozen component versions and account replays",
}
_RESEARCH_ENTRIES = {
    "T4": ["python -B -m tickmark.t4_wide_daily",
           "python -B -m tickmark.t4_wide_bars",
           "python -B -m tickmark.t4_wide_frames TAPE_SHA256",
           "python -B -m tickmark.t4_wide_run TAPE_SHA256 MODULE GROUP SECTOR [SECTOR ...]",
           "python -B -m tools.t4_wide_batch TAPE_SHA256 GROUP [GROUP ...]",
           "python -B -m tickmark.t4_wide_five TAPE_SHA256 measure ROUND before|after",
           "python -B -m tickmark.t4_wide_five TAPE_SHA256 certify TEN_ATTEMPT_IDS",
           "python -B -m tickmark.t4_wide_five TAPE_SHA256 apply PROFILE_SHA256 terminal|forest SECTOR [SECTOR ...]",
           "python -B -m tickmark.t4_wide_final TAPE_SHA256 all",
           "python -B -m tickmark.t4_wide_book TAPE_SHA256 all",
           "python -B -m tickmark.t4_wide_stats TAPE_SHA256 all",
           "python -B -m tickmark.t4_wide_report TAPE_SHA256",
           "python -B -m tickmark.t4_tech_inputs TAPE_SHA256 PROFILE_SHA256",
           "python -B -m tickmark.t4_tech_prior ORIGINAL_BINDING",
           "python -B -m tickmark.t4_tech_sources ORIGINAL_BINDING",
           "python -B -m tickmark.t4_tech_project SOURCE_SHA256",
           "python -B -m tickmark.t4_tech_open_bank PROJECTION_SHA256",
           "python -B -m tickmark.t4_tech_open OPEN30_BINDING XLK_OR_THEME PHASE",
           "python -B -m tools.t4_tech_batch OPEN30_BINDING [--resume] [--check]",
           "python -B -m tickmark.t4_tech_report OPEN30_BINDING plan|report|verify",
           "python -B -m tickmark.t4_tech_perf OPEN30_PROJECTION EARLIER_FIT",
           "python -B -m tickmark.t4_tech_universe OPEN30_BINDING roster|sources",
           "python -B -m tickmark.t4_tech_blocks OPEN30_BINDING [--start YYYY-MM] [--end YYYY-MM]",
           "python -B -m tickmark.t4_tech_preflight OPEN30_BINDING GRID_SHA256 PROFILE_SHA256",
           "python -B -m tickmark.t4_tech_views OPEN30_BINDING GRID_SHA256",
           "python -B -m tools.t4_tech_market symbols|months OPEN30_BINDING [--only PART ...]",
           "python -B -m tools.t4_tech_recover OPEN30_BINDING --only MONTH ...",
           "python -B -m tickmark.t4_tech_etf_history OPEN30_BINDING T2_ATTEMPT",
           "python -B -m tickmark.t4_tech_etf_path ETF_PRIOR DATE_PROOF [--pilot YYYY-MM]",
           "python -B -m tickmark.t4_tech_sampled OPEN30_BINDING PROFILE_SHA256 XLK_OR_THEME FAMILY",
           "python -B -m tickmark.t4_tech_train INDEX PROFILE_SHA256 STORAGE_SHA256 SUBJECT PHASE",
           "python -B -m tools.t4_tech_full sample OPEN30_BINDING PROFILE_SHA256 --workers N [--resume]",
           "python -B -m tickmark.t4_tech_bins OPEN30_BINDING PROFILE_SHA256 baseline|optimized|compare [--attempts A B]",
           "python -B -m tickmark.t4_tech_speed OPEN30_BINDING PROFILE_SHA256 SERIALIZATION_SHA256 A B",
           "python -B -m tickmark.t4_tech_cost_report OPEN30_BINDING PROFILE_SHA256 STORAGE_SHA256 REJECTED_SHA256",
           "python -B -m tickmark.t4_tech_application COST ORIGINAL BOUNDED APPLICATION CACHE SECURITY SECTOR HOLDING FUND",
           "python -B -m tickmark.t4_tech_runtime_perf OPEN30_BINDING PROFILE_SHA256 XLK_BACKWARD_FIT measure ROUND before|after",
           "python -B -m tickmark.t4_tech_runtime_perf OPEN30_BINDING PROFILE_SHA256 XLK_BACKWARD_FIT certify TEN_MEASUREMENT_IDS",
           "python -B -m tickmark.t4_tech_runtime_run STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 advance|batch [--inspect] [--workers N] [--slots N] [--reserve MIB] [--resume]",
           "python -B -m tickmark.t4_tech_runtime_run STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 NEW_SUBJECT PHASE",
           "python -B -m tickmark.t4_tech_runtime_fold STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 CASE before|after",
           "python -B -m tickmark.t4_tech_runtime_report STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 PRIOR_REPORT FULL_ID REOPEN_ID [...] --folds SIX_CASE_ATTEMPT_IDS REVERSED_BACKWARD_AFTER_ID REVERSED_BACKWARD_BEFORE_ID",
           "python -B -m tickmark.t4_tech_compute STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT FAMILY [--steps STEP ...] [--profile]",
           "python -B -m tickmark.t4_tech_effort STEP --before ATTEMPT ... --after ATTEMPT ... [--original ATTEMPT ...]",
           "python -B -m tickmark.t4_tech_rounds measure STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT FAMILY [--steps STEP ...] [--profile]",
           "python -B -m tickmark.t4_tech_rounds assess STEP --before ATTEMPT ... --after ATTEMPT ...",
           "python -B -m tickmark.t4_tech_rounds_report STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 PREVIOUS_ATTEMPT --reopen FIRST REOPEN [...] [--verify]",
           "python -B -m tickmark.t4_tech_dispatch STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 release ACCEPTED_SHA256",
           "python -B -m tickmark.t4_tech_tree_audit STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT forest|denseforest",
           "python -B -m tickmark.t4_tech_r23",
           "python -B -m tickmark.t4_tech_r24",
           "python -B -m tickmark.t4_tech_continuation STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT window [--steps STEP ...] [--profile]",
           "python -B -m tickmark.t4_tech_r25 STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT",
           "python -B -m tickmark.t4_tech_r26 STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT forest|denseforest|window",
           "python -B -m tickmark.t4_tech_plain STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT FAMILY [--steps RELEASED_STEP ...]",
           "python -B -m tickmark.t4_tech_plain STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 transfer --before ATTEMPT ... --after ATTEMPT ...",
           "python -B -m tickmark.t4_tech_pending STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 OLD_SUBJECT FAMILY",
           "python -B -m tickmark.t4_tech_handoff STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 batch [--inspect] [--workers N] [--slots N] [--reserve MIB] --resume",
           "python -B -m tickmark.t4_tech_r27 STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 SUBJECT",
           "python -B -m tickmark.t4_tech_compute_report STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 PREVIOUS_REPORT --reopen FIRST AGAIN [--reopen FIRST AGAIN ...] --audit ATTEMPT ... [--verify]",
           "python -B -m tickmark.t4_tech_equity_report STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 [--verify]",
           "python -B -m tickmark.t4_tech_equity_pairs STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 inspect|compare|report [SUBJECT ...]",
           "python -B -m tickmark.t4_tech_overview STOCKS FUNDS SOURCE_CHANGE ISSUER FIRST_INDUSTRY FIRST_HOLD THEMES SAMPLED INSTRUMENTS ORIGINAL RUNTIME COST PAIRS SUPPLEMENT TECHNOLOGY EQUITY [--extension ADDITIONAL_COST] [--verify]",
           "python -B -m tickmark.t4_tech_dispatch STOCK_INDEX PROFILE_SHA256 STORAGE_SHA256 RUNTIME_SHA256 NEW_SUBJECT PHASE",
           "python -B -m tickmark.t4_tech_fund_supply ETF_INDEX STOCK_SUPPLY_REPORT",
           "python -B -m tools.t4_tech_alpaca SURVEY_ATTEMPT [SYMBOL ...]",
           "python -B -m tickmark.t4_tech_augmented SURVEY_ATTEMPT [--pilot MONTH]",
           "python -B -m tickmark.t4_tech_augmented_report NEW_INDEX ORIGINAL_COVERAGE",
           "python -B -m tickmark.t4_tech_augmented_run NEW_INDEX PROFILE NEW_CACHE batch [--resume] [--check]",
           "python -B -m tickmark.t4_tech_augmented_run NEW_INDEX PROFILE NEW_CACHE etf_SYMBOL PHASE",
           "python -B -m tickmark.t4_tech_supply STOCK_INDEX",
           "python -B -m tickmark.t4_tech_cards KEY SUBJECT ... [--group intraday|individual] [--profile PROFILE --serial STORAGE]",
           "python -B -m tickmark.t4_tech_fills KEY SUBJECT [--mode intraday|context|individual] [--profile PROFILE --serial STORAGE] [--reference FIRST_FILL_SHA256]",
           "python -B -m tickmark.t4_tech_groups KEY PROFILE sampled|matched_stock SUBJECT ... [--serial STORAGE]",
           "python -B -m tickmark.t4_tech_relative STOCK_INDEX PROFILE STORAGE COHORT ... [--against per_security|SECTOR]",
           "python -B -m tickmark.t4_tech_digest COMPLETED_ATTEMPT ...",
           "python -B -m tickmark.t4_tech_cache ETF_INDEX original|compact|certify [--profile PROFILE --serial STORAGE --attempts A B]",
           "python -B -m tickmark.t4_tech_fund_run ETF_INDEX PROFILE CACHE_RECEIPT batch --workers N [--resume] [--check]",
           "python -B -m tickmark.t4_tech_fund_run ETF_INDEX PROFILE CACHE_RECEIPT etf_SYMBOL PHASE",
           "python -B -m tickmark.t4_tech_fund_report instruments|supplement ETF_INDEX PROFILE CACHE_RECEIPT [--verify]",
           "python -B -m tools.t4_tech_full stocks|instruments INDEX PROFILE_SHA256 --serial STORAGE_SHA256 --workers N [--resume] [--check]"],
    "T5": ["t5-gam --benchmark SHA256"],
    "T1": ["--historical-replay --market-state --historical-snapshot SNAPSHOT"],
    "T2": ["--historical-replay --industry-observation",
           "--historical-replay --sector-structure --observation-run RUN",
           "python -B -m tickmark.t2_tech_aligned run --snapshot ID --members ID --early ID",
           "python -B -m tickmark.t2_tech_vtwo run --base-run ID"],
    "T3": ["--historical-replay --challenger", "--historical-replay --ranking-study",
           "--historical-replay --nomination-review", "python -B -m tickmark.t3_downside train",
           "python -B -m tickmark.t3_sector_inputs --reference SHA256",
           "python -B -m tickmark.t3_sector_train --reference SHA256",
           "python -B -m tickmark.t3_sector_evaluate --reference SHA256",
           "python -B -m tools.t3_sector_delivery",
           "python -B -m tickmark.t3_sector_continuity --reference SHA256 --delivery SHA256",
           "python -B -m tickmark.t3_sector_evaluate --reference SHA256 --delivery SHA256",
           "python -B -m tickmark.t3_sector_a2 --reference SHA256 --delivery SHA256 --equations FILE",
           "python -B -m tools.t3_fund_archive QUARTER [QUARTER ...]",
           "python -B -m tools.t3_fund_holdings QUARTER [QUARTER ...]",
           "python -B -m tools.t3_filing_index YEAR [YEAR ...]",
           "python -B -m tickmark t3-hierarchy status --parent SHA256 --delivery SHA256",
           "python -B -m tickmark t3-hierarchy run --parent SHA256 --delivery SHA256",
           "python -B -m tickmark.t3_cash_supply",
           "python -B -m tickmark.t3_cash_study prepare --cash-evidence SHA256",
           "python -B -m tickmark.t3_core_industry --cash-evidence SHA256",
           "python -B -m tools.t3_action_links LOCATOR_SHA256 REFERENCES_SHA256 SECURITY_SHA256",
           "python -B -m tools.t3_core_evidence CASH_SUPPLEMENT_SHA256 SCHEDULE_SUPPLEMENT_SHA256",
           "python -B -m tickmark.t3_cash_study train --cash-evidence SHA256",
           "python -B -m tickmark.t3_cash_study verify --cash-evidence SHA256",
           "python -B -m tickmark.t3_cash_study evaluate --cash-evidence SHA256",
           "python -B -m tickmark t3-hierarchy status --cash-evidence SHA256",
           "python -B -m tickmark t3-hierarchy run --cash-evidence SHA256",
           "python -B -m tickmark t3-long status --cash-supplement SHA256 --industry SHA256 --early SHA256",
           "python -B -m tickmark t3-long run --cash-supplement SHA256 --industry SHA256 --early SHA256",
           "python -B -m tickmark t3-long verify --cash-supplement SHA256 --industry SHA256 --early SHA256"],
}


def component(target):
    """Expose the current role and operator entry alongside the model specification."""
    spec = describe(target)
    if target in ("T1", "T2"):
        from . import t12_backtest
        spec["backtest_preset"] = t12_backtest.describe()
    if target == "T4":
        from . import t4_backtest
        spec["backtest_preset"] = t4_backtest.describe()
        from . import t4_wide as wide, t4_wide_context as daily_context
        from . import t4_wide_classic as classic, t4_wide_two as two, t4_wide_four as four
        from . import t4_wide_backward as backward, t4_wide_candidates as r2, t4_wide_final as full
        from copy import deepcopy
        spec["industry_retrain"] = deepcopy(dict(
            name=wide.NAME, protocol=wide.PROTOCOL, industries=list(wide.SECTORS), final108=full.RULE,
            families={group: module.protocol(group)
                      for module, groups in ((classic, ("legacy", "paired", "window")),
                            (two, ("intraday", "pilot15")), (daily_context, ("context",)),
                            (four, four.SETTINGS), (backward, backward.SPACING),
                            (r2, ("candidates",))) for group in groups}))
        from . import t4_tech_inputs as groups, t4_tech_clock as trading
        spec["technology_retrain"] = deepcopy(dict(
            name=trading.NAME, parent=groups.PARENT, themes=groups.LABELS,
            protocol=trading.protocol(wide.PROTOCOL), archived_clock=groups.NAME,
            plan=dict(groups.PLAN, incremental="same plans and same earlier release against the matched parent"),
            families=list(groups.book.GROUPS),
            current_entry="tickmark.t4_tech_open",
            execution="simulated regular orders only, no emergency or account deployment",
            inference="per-minute within a plan, never earlier than the plan's own release and execution limits"))
        from . import t4_tech_universe as expanded, t4_tech_stock as stocks
        spec["opening_retrain"] = deepcopy(dict(
            name=expanded.NAME, plan=expanded.PLAN, active_clock=trading.POLICY,
            parent=groups.PARENT, sectors=list(wide.SECTORS), themes=groups.LABELS,
            portfolios="27 historical fund holdings intersected with the eligible 13F names, including cross-industry holdings",
            instruments="27 ETF price paths fitted separately by security, without a 13F rank filter",
            individual=stocks.protocol(stocks.GROUP),
            families={name: spec["industry_retrain"]["families"][name] for name in expanded.FAMILIES},
            additional_families=list(expanded.FAMILIES[len(groups.book.GROUPS):]),
            terminal=full.RULE, entry="tools.t4_tech_full",
            performance="certify the timing and storage profiles independently. Refuse different clocks and unverified kernels.",
            measurement=dict(kernels="tickmark.t4_tech_perf", persistence=["tickmark.t4_tech_store", "tickmark.t4_tech_binary"],
                             exactness=["tickmark.t4_tech_gram", "tickmark.t4_tech_bins"],
                             combined="tickmark.t4_tech_speed", report="tickmark.t4_tech_cost_report",
                             application="tickmark.t4_tech_application",
                             stock_efficiency=dict(measure="tickmark.t4_tech_runtime_perf", entry="tickmark.t4_tech_runtime_run",
                                 cohort="tickmark.t4_tech_runtime_scope", proof="tickmark.t4_tech_runtime_report",
                                 full_fold="tickmark.t4_tech_runtime_fold",
                                 rounds=[13,14,15,16,17], adoption="previously untouched groups in the registered stock universe only"),
                             compute_budget=dict(measure="tickmark.t4_tech_compute", comparison="tickmark.t4_tech_effort",
                                 application="tickmark.t4_tech_dispatch", budget=list(range(18,28)),
                                 nodes="tickmark.t4_tech_tree_audit", earlier_comparison="tickmark.t4_tech_plain",
                                 continuation="tickmark.t4_tech_continuation", mask_audit="tickmark.t4_tech_r25",
                                 packet_audit="tickmark.t4_tech_r26", stock_resume="tickmark.t4_tech_handoff",
                                 prune_audit="tickmark.t4_tech_r27", proof="tickmark.t4_tech_compute_report",
                                 extension=dict(steps=list(range(28,33)),entry="tickmark.t4_tech_rounds",
                                                proof="tickmark.t4_tech_rounds_report",
                                                phases=["smooth","paired","candidates"]),
                                 earlier_route="tickmark.t4_tech_pending",
                                 admission="explicit completed release after an approved matched fold, preserve every started subject and method"),
                             fund_lookback="tickmark.t4_tech_cache", certified_fund_entry="tickmark.t4_tech_fund_run",
                             instrument_results="tickmark.t4_tech_fund_report",
                             equity_results="tickmark.t4_tech_equity_report",
                             equity_pairs="tickmark.t4_tech_equity_pairs",
                             opening_summary="tickmark.t4_tech_overview",
                             scope="maintain existing core fit identities, certify sampled extensions and the combined stock and ETF profiles separately"),
            evidence=dict(supply="tickmark.t4_tech_supply", fixed_by_security="tickmark.t4_tech_cards",
                          fund_coverage="tickmark.t4_tech_fund_supply",
                          additional=dict(source="tools.t4_tech_alpaca", grid="tickmark.t4_tech_augmented",
                             comparison="tickmark.t4_tech_augmented_report", entry="tickmark.t4_tech_augmented_run"),
                          supplemental="tickmark.t4_tech_groups", same_order="tickmark.t4_tech_relative",
                          reader="tickmark.t4_tech_digest", first_fills="tickmark.t4_tech_fills",
                          restricted="full evidence in both scenarios, individual feature views require joint direct decisions across all six"),
            exclusions="previous start window cancelled. No test, brokerage or live risk-rule changes."))
    if target == "T3":
        from copy import deepcopy
        from . import t3_sector_plan as sector
        from . import t3_peer_groups
        spec["hierarchy"] = deepcopy(t3_peer_groups.PLAN)
        from . import t3_long
        spec["long_history"] = deepcopy(t3_long.describe())
        from . import t3_backtest_rules
        spec["backtest_preset"] = deepcopy(t3_backtest_rules.describe())
        from . import t3_core_expansion as expanded, t3_core_industry as industry
        spec["verified_core"] = deepcopy(dict(
            cash=expanded.coverage.cash.RULES, sectors=expanded.broad.PROTOCOL, industry_review=industry.RULE,
            themes=expanded.protocol(dict(study_themes=expanded.THEMES, anchors=t3_peer_groups.ANCHORS))))
        spec["industry_retrain"] = {
            "name": sector.NAME, "primary": list(sector.PRIMARY), "short_only": sector.SHORT,
            "scope": sector.RULES["scope"], "features": {
                "base": list(sector.BASE), "enhanced": list(sector.ENHANCED),
                "adapted": list(sector.ADAPTED),
                "industry": {s: list(sector.feature_names(s, "custom")) for s in sector.ACTIVE}},
            "arms": {s: sector.arms(s) for s in sector.ACTIVE},
            "parameters": deepcopy(sector.PARAMS), "eligibility": dict(sector.MINIMUM),
            "step": sector.BLOCK, "trade_rank": sector.RULES["trade_rank"],
            "train_rank": sector.RULES["train_rank"], "cutoff": sector.RULES["cutoff_exclusive"],
        }
    if target == "T5":
        from .t5_gam import METHOD, PARAMS
        spec["research_methods"] = {METHOD: {"params": PARAMS, "entry": _RESEARCH_ENTRIES["T5"][0],
                                             "comparators": ["shallow_gbr", "fixed_horizon_exit"]}}
    if target in ("T5", "T6", "T7", "T8"):
        from . import t4_routing, t7_review
        if target == "T5":
            spec["account_rules"] = [t7_review.OFF, t7_review.VALUE]
        if target == "T6":
            from . import t6_backtest
            spec["backtest_preset"] = t6_backtest.describe()
            spec["account_protection"] = dict(authorization="T7", triggers=["open", "intraday"],
                                              recovery="evidence before independent re-entry review")
        if target == "T7":
            spec["account_review"] = t7_review.rules({})
        if target == "T8":
            spec["timing_rules"] = [t4_routing.OPEN, *t4_routing.MODES]
            spec["holding_rules"] = [t7_review.OFF, t7_review.VALUE]
    if target in _ROLES:
        spec.update(role=_ROLES[target], active_component=True)
        if target in _RESEARCH_ENTRIES:
            spec["research_entry_options"] = list(_RESEARCH_ENTRIES[target])
    elif target == "T3_INTRADAY":
        spec.update(role="intraday correction of T3 on the same execution horizon", parent="T3")
    else:
        spec.update(active_component=False, legacy_identity=_LEGACY_TARGETS[target])
    return spec
