"""Run with python -B -m tickmark from the project root."""
import argparse
import json
import sys

from . import layout, pipeline, storage
from .resources import JobMeter


def _t5_command(command, *, historical_replay=False):
    from . import t5_data

    project = pipeline.LAYOUT
    synthetic = command == "acceptance"
    scope = "engineering" if synthetic else "development"
    root = layout.safe_child(project.data, "T5")
    if (not historical_replay and not layout.safe_child(root, t5_data.MANIFEST).is_file()
            and layout.safe_child(project.data, t5_data.MANIFEST).is_file()):
        root = project.data
    shared_root = None if synthetic or root == project.data else project.data
    meter = None if command == "status" else JobMeter()
    if synthetic:
        from . import t5_fixture
        version = storage.file_hash(t5_fixture.__file__)[:16]
        root = project.path("training", scope, "fixtures", "t5-" + version)
        storage.publish(root, lambda staging: t5_fixture.write_fixture(staging, count=t5_fixture.ACCEPTANCE_DAYS))
        layout.check_tree(root)

    accounting = None
    if historical_replay and not synthetic:
        from .t5_replay import simple_accounting
        accounting = simple_accounting()
    state = t5_data.preflight(root, cutoff=pipeline.CUTOFF, shared_root=shared_root,
                              historical_replay=historical_replay, required_accounting=accounting)
    kind = "synthetic" if synthetic else "real"
    if state["ready"] and state.get("kind") != kind:
        state.update(ready=False, status="wrong_delivery_kind" if synthetic else "waiting_for_real_data",
                     missing=[kind + " T5 delivery"])
    state.update(target="T5", data_root=str(root), scope=scope)
    if accounting is not None:
        state["planned_accounting"] = accounting
        if state["ready"]:
            report_path = project.path("results", scope, "t5", "preparation", state["version"], "coverage.json")
            if report_path.is_file():
                report = storage.read(report_path)
                if report["delivery_id"] != state["delivery_id"]:
                    raise ValueError("T5 preparation receipt references another delivery")
                state["sample_readiness"] = {
                    "fit_eligible_days": report["fit_eligible_days"],
                    "scorable_folds": sum(fold["can_score"] for fold in report["folds"]),
                    "receipt": str(report_path),
                }
                if state["sample_readiness"]["scorable_folds"] == 0:
                    state.update(ready=False, status="insufficient_t5_training_coverage",
                                 missing=["a historical fold with mature inputs and scoreable reviews"])
    if not synthetic and not state["ready"]:
        from .t5_oof import registration_status
        state["upstream_fit_registrations"] = registration_status(project, scope, cutoff=pipeline.CUTOFF,
                                                                  historical_replay=historical_replay)
        name = t5_data.HISTORICAL_MANIFEST if historical_replay else t5_data.MANIFEST
        exists = layout.safe_child(root, name).is_file()
        state["holding_tax_basis_delivery"] = {
            "status": "review_manifest_not_admitted" if exists else "no_frozen_review_delivery",
            "review_manifest": str(layout.safe_child(root, name)),
            "review_directory_present": layout.safe_child(root, "training-input", "t5_reviews").is_dir(),
            "delivery_owner": "T5",
        }
        if historical_replay:
            state["holding_tax_basis_delivery"]["portfolio_signal"] = "historical_t3_daily_equal_oof"
    if not synthetic and not state["ready"] and layout.safe_child(root, "calendar-reference.json").is_file():
        from .t5_publish import calendar_receipt
        clock = calendar_receipt(root)
        state["prepared_review_clock"] = {k: clock[k] for k in
                                          ("first_session", "last_session", "sessions", "calendar_matched")}
        coverage = layout.safe_child(root, "coverage-reference.json")
        if coverage.is_file():
            state["dual_frequency_coverage"] = storage.read(coverage)
    if command == "status" or not state["ready"]:
        return state, 0 if command == "status" else 2

    from . import t5
    cutoff = state["cutoff"]
    delivery_id = state["delivery_id"]

    def run_fit():
        return t5.fit(
            lambda: t5_data.iter_t5(root, cutoff=cutoff, delivery_id=delivery_id, shared_root=shared_root,
                                     historical_replay=historical_replay),
            project.scope("training", scope), project.scope("results", scope),
            delivery_id=delivery_id, cutoff=cutoff, upstream=state["upstream"],
            min_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
            resource_snapshot=meter.snapshot, historical_replay=historical_replay,
        )

    first = run_fit()
    if not synthetic:
        return {"status": "historical_replay_fit_complete" if historical_replay else "development_fit_complete",
                "target": "T5", "delivery_id": delivery_id, "evidence_mode": state["evidence_mode"],
                "label_version": state["label_version"], "cutoff": cutoff, "fit": first, "resources": meter.snapshot()}, 0
    paired = first["paired_review"]
    if (first["input_rows"] != 2 * t5_fixture.ACCEPTANCE_DAYS or
            min(paired["fitted_folds"], paired["scored_folds"], paired["paired_rows"]) <= 0):
        raise ValueError("T5 engineering fixture requires the full sample and paired out-of-fold predictions")
    repeated = run_fit()
    if (repeated["fit_count"] or repeated["incremental_bytes"] or
            any(first[k] != repeated[k] for k in ("run_id", "registered_fit", "paired_review"))):
        raise ValueError("Identical T5 engineering run changed its result or published duplicate payloads")
    receipt = project.path("results", scope, "t5", "acceptance.json")
    summary = {"status": "synthetic_acceptance_passed", "target": "T5", "kind": kind, "scope": scope,
               "real_training_started": False, "real_observation_rows": 0,
               "delivery_id": delivery_id, "run_id": first["run_id"], "registered_fit": first["registered_fit"],
               "input_rows": first["input_rows"], "paired_review": paired,
               "new_fits_this_call": first["fit_count"], "repeat_new_fits": repeated["fit_count"],
               "repeat_payload_bytes": repeated["incremental_bytes"], "resources": meter.snapshot()}
    storage.atomic_write(receipt, summary)
    return {**summary, "receipt": str(receipt)}, 0


def _t3_intraday_command(command):
    from . import t3_intraday
    project = pipeline.LAYOUT
    engineering = command == "acceptance"
    scope = "engineering" if engineering else "development"
    root = project.data
    minimum, width = pipeline.CONFIG["first_train_dates"], pipeline.CONFIG["fold_dates"]
    if engineering:
        from . import t3_intraday_fixture
        root = project.path("training", scope, "fixtures", "t3-intraday-v1-32")
        t3_intraday_fixture.write_fixture(root, decision_days=32)
        minimum, width = 4, 5
    state = t3_intraday.preflight(root, cutoff=pipeline.CUTOFF)
    expected = "synthetic" if engineering else "real"
    if state["ready"] and state.get("kind") != expected:
        state.update(ready=False, status="wrong_delivery_kind", missing=[expected + " T3 delivery"])
    state.update(target="T3_INTRADAY", data_root=str(root))
    if command == "status" or not state["ready"]:
        return state, 0 if command == "status" else 2
    meter = JobMeter()
    result = t3_intraday.fit(project, scope, root, meter, cutoff=pipeline.CUTOFF,
                             min_train_dates=minimum, fold_dates=width)
    if engineering and not (result["paired_oof_rows"] and result["base_runs"] and result["residual_runs"]):
        raise ValueError("Synthetic T3 intraday acceptance needs paired predictions and verified runs")
    return {**result, "resources": meter.snapshot()}, 0


def main():
    parser = argparse.ArgumentParser(description="Tou Tickmark Quant · development research CLI")
    cmd = parser.add_subparsers(dest="command", required=True)
    from . import account, methods, registry, t7_position
    targets = tuple(methods.REGISTRY)
    gam = cmd.add_parser("t5-gam", help="train the registered T5 paired GAM study on frozen development reviews")
    gam.add_argument("--benchmark", required=True, help="verified five-round engineering benchmark identity")
    gam.add_argument("--base-reference", help="reuse the exact base fit in a revised holding-price study")
    gap = cmd.add_parser("t6-gap", help="run the registered T6 daily overnight-gap development study")
    gap.add_argument("action", choices=("status", "acceptance", "train"))
    lines = cmd.add_parser("t6-lines", help="show five-session long stop-loss and take-profit prices")
    lines.add_argument("--asset", required=True, help="13F permanent security ID (CUSIP)")
    lines.add_argument("--date", required=True, help="historical decision date (YYYY-MM-DD)")
    status = cmd.add_parser("status", help="inspect real delivery metadata without reading market rows")
    status.add_argument("--target", choices=targets, default="T3")
    acceptance_parser = cmd.add_parser("acceptance", help="verify the engineering path on a synthetic delivery")
    acceptance_parser.add_argument("--target", choices=tuple(t for t in targets if t != "T2"), default="T3")
    train = cmd.add_parser("train", help="fit the selected target on admitted real development partitions")
    train.add_argument("--target", choices=targets, default="T3")
    for action in (status, train, acceptance_parser):
        action.add_argument("--t6-calibration", action="store_true", help="train or check the T6 additive quantile calibration")
        action.add_argument("--t6-tree-reference", help="reuse existing paired T6 daily-tree fold predictions")
    for action in (status, train):
        action.add_argument("--historical-replay", action="store_true",
                               help="use separately frozen historical bar assumptions for this target")
        action.add_argument("--historical-snapshot", help="reuse the exact frozen T1 historical feature panel")
        action.add_argument("--historical-delivery", help="select a frozen T3 daily historical input delivery ID")
        action.add_argument("--t2-historical-label-index", help="use a versioned historical T2 label index filename")
    for action in (status, train):
        action.add_argument("--t7-hierarchy", action="store_true", help="fit or check the five-round T7 allocation study")
        action.add_argument("--t7-split", action="store_true", help="fit or check the fixed-transfer T7 split study")
        action.add_argument("--t7-defense", action="store_true", help="fit or check the three-round T7 defensive action study")
        action.add_argument("--market-state", action="store_true", help="T1 historical market environment")
        action.add_argument("--t6-five-rounds", action="store_true",
                            help="run T6 on the expanded vintage with five nested optimization rounds")
        action.add_argument("--expanded-input", action="store_true",
                            help="use expanded historical T3 intraday sources")
        action.add_argument("--nomination-review", action="store_true",
                            help="evaluate T3 three-model nominations and the weakest-strength substitution")
        action.add_argument("--latest-challenges", action="store_true",
                            help="fit the scoped T3 GAM, industrial and consumer challengers")
        action.add_argument("--direction-study", action="store_true",
                            help="fit separate T3 industry direction and relative-return models")
        action.add_argument("--ranking-study", action="store_true",
                            help="run the T3 residual-momentum, 13F consensus and pairwise ranking study")
        action.add_argument("--challenger", action="store_true",
                            help="run the expanded historical T3 model and industry-feature comparison")
        action.add_argument("--industry-observation", action="store_true", help="T2 historical ETF state, relations and leading indicators")
        action.add_argument("--tech-subsectors", action="store_true",
                            help="train T2 industry observation on the archived technology subsector cohort")
        action.add_argument("--sector-structure", action="store_true", help="T2 industry clusters and dynamic correlations")
        action.add_argument("--observation-run", help="frozen industry observation run used as the T2 comparator")
        action.add_argument("--state-refresh-run", help="optional T2 member-state update bound to that observation run")
        action.add_argument("--legacy-etf-daily-bridge", action="store_true", help="recheck legacy ETF Ridge on long daily history")
        action.add_argument("--pool-sector", action="store_true", help="historical T2 pool-relative development variant")
        action.add_argument("--t2-etf-run", help="frozen T2 ETF OOF run to compare")
        action.add_argument("--t3-run", help="frozen T3 daily OOF run shared across portfolios")
    from . import t3_long
    t3_long.register(cmd)
    from . import t12_backtest, t3_backtest, t4_backtest, t6_backtest
    t12_backtest.register(cmd)
    t3_backtest.register(cmd)
    t4_backtest.register(cmd)
    t6_backtest.register(cmd)
    peer = cmd.add_parser("t3-hierarchy", help="T3 historical sector, ETF peer group and stock ranking study")
    peer.add_argument("action", choices=("status", "train", "evaluate", "run"))
    source = peer.add_mutually_exclusive_group(required=True)
    source.add_argument("--cash-evidence", help="verified DATA cash delivery and same-version sector refit")
    source.add_argument("--parent", help="published technology continuity fit SHA256")
    peer.add_argument("--delivery", help="T3 historical industry evidence SHA256, only with --parent")
    catalog = cmd.add_parser("registry", help="show component roles, registered methods and entry points")
    selection = catalog.add_mutually_exclusive_group()
    selection.add_argument("--target", choices=targets, default="T4")
    selection.add_argument("--all", dest="all_components", action="store_true", help="show the eight current components")
    position = cmd.add_parser("replay-position", help="replay one published T7 allocation through the shared account")
    position.add_argument("--scope", choices=("engineering", "development"), required=True)
    position.add_argument("--execution-inputs", required=True, help="frozen execution bundle identity")
    position.add_argument("--position-run", required=True, help="published T7 run identity")
    position.add_argument("--account-id", required=True)
    position.add_argument("--variant", choices=t7_position.VARIANTS, required=True)
    position.add_argument("--cost", choices=tuple(t7_position.POSITION_COSTS), required=True)
    position.add_argument("--execution-model", choices=account.EXECUTION_MODELS, default=account.VOLUME_CAPPED,
                          help="price_only assumes uncapped fills at the quote subject to the frozen order limits")
    formal = cmd.add_parser("t8-formal-preflight", help="validate the explicitly named T8 formal registration metadata")
    formal.add_argument("--registration")
    formal.add_argument("--registration-sha256")
    reuse = cmd.add_parser("evaluate", help="load existing out-of-fold predictions, without fitting")
    reuse.add_argument("--scope", choices=["engineering", "development"], default="development")
    reuse.add_argument("--weight-a", type=float, default=0.5)
    for action in (train, acceptance_parser):
        action.add_argument("--mean-anchored", action=argparse.BooleanOptionalAction, default=None,
                            help="include the exploratory T1 residual correction (default for T1)")
    args = parser.parse_args()
    if args.command == "t12-backtest":
        return t12_backtest.execute(pipeline.LAYOUT, args), 0
    if args.command == "t3-backtest":
        return t3_backtest.execute(pipeline.LAYOUT, args), 0
    if args.command == "t6-backtest":
        return t6_backtest.execute(pipeline.LAYOUT, args), 0
    if args.command == "t4-backtest":
        return t4_backtest.execute(pipeline.LAYOUT, args), 0
    if args.command == "t3-long":
        return t3_long.execute(pipeline.LAYOUT, args), 0
    if args.command == "t3-hierarchy":
        if bool(args.parent) != bool(args.delivery):
            parser.error("--parent and --delivery must be supplied together, separately from --cash-evidence")
        if args.cash_evidence is not None:
            from . import t3_core_expansion
            return t3_core_expansion.execute(pipeline.LAYOUT, args.cash_evidence, args.action), 0
        from . import t3_hierarchy
        return t3_hierarchy.execute(args.action, args.parent, args.delivery), 0
    historical_delivery = getattr(args, "historical_delivery", None)
    if historical_delivery is not None and (args.target != "T3" or not args.historical_replay or any((
            args.latest_challenges, args.direction_study, args.nomination_review, args.ranking_study,
            args.challenger, args.expanded_input))):
        parser.error("--historical-delivery requires standard T3 daily historical replay")
    label_index = getattr(args, "t2_historical_label_index", None)
    if label_index is not None and (args.target != "T2" or not args.historical_replay or any(
            (args.industry_observation, args.sector_structure, args.legacy_etf_daily_bridge, args.pool_sector))):
        parser.error("--t2-historical-label-index requires the standard T2 historical replay")
    if args.command == "t5-gam":
        from . import t5_gam_study
        return t5_gam_study.run(args.benchmark, args.base_reference), 0
    if args.command == "t6-gap":
        from . import t6_gap
        return t6_gap.command(args.action)
    if args.command == "t6-lines":
        from . import t6_lines
        return t6_lines.command(args.asset, args.date)
    if getattr(args, "t6_calibration", False):
        if args.target != "T6" or getattr(args, "t6_five_rounds", False):
            parser.error("--t6-calibration requires a standalone --target T6 action")
    elif getattr(args, "t6_tree_reference", None):
        parser.error("--t6-tree-reference requires --t6-calibration")
    tech_subsectors = getattr(args, "tech_subsectors", False)
    if tech_subsectors and (args.target != "T2" or not args.historical_replay or not args.industry_observation):
        parser.error("--tech-subsectors requires T2 historical industry observation")
    if args.command == "t8-formal-preflight":
        from . import t8_formal
        return t8_formal.preflight(pipeline.LAYOUT, args.registration, args.registration_sha256), 0
    if args.command == "replay-position":
        return pipeline.evaluate_position(scope_name=args.scope, execution_inputs=args.execution_inputs,
                                          run_id=args.position_run, account_id=args.account_id,
                                          variant=args.variant, scenario=args.cost,
                                          execution_model=args.execution_model), 0
    if getattr(args, "market_state", False):
        if (args.target != "T1" or not args.historical_replay or not args.historical_snapshot
                or any(getattr(args, flag, False) for flag in (
                    "ranking_study", "nomination_review", "expanded_input", "challenger", "industry_observation",
                    "sector_structure", "observation_run", "state_refresh_run", "legacy_etf_daily_bridge",
                    "pool_sector", "t2_etf_run", "t3_run")) or getattr(args, "mean_anchored", None) is not None):
            parser.error("--market-state requires T1 historical replay with a frozen snapshot")
        from . import t1_market, t1_market_data
        if args.command == "status":
            return t1_market_data.preflight(pipeline.LAYOUT, pipeline.CONFIG, args.historical_snapshot), 0
        return t1_market.train(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), snapshot=args.historical_snapshot)
    if getattr(args, "latest_challenges", False):
        if (args.target != "T3" or not args.historical_replay or args.ranking_study
                or args.direction_study or args.challenger or args.expanded_input
                or args.pool_sector or args.nomination_review):
            parser.error("--latest-challenges requires T3 historical replay")
        from . import t3_latest_challenges
        if args.command == "status":
            return t3_latest_challenges.status(pipeline.LAYOUT, pipeline.CUTOFF), 0
        return t3_latest_challenges.run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter()), 0
    if getattr(args, "direction_study", False):
        if (args.target != "T3" or not args.historical_replay or args.ranking_study
                or args.challenger or args.expanded_input or args.pool_sector or args.nomination_review):
            parser.error("--direction-study requires T3 historical replay")
        from . import t3_direction
        if args.command == "status":
            return t3_direction.status(pipeline.LAYOUT, pipeline.CUTOFF), 0
        return t3_direction.run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter()), 0
    if getattr(args, "nomination_review", False):
        if (args.target != "T3" or not args.historical_replay or args.ranking_study
                or args.challenger or args.expanded_input or args.pool_sector):
            parser.error("--nomination-review requires T3 historical replay")
        from . import t3_nomination
        if args.command == "status":
            return t3_nomination.status(pipeline.LAYOUT, pipeline.CUTOFF), 0
        return t3_nomination.run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter()), 0
    if getattr(args, "ranking_study", False):
        if (args.target != "T3" or not args.historical_replay
                or args.challenger or args.expanded_input or args.pool_sector):
            parser.error("--ranking-study requires T3 historical replay")
        from . import t3_rank_study
        if args.command == "status":
            return t3_rank_study.status(pipeline.LAYOUT, pipeline.CUTOFF), 0
        result = t3_rank_study.train(pipeline.LAYOUT, pipeline.CONFIG, JobMeter())
        return result, 0 if result["status"] == "complete" else 2
    if getattr(args, "expanded_input", False):
        if args.target != "T3_INTRADAY" or not args.historical_replay or args.challenger or args.pool_sector:
            parser.error("--expanded-input requires historical T3_INTRADAY")
        from . import t3_intraday
        project = pipeline.LAYOUT
        if args.command == "status":
            return t3_intraday.historical_preflight(project.data, cutoff=pipeline.CUTOFF, expanded=True), 0
        return t3_intraday.fit_historical(
            project, project.data, JobMeter(), cutoff=pipeline.CUTOFF,
            min_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
            expanded=True,
        ), 0
    if getattr(args, "challenger", False):
        if args.target != "T3" or not args.historical_replay or args.pool_sector:
            parser.error("--challenger requires T3 historical replay")
        from . import t3_challenger
        if args.command == "status":
            return t3_challenger.status(pipeline.LAYOUT, pipeline.CUTOFF), 0
        return t3_challenger.train(pipeline.LAYOUT, pipeline.CONFIG, JobMeter()), 0
    if getattr(args, "sector_structure", False):
        if (args.target != "T2" or not args.historical_replay or not args.observation_run
                or args.industry_observation or args.legacy_etf_daily_bridge or args.pool_sector
                or args.t2_etf_run or args.t3_run):
            parser.error("--sector-structure requires T2 historical replay and --observation-run")
        from . import t2_structure

        binding = {"snapshot": getattr(args, "historical_snapshot", None),
                   "base_run": args.observation_run, "refresh_run": args.state_refresh_run}
        if args.command == "status":
            return t2_structure.status(pipeline.LAYOUT, pipeline.CONFIG, **binding), 0
        return t2_structure.train(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), **binding)
    if getattr(args, "observation_run", None) or getattr(args, "state_refresh_run", None):
        parser.error("Observation and state refresh identities require --sector-structure")
    observation = getattr(args, "industry_observation", False)
    bridge = getattr(args, "legacy_etf_daily_bridge", False)
    if observation or bridge:
        if (args.target != "T2" or not args.historical_replay or args.pool_sector
                or args.t3_run or (observation and (bridge or args.t2_etf_run))):
            parser.error("Choose one T2 historical observation or daily bridge. Only the bridge accepts --t2-etf-run")
        from . import t2_etf

        binding = {"snapshot": getattr(args, "historical_snapshot", None)}
        if bridge:
            from . import t2_etf_legacy

            binding["legacy_etf_run"] = args.t2_etf_run
            if args.command == "status":
                return t2_etf_legacy.preflight(pipeline.LAYOUT, pipeline.CONFIG, **binding), 0
            return t2_etf_legacy.run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), **binding)
        binding["tech_subsectors"] = tech_subsectors
        if args.command == "status":
            return t2_etf.preflight(pipeline.LAYOUT, pipeline.CONFIG, **binding), 0
        return t2_etf.train(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), **binding)
    if getattr(args, "pool_sector", False):
        if args.target != "T2" or not args.historical_replay or not args.t2_etf_run or not args.t3_run:
            parser.error("--pool-sector requires T2 historical replay plus --t2-etf-run and --t3-run")
        from . import t2_pool
        binding = dict(t2_etf_run=args.t2_etf_run, t3_run=args.t3_run,
                       snapshot=getattr(args, "historical_snapshot", None))
        if args.command == "status":
            return t2_pool.preflight(pipeline.LAYOUT, pipeline.CONFIG, **binding), 0
        return t2_pool.train(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), **binding)
    if getattr(args, "t2_etf_run", None) or getattr(args, "t3_run", None):
        parser.error("--t2-etf-run and --t3-run require --pool-sector")
    if getattr(args, "mean_anchored", None) is not None and args.target != "T1":
        parser.error("--mean-anchored requires T1")
    if getattr(args, "historical_snapshot", None) and (args.target not in ("T1", "T2") or not args.historical_replay):
        parser.error("--historical-snapshot requires T1 or T2 historical training")
    if getattr(args, "historical_replay", False) and args.target not in ("T3", "T3_INTRADAY", "T1", "T2", "T4", "T5"):
        parser.error("Historical replay is unavailable for the selected target")
    if getattr(args, "historical_replay", False) and args.target in ("T3", "T3_INTRADAY"):
        from . import t3_history, t3_intraday
        project = pipeline.LAYOUT
        if args.command == "status":
            try:
                if historical_delivery is None:
                    delivery = t3_history.identity(project.data, pipeline.CUTOFF)
                else:
                    loaded = t3_history.load(project.data, pipeline.CUTOFF, delivery_id=historical_delivery)
                    delivery = loaded[0]["version"]
            except (OSError, KeyError, ValueError) as exc:
                return {"ready": False, "target": args.target, "missing": [str(exc)]}, 0
            return {"daily_input_frozen": True, "target": args.target, "daily_delivery_id": delivery}, 0
        meter = JobMeter()
        run = t3_history.fit if args.target == "T3" else t3_intraday.fit_historical
        delivery_options = {} if historical_delivery is None else {"delivery_id": historical_delivery}
        result = run(project, project.data, meter, cutoff=pipeline.CUTOFF,
                     min_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
                     **delivery_options)
        if args.target == "T3":
            from . import t3_final
            oof = project.path("training", "development", "t3", "historical", "models", "runs", result["run_id"])
            result["final_refit"] = t3_final.refit_daily(project, project.data, meter, run_dir=oof,
                                                       cutoff=pipeline.CUTOFF, **delivery_options)
            result["resources"] = meter.snapshot()
        return result, 0
    if args.command in ("train", "status", "acceptance") and args.target == "T3_INTRADAY":
        return _t3_intraday_command(args.command)
    if args.command in ("status", "train") and args.target == "T2":
        from . import t2_training
        if args.command == "status":
            if args.historical_replay:
                from . import t2_history
                return t2_history.preflight(pipeline.LAYOUT, pipeline.CUTOFF, args.historical_snapshot,
                                            label_index=label_index), 0
            return t2_training._state(pipeline.LAYOUT, "development", pipeline.CONFIG)[1], 0
        return t2_training.train(pipeline.LAYOUT, "development", pipeline.CONFIG, JobMeter(),
                                 historical=args.historical_replay, snapshot=args.historical_snapshot,
                                 label_index=label_index)
    if getattr(args, "t7_split", False):
        if args.target != "T7" or args.t7_hierarchy or args.t7_defense:
            parser.error("--t7-split requires --target T7 and excludes other T7 study options")
        from . import t7_split
        return t7_split.command(args.command)
    if getattr(args, "t7_defense", False):
        if args.target != "T7" or args.t7_hierarchy:
            parser.error("--t7-defense requires --target T7 and excludes --t7-hierarchy")
        from . import t7_defense
        return t7_defense.command(args.command)
    if getattr(args, "t7_hierarchy", False):
        if args.target != "T7":
            parser.error("--t7-hierarchy requires --target T7")
        from . import t7_hierarchy
        return t7_hierarchy.command(args.command)
    if args.command in ("status", "train", "acceptance"):
        if args.target == "T7":
            from . import t7_position
            return t7_position.command(args.command)
        if args.target == "T8":
            from . import t8_portfolio
            return t8_portfolio.command(args.command)
        if args.target == "T7_CAPACITY":
            from . import t7
            result, code = t7.command(args.command)
            return {**result, "target": args.target, "historical_target": "T7", "legacy": True}, code
        if args.target in ("T8_ACTION_V3", "T8_CAPACITY_V2"):
            from . import t8
            result, code = t8.command(args.command, legacy=args.target == "T8_CAPACITY_V2")
            return {**result, "target": args.target, "historical_target": "T8", "legacy": True}, code
    if args.command in ("status", "train", "acceptance") and args.target == "T6":
        from . import t6
        if getattr(args, "t6_calibration", False):
            from . import t6_calibration_run
            return t6_calibration_run.command(args.command, tree_reference=args.t6_tree_reference)
        if getattr(args, "t6_five_rounds", False):
            from . import t6_study
            return t6_study.command(args.command)
        return t6.command(args.command)
    if args.command in ("status", "train", "acceptance") and args.target == "T1":
        from . import t1
        return t1.dispatch(args.command, historical_replay=getattr(args, "historical_replay", False),
                           historical_snapshot=getattr(args, "historical_snapshot", None),
                            mean_anchored=getattr(args, "mean_anchored", None) is not False)
    if args.command in ("status", "train", "acceptance") and args.target == "T4":
        from . import t4
        return t4.execute(args.command, historical_replay=getattr(args, "historical_replay", False))
    if args.command in ("status", "train", "acceptance") and args.target == "T5":
        return _t5_command(args.command, historical_replay=getattr(args, "historical_replay", False))
    if args.command == "registry":
        # Keep planned studies out of registry.describe() and the file hashes of existing fits.
        def public_entry(target):
            spec = registry.component(target)
            if target == "T5":
                from . import t5_train_plan
                spec["training_plan"] = {
                    "id": "T5-V4", "status": "development",
                    "development": dict(t5_train_plan.public(),
                        entry="python -B -m tickmark.t5_train --gbr-workers 4",
                        verifier=t5_train_plan.VERIFY, event_clock="t5-simple-event-asof-v2",
                        policy_preflight="python -B -m tickmark.t5_train_speed scenario A B C",
                        policy_performance="python -B -m tickmark.t5_r2_bench scenario A B C",
                        policy_entry="python -B -m tickmark.t5_r2 --gbr-workers 4 --workers 2"),
                    "contract": "docs/target-contracts.md#t5-v4",
                    "purpose": "value existing shares and recommend remaining quantity to T7",
                    "historical_control": "hold vs sell now, next session same clock, after tax USD",
                    "comparators": {"M582": "fixed_horizon_exit", "M096": "t5_penalized_gam",
                                    "M228": "shallow_gbr"},
                    "proposed_estimators": {
                        "M081": "elastic net", "M095": "quantile regression",
                        "M634": "shared slopes with shrunk industry intercepts",
                        "value": ["historical_mean", "holding_state_gam"],
                        "risk": ["loss_probability", "downside_second_moment",
                                 "adverse_path", "mature_oof_squared_error"],
                    },
                    "remaining_fractions": [[0, 1], [0, 0.5, 1], [0, 0.25, 0.5, 0.75, 1]],
                    "b_nav_fractions": t5_train_plan.BS,
                    "routes": {
                        "T5-V4-A": "control: fixed b, selected fixed b and calibrated fixed b",
                        "T5-V4-B": "candidate: state-dependent b, shallow policy tree first",
                        "T5-V4-C": "candidate: direct remaining fraction, shallow policy tree first",
                        "T5-V4-D": "conditional: quantity-specific value and downside regression",
                    },
                    "stages": ["R1 paired value and risk", "R2 matched-risk policy comparison",
                               "R3 wait and sequential exits", "R4 marginal portfolio contribution"],
                }
            return spec

        if args.all_components:
            from . import labels
            return {target: public_entry(target) for target in labels.TARGETS}, 0
        return public_entry(args.target), 0
    if args.command == "status":
        return pipeline.status(), 0
    meter = JobMeter()
    if args.command == "evaluate":
        ref_file = pipeline.LAYOUT.path("training", args.scope, "last_fit.json")
        if not ref_file.is_file():
            outcome = {"status": "no_saved_fit", "scope": args.scope}
            if args.scope == "engineering":
                # Historical receipts keep their original paths and are not new research evidence.
                outcome["legacy_receipt_location"] = str(pipeline.ROOT / "var" / "engineering" / "acceptance.json")
            return outcome, 2
        reference = storage.read(ref_file)
        if reference.get("scope") != args.scope:
            raise ValueError("Saved fit belongs to another scope")
        return pipeline.evaluate(reference, meter, fixed_weight=args.weight_a), 0
    acceptance = args.command == "acceptance"
    if acceptance:
        from . import fixture
        scope = "engineering"
        version = storage.file_hash(fixture.__file__)[:16]
        root = pipeline.LAYOUT.path("training", scope, "fixtures", version)
        if not storage.publish(root, fixture.write_fixture):
            layout.check_tree(root)
            if not (root / fixture.MANIFEST).is_file():
                raise ValueError("Published fixture is missing its delivery manifest")
            fixture.write_fixture(root)  # Validate the published fixture version before reuse.
    else:
        current = pipeline.status()
        if not current["ready"]:
            return current, 2
        scope = "development"
        root = pipeline.LAYOUT.data
    fitted = pipeline.fit(scope, root, meter)
    checked = pipeline.evaluate(fitted["reference"], meter)
    if checked["common_rows"] <= 0:
        raise ValueError("Both methods must produce comparable out-of-fold predictions")
    if not acceptance:
        status = "development_fit_complete_account_data_pending" if checked["accounts_unavailable"] else "development_run_complete"
        return {"status": status, "fit": fitted, "evaluation": checked}, 0

    if checked["accounts_unavailable"]:
        raise ValueError("The synthetic fixture must cover all benchmark and strategy accounts")
    report = storage.read(checked["report"])
    for scenario, entries in report["accounts"].items():
        if set(entries) != {"A", "B", "equal", "learned", "SPY", "QQQ"}:
            raise ValueError(f"Incomplete fixture comparison for {scenario}")
        if not all(entry["metrics"]["replay_verified"] for entry in entries.values()):
            raise ValueError("Account journal replay verification failed")
    if not all(case and case["normal_cost_account_traces"] for case in report["prediction"]["examples"].values()):
        raise ValueError("Fixture is missing better or worse examples with account traces")
    # This is the same public evaluation path, using saved predictions after fitting.
    resumed = pipeline.fit(scope, root, meter, block_size=11)
    if resumed["reference"] != fitted["reference"] or resumed["fit_count"] != 0:
        raise RuntimeError("Changing chunk size or resuming changed the fitted run or market inputs")
    if resumed["incremental_bytes"] != 0:
        raise RuntimeError("Identical fit published duplicate model, prediction or execution payloads")
    repeated = pipeline.evaluate(resumed["reference"], meter)
    if (repeated["report"] != checked["report"] or repeated["fit_count"] != 0 or
            repeated["new_replays"] != 0 or repeated["incremental_bytes"] != 0):
        raise RuntimeError("Identical evaluation published duplicate results or analysis")
    changed = pipeline.evaluate(resumed["reference"], meter, fixed_weight=0.25)
    if changed["study_classification"] != "exploratory_development":
        raise RuntimeError("A post-hoc weight was reported as an original comparison")
    weights = report["combination"]["weights"]
    for fold in weights:
        if (fold["informative_oof_dates"] < fold["minimum_oof_dates"] and
                (fold["weight_a"] != 0.5 or not fold["fallback_equal"])):
            raise RuntimeError("Learned weight used insufficient historical dates")
        if fold["mature_oof_through"] and fold["mature_oof_through"] >= fold["start"]:
            raise RuntimeError("Weight history overlaps its evaluation fold")
    if checked["fit_count"] or changed["fit_count"]:
        raise RuntimeError("A fusion requested new base fits")
    changed_report = storage.read(changed["report"])
    for costs, entries in report["accounts"].items():
        for name in ("A", "B", "learned", "SPY", "QQQ"):
            if entries[name]["artifact"] != changed_report["accounts"][costs][name]["artifact"]:
                raise RuntimeError("Fixed-weight change invalidated independent accounts")
        for name, entry in report["fixed_sector_budgets"][costs]["accounts"].items():
            if name != "equal" and entry["artifact"] != changed_report["fixed_sector_budgets"][costs]["accounts"][name]["artifact"]:
                raise RuntimeError("Fixed-weight change invalidated independent sector-budget accounts")
    from pathlib import Path
    base_receipts = [storage.read(p) for p in Path(fitted["run_dir"]).glob("*/fold-*/receipt.json")]
    fitted_models = sum(r["fit_count"] for r in base_receipts)
    if fitted_models < 2 or any(r["status"] != "complete" for r in base_receipts):
        raise ValueError("Expected both validated, fitted base methods")
    out = {"status": "synthetic_acceptance_passed", "kind": "synthetic", "fit": fitted,
           "sample_rows": report["prediction"]["methods"]["A"]["full"]["universe_rows"],
           "published_base_fits": fitted_models,
           "equal_weight_evaluation": checked, "changed_weight_evaluation": changed,
           "chunk_and_resume_check": {"block_sizes": [32, 11], "same_inputs_and_run": True,
                                      "fit_count": resumed["fit_count"], "reused_fold_units": resumed["reused_folds"]},
           "research_controls": {"evaluation_folds_checked": len(weights),
                                 "posthoc_weight": changed["study_classification"],
                                 "independent_test_evidence": False,
                                 "primary_paired_dates": report["prediction"]["primary_stability"]["paired_dates"]},
           "storage_controls": {"identical_fit_payload_bytes": resumed["incremental_bytes"],
                                "identical_evaluation_payload_bytes": repeated["incremental_bytes"],
                                "identical_evaluation_new_replays": repeated["new_replays"],
                                "changed_weight_base_fits": changed["fit_count"]},
           "real_training_started": False, "real_data_rows_read": 0}
    storage.atomic_write(pipeline.LAYOUT.path("results", scope, "acceptance.json"), out)
    return out, 0


if __name__ == "__main__":
    try:
        result, code = main()
    except (ValueError, KeyError, OSError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=True), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2, ensure_ascii=True, default=str))
    sys.exit(code)
