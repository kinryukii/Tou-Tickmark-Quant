"""Ticket 004. Frozen T3 nominations -> T7 allocation -> scheduled, paired M4/T8 replay.

This development-only experiment uses existing OOF signals. The earlier T3-only
account preset and its volume requirement are never changed or reclassified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from . import (account, data, layout, pipeline, replay, storage, study, t3_backtest,
               t3_backtest_delivery as signals, t3_backtest_rules as rules, t7_position,
               t7_theory, t8_portfolio)
from .layout import safe_child

SCOPE = "development"
ACCOUNT = "theory-v1"
COSTS = ("zero", "normal")
BUDGET = "0.80"
NAMES = 2


def policy():
    # Explicit simple alternatives. No model trained on the evaluated period.
    return dict(budgets={n: "0.20" for n in rules.FUNDED}, equity_limit="0.90",
                direction_limit="0.25", shock="0.20", loss_limit="0.17",
                hold_sessions=5, stop_loss="0.10", cooldown=5, rebalance=False, max_grid=256)


def _protocol(project, key, supplemental=None, *, repair=False, day_quotes=None, minute_quotes=None):
    from . import t7_theory_prices as prices
    spec = storage.read(safe_child(t3_backtest.plan_root(project, key), "plan.json"))
    rc = storage.read(safe_child(signals.folder(project, key), "receipt.json"))
    limit = pipeline.CUTOFF
    # This is a consumer of the immutable signal release, not a new predictor.
    # Reject changed signal producers, but do not invalidate OOF due to a new ledger.
    src = t3_backtest.sources
    modules = [t3_backtest, rules, src, signals, src.projection, src.read, src.study, signals.metrics]
    if (storage.digest(spec) != key or spec["schema"] != t3_backtest.SCHEMA
            or storage.digest(spec["policy"]) != storage.digest(rules.policy()) or spec["policy"]["scope"] != SCOPE
            or spec["policy"]["formal_test"] is not False or spec["policy"]["live"] is not False
            or spec["implementation"][:len(modules)] != [storage.file_hash(m.__file__) for m in modules]
            or rc["scope"] != SCOPE or rc["plan"] != key or rc["cutoff_exclusive"] != limit
            or limit > data.HARD_STOP or spec["policy"]["cutoff_exclusive"] != limit
            or not rc["first"] <= rc["last"] < limit or rc["days"] != spec["inputs"]["oof_sessions"]
            or (rc["first"],rc["last"]) != (spec["inputs"]["first_clock"],spec["inputs"]["last_clock"])):
        raise ValueError("Frozen OOF identity, producer, cutoff or calendar mismatch")
    source = prices.provenance(project, limit, supplemental=supplemental, repair=repair,
                               day_quotes=day_quotes, minute_quotes=minute_quotes)
    if not source["start_day"] <= source["last_day"] < limit:
        raise ValueError("Supply is not bounded by the development cutoff")
    return dict(target="T7", operation="theory-v1-inputs", cutoff=limit, scope=SCOPE,
                exposure="previously_exposed_development", plan=key, signal=rc, price_source=source, supplemental=supplemental,
                initial_cash=pipeline.CONFIG["initial_cash_usd"], account=ACCOUNT, policy=policy(),
                budget=BUDGET, top=NAMES, t5=t7_theory.HOLDING, t6=t7_theory.STOP,
                t4=t8_portfolio.SIMPLE["T4"], comparison=list(t7_position.THEORY_VARIANTS),
                model=source["execution_model"], repair=repair, day_quotes=day_quotes, minute_quotes=minute_quotes,
                costs={k:t7_position.POSITION_COSTS[k] for k in COSTS},
                objective="minimize target deviation in USD plus reference friction, then turnover",
                eligibility="all four primary slates, no replacements for missing or nonpositive nominations",
                code=pipeline._implementation("t7_foundation","t7_theory_prices","t7_theory","t7_v1",
                         "t7_plan","t7_position","t7_review","pipeline","account","replay","t8_portfolio",
                         "t8_diagnostics","t3_rank_evaluation"))


def _requests(project, protocol):
    key = protocol["plan"]
    rc = signals.verify(project,key)
    if rc != protocol["signal"]:
        raise ValueError("Signal receipt changed after registration")
    path = safe_child(signals.folder(project,key), "decisions.jsonl")
    ruleset = rules.routes()
    days, rows, previous = 0, [], None
    span = protocol["price_source"]
    with path.open("rb") as f:
        for line in f:
            item = json.loads(line)
            at = item["as_of"]
            if not rc["first"] <= at <= rc["last"] or (previous is None and at != rc["first"]) or (
                    previous is not None and at <= previous):
                raise ValueError("Invalid decision chronology")
            days += 1
            previous = at
            if not span["start_day"] <= at[:10] <= span["last_day"]:
                continue
            groups = item["groups"]
            row = rules.targets(at, ruleset, groups, "candidate")
            selection = {}
            for group in rules.FUNDED:
                arm = groups[group]["arms"][ruleset[group]["accounts"]["candidate"]]
                chosen = arm["top"][:protocol["top"]]
                for asset, score in chosen:
                    if row["sectors"].get(asset) != group:
                        raise ValueError("Nomination outside the registered industry")
                    row["scores"][asset] = score
                selection[group] = dict(eligible=groups[group]["eligible"], scored=arm["scored"],
                                        ranked=[a for a,_ in chosen],
                                        positive=sum(v>0 for _,v in chosen), status=arm["status"])
            rows.append(dict(row, selection=selection, account_id=ACCOUNT, equity_budget=BUDGET))
    if days != rc["days"] or previous != rc["last"] or not rows:
        raise ValueError("Incomplete T3 registration or no common span")
    return rows


def _save(path, payload):
    """Publish an immutable file without replacing an existing active registration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(".pending-"+path.name+"-"+str(time.time_ns()))
        with tmp.open("xb") as f:
            f.write(payload)
        tmp.rename(path)  # Windows rename refuses an existing destination
    if storage.file_hash(path) != hashlib.sha256(payload).hexdigest():
        raise ValueError("Refusing conflicting delivery: " + str(path))


def _release(project, protocol, rows, tape, coverage):
    opens, end = coverage["opens"], coverage["end_at"]
    if not rows or end >= protocol["cutoff"]:
        raise ValueError("Invalid end of replay")
    roster, retained = [], []
    for i,r in enumerate(rows):
        at = r["as_of"]
        op = opens.get(at[:10])
        if not op:
            if i == len(rows)-1 and at[:10] == end[:10]:
                continue
            raise ValueError("Missing next session for " + at)
        if not replay._utc(at) < replay._utc(op) <= replay._utc(end):
            raise ValueError("Opening does not follow its decision")
        if i + 1 < len(rows) and op[:10] != rows[i+1]["as_of"][:10]:
            raise ValueError("Decision gap would alter trading-session age or cooldown")
        retained.append(r)
        for a in sorted(r["scores"]):
            roster.append(dict(sample_id=at[:10]+"-"+a,asset=a,decision_at=at,available_at=op,end_at=end,
                               benchmark="SPY",sector=r["sectors"][a],market="US",
                               trade_eligible=True,baseline=None,rank=None))
        if not r["scores"]:
            # An abstention is a real clock at which earlier positions can still expire.
            roster.append(dict(sample_id=at[:10]+"-cash",asset="USD",decision_at=at,available_at=op,end_at=end,
                               benchmark="SPY",sector="cash",market="US",trade_eligible=False,baseline=None,rank=None))
    first, last = retained[0]["as_of"], retained[-1]["as_of"]
    admission = dict(scope=SCOPE,kind="real",cutoff=protocol["cutoff"],
                     delivery_id=storage.digest(dict(price=protocol["price_source"],signal=protocol["signal"])),
                     model=protocol["model"])
    if protocol.get("repair"):
        admission.update(evidence_mode=coverage["volume"]["evidence_mode"], execution_admission=False,
                         original_publication_verified=False)
    ident, added = pipeline._bundle(SCOPE,roster,tape,admission=admission)
    root = project.data
    raw = b"".join(storage.encode(r)+b"\n" for r in retained)
    digest = hashlib.sha256(raw).hexdigest()
    name = f"{first[:10]}_{last[:10]}_{last[:10]}__{digest}.jsonl"
    path = "training-input/"+t7_position.ROLE+"/"+name
    _save(safe_child(root,*Path(path).parts),raw)
    part = dict(first=first[:10],last=last[:10],last_knowledge_date=last[:10],path=path,sha256=digest)
    source = dict(account=storage.digest([ACCOUNT,protocol["initial_cash"],policy()]),
                  universe=storage.digest([protocol["plan"],list(rules.FUNDED),NAMES]),
                  T1="fixed_equity",T2="fixed_direction",T3=rules.source_id(protocol["plan"],"candidate"),
                  T6=t7_theory.STOP)
    delivery = dict(schema=t7_position.SCHEMA,kind="real",exclusive_cutoff=protocol["cutoff"],
                    sources=source,partitions=[part],fixed_equity_budget=BUDGET,theory=policy())
    path = "T7/theory-v1/"+storage.digest(delivery)+"/"+t7_position.MANIFEST
    _save(safe_child(root,*Path(path).parts),storage.encode(delivery)+b"\n")
    return dict(binding=path, sources=source, execution_inputs=ident, first_decision=first, end_at=end,
                execution_model=protocol["model"],
                last_decision=last, decisions=len(retained), eligible=sum(r["trade_eligible"] for r in roster),
                signal_days=protocol["signal"]["days"], inactive_days=protocol["signal"]["days"]-len(retained),
                storage_bytes=dict(execution_new=added,partition=len(raw)), coverage=coverage)


def _prepare(project, protocol):
    from . import t7_theory_prices as prices
    key = storage.digest(protocol)
    folder = project.path("training", SCOPE, t7_position.ROLE, "theory", key)
    storage.publish(folder,lambda tmp:storage.write(tmp/"protocol.json",protocol))
    if storage.digest(storage.read(folder/"protocol.json")) != key:
        raise ValueError("Input registration changed")
    receipt = folder/"release"/"receipt.json"
    if not receipt.exists():
        with study.track(project.scope("training",SCOPE),"fit",dict(protocol=protocol)) as trial:
            def build(tmp):
                requests = _requests(project,protocol)
                print("nominations",len(requests),requests[0]["as_of"],requests[-1]["as_of"],flush=True)
                options = dict(supplemental=protocol["supplemental"], repair=protocol["repair"],
                               day_quotes=protocol["day_quotes"], minute_quotes=protocol["minute_quotes"])
                tape, coverage = prices.build(project, protocol["cutoff"], requests, **options)
                if prices.provenance(project, protocol["cutoff"], **options) != protocol["price_source"]:
                    raise ValueError("Price supply changed during projection")
                release = _release(project,protocol,requests,tape,coverage)
                storage.write(tmp/"receipt.json",dict(input_id=key,**release))
            storage.publish(receipt.parent,build)
            trial.result = dict(input_id=key, fit_count=0, execution_inputs=storage.read(receipt)["execution_inputs"],
                                receipt_sha256=storage.file_hash(receipt))
    result = storage.read(receipt)
    if result["input_id"] != key:
        raise ValueError("Input registration and release differ")
    return result


def _spec(project, release, run_id, scenario, *, scope=SCOPE):
    def branch(name, variant, role):
        c = dict(T4=t8_portfolio.SIMPLE["T4"],T5=t7_theory.HOLDING,T7=variant,
                 **{k:release["sources"][k] for k in ("T1","T2","T3","T6")})
        return dict(name=name,role=role,replaced=None,run_id=run_id,variant=variant,components=c)
    a,b = t7_position.THEORY_VARIANTS
    spec = dict(schema=t8_portfolio.SCHEMA,scope=scope,kind="synthetic" if scope=="engineering" else "real",
                exclusive_cutoff=pipeline.CUTOFF,
                first_decision=release["first_decision"],end_at=release["end_at"],account_id=ACCOUNT,
                execution_inputs=release["execution_inputs"],scenario=scenario,paired_component="T7",
                execution_model=release.get("execution_model", account.PRICE_ONLY),initial_cash_usd=pipeline.CONFIG["initial_cash_usd"],
                branches=[branch("direct",a,"baseline"),branch("joint",b,"complete")])
    # The immutable study also pins the implementation (including M5).
    versions = t8_portfolio._plan(spec,{})["implementation"]
    spec["study_id"] = "t7v1_"+scenario+"_"+storage.digest([spec,versions])
    return spec


def _registrations(project, release, run_id, *, scope=SCOPE):
    return t8_portfolio.bind_family([_spec(project,release,run_id,cost,scope=scope) for cost in COSTS])


def _publish(project, release):
    r,code = t7_position.command("train",manifest_name=release["binding"])
    if code:
        raise ValueError(r.get("missing"))
    pub = r["publication"]
    if pub["decisions"] != release["decisions"] or pub["targets"] != 2*release["decisions"]:
        raise ValueError("Not all account clocks were published")
    plans = {}
    for spec in _registrations(project,release,pub["run_id"]):
        scenario = spec["scenario"]
        refs = t8_portfolio._settings(project,spec,SCOPE)
        folder = project.path("training",SCOPE,"t8_portfolio","registrations",spec["study_id"])
        frozen = t8_portfolio._plan(spec,refs)
        storage.publish(folder,lambda tmp:storage.write(tmp/"registration.json",frozen))
        if storage.read(folder/"registration.json") != frozen:
            raise ValueError("Comparison superseded")
        plans[scenario] = (spec,refs)
    return pub,plans


def _run(project, release, repeat=False):
    from . import t7_theory_audit
    pub, plans = _publish(project,release)
    print("published",pub["run_id"],pub["targets"],"new",pub["created"],flush=True)
    results = {}
    for scenario,(spec,refs) in plans.items():
        before = time.perf_counter()
        result = t8_portfolio._run(project,SCOPE,spec,refs,reproduce=repeat)
        if repeat and (pub["created"] or result["created"] or result["replay_count"] or result["incremental_bytes"]):
            raise ValueError("Reproducibility check created new account artifacts")
        audit = t7_theory_audit.audit(result["report_path"],release["coverage"])
        print(scenario,"seconds",round(time.perf_counter()-before,2), "replays",result["replay_count"],
              "audit",audit["ledger_verified"],audit["all_branches_traded"], "report",result["report_path"],flush=True)
        results[scenario] = dict(report=result["report_path"],audit=audit)
    volume = release["coverage"].get("volume")
    summary = dict(scope=SCOPE, stage="theory_opening_volume_proxy" if volume else "theory_price_only",
                   exposure="previously_exposed",
                   binding=release["binding"], run_id=pub["run_id"],input_id=release["input_id"],
                   first=release["first_decision"],end=release["end_at"],days=release["decisions"],
                   comparisons=results, no_volume_evidence=not (volume and volume["covered"]),
                   economic_acceptance=all(x["audit"]["economic_acceptance"] for x in results.values()),
                   recommended_capital=None)
    folder = project.path("analysis",SCOPE,t7_position.ROLE,"theory",storage.digest(summary))
    storage.publish(folder,lambda tmp:storage.write(tmp/"audit.json",summary))
    print("audit",folder/"audit.json",flush=True)
    if not all(x["audit"]["ledger_verified"] and x["audit"]["all_branches_traded"]
               and all(b["buy_fills"] and b["sell_fills"] for b in x["audit"]["branches"].values())
               for x in results.values()):
        raise ValueError("Account did not complete both buys and sells on all paths")
    if repeat and volume:
        # A historical minute proxy cannot supersede an existing default comparison.
        print("verified immutable repair study; default registrations preserved", flush=True)
    elif repeat:
        data_root = project.data
        # Only install the standard (reference cost) registration, never change a live binding.
        t7 = safe_child(data_root,release["binding"]).read_bytes()
        t8 = storage.encode(plans["normal"][0])+b"\n"
        for path,raw in [(safe_child(data_root,t7_position.MANIFEST),t7),
                         (safe_child(data_root,t8_portfolio.MANIFEST),t8)]:
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Active registration belongs to another study: "+str(path))
        _save(safe_child(data_root,t7_position.MANIFEST),t7)
        _save(safe_child(data_root,t8_portfolio.MANIFEST),t8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","prepare","run","verify"))
    parser.add_argument("--plan",required=True,help="Frozen T3 daily-industry OOF identity")
    parser.add_argument("--supplemental",action="append",help="Repeat for each frozen T7 raw USD supplement")
    parser.add_argument("--repair",action="store_true",help="Reconcile actions and use historical opening-minute volume")
    parser.add_argument("--day-quotes",help="Bounded original day bars, protocol/release")
    parser.add_argument("--minute-quotes",help="Bounded opening-minute evidence, protocol/release")
    opts = parser.parse_args()
    project = pipeline.LAYOUT
    sources = opts.supplemental or []
    if len(set(sources)) != len(sources):
        parser.error("Duplicate T7 supplemental price release")
    extra = sorted(sources) if len(sources)>1 else next(iter(sources),None)
    protocol = _protocol(project,opts.plan,extra,repair=opts.repair,day_quotes=opts.day_quotes,
                         minute_quotes=opts.minute_quotes)
    print("input identity",storage.digest(protocol),protocol["price_source"]["start_day"],
          protocol["price_source"]["last_day"],"costs",COSTS,flush=True)
    if opts.action == "check":
        return
    release = _prepare(project,protocol)
    print("execution",release["execution_inputs"],"days",release["decisions"],"eligible",release["eligible"],
          "gaps",len(release["coverage"].get("action_gaps",{})),flush=True)
    if opts.action in ("run","verify"):
        _run(project,release,opts.action=="verify")


if __name__ == "__main__":
    main()
