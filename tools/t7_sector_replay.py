"""Build a new equal-sector path under the initial T3 rule, with a fixed market budget."""
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from math import isclose
from pathlib import Path
import re

from tickmark import data, layout, methods, storage, t3_history, t5_oof, t7_hierarchy, t7_hierarchy_fit as fit
from tickmark import t7_hierarchy_inputs as inputs
from tools.t7_market_timing import require


def _context(project, parent, study):
    require(all(re.fullmatch("[0-9a-f]{64}", key) for key in (parent, study)), "Invalid study identity")
    branch = ("development", "t7_position", "hierarchy", parent)
    path = (*branch, "sectors", study)
    recipe = storage.read(project.path("training", *path, "registration.json"))
    original = storage.read(project.path("training", *branch, "registration.json"))
    source = project.path("results", *branch)
    receipt = storage.read(source / "receipt.json")
    require(storage.digest(recipe) == study and recipe["mode"] == "t7-fixed-market-sector-strength-vs-equal-v1"
            and storage.digest(original) == parent == recipe["parent"] == receipt["run_id"]
            and recipe["scope"] == receipt["scope"] == original["scope"] == "development"
            and recipe["cutoff"] == original["cutoff"] == receipt["cutoff"] <= data.HARD_STOP
            and recipe["parent_files"] == receipt["files"]
            and recipe["strength"] == fit.BASELINE | fit.CONTROLS["fixed_t1"]
            and recipe["equal"] == recipe["strength"] | {"sector_mode": "equal"}
            and original["source_binding"]["cash_basis"] == inputs.CASH_BASIS,
            "Invalid sector comparison parents or assumptions")
    return project.path("results", *path), source, recipe, original["source_binding"], receipt


def _parents(source, receipt):
    file = source / "targets.jsonl"
    require(storage.file_hash(file) == receipt["files"][file.name], "Corrupt frozen T7 weights")
    dates = defaultdict(dict)
    with file.open("rb") as stream:
        for line in stream:
            t = json.loads(line)
            if t["variant"] not in {"fixed_t1", "equal_sectors"}:
                continue
            clock = t["as_of"]
            require(t["scope"] == "development" and t["run_id"] == receipt["run_id"]
                    and t["available_at"] == clock and t["variant"] not in dates[clock]
                    and receipt["first_outer_decision"] <= clock <= receipt["last_outer_decision"]
                    and clock[:10] < receipt["cutoff"], "Unexpected original target")
            dates[clock][t["variant"]] = t
    require(len(dates) == receipt["oos_days"] and all(len(v) == 2 for v in dates.values()),
            "Incomplete reference portfolio clock")
    return dates


def _members(project, binding):
    # Project only the frozen membership table. The full T3 loader also materializes realized prices.
    key, manifest = t3_history._manifest(project.data, binding["cutoff"])
    require(key == binding["t3_daily_manifest"], "T3 membership vintage changed")
    members = defaultdict(list)
    hash_ = hashlib.sha256()
    source, _ = t3_history._paths(project.data)
    with closing(t3_history._db(source)) as db:
        for rec in db.execute(t3_history.MEMBERS, (manifest["cutoff"] + "T00:00:00+00:00",)):
            hash_.update(storage.encode(rec) + b"\n")
            quarter, asset, rank, start, end, status, sector = rec
            start, end = data._stamp(start), data._stamp(end)
            members[asset].append(dict(valid_from=start[:10], valid_to=end[:10], valid_until_at=end,
                                       published_at=start, membership_id=quarter + "|" + start, rank=rank,
                                       sector=sector if status == "single_sector" and sector in manifest["etf"] else None))
    require(hash_.hexdigest() == manifest["membership_projection"], "Frozen membership projection changed")
    return members


def _signal(forecasts, clock, members, binding):
    require(methods._utc(clock).astimezone(inputs.NEW_YORK).time() == inputs.DECISION_TIME,
            "Decision is not the original T7 clock")
    sectors = {}
    if clock >= binding["t2_hierarchy_effective_at"]:
        for sector in binding["sectors"]:
            value = forecasts.lookup(clock, market=inputs.MARKET, sector=sector, asset=None).get("T2")
            if value and value["benchmark"] == inputs.MARKET:
                sectors[sector] = value["prediction"]
    market = forecasts.lookup(clock, market=inputs.MARKET, sector=None, asset=None).get("T1")
    universe, scores = {}, {}
    for asset, intervals in members.items():
        row = data._membership(intervals, clock[:10], clock)
        if row is None:
            continue
        sector = row["sector"]
        universe[asset] = sector if sector in binding["sectors"] else None
        if sector in binding["sectors"]:
            pred = forecasts.lookup(clock, market=inputs.MARKET, sector=sector, asset=asset).get("T3")
            if pred is not None:
                scores[asset] = pred["prediction"]
    return dict(decision_at=clock, sectors=sectors, universe=universe, scores=scores,
                market=market["prediction"] if market else None)


def _same_weights(left, right, scale=1.0):
    require(all(isclose(left.get(asset, 0.), scale * right.get(asset, 0.), abs_tol=1e-12, rel_tol=1e-11)
                for asset in left.keys() | right.keys()), "Frozen weight vector disagrees with replay")


def _check(folder, file, parent, study):
    info = storage.read(folder / "receipt.json")
    require(info["parent"] == parent and info["registration"] == study and info["scope"] == "development"
            and storage.file_hash(folder / file) == info["sha256"], "Corrupt sector study publication")
    return info


def freeze(project, parent, study):
    """Freeze both paths from point-in-time predictions and classifications, without prices or returns."""
    root, source, recipe, binding, receipt = _context(project, parent, study)
    folder = layout.safe_child(root, "weights")

    def build(dest):
        require(inputs.freeze(project, recipe["cutoff"]) == binding, "Parent hierarchy references changed")
        dates = _parents(source, receipt)
        members = _members(project, binding)
        previous = {}
        checks = Counter()
        with t5_oof.OOFJoin(project, "development", run_ids=binding["runs"], delivery_ids=binding["deliveries"],
                              cutoff=recipe["cutoff"], historical_replay=True) as forecasts, (
                dest / "targets.jsonl").open("wb") as stream:
            for clock in sorted(dates):
                day = _signal(forecasts, clock, members, binding)
                current = {name: t7_hierarchy.allocate(day, recipe[name], previous.get(name))
                           for name in ("strength", "equal")}
                strength, equal = current["strength"], current["equal"]
                unit, old_equal = (dates[clock][key] for key in ("fixed_t1", "equal_sectors"))
                _same_weights(unit["asset_weights"], strength["asset_weights"])
                require(strength["allocation_status"] == unit["allocation_status"] == equal["allocation_status"]
                        and isclose(strength["equity_weight"], unit["equity_weight"], abs_tol=1e-12)
                        and strength["requested_equity_budget"] == equal["requested_equity_budget"] == 1.0,
                        "Original fixed-market shadow path mismatch")
                checks["strength_parent_weight_days"] += 1
                joint = day["market"] is not None and any(day["universe"][asset] in day["sectors"]
                                                            for asset in day["scores"])
                budget = old_equal["requested_equity_budget"]
                if joint:
                    require(old_equal["allocation_status"] == "allocated", "Unexpected original equal path pause")
                    _same_weights(old_equal["asset_weights"], equal["asset_weights"], budget)
                    checks["equal_dynamic_weight_positive_budget_days" if budget else "equal_dynamic_zero_days"] += 1
                equal_positive = {asset: w for asset, w in equal["asset_weights"].items() if w > 0.}
                require(set(equal_positive) == {asset for asset, w in strength["asset_weights"].items() if w > 0.},
                        "Sector allocation unexpectedly changed the names held")
                row = dict(decision_at=clock, fold=unit["fold"], joint=joint, status=equal["allocation_status"],
                           equal_weights=equal_positive, equal_equity=equal["equity_weight"],
                           strength_equity=strength["equity_weight"], parent_equal_budget=budget)
                stream.write(storage.encode(row) + b"\n")
                previous = current
        storage.write(dest / "receipt.json", dict(parent=parent, registration=study, scope="development",
                      decisions=len(dates), checks=checks, reference_variant="fixed_t1",
                      reference_weights=recipe["parent_files"]["targets.jsonl"], source_sha256=storage.file_hash(__file__),
                      sha256=storage.file_hash(dest / "targets.jsonl")))

    storage.publish(folder, build)
    _check(folder, "targets.jsonl", parent, study)
    return folder


def _same_score(value, old, scale=1.0):
    require((value is None and old is None) or (value is not None and old is not None and
            isclose(value * scale, old, abs_tol=1e-12, rel_tol=1e-10)), "Return disagrees with parent release")


def score(project, parent, study):
    """Apply original five-session stock labels only after both sets of targets have been frozen."""
    root, source, recipe, binding, receipt = _context(project, parent, study)
    weights = layout.safe_child(root, "weights")
    wr = _check(weights, "targets.jsonl", parent, study)
    out = layout.safe_child(root, "evaluation")

    def build(dest):
        dates = _parents(source, receipt)
        original_file = source / "paired_returns.jsonl"
        require(storage.file_hash(original_file) == recipe["parent_files"][original_file.name],
                "Original return release changed")
        manifest, limit, calendar, _, prices = t3_history.load(project.data, recipe["cutoff"], include_unclassified=True)
        require(manifest["version"] == binding["t3_daily_manifest"] and limit <= recipe["cutoff"],
                "Historical valuation input vintage changed")
        checks = Counter()
        with (dest / "paired.jsonl").open("wb") as stream:
            for r, obs in zip(storage.read_lines(weights / "targets.jsonl"), storage.read_lines(original_file), strict=True):
                clock = r["decision_at"]
                day = clock[:10]
                first, last = prices.days[prices.index[day]+1], prices.days[prices.index[day]+5]
                require(clock == obs["decision_at"] and r["fold"] == obs["fold"]
                        and r["joint"] == (obs["allocation_status"] == "joint_signal")
                        and calendar[first][0] == data._stamp(obs["entry_at"])
                        and calendar[last][1] == data._stamp(obs["valuation_at"])
                        and calendar[last][2] == data._stamp(obs["label_available_at"])
                        and last < limit, "Outcome clocks differ from the registered five-session horizon")
                source_strength = dates[clock]["fixed_t1"]
                strong = {asset: w for asset, w in source_strength["asset_weights"].items() if w > 0.}
                equal = r["equal_weights"]
                strong_value, equal_value, gaps = None, None, []
                if r["joint"]:
                    observed = inputs._returns(prices, strong.keys() | equal.keys(), day, clock, first, last, limit)
                    strong_value, gaps = fit._gross_return({"returns": observed}, dict(
                        asset_weights=strong, cash_weight=1.-r["strength_equity"]))
                    equal_value, other = fit._gross_return({"returns": observed}, dict(
                        asset_weights=equal, cash_weight=1.-r["equal_equity"]))
                    require(gaps == other, "Different missing holdings between the two sector paths")
                    if r["parent_equal_budget"] > 0.:
                        _same_score(equal_value, obs["gross_returns"]["equal_sectors"], r["parent_equal_budget"])
                        checks["equal_dynamic_positive_budget_clock_checks"] += 1
                        checks["equal_dynamic_observed_checks"] += int(equal_value is not None)
                    else:
                        checks["original_zero_budget_now_scored"] += int(equal_value is not None)
                _same_score(strong_value, obs["gross_returns"]["fixed_t1"])
                require(gaps == obs["missing_return_assets"]["fixed_t1"], "Missing returns disagree with parent")
                checks["strength_parent_clock_checks"] += 1
                checks["paired_days"] += int(equal_value is not None and strong_value is not None)
                checks["joint_days"] += int(r["joint"])
                record = dict(decision_at=clock, valuation_date=last, fold=r["fold"], joint=r["joint"],
                              strength_equity=r["strength_equity"], equal_equity=r["equal_equity"],
                              strength_return=strong_value, equal_return=equal_value, missing_return_assets=gaps)
                stream.write(storage.encode(record) + b"\n")
        storage.write(dest / "receipt.json", dict(parent=parent, registration=study, scope="development",
                      decisions=wr["decisions"], checks=checks, weight_sha256=wr["sha256"],
                      parent_outcomes_sha256=recipe["parent_files"]["paired_returns.jsonl"],
                      sha256=storage.file_hash(dest / "paired.jsonl")))

    storage.publish(out, build)
    info = _check(out, "paired.jsonl", parent, study)
    require(info["weight_sha256"] == wr["sha256"], "Published scores reference different frozen weights")
    return out / "paired.jsonl"
