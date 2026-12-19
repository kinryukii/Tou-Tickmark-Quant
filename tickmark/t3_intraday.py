"""T3 minute correction with freshly trained daily OOF baselines for each executable origin."""
from collections import Counter
from contextlib import closing
from datetime import timedelta
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
import json
import math
import sqlite3
import tempfile

from . import data, labels, methods, minutes, storage, study, t1_samples, t4_data
from .layout import safe_child

BASE_METHODS = methods.DEFAULT_PAIR
METHOD = "shallow_gbr"
FEATURES = ("path_since_open", "same_clock_relative_volume", "peer_relative_path")
STEP = minutes.STEP


def preflight(root, *, cutoff=data.HARD_STOP):
    root = safe_child(root)
    state = data.preflight(root, cutoff=cutoff)
    state.setdefault("kind", None)
    minute_file = safe_child(root, t1_samples.T1_MINUTES)
    if not minute_file.is_file():
        return {**state, "ready": False, "status": "waiting_for_data",
                "missing": [*state["missing"], t1_samples.T1_MINUTES]}
    if not state["ready"]:
        return state
    try:
        daily, limit, identity, parts = t1_samples._delivery(root, cutoff, require_cash_basis=False)
        if not daily["first_decision"] <= data._day(daily["last_decision"]) < limit:
            raise ValueError("T3 intraday needs a frozen development decision interval")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return {**state, "ready": False, "status": "waiting_for_data", "missing": [str(exc)]}
    return {**state, "cutoff": limit, "delivery_id": identity,
            "minute_partitions": sum(map(len, parts.values()))}


def _projections(db, parts, sessions, days, limit, block_size):
    """Read each admitted partition once. Keep at most one session's bars in memory."""
    db.execute("""CREATE TABLE bars(asset,day,slot,path,volume,n,release,entry,entry_release,
               PRIMARY KEY(asset,day,slot)) WITHOUT ROWID""")
    boundary = labels.timestamp(limit + "T00:00:00+00:00")
    for asset, entries in parts.items():
        for first, last, path, item, profile in entries:
            windows = [(labels.timestamp(sessions[d][0]), labels.timestamp(sessions[d][1]))
                       for d in days if first <= d <= last]
            if not windows:
                continue
            delay = timedelta(microseconds=math.ceil(profile["publication_delay_seconds"] * 1_000_000))
            raw_delay = delay + (STEP if profile["bar_label"] == "start" else timedelta())
            t4_data._verify_minutes(path, item, raw_delay)
            rows = minutes._quotes(path, source=item["source"], quarter=item["quarter"], asset=asset,
                                   year=int(first[:4]), first=windows[0][0], last=windows[-1][1],
                                   limit=boundary, label=profile["bar_label"], block=block_size,
                                   windows=windows)
            for day, group in groupby(rows, key=lambda pair: pair[1]["session"]):
                op, close = map(labels.timestamp, sessions[day][:2])
                bars = {}
                for ts, bar in group:
                    if bar["source"] != profile["source_label"]:
                        raise ValueError("Minute source differs from frozen coverage certificate")
                    bars[(ts - op) // STEP] = bar
                duration = (close - op) // STEP
                volume = [0]
                for i in range(duration):
                    if i not in bars:
                        break
                    volume.append(volume[-1] + int(bars[i]["volume"]))
                for slot in range(30, duration, 30):
                    n = (slot * STEP - delay) // STEP
                    path_return = count = release = None
                    if 0 < n < len(volume) and bars[0]["volume"] > 0 and bars[n-1]["volume"] > 0:
                        path_return = labels.total_return(bars[0]["open"], bars[n-1]["close"])
                        count = volume[n]
                        release = (op + n * STEP + delay).isoformat()
                    anchor = bars.get(slot)
                    entry = anchor["open"] if anchor and anchor["volume"] > 0 else None
                    entry_release = (op + (slot + 1) * STEP + delay).isoformat() if entry else None
                    db.execute("INSERT INTO bars VALUES(?,?,?,?,?,?,?,?,?)",
                               (asset, day, slot, path_return, count, n, release, entry, entry_release))
    db.commit()


def _sample_panels(db, loaded, indices, slot, *, daily, admitted=None):
    manifest, limit, sessions, members, prices = loaded
    days = sorted(sessions)
    for i in indices:
        previous, day, end_day = days[i-1], days[i], days[i+4]
        prev_clock = sessions[previous][2]
        op, close = map(labels.timestamp, sessions[day][:2])
        review = op + slot * STEP
        if review >= close:
            continue
        review = review.isoformat()
        decision = prev_clock if daily else review
        names = members if admitted is None else admitted.get(day, ())
        for asset in sorted(names):
            member = data._membership(members[asset], day, decision)
            if member is None:
                continue
            peer = member["benchmark"]
            key = f"{day}|{slot}|{asset}|{peer}"
            row = dict(sample_id=key, asset=asset, benchmark=peer, decision_at=decision,
                       available_at=review, end_at=sessions[end_day][1], unit="return", target="T3",
                       features=None, features_available_at=None, missing_reason="", y=None,
                       label_available_at=None, label_missing_reason="", simple_baseline=None,
                       clock="previous_close" if daily else "half_hour_review",
                       horizon="review_open_to_fifth_session_close")
            def bar(a, d):
                return db.execute("SELECT path,volume,n,release,entry,entry_release FROM bars "
                                  "WHERE asset=? AND day=? AND slot=?", (a, d, slot)).fetchone()
            if admitted is None:
                own, benchmark = bar(asset, day), bar(peer, day)
            else:
                from . import t3_history_minutes
                intraday, own_ratio, peer_ratio = t3_history_minutes.observations(
                    db, asset, peer, day, previous, slot, want_features=not daily)
            try:
                if daily and admitted is not None:
                    cache_key=(asset,peer,previous)
                    cached=db.execute("SELECT payload,error FROM hist_daily WHERE asset=? AND peer=? AND day=?",
                                      cache_key).fetchone()
                    if cached is None:
                        try:
                            payload=storage.encode(data._features(prices,asset,peer,days,i-1,prev_clock))
                            cached=(payload,None)
                        except LookupError as exc:
                            cached=(None,str(exc))
                        db.execute("INSERT INTO hist_daily VALUES(?,?,?,?,?)",(*cache_key,*cached))
                    if cached[1]:
                        raise LookupError(cached[1])
                    values,_,release=json.loads(cached[0])
                elif daily:
                    values, _, release = data._features(prices, asset, peer, days, i-1, prev_clock)
                elif admitted is not None:
                    if intraday is None:
                        raise LookupError("missing historical matched-volume minute or peer path")
                    values, release = intraday, review
                else:
                    before = bar(asset, previous)
                    if (not own or not benchmark or not before or own[0] is None or benchmark[0] is None
                            or not before[1] or before[2] != own[2] or benchmark[2] != own[2]):
                        raise LookupError("missing comparable published minute paths or same-clock volume")
                    values = [own[0], own[1] / before[1] - 1, own[0] - benchmark[0]]
                    release = max(own[3], before[3], benchmark[3])
                row.update(features=values, features_available_at=max(release, member["published_at"]))
            except LookupError as exc:
                row["missing_reason"] = str(exc)
            try:
                if admitted is None and (not own or not benchmark or not own[4] or not benchmark[4]):
                    raise LookupError("missing executable stock or peer minute")
                equity, industry = [data._initial(prices, a, day) for a in (asset, peer)]
                equity_end, industry_end = [data._initial(prices, a, end_day) for a in (asset, peer)]
                if admitted is not None:
                    if own_ratio is None or peer_ratio is None:
                        raise LookupError("missing same-feed opening minute or executable entry minute")
                    for entry, end in ((equity,equity_end),(industry,industry_end)):
                        if entry.get("tri_segment") is None or entry["tri_segment"] != end.get("tri_segment"):
                            raise LookupError("total-return series crossed a segment boundary")
                    minute_release = (labels.timestamp(review) + STEP).isoformat()
                else:
                    own_ratio, peer_ratio = own[4] / equity["open"], benchmark[4] / industry["open"]
                    minute_release = max(own[5], benchmark[5])
                maturity = max(minute_release, *(r["published_at"] for r in
                               (equity, industry, equity_end, industry_end)))
                if maturity[:10] >= limit:
                    raise LookupError("unmatured joint return")
                if admitted is None:
                    own_entry_tri = equity["tri_open"] * own[4] / equity["open"]
                    peer_entry_tri = industry["tri_open"] * benchmark[4] / industry["open"]
                else:
                    own_entry_tri = equity["tri_open"] * own_ratio
                    peer_entry_tri = industry["tri_open"] * peer_ratio
                realized = labels.t3_return(own_entry_tri, equity_end["tri_close"],
                                            peer_entry_tri, industry_end["tri_close"])
                row.update(y=realized["y"], label_available_at=maturity)
            except LookupError as exc:
                row["label_missing_reason"] = str(exc)
            yield row


def _save_base(db, run, results):
    count = 0
    for fold in methods.iter_evaluation_folds(run, result_store=results):
        for row in fold["predictions"]["equal"]:
            if row["coverage"] != "paired" or not row["model_ready"]:
                continue
            # Store only the joined identity and prediction from verified model-fold artifacts.
            columns = ("sample_id", "asset", "benchmark", "decision_at", "available_at", "end_at",
                       "target", "unit", "fold", "prediction")
            db.execute("INSERT INTO oof VALUES(?,?,?,?,?,?,?,?,?,?)", tuple(row[k] for k in columns))
            count += 1
    db.commit()
    return count


def _residual_rows(db, loaded, indices, slots, counts, admitted=None):
    for slot in slots:
        for row in _sample_panels(db, loaded, indices, slot, daily=False, admitted=admitted):
            if admitted is not None:
                if row["missing_reason"]:
                    counts["minute_feature_unavailable_rows"] += 1
                if row["label_missing_reason"]:
                    counts["label_unavailable_rows"] += 1
            saved = db.execute("SELECT asset,benchmark,decision_at,available_at,end_at,target,unit,"
                               "fold,prediction FROM oof WHERE sample_id=?", (row["sample_id"],))
            entry = saved.fetchone()
            base = dict(zip((c[0] for c in saved.description), entry)) if entry else None
            if base is None:
                row.update(features=None, features_available_at=None, y=None,
                           missing_reason="matching paired daily OOF unavailable",
                           label_missing_reason="matching paired daily OOF unavailable",
                           label_available_at=None)
            else:
                counts["matched_daily_oof_rows"] += 1
                if row["y"] is not None:
                    row["y"] = labels.intraday_residual(row, base)
                    counts["paired_label_rows"] += 1
                if row["features"] is not None:
                    counts["minute_feature_rows"] += 1
            counts["scheduled_rows"] += 1
            row.update(target="T3_INTRADAY", feature_version=("t3-historical-minute-last-volume-v1"
                       if admitted is not None else "t3-minute-path-volume-peer-v1"),
                       label_version="same-origin-paired-equal-oof-residual-v1", simple_baseline=0.)
            yield row


def _score(run, result_store):
    """Score unchanged daily forecast (zero residual) and OOF correction on identical rows."""
    plan = storage.read(safe_child(run, "manifest.json"))
    dataset = safe_child(result_store, "datasets", plan["dataset"])
    manifest = storage.read(safe_child(dataset, "manifest.json"))
    inputs = safe_child(dataset, "evaluation_inputs.jsonl")
    checksum = manifest.pop("sha256")
    if (methods._hash(plan) != run.name or methods._hash(manifest) != dataset.name
            or checksum != storage.file_hash(inputs)):
        raise ValueError("T3 correction run or evaluation input digest mismatch")
    scores = Counter()
    metadata = iter(methods._read_rows(inputs))
    for fold in range(plan["fold_count"]):
        receipt, path = methods._read_fold(safe_child(run, METHOD, f"fold-{fold:05d}"),
                                           run.name, METHOD, fold, check_model=True, result_store=result_store)
        seen = 0
        for prediction in methods._read_rows(path):
            row = next(metadata, None)
            if row is None or row["sample_id"] != prediction["sample_id"]:
                raise ValueError("Correction prediction and input identities differ")
            seen += 1
            if row["y"] is not None and prediction["prediction"] is not None:
                scores["n"] += 1
                scores["base"] += abs(row["y"])
                scores["corrected"] += abs(row["y"] - prediction["prediction"])
        if seen != receipt["prediction_count"]:
            raise ValueError("Incomplete correction fold")
    if next(metadata, None) is not None:
        raise ValueError("Incomplete T3 intraday OOF evaluation")
    return scores


def fit(layout, scope, root, meter, *, cutoff=data.HARD_STOP, min_train_dates=30, fold_dates=20,
        block_size=2048):
    return _fit(layout,scope,root,meter,cutoff,min_train_dates,fold_dates,block_size,historical=False)


def _historical_inputs(root, cutoff, expanded):
    from . import t3_history, t3_history_minutes
    if expanded:
        from . import t3_expanded_input
        daily = t3_expanded_input.inventory(root, cutoff)
        daily_registration = storage.digest(daily)
    else:
        daily = None
        daily_registration = t3_history.identity(root, cutoff)
    inputs = t3_history_minutes.inventory(root, cutoff)
    return daily, daily_registration, inputs, t3_history_minutes.version(root, inputs)


def historical_preflight(root, *, cutoff=data.HARD_STOP, expanded=False):
    """Report physical development input partitions without reading any price observations."""
    from . import t3_history, t3_history_minutes
    root = safe_child(root)
    daily, daily_registration, inputs, minute_id = _historical_inputs(root, cutoff, expanded)
    peers = [part for part in inputs if part[1] in t3_history.ETFS]
    stocks = [part for part in inputs if part[1] not in t3_history_minutes.SECTORS]
    if not peers:
        raise ValueError("No physically bounded minute archive for the T3 sector ETF universe")
    return dict(target="T3_INTRADAY", cutoff=cutoff, expanded=expanded, daily_registration_id=daily_registration,
                daily_extension_partitions=sum(part["status"] == "available" for part in daily["partitions"])
                if daily else 0, minute_inventory_id=minute_id, minute_partitions=len(inputs),
                sector_minute_sessions=[min(part[2] for part in peers), max(part[3] for part in peers)],
                missing_sector_minute_etfs=sorted(set(t3_history.ETFS) - {part[1] for part in peers}),
                stock_minute_sessions=[min(part[2] for part in stocks), max(part[3] for part in stocks)] if stocks else [],
                stock_minute_partitions_before_2021=sum(part[2] < "2021-01-01" for part in stocks))


def fit_historical(layout,root,meter,*,cutoff=data.HARD_STOP,min_train_dates=30,fold_dates=20,block_size=8192,
                   expanded=False):
    """Fit the registered development replay at all admitted review origins."""
    return _fit(layout,"development",root,meter,cutoff,min_train_dates,fold_dates,block_size,
                historical=True,expanded=expanded)


def _fit(layout,scope,root,meter,cutoff,min_train_dates,fold_dates,block_size,*,historical,expanded=False):
    if type(block_size) is not int or min(block_size, min_train_dates, fold_dates) < 1:
        raise ValueError("Positive block and fold sizes required")
    root = safe_child(root)
    training = layout.scope("training", scope)
    fixtures = layout.path("training", "engineering", "fixtures")
    if scope == "development" and root != layout.data or scope == "engineering" and (
            not root.is_relative_to(fixtures) or root == fixtures):
        raise ValueError("T3 intraday input outside its configured scope")
    kind = "real" if scope == "development" else "synthetic"
    if historical:
        from . import t3_history, t3_history_minutes as historical_minutes
        daily_inventory, daily_registration, inputs, metadata_id = _historical_inputs(root, cutoff, expanded)
        daily_id = daily_registration
        state = {"ready":True,"kind":kind,"cutoff":cutoff,"delivery_id":storage.digest([daily_registration,metadata_id])}
    else:
        state = preflight(root, cutoff=cutoff)
    if not state["ready"] or state["kind"] != kind:
        raise ValueError("T3 intraday data preflight: " + str(state["missing"]))
    for suffix in ("", "-wal", "-shm", "-journal"):
        safe_child(training, "research_trials.sqlite3" + suffix)
    paths = {m.__name__: m.__file__ for m in (data, minutes, t1_samples, t4_data, labels, methods, study)}
    paths["intraday"] = __file__
    if historical:
        paths.update(history=t3_history.__file__, history_minutes=historical_minutes.__file__,
                     bounded_minute_reader=historical_minutes.history.__file__)
        if expanded:
            from . import t3_expanded_input
            paths["expanded_daily_input"] = t3_expanded_input.__file__
    code = {name: storage.file_hash(path) for name, path in paths.items()}
    spec = {"delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
            "protocol": {"target": "T3_INTRADAY", "features": FEATURES, "base_features": data.FEATURES,
                         "params": {m: methods.PARAMS[m] for m in (*BASE_METHODS, METHOD)},
                         "base_weight": .5, "base_methods": BASE_METHODS, "method": METHOD,
                         "first_train_dates": min_train_dates, "fold_dates": fold_dates,
                         "review_step_minutes": 30, "label": "five_session_same_origin_relative",
                         "versions": {n: version(n) for n in ("numpy", "scikit-learn", "pyarrow")},
                         "code": code}}
    if historical:
        spec["protocol"].update(features=historical_minutes.FEATURES,availability=historical_minutes.RULE,
                                daily_id=daily_registration,minute_metadata=metadata_id)
        if expanded:
            spec["protocol"].update(daily_input_mode="expanded", daily_inventory=daily_inventory)
    train_store = layout.path("training", scope, "t3_intraday", "models")
    result_store = layout.path("results", scope, "t3_intraday", "models")
    with study.track(training, "fit", spec) as trial:
        start_resources = meter.snapshot()
        if historical:
            if expanded:
                loaded, expanded_receipt = t3_expanded_input.load(root, cutoff, expected_inventory=daily_inventory)
                daily_id = expanded_receipt["delivery_id"]
            else:
                loaded = t3_history.load(root,cutoff)
                if t3_history.identity(root,cutoff) != daily_id:
                    raise ValueError("Historical daily delivery changed after registration")
            daily,limit = loaded[:2]
        else:
            daily, limit, delivery, partitions = t1_samples._delivery(root, cutoff, require_cash_basis=False)
            loaded = data._load(root, limit, account_fields=False)
            if delivery != state["delivery_id"] or loaded[0] != daily:
                raise ValueError("Frozen T3 intraday delivery changed after registration")
        sessions = loaded[2]
        days = sorted(sessions)
        if daily["first_decision"] not in sessions or daily["last_decision"] not in sessions:
            raise ValueError("Missing frozen decision calendar")
        first, last = days.index(daily["first_decision"]), days.index(daily["last_decision"])
        if first >= last or last + 4 >= len(days):
            raise ValueError("Missing previous decision or five-session total-return horizon")
        # Both the prior daily decision and the new intraday review must be admitted decisions.
        indices = range(first+1, last+1)
        slots = sorted({n for i in indices for n in range(30, (labels.timestamp(sessions[days[i]][1])
                        - labels.timestamp(sessions[days[i]][0])) // STEP, 30)})
        kwargs = dict(cutoff=limit, min_train_dates=min_train_dates, fold_dates=fold_dates,
                      result_store=result_store, resource_snapshot=meter.snapshot)
        counts = Counter()
        final_units = {}
        def fit_unit(rows, target, slot, parents=(), **options):
            if not historical:
                return methods.run_methods(rows,train_store,**options)
            from . import t3_final
            fitted = t3_final.run_and_refit(rows,train_store,scope_root=training,target=target,
                                            origin=slot,parent_oof=parents,**options)
            final_units.setdefault(str(slot),{})[target] = fitted["final_refit"]
            return fitted
        base_runs, residual_runs, skipped = {}, {}, {}
        baseline_fits = residual_fits = 0
        scores = Counter()
        train_store.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=train_store, prefix=".projection-") as temp, closing(
                sqlite3.connect(Path(temp) / "review.sqlite")) as db:
            admitted = None
            if historical:
                attempt = layout.path("training",scope,"t3_intraday","attempts",f"{trial.attempt}.json")
                storage.atomic_write(attempt,{"status":"projecting_minutes","design":trial.key,
                    "minute_files_considered":len(inputs),"resources":meter.snapshot()})
                db.execute("CREATE TABLE hist_daily(asset,peer,day,payload,error,"
                           "PRIMARY KEY(asset,peer,day)) WITHOUT ROWID")
                def checkpoint(stats):
                    storage.atomic_write(attempt,{"status":"projecting_minutes","design":trial.key,
                        "minute_files_considered":len(inputs),"coverage":stats,"resources":meter.snapshot()})
                admitted,coverage,content = historical_minutes.project(root,db,inputs,loaded,indices,block_size,
                                                                        checkpoint=checkpoint, expanded=expanded)
                delivery = storage.digest([daily_id,content,historical_minutes.RULE])
                attempt = layout.path("training",scope,"t3_intraday","attempts",f"{trial.attempt}.json")
                progress = {"status":"projected","design":trial.key,"delivery":delivery,"coverage":coverage,
                            "resources_before":start_resources,"projection_resources":meter.snapshot(),"origins":{}}
                storage.atomic_write(attempt,progress)
            else:
                _projections(db, partitions, sessions, days[first:last+1], limit, block_size)
            db.execute("""CREATE TABLE oof(sample_id PRIMARY KEY, asset, benchmark, decision_at,
                       available_at,end_at,target,unit,fold,prediction) WITHOUT ROWID""")
            for slot in slots:
                eligible_days = sum(labels.timestamp(sessions[days[i]][0]) + slot * STEP <
                                    labels.timestamp(sessions[days[i]][1]) for i in indices
                                    if admitted is None or admitted.get(days[i]))
                if eligible_days <= min_train_dates:
                    skipped[str(slot)] = f"insufficient scheduled review dates: {eligible_days}"
                    continue
                source = _sample_panels(db, loaded, indices, slot, daily=True, admitted=admitted)
                # run_methods hashes every sample and the model implementation. The trial
                # separately records all source revisions, including changes to other targets.
                identity = {"delivery": delivery, "origin_minutes": slot}
                fitted = fit_unit(source,"T3",slot,data_version=storage.digest(identity),
                        methods=BASE_METHODS, feature_version="t3-previous-close-v1",
                        label_version="t3-review-to-fifth-close-v1", **kwargs)
                run = Path(fitted["run_dir"])
                base_runs[str(slot)] = run.name
                baseline_fits += fitted["fit_count"]
                paired = _save_base(db, run, result_store)
                counts["paired_base_predictions"] += paired
                if not paired:
                    skipped[str(slot)] = "no paired daily OOF for this origin"
                    continue
                residual = fit_unit(_residual_rows(db, loaded, indices, (slot,), counts, admitted),
                            "T3_INTRADAY",slot,(run.name,),data_version=delivery, upstream=(run.name,),
                            methods=(METHOD,), **kwargs)
                residual_run = Path(residual["run_dir"])
                residual_runs[str(slot)] = residual_run.name
                residual_fits += residual["fit_count"]
                observed = _score(residual_run, result_store)
                if not observed["n"]:
                    skipped[str(slot)] = "no scorable correction OOF for this origin"
                scores.update(observed)
                if historical:
                    progress["origins"][str(slot)] = {"paired_oof":observed["n"],"base":run.name,
                        "correction":residual_run.name,"resources":meter.snapshot()}
                    storage.atomic_write(attempt,progress)
                db.execute("DELETE FROM oof")
                db.commit()
        if not scores["n"]:
            raise ValueError("No paired, scorable T3 intraday OOF across scheduled review origins")
        if any(storage.file_hash(path) != code[name] for name, path in paths.items()):
            raise ValueError("T3 intraday implementation changed during training; resume with the new identity")
        identity = dict(schema=1, study=trial.key, base_runs=base_runs, residual_runs=residual_runs)
        directory = layout.path("training", scope, "t3_intraday", "runs", storage.digest(identity))
        storage.publish(directory, lambda path: storage.write(path / "manifest.json", identity))
        if storage.read(safe_child(directory, "manifest.json")) != identity:
            raise ValueError("T3 intraday run group differs from its recorded identity")
        result = {"status": "t3_intraday_fit_complete", "kind": kind, "scope": scope,
                  "cutoff": limit, "delivery_id": delivery, "registered_fit": trial.key,
                  "base_runs": base_runs, "residual_runs": residual_runs, "run_dir": str(directory),
                  "base_fit_count": baseline_fits, "residual_fit_count": residual_fits,
                  "fit_count": baseline_fits + residual_fits, **counts, "skipped_review_origins": skipped,
                  "paired_oof_rows": scores["n"], "base_mae": scores["base"] / scores["n"],
                  "corrected_mae": scores["corrected"] / scores["n"]}
        if historical:
            result.update(historical_replay=True,coverage=coverage,bar_availability=historical_minutes.RULE,
                          daily_id=daily_id,minute_content=content)
            if expanded:
                result["daily_expansion"] = {key: expanded_receipt[key] for key in
                    ("base_delivery_id", "first_decision", "last_decision", "admitted_extension_asset_days")}
                result["daily_registration_id"] = daily_registration
        summary = {k: v for k, v in result.items() if k not in
                   {"fit_count", "base_fit_count", "residual_fit_count"}}
        summary["review_dates"] = [days[indices.start], days[indices.stop - 1]]
        summary["baseline_decision_dates"] = [days[indices.start - 1], days[indices.stop - 2]]
        summary["mae_weighting"] = "equal_common_stock_review_rows"
        report = layout.path("results", scope, "t3_intraday", "comparisons", directory.name)
        storage.publish(report, lambda path: storage.write(path / "summary.json", summary))
        filename = safe_child(report, "summary.json")
        if storage.encode(storage.read(filename)) != storage.encode(summary):
            raise ValueError("T3 intraday comparison differs from the recorded run")
        result["summary"] = str(filename)
        if historical:
            progress.update(status="complete",run=directory.name,resources_after=meter.snapshot(),final_refits=final_units)
            result["final_refits"] = final_units
            storage.atomic_write(attempt,progress)
            result["attempt_receipt"] = str(attempt)
        trial.result = {"run": directory.name, "scope": scope}
        return result

