"""Synthetic time joins with the same fold artifacts emitted by the three trainers."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import methods, storage, study, t5_oof
from tickmark.layout import Layout


def write_upstream_runs(project, first, asset="CUSIP-A", *, historical_replay=False):
    ids, feeds, registered = {}, {}, {}
    training = project.scope("training", "engineering")
    for target, subject, benchmark in (("T1", "SPY", "self"), ("T2", "XLK", "SPY"), ("T3", asset, "XLK")):
        prefix, label, feature, mode = t5_oof._source_contract(target, historical_replay)
        rows = []
        for i in range(14):
            decision = first + timedelta(days=i)
            entry = decision + timedelta(hours=17)
            end = decision + timedelta(days=2)
            rows.append(dict(sample_id=str(i), asset=subject, target=target, unit="return", benchmark=benchmark,
                             decision_at=decision.isoformat(), available_at=entry.isoformat(), end_at=end.isoformat(),
                             features_available_at=decision.isoformat(), label_available_at=end.isoformat(),
                             feature_version=feature or "synthetic",
                             y=(i % 3) * 0.031, features=[i, i % 4], label_version=label))
        binding = {"rules": "synthetic historical T2"} if historical_replay and target == "T2" else None
        feeds[target] = storage.digest(binding if binding else ["synthetic", target])
        store = project.path("results", "engineering", *prefix, "models")
        model_store = project.path("training", "engineering", *prefix, "models")
        spec = dict(protocol={"target": target}, delivery_id=feeds[target], cutoff="2025-01-01")
        if binding:
            spec["protocol"]["source_binding"] = binding
        elif mode == t5_oof.t3_history.REPLAY:
            spec["protocol"]["mode"] = mode
        elif mode == t5_oof.t1_history.MODE:
            spec["protocol"]["historical_rules"] = {"evidence_mode": mode}
        with study.track(training, "fit", spec) as trial:
            fit = methods.run_methods(rows, model_store, result_store=store, methods=methods.list_methods(target),
                                      data_version=feeds[target], cutoff=spec["cutoff"], min_train_dates=2, fold_dates=2)
            run = Path(fit["run_dir"])
            ids[target] = run.name
            trial.result = {"T1": {"runs": {"own_return": run.name}}, "T2": {"run": run.name},
                            "T3": {"run_id": run.name}}[target]
            if mode == t5_oof.t3_history.REPLAY:
                trial.result["mode"] = mode
            elif target == "T1" and mode == t5_oof.t1_history.MODE:
                trial.result["evidence_mode"] = mode
        registered[target] = run, store
    return ids, feeds, registered


class T5OOFTest(unittest.TestCase):
    def test_historical_run_paths_labels_and_evidence(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            project = Layout(**{key: root / key for key in ("source", "data", "training", "results", "analysis", "formal")})
            first = datetime(2024, 3, 1, 21, 5, tzinfo=timezone.utc)
            ids, feeds, _ = write_upstream_runs(project, first, historical_replay=True)
            args = dict(run_ids=ids, delivery_ids=feeds, cutoff="2025-01-01")
            with t5_oof.OOFJoin(project, "engineering", **args, historical_replay=True) as join:
                forecasts = join.lookup(first + timedelta(days=11, hours=17), market="SPY", sector="XLK", asset="CUSIP-A")
            self.assertEqual({k: v["upstream_evidence_mode"] for k, v in forecasts.items()},
                             {"T1": t5_oof.t1_history.MODE, "T2": t5_oof.t2_history.MODE, "T3": t5_oof.t3_history.REPLAY})
            self.assertEqual(forecasts["T3"]["upstream_label_version"], "T3-contiguous-gross-open-to-fifth-close-v1")
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                t5_oof.OOFJoin(project, "engineering", **args)
            import sqlite3
            from contextlib import closing
            path = project.path("training", "engineering", "research_trials.sqlite3")
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE attempts SET result=json_remove(result,'$.mode') WHERE json_extract(result,'$.run_id')=?",
                           (ids["T3"],))
            with self.assertRaisesRegex(ValueError, "Unregistered or incomplete"):
                t5_oof.OOFJoin(project, "engineering", **args, historical_replay=True)

    def test_old_t1_registration_remains_advertised_for_historical_v1(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            project = Layout(*(root / key for key in ("source", "data", "training", "results", "analysis", "formal")))
            training = project.scope("training", "engineering")
            cutoff = "2025-01-01"
            mode = t5_oof.t1_history.MODE
            for rules, run in (({"evidence_mode": mode}, "a" * 64),
                               ({"evidence_mode": mode, "additional_minute_sources": "extended"}, "b" * 64)):
                protocol = {"target": "T1", "historical_rules": rules}
                with study.track(training, "fit", {"cutoff": cutoff, "delivery_id": run, "protocol": protocol}) as trial:
                    trial.result = {"evidence_mode": mode, "runs": {"own_return": run}}
            report = t5_oof.registration_status(project, "engineering", cutoff=cutoff, historical_replay=True)
            self.assertEqual(report["T1"]["run_id"], "a" * 64)

    def test_registered_outputs_asof_and_provenance(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            project = Layout(**{name: root / name for name in ("source", "data", "training", "results", "analysis", "formal")})
            first = datetime(2024, 3, 1, 21, 5, tzinfo=timezone.utc)
            ids, feeds, registered = write_upstream_runs(project, first)

            def index(**overrides):
                args = dict(run_ids=ids, delivery_ids=feeds, cutoff="2025-01-01")
                return t5_oof.OOFJoin(project, "engineering", **{**args, **overrides})

            kwargs = dict(market="SPY", sector="XLK", asset="CUSIP-A")
            # At the opening of day 12 the day-11 EOD forecast can first be used.
            signal = first + timedelta(days=11)
            entry = signal + timedelta(hours=17)
            with index() as joined:
                before = joined.lookup(entry - timedelta(microseconds=1), **kwargs)
                after = joined.lookup(entry, **kwargs)
                self.assertLess(before["T3"]["decision_at"], signal.isoformat())
                self.assertEqual(set(after), set(t5_oof.LABELS))
                for target, pred in after.items():
                    self.assertEqual(pred["run_id"], ids[target])
                    self.assertEqual(pred["decision_at"], signal.isoformat())
                    self.assertEqual(pred["available_at"], entry.isoformat())
                    self.assertLess(pred["train_labels_through"], pred["decision_at"])
                run, results = registered["T3"]
                values = []
                for name in methods.DEFAULT_PAIR:
                    fold = after["T3"]["fold"]
                    _, path = methods._read_fold(run / name / f"fold-{fold:05d}", run.name, name, fold, result_store=results)
                    values.append(next(row["prediction"] for row in methods._read_rows(path) if row["sample_id"] == "11"))
                self.assertEqual(after["T3"]["prediction"], sum(values) / 2)
                self.assertNotIn("T3", joined.lookup(entry, market="SPY", sector="XLE", asset="CUSIP-A"))
                with self.assertRaisesRegex(ValueError, "sequential"):
                    joined.lookup(signal, **kwargs)
                self.assertFalse(joined.lookup(first + timedelta(days=20), **kwargs))
            with self.assertRaisesRegex(ValueError, "cutoff|delivery"):
                index(cutoff="2024-10-01")
            with self.assertRaisesRegex(ValueError, "delivery"):
                index(delivery_ids={**feeds, "T1": feeds["T2"]})
            run, result = registered["T3"]
            fold = after["T3"]["fold"]
            receipt_path = run / methods.DEFAULT_PAIR[0] / f"fold-{fold:05d}" / "receipt.json"
            receipt = storage.read(receipt_path)
            # A later documented model release takes precedence over the reconstructed clock.
            later = entry + timedelta(minutes=20)
            storage.write(receipt_path, {**receipt, "model_available_at": later.isoformat()})
            with index() as joined:
                latest = joined.lookup(entry, **kwargs).get("T3")
                self.assertTrue(latest is None or latest["decision_at"] < signal.isoformat())
                self.assertEqual(joined.lookup(later, **kwargs)["T3"]["available_at"], later.isoformat())
            storage.write(receipt_path, receipt)
            r, path = methods._read_fold(run / methods.DEFAULT_PAIR[0] / "fold-00003", run.name,
                                         methods.DEFAULT_PAIR[0], 3, result_store=result)
            with path.open("ab") as stream:
                stream.write(b" ")
            with index() as joined, self.assertRaisesRegex(ValueError, "checksum"):
                joined.lookup(entry, **kwargs)

