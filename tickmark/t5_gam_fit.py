"""Fit both T5 estimators on identical mature prefixes and freeze the all-history fits."""
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import methods, storage, t5_data, t5_gam
from .layout import safe_child


def _phase(at, expiry):
    if not expiry:
        return "unknown"
    due = methods._utc(expiry)
    if at < due:
        return "before_due"
    return "at_due" if at == due else "past_due"


def prepare(source_rows, cutoff, delivery_id, extra_names):
    details = {}
    feature_gaps, label_gaps, extra_gaps, price_sources = (Counter() for _ in range(4))
    mode, version, horizon = t5_data.label_contract(True)
    def checked():
        for r in source_rows:
            if (r["target"], r["unit"], r["delivery_id"], r["evidence_mode"], r["horizon"],
                r["label_version"], r["feature_version"], r["benchmark"], r["clock"]) != (
                    "T5", "USD", delivery_id, mode, horizon, version, t5_data.FEATURE_VERSION,
                    "fixed_horizon_exit", "regular_half_hour"):
                raise ValueError("Review violates the registered T5 contract")
            x, ext = r["features"], r["extended_features"]
            if x is not None and len(x) != len(t5_data.FEATURES):
                raise ValueError("Unexpected T5 base features")
            if ext is not None and (x is None or r["extension_missing_reason"] or
                                    len(ext) != len(t5_data.FEATURES) + len(extra_names)
                                    or tuple(ext[:len(x)]) != tuple(x) or not np.isfinite(ext).all()):
                raise ValueError("Invalid extended T5 feature vector")
            if ext is None and not r["extension_missing_reason"] and x is not None:
                raise ValueError("Missing extended inputs without a reason")
            mark, known, source = r.get("price_at"), r.get("price_known_at"), r.get("price_source")
            if ext is not None and (not mark or not known or not source or
                    not methods._utc(mark) <= methods._utc(known) <= methods._utc(r["decision_at"])):
                raise ValueError("Extended position valuation lacks an available price")
            details[r["sample_id"]] = (ext, r["fixed_exit_at"], r["holding_id"], r["extension_missing_reason"],
                                        mark, known, source)
            for counter, value in ((feature_gaps, r["missing_reason"]), (label_gaps, r["label_missing_reason"]),
                                   (extra_gaps, r["extension_missing_reason"]), (price_sources, r["price_source"])):
                if value:
                    counter[value] += 1
            yield r
    indexed, content = methods._rows_and_manifest(checked(), methods._utc(cutoff, cutoff=True))
    outcomes = []
    for decision, maturity, meta, x in indexed:
        ext, due, holding, extra_gap, mark, known, source = details[meta["sample_id"]]
        outcomes.append(dict(sample_id=meta["sample_id"], asset=meta["asset"], decision_at=meta["decision_at"],
                             end_at=meta["end_at"], label_available_at=meta["label_available_at"],
                             label_missing_reason=meta["label_missing_reason"], holding_id=holding,
                             phase=_phase(decision, due), fixed=meta["simple_baseline"], y=meta["y"],
                             base_gap=meta["missing_reason"], state_gap=extra_gap,
                             state_price_at=mark, state_price_known_at=known, state_price_source=source))
    coverage = dict(reviews=len(indexed), mature_labels=sum(row[1] is not None for row in indexed),
                    first_decision=indexed[0][2]["decision_at"], last_decision=indexed[-1][2]["decision_at"],
                    feature_gaps=dict(feature_gaps), label_gaps=dict(label_gaps), state_gaps=dict(extra_gaps),
                    state_price_sources=dict(price_sources), base_content_sha256=content)
    return indexed, details, outcomes, coverage


def train_models(indexed, details, outcomes, units, training_path, *, minimum, optimization, extra_names, base_reference=None, matched_control=False):
    records = {}
    total_new = 0
    groups = ["base", "state"]
    eligible = [i for i,r in enumerate(indexed) if r[1] is not None and r[3] is not None and not r[2]["missing_reason"]]
    state_n = sum(details[indexed[i][2]["sample_id"]][0] is not None for i in eligible)
    if matched_control and 0 < state_n < len(eligible):
        groups.append("matched")
    for name in groups:
        def features(i):
            row = indexed[i]
            if row[2]["missing_reason"]:
                return None
            extended = details[row[2]["sample_id"]][0]
            if name == "matched":
                return row[3] if extended is not None else None
            return row[3] if name == "base" else extended

        valid = [i for i in range(len(indexed)) if features(i) is not None]
        valid_set = set(valid)
        mature = sorted((indexed[i][1], i) for i in valid if indexed[i][1] is not None)
        train_x = np.array([features(i) for _, i in mature], dtype=float)
        train_y = np.array([indexed[i][2]["y"] for _, i in mature], dtype=float)
        train_dates = set()
        prefix = 0
        folds = []
        final_effects = None
        for fold, indices in enumerate([*units, []]):
            final = fold == len(units)
            start = None if final else indexed[indices[0]][0]
            while prefix < len(mature) and (final or mature[prefix][0] < start):
                train_dates.add(indexed[mature[prefix][1]][0].date())
                prefix += 1
            possible = [i for i in indices if i in valid_set]
            ready = prefix >= 2 and (len(train_dates) >= (2 if final else minimum)) and fold > 0
            if name != "base" and not final and not possible:
                ready = False
            parent = base_reference if base_reference and name == "base" else training_path
            folder = safe_child(parent, name, "final" if final else f"fold-{fold:05}")
            training_ids = storage.digest([indexed[i][2]["sample_id"] for _, i in mature[:prefix]])
            identity = dict(fold="final" if final else fold, validation_start=start.isoformat() if start else None,
                            train_rows=prefix, train_dates=len(train_dates), validation_rows=len(indices),
                            first_train_date=str(min(train_dates)) if train_dates else None,
                            last_train_date=str(max(train_dates)) if train_dates else None,
                            train_sample_ids_sha256=training_ids, validation_features=len(possible),
                            label_mature_through=mature[prefix-1][0].isoformat() if prefix else None,
                            fitted=ready)
            fresh = {}
            def build(temp):
                if ready:
                    fresh["gam"] = t5_gam.PenalizedSplineGAM(optimization=optimization).fit(train_x[:prefix], train_y[:prefix])
                    fresh["tree"] = methods._model("shallow_gbr").fit(train_x[:prefix], train_y[:prefix])
                    joblib.dump(fresh, temp / "models.joblib", compress=3)
                storage.write(temp / "receipt.json", dict(identity=identity,
                              model_sha256=storage.file_hash(temp / "models.joblib") if ready else None))
            with threadpool_limits(limits=1):
                if base_reference and name == "base" and not folder.is_dir():
                    raise ValueError("The registered base reference has an incomplete fold")
                added = storage.publish(folder, build)
                total_new += 2 * int(ready and added)
                receipt = storage.read(safe_child(folder, "receipt.json"))
                model = safe_child(folder, "models.joblib")
                if receipt["identity"] != identity or (storage.file_hash(model) if ready else None) != receipt["model_sha256"]:
                    raise ValueError("T5 fold identity or model checksum mismatch")
                estimators = fresh or (joblib.load(model) if ready else {})
                for i in indices:
                    outcomes[i]["fold"] = fold
                    outcomes[i][name + "_reason"] = (outcomes[i]["base_gap"] or
                        (outcomes[i]["state_gap"] if name != "base" else "") or
                        ("" if ready else "insufficient_mature_training"))
                    for kind in ("gam", "tree"):
                        outcomes[i][name + "_" + kind] = None
                if ready and possible:
                    predict_x = np.array([features(i) for i in possible])
                    for kind, estimator in estimators.items():
                        values = estimator.predict(predict_x)
                        if not np.isfinite(values).all():
                            raise ValueError("Nonfinite T5 prediction")
                        for i, value in zip(possible, values, strict=True):
                            outcomes[i][name + "_" + kind] = float(value)
                if ready and final:
                    center = np.median(train_x, axis=0)
                    columns = list(t5_data.FEATURES) + (list(extra_names) if name == "state" else [])
                    final_effects = {}
                    for k, column in enumerate(columns):
                        grid = np.quantile(train_x[:, k], [.1, .5, .9])
                        design = np.tile(center, (len(grid), 1))
                        design[:, k] = grid
                        final_effects[column] = {"input_p10_p50_p90": grid.tolist(),
                            "prediction_usd_at_other_input_medians": estimators["gam"].predict(design).tolist()}
            folds.append({**identity, "receipt_sha256": storage.file_hash(safe_child(folder, "receipt.json"))})
        records[name] = dict(folds=folds[:-1], final=folds[-1], final_effects=final_effects,
                             complete_inputs=len(valid), fixed_comparable_full=sum(
                                 indexed[i][2]["simple_baseline"] is not None for _, i in mature),
                             phases_full=dict(Counter(outcomes[i]["phase"] for _, i in mature)))
    if matched_control and "matched" not in groups:
        for row in outcomes:
            for kind in ("gam","tree"):
                row["matched_" + kind] = row["base_" + kind] if row["state_" + kind] is not None else None
    return records, total_new
