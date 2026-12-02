"""Run with python -B -m tickmark from the project root."""
import argparse
import json
import sys

from . import pipeline, storage
from .resources import JobMeter


def main():
    parser = argparse.ArgumentParser(description="Tou Tickmark Quant · development research CLI")
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("status", help="inspect real delivery metadata without reading market rows")
    cmd.add_parser("acceptance", help="use a generated synthetic delivery and verify ticket 001")
    cmd.add_parser("train", help="fit the two T3 methods on the admitted real development partitions")
    reuse = cmd.add_parser("evaluate", help="load existing out-of-fold predictions, without fitting")
    reuse.add_argument("--scope", choices=["engineering", "development"], default="development")
    reuse.add_argument("--weight-a", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "status":
        return pipeline.status(), 0
    meter = JobMeter()
    if args.command == "evaluate":
        ref_file = pipeline.VAR / args.scope / "last_fit.json"
        if not ref_file.is_file():
            return {"status": "no_saved_fit", "scope": args.scope}, 2
        return pipeline.evaluate(storage.read(ref_file), meter, fixed_weight=args.weight_a), 0
    acceptance = args.command == "acceptance"
    if acceptance:
        from . import fixture
        scope = "engineering"
        version = storage.file_hash(fixture.__file__)[:16]
        root = fixture.write_fixture(pipeline.VAR / "fixtures" / version)
    else:
        current = pipeline.status()
        if not current["ready"]:
            return current, 2
        scope = "development"
        root = pipeline.CONFIG["data_root"]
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
           "real_training_started": False, "real_data_rows_read": 0}
    storage.atomic_write(pipeline.VAR / scope / "acceptance.json", out)
    return out, 0


if __name__ == "__main__":
    try:
        result, code = main()
    except (ValueError, KeyError, OSError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=True), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2, ensure_ascii=True, default=str))
    sys.exit(code)
