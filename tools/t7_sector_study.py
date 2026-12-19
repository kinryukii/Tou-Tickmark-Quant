"""Run the registered fixed-market T2 weighting comparison on a frozen T7 development release."""
import argparse
from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path
import re

from tickmark import layout, storage
from tools.t7_market_timing import require


def run(project, parent, study):
    from tools import t7_sector_replay, t7_sector_stats

    require(all(re.fullmatch("[0-9a-f]{64}", item) for item in (parent, study)), "Invalid release identity")
    base = ("development", "t7_position", "hierarchy", parent)
    branch = (*base, "sectors", study)
    recipe = storage.read(project.path("training", *branch, "registration.json"))
    original = storage.read(project.path("training", *base, "registration.json"))
    original_receipt = storage.read(project.path("results", *base, "receipt.json"))
    strength = original["optimization"]["baseline"] | {"market_mode": "fixed", "fixed_equity": 1.0}
    cutoff = recipe["cutoff"]
    require(storage.digest(recipe) == study and storage.digest(original) == recipe["parent"] == parent
            and original_receipt["run_id"] == parent and recipe["scope"] == original_receipt["scope"] == "development"
            and recipe["mode"] == "t7-fixed-market-sector-strength-vs-equal-v1"
            and cutoff == original["cutoff"] == original_receipt["cutoff"] <= "2026-01-01"
            and recipe["parent_files"] == original_receipt["files"]
            and recipe["strength"] == strength and recipe["equal"] == strength | {"sector_mode": "equal"},
            "Mismatched experiment, parent release or fixed-market parameters")

    weights = t7_sector_replay.freeze(project, parent, study)
    daily = t7_sector_replay.score(project, parent, study)
    require(weights == project.path("results", *branch, "weights")
            and daily == project.path("results", *branch, "evaluation", "paired.jsonl"), "Unexpected release paths")
    weight_receipt = storage.read(weights / "receipt.json")
    score_receipt = storage.read(daily.parent / "receipt.json")
    require(all(r["parent"] == parent and r["registration"] == study for r in (weight_receipt, score_receipt))
            and storage.file_hash(daily) == score_receipt["sha256"], "Invalid published research input")
    rows = storage.read_lines(daily)
    require(len(rows) == original_receipt["oos_days"]
            and rows[0]["decision_at"] == original_receipt["first_outer_decision"]
            and rows[-1]["decision_at"] == original_receipt["last_outer_decision"],
            "Incomplete decision calendar")
    for row in rows:
        decision = datetime.fromisoformat(row["decision_at"]).astimezone(timezone.utc).date()
        require(decision < date.fromisoformat(row["valuation_date"]) < date.fromisoformat(cutoff),
                "Outcome exceeds development boundary")
        for arm in ("strength", "equal"):
            require(0 <= row[arm + "_equity"] <= 1 and (row[arm + "_return"] is None or
                    row["joint"] and isfinite(row[arm + "_return"])), "Invalid exposure or gross score")

    result = t7_sector_stats.summarize(rows, *recipe["focus"])
    report = dict(study=study, parent=parent, scope="development", cutoff=cutoff, focus=recipe["focus"],
                  matching=recipe["matching"], evidence=recipe["stage"],
                  weights=str(weights / "receipt.json"), weights_receipt_hash=storage.file_hash(weights / "receipt.json"),
                  scores=str(daily), scores_receipt_hash=storage.file_hash(daily.parent / "receipt.json"),
                  checks={"weights":weight_receipt["checks"], "scores":score_receipt["checks"]},
                  implementation={m:storage.file_hash(f) for m,f in (("report",__file__),
                                  ("replay",t7_sector_replay.__file__),("statistics",t7_sector_stats.__file__))},
                  statistics=result)
    output = project.path("analysis", *branch)
    storage.publish(output, lambda directory: storage.write(directory / "report.json", report))
    require(storage.read(output / "report.json") == report, "Published results differ from replay")
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument("study")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = layout.Layout.from_config(root, storage.read(root / "config" / "project.json"))
    print(run(project, args.parent, args.study))
