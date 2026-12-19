"""Bind T5 development fits to the measured equivalent GAM implementation."""
import math
from pathlib import Path
import re
from importlib.metadata import version

from . import storage
from .layout import Layout, safe_child
from .t5_gam import OPTIMIZATIONS, PARAMS


def verified(project, benchmark_id):
    if not isinstance(benchmark_id, str) or not re.fullmatch("[0-9a-f]{64}", benchmark_id):
        raise ValueError("T5 GAM benchmark requires a SHA-256 receipt identity")
    if isinstance(project, Layout):
        layout = project
    else:
        root = Path(project).absolute()
        layout = Layout.from_config(root, storage.read(safe_child(root, "config", "project.json")))
    path = layout.path("training", "engineering", "t5", "gam-benchmark", benchmark_id, "benchmark.json")
    receipt = storage.read(path)
    if storage.digest(receipt) != benchmark_id or receipt.get("schema") != "tickmark_t5_gam_performance_v1":
        raise ValueError("Invalid T5 GAM performance receipt")
    code_root = Path(__file__).resolve().parents[1]
    expected = {"engine": storage.file_hash(code_root / "tickmark" / "t5_gam.py"),
                "benchmark": storage.file_hash(code_root / "tools" / "t5_gam_benchmark.py")}
    versions = {name: version(name) for name in ("numpy", "scipy", "scikit-learn")}
    if (receipt["source_hashes"] != expected or receipt["method_parameters"] != PARAMS
            or receipt["versions"] != versions or receipt["threads"] != 1):
        raise ValueError("T5 GAM benchmark differs from the active code, estimator or package versions")
    stages = receipt["stages"]
    if [r["stage"] for r in stages] != list(range(len(OPTIMIZATIONS))):
        raise ValueError("T5 GAM benchmark requires the reference and all five rounds")
    for i, row in enumerate(stages):
        if (row["change"] != OPTIMIZATIONS[i] or row["action_mismatches"] != 0
                or not 0 <= row["max_abs_prediction_error_usd"] <= 1e-7
                or not math.isfinite(row["fit_predict_seconds"]) or row["fit_predict_seconds"] <= 0
                or row["peak_working_set_bytes"] <= 0
                or row["seconds_x_peak_bytes"] != row["fit_predict_seconds"] * row["peak_working_set_bytes"]):
            raise ValueError("T5 GAM stage failed resource or equivalence verification")
    chosen = min(stages, key=lambda row: (row["seconds_x_peak_bytes"], row["stage"]))
    if receipt["selected_by_measurement"] != chosen["stage"]:
        raise ValueError("T5 GAM optimization does not match measured ranking")
    return {"optimization": chosen["stage"], "benchmark_id": benchmark_id,
            "peak_working_set_bytes": int(chosen["peak_working_set_bytes"]),
            "fit_predict_seconds": chosen["fit_predict_seconds"], "fixture": receipt["fixture"],
            "max_abs_prediction_error_usd": chosen["max_abs_prediction_error_usd"],
            "action_mismatches": chosen["action_mismatches"], "source_hashes": expected}
