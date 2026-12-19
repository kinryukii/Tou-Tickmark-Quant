"""Use the published historical dual-frequency feature snapshot for T2."""
from collections import defaultdict
import math
import re

from . import data, labels, storage, t1_history, t1_history_panel, t1_samples, t2_samples
from .layout import safe_child

MODE = t1_history.MODE
FEATURE_VERSION = "t2-shared-historical-lag1-last30-v1"
RULES = {
    "inputs": "Already frozen shared T1 historical features, excluding T1 outcomes.",
    "daily": "Industry and parent 5/20-session returns through the prior completed session; industry volatility and turnover.",
    "members": "Shared historical 13F and then-public sector ETF holdings; reuse daily breadth and 30-minute statistics.",
    "labels": "Independent T2 industry and parent five-session outcomes, admitted at each historical publication bound.",
    "availability": "Historical bar rule; data vendor revisions and capture times are not certified live measurements.",
}
LABEL_INDEX = "label-supply-v1.json"
LABEL_FILE = "five-session-sector-labels.parquet"
PROJECTION = ("asset", "parent", "decision_session", "entry_session", "end_session", "decision_at", "available_at", "end_at",
              "y", "sector_gross_total_return", "parent_gross_total_return", "label_known_by", "historical_missing_reason")


def _label_files(project, cutoff, label_index=None):
    root = safe_child(project.data, "T2", "daily")
    if label_index is not None and not re.fullmatch(r"label-supply-[0-9a-f]{64}\.json", label_index):
        raise ValueError("Expected a versioned T2 label index filename")
    index = safe_child(root, label_index or LABEL_INDEX)
    supply = storage.read(index)
    if label_index and label_index != f"label-supply-{storage.digest(supply)}.json":
        raise ValueError("Versioned T2 label index differs from its frozen identity")
    if supply["target"] != "T2" or data._day(supply["development_read_cutoff_exclusive"]) > cutoff:
        raise ValueError("T2 label index exceeds the historical boundary")
    parts = []
    for entry in supply["source_receipts"]:
        folder = safe_child(root, entry["directory"])
        receipt = safe_child(folder, "source.json")
        if storage.file_hash(receipt) != entry["receipt_sha256"]:
            raise ValueError("T2 label source receipt has changed")
        source = storage.read(receipt)
        first, last = map(data._day, entry["decision_sessions"])
        maturity = data._stamp(entry["conservative_label_known_by"])
        if not first <= last <= data._day(entry["observation_end"]) < maturity[:10] < cutoff:
            raise ValueError("T2 label publication or observation boundary is invalid")
        if list(source["decision_sessions"]) != [first, last] or data._stamp(source["label_known_by_conservative_utc"]) != maturity:
            raise ValueError("T2 label source and index clocks disagree")
        path = safe_child(folder, LABEL_FILE)
        if not path.is_file() or not re.fullmatch("[0-9a-f]{64}", source["parquet_sha256"]):
            raise ValueError("Missing T2 historical label payload or checksum")
        parts.append((path, source["parquet_sha256"], first, last, maturity, entry["scheduled_rows"]))
    if not parts:
        raise ValueError("Empty T2 historical label index")
    return storage.file_hash(index), parts


def _hierarchy(project, cutoff):
    path = safe_child(project.data, t2_samples.HIERARCHY)
    book = storage.read(path)
    effective = max(data._stamp(book["published_at"]), data._stamp(book.get("effective_at", book["published_at"])))
    sectors = book["sectors"]
    if (book["schema"] != 1 or effective[:10] >= cutoff or not sectors or "daily_delivery_id" in book or
            any(x["market"] != "US" or x["level"] != "sector" or x["parent"] != "SPY" for x in sectors.values())):
        raise ValueError("Historical T2 v1 requires a published US top-level sector map to SPY")
    return storage.file_hash(path), effective, sorted(sectors)


def preflight(project, cutoff, snapshot=None, *, label_index=None):
    """Identify source bindings from metadata before any model inputs are read."""
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T2 historical cutoff exceeds the development boundary")
    default = dict(target="T2", scope="development", kind="real", cutoff=cutoff, evidence_mode=MODE)
    try:
        if snapshot is None:
            root = project.path("training", "development", "t1", "historical-inputs")
            ids = sorted(p.name for p in root.iterdir() if re.fullmatch("[0-9a-f]{64}", p.name)) if root.is_dir() else []
            # Additional T1 coverage needs an explicit T2 source change.
            if len(ids) > 1:
                legacy = []
                for identity in ids:
                    try:
                        if t1_history_panel.rules_for(project, identity, cutoff) == t1_history.RULES:
                            legacy.append(identity)
                    except (OSError, KeyError, TypeError, ValueError):
                        continue
                if len(legacy) == 1:
                    ids = legacy
            if len(ids) != 1:
                raise ValueError("Select one complete shared T1 historical feature snapshot")
            snapshot = ids[0]
        rules = t1_history_panel.rules_for(project, snapshot, cutoff)
        state = t1_history_panel.state_for(project, snapshot, cutoff, rules)
        label_id, parts = _label_files(project, cutoff, label_index)
        hierarchy_id, _, sectors = _hierarchy(project, cutoff)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return {**default, "ready": False, "missing": [str(exc)], "status": "waiting_for_historical_inputs"}
    binding = {"t1_feature_snapshot": snapshot, "label_index_sha256": label_id, "hierarchy_sha256": hierarchy_id,
               "cutoff": cutoff, "rules": RULES}
    if label_index is not None:
        default["label_index"] = label_index
    return {**default, "ready": True, "missing": [], "status": "historical_inputs_frozen", "delivery_id": storage.digest(binding),
            "source_binding": binding, "feature_names": t2_samples.feature_names(sectors), "dual_frequency_id": snapshot,
            "feature_version": FEATURE_VERSION, "minute_partitions": state.get("minute_partitions"),
            "label_partitions": len(parts)}


def _observed_labels(parts, cutoff, sectors):
    import pyarrow.parquet as pq
    result = {}
    for path, digest, first, last, maturity, count in parts:
        with pq.ParquetFile(path) as pf:
            if pf.metadata.num_rows != count:
                raise ValueError("T2 historical label count changed")
            for i in range(pf.num_row_groups):
                group = pf.metadata.row_group(i)
                for key in ("decision_session", "entry_session", "end_session", "label_known_by"):
                    stats = group.column(pf.schema.names.index(key)).statistics
                    if key == "label_known_by" and stats is not None and stats.null_count == group.num_rows:
                        continue
                    if (stats is None or not stats.has_min_max or
                            any(data._day(str(stamp)[:10]) >= cutoff for stamp in (stats.min, stats.max))):
                        raise ValueError("T2 historical label bounds are unproven")
            if storage.file_hash(path) != digest:
                raise ValueError("T2 label integrity failed")
            for batch in pf.iter_batches(columns=PROJECTION, batch_size=1024, use_threads=False):
                for r in batch.to_pylist():
                    day, sector = r["decision_session"], r["asset"]
                    if not first <= day <= last or sector not in sectors or r["parent"] != "SPY" or (day, sector) in result:
                        raise ValueError("Unexpected or duplicate historical label identity")
                    if r["y"] is not None:
                        if (not r["decision_session"] < r["entry_session"] <= r["end_session"]
                                or not data._stamp(r["end_at"]) <= maturity
                                or data._stamp(r["label_known_by"]) != maturity or r["historical_missing_reason"]
                                or not math.isclose(r["y"], labels.relative(r["sector_gross_total_return"], r["parent_gross_total_return"]), rel_tol=1e-12, abs_tol=1e-15)):
                            raise ValueError("Invalid T2 historical outcome clock or relative return")
                    result[day, sector] = r
    return result


def prepare(project, state):
    cutoff = state["cutoff"]
    snapshot = state["dual_frequency_id"]
    label_index = state.get("label_index")
    current = preflight(project, cutoff, snapshot, label_index=label_index)
    if not current["ready"] or current["delivery_id"] != state["delivery_id"]:
        raise ValueError("T2 inputs changed after registration")
    _, effective, sectors = _hierarchy(project, cutoff)
    _, parts = _label_files(project, cutoff, label_index)
    outcomes = _observed_labels(parts, cutoff, sectors)
    days = defaultdict(dict)
    rules = t1_history_panel.rules_for(project, snapshot, cutoff)
    t1state = t1_history_panel.state_for(project, snapshot, cutoff, rules)
    archived_rows, _ = t1_history_panel.load(project, t1state)
    for row in archived_rows:
        day, asset = row["decision_at"][:10], row["asset"]
        if row["decision_at"] >= effective and (asset == "SPY" or (day, asset) in outcomes):
            days[day][asset] = row
    feature_index = {name: i for i, name in enumerate(t1_samples.FEATURES)}
    own_fields = ("volatility_20", "dollar_volume_change_20", "research_pool_breadth", "research_pool_dispersion",
                  "daily_member_coverage", "member_last30_return", "member_last30_realized_vol", "minute_member_coverage")
    identity_features = {s: [float(k == s) for k in sectors] for s in sectors}
    result = []
    for key, outcome in sorted(outcomes.items()):
        day, asset = key
        panel = days.get(day, {})
        if asset not in panel:
            continue
        own, parent = panel[asset], panel.get("SPY")
        clock, start, end = (data._stamp(outcome[k]) for k in ("decision_at", "available_at", "end_at"))
        for bar in (own, parent):
            if bar and (bar["decision_at"], bar["available_at"], bar["end_at"]) != (clock, start, end):
                raise ValueError("T2 label clocks differ from the shared feature snapshot")
        features = baseline = available = None
        minute_count = 0
        reason = own["missing_reason"]
        if own["features"] is not None and parent and parent["features"] is not None:
            values, benchmark = own["features"], parent["features"]
            momentum = [values[feature_index[k]] - benchmark[feature_index[k]] for k in ("ret_5", "ret_20")]
            baseline = momentum[1]
            available = max(own["features_available_at"], parent["features_available_at"], effective)
            minute_count = round(values[feature_index["minute_member_coverage"]] * own["member_count"])
            if minute_count < 1:
                raise ValueError("T2 feature row lacks a complete member minute window")
            features = [*momentum, *(values[feature_index[k]] for k in own_fields), 1.0, *identity_features[asset]]
        elif not reason:
            reason = "SPY shared daily feature missing"
        maturity = data._stamp(outcome["label_known_by"]) if outcome["y"] is not None else None
        result.append(dict(target="T2", asset=asset, benchmark="SPY", unit="return",
            sample_id=f"T2|{MODE}|{asset}|{day}", decision_at=clock, available_at=start, end_at=end,
            clock="historical_bar_proxy_close_plus_5", horizon="5_sessions", delivery_id=state["delivery_id"],
            feature_version=FEATURE_VERSION, label_version=t2_samples.LABEL_VERSION, features=features,
            features_available_at=available, y=outcome["y"], label_available_at=maturity,
            missing_reason=reason, label_missing_reason=outcome["historical_missing_reason"] or "",
            simple_baseline=baseline, member_count=own["member_count"], minute_member_count=minute_count))
    return result
