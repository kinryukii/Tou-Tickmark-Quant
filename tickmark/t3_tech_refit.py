"""Two XLK ranking challenges under the frozen T3 five-session relative-return target."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
import gzip
import json
from math import isfinite, prod, sqrt
from statistics import mean, pstdev

import numpy as np
from threadpoolctl import threadpool_limits

from . import data, storage, t2_dcc, t3_direction_features, t3_direction_models, t3_pairwise
from .methods import _utc

SECTOR = "XLK"
OBSERVATION = "d3eb25ddd18cb43ee1168330fbb4b28101efecdb7345c1ac8ccc8e06349b8f1c"
DCC_RUN = "a942fa72dc5ac4481c3982f3bab790267182632f9236dfff1ce3fab9e3549207"
ARCHIVE_CUTOFF = "2026-01-01"
T2_VARIANT = "industry_observation_tech_subsectors"
ETFS = ("SOXX", "XSD", "IGV")
SYMBOLS = (SECTOR, *ETFS)
CORRELATION = ("rolling", "shrinkage", "dcc")
REGRESSORS = ("elastic_net", "shallow_gbr")
PAIRWISE = "pairwise"
ETF_FIELDS = ("relative_10", "relative_20", "relative_10_x_stock_strength", "relative_20_x_stock_strength")
ETF_COLUMNS = {symbol: tuple(symbol.lower() + "_" + suffix for suffix in ETF_FIELDS) for symbol in ETFS}
NORMALIZED = ("signal_realized_in_pre_event_volatility",)
BASE_NAMES = t3_direction_features.BASE_FEATURES
R1_NAMES = BASE_NAMES + t3_direction_features._columns(ETF_COLUMNS["SOXX"])
R2_NAMES = (t3_direction_features.ENHANCED_FEATURES
            + t3_direction_features._columns((*ETF_COLUMNS["SOXX"], *ETF_COLUMNS["XSD"],
                                             *ETF_COLUMNS["IGV"], *NORMALIZED)))
CORR_NAMES = t3_direction_features._columns(("tech_etf_mean_correlation", "correlation_x_stock_strength",
                                            "correlation_x_realized_strength"))
ROUND_METHODS = {
    1: ("tech_r1_base_pairwise", *(f"tech_r1_soxx_{method}" for method in (*REGRESSORS, PAIRWISE))),
    2: (*(f"tech_r2_{method}" for method in (*REGRESSORS, PAIRWISE)),
        *(f"tech_r2_{kind}_pairwise" for kind in CORRELATION)),
}
PLAN = {
    "target": "original stock five-session total return less XLK over the same execution window",
    "round1": "base matched pairwise; add SOXX-to-XLK historical proxy to the common three-model panel",
    "round2": "keep base and SOXX; add XSD and IGV context, observable signal path and leave-one-out industry peers",
    "dcc": "separate final same-algorithm diagnostic: average SOXX/XSD/IGV residual correlation and two predeclared interactions",
    "coverage": "all complete base-feature rows remain eligible; missing supplemental inputs have explicit masks",
    "membership": "no certificate of historical stock-to-subsector membership; ETF state is shared XLK context",
    "normalization": "realized stock move over pre-signal 20-session stock volatility times square root of elapsed sessions",
    "regression": t3_direction_models.PARAMS,
    "pairwise": t3_pairwise.PARAMS[t3_pairwise.PAIRWISE],
}


def _artifact(layout, variant, run, name, cutoff):
    report = layout.path("analysis", "development", "t2", variant, run, "report.json")
    folder = layout.path("results", "development", "t2", variant, run)
    manifest = storage.read(folder / "manifest.json")
    receipt = storage.read(report)
    sha = manifest["files"].get(name)
    if (manifest.get("run") != run or receipt.get("run") != run or not sha
            or receipt.get("cutoff", receipt.get("spec", {}).get("cutoff")) != cutoff):
        raise ValueError(f"Incompatible frozen T2 development artifact: {variant}/{name}")
    return receipt, sha


def sources(layout, cutoff):
    """Inspect only development report and manifest metadata before trial registration."""
    if cutoff != ARCHIVE_CUTOFF:
        return {"status": "narrower_cutoff_excludes_frozen_t2_archives", "cutoff": cutoff}
    observation, state = _artifact(layout, T2_VARIANT, OBSERVATION, "state.jsonl.gz", cutoff)
    _, signals = _artifact(layout, T2_VARIANT, OBSERVATION, "signals.jsonl.gz", cutoff)
    dcc, correlation = _artifact(layout, "tech_subsector_dcc", DCC_RUN, "dcc-asof.jsonl.gz", cutoff)
    if (observation["design"]["state"]["parent"] != SECTOR
            or observation["design"]["state"]["daily_state_lag_sessions"] != 1
            or not set(SYMBOLS) <= set(observation["summary"]["symbols"])
            or dcc["spec"]["base_observation_run"] != OBSERVATION
            or dcc["spec"]["base_signal_sha256"] != signals):
        raise ValueError("T2 technology state or DCC clock lineage differs from the registered source")
    return {
        "status": "frozen_prior_bar_historical_proxy",
        "cutoff": cutoff,
        "observation": OBSERVATION,
        "observation_input": observation["input_id"],
        "state_sha256": state,
        "signals_sha256": signals,
        "dcc": DCC_RUN,
        "dcc_asof_sha256": correlation,
        "membership": PLAN["membership"],
    }


def _rows(layout, variant, run, name, checksum, cutoff):
    path = layout.path("results", "development", "t2", variant, run, name)
    if storage.file_hash(path) != checksum:
        raise ValueError(f"Frozen T2 input checksum differs for {name}")
    prior = ""
    limit = _utc(cutoff, cutoff=True)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            day = row["session"]
            if not prior < day < cutoff or _utc(row["decision_at"]) >= limit:
                raise ValueError(f"Out of order or out-of-bound T2 technology state in {name}")
            prior = day
            yield row


@dataclass
class Context:
    prices: object
    state: dict
    correlation: dict
    audit: dict
    pre_signal_volatility: dict = field(default_factory=dict)


def _state(layout, binding, cutoff, sessions):
    history = {symbol: deque(maxlen=20) for symbol in SYMBOLS}
    state = {}
    for row in _rows(layout, T2_VARIANT, OBSERVATION, "state.jsonl.gz", binding["state_sha256"], cutoff):
        day = row["session"]
        for symbol, series in history.items():
            series.append(row["state"].get(symbol, {}).get("return_1"))
        if day not in sessions:
            continue
        estimates = {}
        for symbol, values in history.items():
            for width in (10, 20):
                sample = list(values)[-width:]
                estimates[symbol, width] = (prod(1.0 + x for x in sample) - 1.0
                                             if len(sample) == width and all(x is not None for x in sample)
                                             else None)
        values = {
            symbol: tuple(None if estimates[symbol, width] is None or estimates[SECTOR, width] is None
                          else estimates[symbol, width] - estimates[SECTOR, width] for width in (10, 20))
            for symbol in ETFS
        }
        state[day] = (_utc(row["decision_at"]), values)
    return state


def _average_correlation(symbols, packed):
    names = tuple(symbols)
    matrix = t2_dcc._unpack(packed, len(names))
    indices = [names.index(symbol) for symbol in ETFS]
    values = [float(matrix[a, b]) for i, a in enumerate(indices) for b in indices[i + 1:]]
    if not all(isfinite(x) and -1.00000001 <= x <= 1.00000001 for x in values):
        raise ValueError("Invalid frozen T2 technology residual correlation")
    return mean(values)


def _correlation(layout, binding, cutoff, sessions):
    forecast = {
        row["session"]: row
        for row in _rows(layout, "tech_subsector_dcc", DCC_RUN, "dcc-asof.jsonl.gz",
                         binding["dcc_asof_sha256"], cutoff)
        if row["session"] in sessions and set(ETFS) <= set(row["symbols"])
    }
    correlations = {}
    for anchor in _rows(layout, T2_VARIANT, OBSERVATION, "signals.jsonl.gz", binding["signals_sha256"], cutoff):
        day = anchor["session"]
        row = forecast.get(day)
        if row is None:
            continue
        known = anchor["relationship"]
        symbols = row["symbols"]
        if row["decision_at"] != anchor["decision_at"] or symbols != known["symbols"]:
            raise ValueError("T2 rolling, shrinkage and DCC origin or support differs")
        packed = (known["residual_sample_corr"], known["residual_ledoit_wolf_corr"],
                  row["packed_correlation"]["dcc"])
        correlations[day] = (_utc(row["decision_at"]), dict(zip(
            CORRELATION, (_average_correlation(symbols, values) for values in packed), strict=True)))
    return correlations


def project(loaded, layout, cutoff):
    binding = sources(layout, cutoff)
    sessions = loaded[2]
    state = correlation = {}
    if "observation" in binding:
        state = _state(layout, binding, cutoff, sessions)
        correlation = _correlation(layout, binding, cutoff, sessions)
    stock_clock_state = {day: value for day, value in state.items() if value[0] <= _utc(sessions[day][2])}
    stock_clock_correlation = {day: value for day, value in correlation.items() if value[0] <= _utc(sessions[day][2])}
    audit = {**binding,
             "sector_context_dates": {symbol: sum(any(x is not None for x in values[symbol])
                                                 for _, values in stock_clock_state.values()) for symbol in ETFS},
             "same_clock_correlation_dates": len(stock_clock_correlation)}
    return Context(loaded[-1], stock_clock_state, stock_clock_correlation, audit)


def _normalize_signal(raw, context):
    signal = raw.get("signal_event") or raw
    start = signal.get("signal_at")
    realized = signal.get("signal_realized_change")
    age = signal.get("signal_age_sessions")
    if not start or realized is None or age is None or context is None:
        return None
    if _utc(start) > _utc(raw["decision_at"]):
        raise ValueError("T3 signal starts after its prediction clock")
    key = (raw["asset"], start)
    cache = context.pre_signal_volatility
    if key not in cache:
        prices = context.prices
        anchor = prices.index[start[:10]]
        history = prices.days[max(0, anchor - 21):anchor]
        vol = None
        if len(history) == 21:
            try:
                bars = [data._asof(prices, raw["asset"], day, start) for day in history]
                if bars[0]["tri_segment"] == bars[-1]["tri_segment"]:
                    vol = pstdev(data.total_return(a["tri_close"], b["tri_close"])
                                 for a, b in zip(bars, bars[1:]))
            except LookupError:
                pass
        cache[key] = vol
    vol = cache[key]
    return realized / (vol * sqrt(max(1, age))) if vol else None


def _supplement(values, strength):
    return (*values, *(None if value is None or strength is None else value * strength for value in values))


def features(raw, context):
    """Use the common base population. Missing time-safe optional history becomes masked."""
    if (raw.get("industry") or raw.get("benchmark")) != SECTOR or raw.get("base_features") is None:
        return {}
    day = raw["decision_at"][:10]
    decision = _utc(raw["decision_at"])
    strength = raw.get("strength20", raw.get("rank_predictions", {}).get("relative_20"))
    clock, state = context.state.get(day, (decision, {})) if context is not None else (decision, {})
    if clock > decision:
        state = {}
    soxx, xsd, igv = (_supplement(state.get(symbol, (None, None)), strength) for symbol in ETFS)
    normalized = _normalize_signal(raw, context)
    r1 = (*raw["base_features"], *t3_direction_features._additions(soxx))
    r2 = (*raw["enhanced_features"], *t3_direction_features._additions((*soxx, *xsd, *igv, normalized)))
    timestamp, known = context.correlation.get(day, (decision, {})) if context is not None else (decision, {})
    corr = {}
    if timestamp <= decision and known:
        for kind, value in known.items():
            corr[kind] = (*r2, *t3_direction_features._additions((
                value, None if strength is None else value * strength,
                None if normalized is None else value * normalized)))
    return {"tech_r1_features": r1, "tech_r2_features": r2, "tech_correlation_features": corr,
            "tech_features_available_at": raw["decision_at"],
            "tech_has_soxx": any(x is not None for x in soxx[:2]), "tech_has_normalized_path": normalized is not None,
            "tech_has_xsd": any(x is not None for x in xsd[:2]), "tech_has_igv": any(x is not None for x in igv[:2])}


def _regression_inputs(rows, cutoff):
    # Pack and check both variants once. Each fold then selects its allowed maturity prefix.
    return t3_direction_models.pack(
        ({"sample_id": row["sample_id"], "decision_at": row["decision_at"], "end_at": row["end_at"],
          "industry": SECTOR, "y": row["y"], "label_available_at": row["label_available_at"],
          "features_available_at": row.get("tech_features_available_at", row["features_available_at"]),
          "base_features": row.get("tech_r1_features"),
          "enhanced_features": row.get("tech_r2_features")} for row in rows),
        cutoff=cutoff)


# Both rounds operate on the same projected population. Retain only the last immutable projection.
_RETAINED = (None, None, None)


def _packed(rows, cutoff):
    global _RETAINED
    existing, bound, packed = _RETAINED
    if existing is not rows or cutoff != bound:
        packed = _regression_inputs(rows, cutoff)
        _RETAINED = (rows, cutoff, packed)
    return packed


def _pairwise(rows, start, minimum, names, get):
    def observations():
        for row in rows:
            x = get(row)
            if x is not None:
                clock = (row["features_available_at"] if names == BASE_NAMES else
                         row.get("tech_features_available_at", row["features_available_at"]))
                yield {**row, "features": x, "features_available_at": clock}
    candidates, audit = t3_pairwise.fit_fold(observations(), start, min_train_dates=minimum,
                                            feature_names=names, fit_ridge=False)
    return candidates.get(t3_pairwise.PAIRWISE), audit


def fit(rows_by_sector, prior_oof, start, minimum, cutoff, round_number):
    if round_number not in ROUND_METHODS or _utc(start, cutoff=True) > _utc(cutoff, cutoff=True):
        raise ValueError("Invalid XLK research round or training cutoff")
    rows = rows_by_sector.get(SECTOR, ())
    eligible = lambda row: row.get("tech_r1_features")
    models, audit = {}, {}
    if round_number == 1:
        models["tech_r1_base_pairwise"], audit["tech_r1_base_pairwise"] = _pairwise(
            rows, start, minimum, BASE_NAMES, lambda row: row.get("base_features"))
        if not any(row.get("tech_has_soxx") for row in rows):
            return models, {**audit, "tech_r1_soxx": "no_admitted_etf_context", "baseline_regressors": "frozen_parent"}
        prefix, names, view = "tech_r1_soxx", R1_NAMES, "base"
    else:
        prefix, names, view = "tech_r2", R2_NAMES, "enhanced"
        eligible = lambda row: row.get("tech_r2_features")

    sector = _packed(rows, cutoff).sectors.get(SECTOR)
    if sector is not None:
        _, blocks = sector
        block = blocks.get((view, "relative"))
        if block is not None:
            with threadpool_limits(limits=1):
                fitted, evidence = t3_direction_models._fit_sector(
                    None, {(view, "relative"): block},
                    t3_direction_models._clock_key(_utc(start, cutoff=True)), minimum)
            models[prefix + "_regression"] = fitted.views.get(view)
            audit[prefix + "_regression"] = evidence["views"][view]["relative"]
    models[prefix + "_pairwise"], audit[prefix + "_pairwise"] = _pairwise(rows, start, minimum, names, eligible)

    if round_number == 2:
        diagnostic = [row for row in rows if len(row.get("tech_correlation_features", {})) == len(CORRELATION)]
        for kind in CORRELATION:
            key = f"tech_r2_{kind}_pairwise"
            models[key], audit[key] = _pairwise(diagnostic, start, minimum, (*R2_NAMES, *CORR_NAMES),
                                                lambda row: row["tech_correlation_features"].get(kind))
    return models, {**audit, "baseline_regressors": "frozen_parent"}


def predict(models, validation, round_number):
    output = defaultdict(dict)
    rows = [row for row in validation if row["industry"] == SECTOR]
    row_key = "tech_r1_features" if round_number == 1 else "tech_r2_features"
    for key, estimator in models.items():
        if estimator is None:
            continue
        if key == "tech_r1_base_pairwise":
            get = lambda row: row.get("base_features")
        elif key.startswith("tech_r2_") and any(key == f"tech_r2_{kind}_pairwise" for kind in CORRELATION):
            kind = key.removeprefix("tech_r2_").removesuffix("_pairwise")
            get = lambda row: row.get("tech_correlation_features", {}).get(kind)
        else:
            get = lambda row: row.get(row_key)
        available = [(row["sample_id"], x) for row in rows if (x := get(row)) is not None]
        if not available:
            continue
        matrix = np.asarray([values for _, values in available])
        if key.endswith("_regression"):
            prefix = key.removesuffix("_regression")
            rank = estimator.predict(matrix)["rank_predictions"]
            estimates = {prefix + "_" + name: rank[name] for name in REGRESSORS}
        else:
            estimates = {key: estimator.predict(matrix)}
        for name, values in estimates.items():
            for (sample_id, _), score in zip(available, values, strict=True):
                output[sample_id][name] = float(score)
    return dict(output)
