"""T5 V4 development supply: point-in-time industry Ridge OOF minus matched SPY OOF.

This is a new sector-relative forecast, not the retired direct relative Ridge.
All input IDs are frozen before decoding. No trade/price, model fit, or scoring.
"""
from bisect import bisect_right
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from . import (labels, pipeline, storage, t1_fit, t1_history, t2_etf, t2_etf_state,
               t2_training, t12_backtest as preset, t12_backtest_signals as shared)
from .layout import safe_child


VERSION = "t5-v4-sector-ridge-minus-mature-spy-5d-v1"
CUTOFF = "2026-01-01"


def binding(project, plan_key):
    """Resolve just the two development forecasts. No dependence on a T3 model."""
    spec = storage.read(safe_child(preset.folder(project, "training", plan_key), "plan.json"))
    if (storage.digest(spec) != plan_key or spec["schema"] != preset.SCHEMA
            or spec["policy"] != preset.policy() or spec["policy"]["cutoff_exclusive"] != CUTOFF
            or pipeline.CONFIG["development_end_exclusive"] != CUTOFF):
        raise ValueError("T5 sector supply requires an unchanged development plan")
    # Verify the original shared delivery and its completed trial, without reading
    # a changed T3 plan, its holdings, or the T2 observation's evaluation payload.
    receipt = shared.verify(project, plan_key, spec)
    t1, t2 = spec["T1"], spec["T2"]
    ref = t2_training._t1_reference(project, "development", t1["snapshot"], CUTOFF, historical=True)
    if (ref != t1["forecast"] or ref["primary_forecast"]["method"] != t1_fit.PRIMARY
            or ref["primary_forecast"]["cutoff"] != CUTOFF or ref["output"] != "own_return"):
        raise ValueError("Wrong T1 SPY reference")
    run = t2["industry_run"]
    source, _ = preset._fit(project, run, t2_etf.VARIANT, by_run=True)
    state = t2_etf.preflight(project, pipeline.CONFIG, snapshot=t1["snapshot"])
    if (not state["ready"] or state["delivery_id"] != source["delivery_id"]
            or source["cutoff"] != CUTOFF or source["protocol"]["leading"] != t2_etf.DESIGN["leading"]):
        raise ValueError("Changed T2 Ridge inputs, folds or horizon")
    base = project.path("results", "development", "t2", t2_etf.VARIANT, run)
    manifest = storage.read(safe_child(base, "manifest.json"))
    if manifest["run"] != run or manifest["files"]["state.jsonl.gz"] != t2["state_sha256"]:
        raise ValueError("Changed T2 industry release")
    signals = manifest["files"]["signals.jsonl.gz"]
    shared._bound(safe_child(base, "signals.jsonl.gz"), signals)
    return dict(version=VERSION, cutoff=CUTOFF, plan=plan_key, snapshot=t1["snapshot"],
                t1=ref, industry_run=run, sectors=t2["sectors"], industry_method="own_spy",
                industry_signal_sha256=signals, plan_release=receipt["sha256"],
                calendar=state["binding"]["calendar"], module=storage.file_hash(Path(__file__)),
                evidence_mode="historical_proxy_open_to_fifth_close", available="next_session_open")


class Panel:
    """Latest same-origin pair whose trading interval contains the review."""
    def __init__(self, sources, rows):
        self.sources = sources
        self.run_id = storage.digest(sources)
        self.rows = {k: [] for k in sources["sectors"]}
        self.starts = {k: [] for k in sources["sectors"]}
        for row in rows:
            k = row["sector"]
            if self.starts[k] and self.starts[k][-1] >= row["available_at"]:
                raise ValueError("Unordered T5 sector forecast")
            self.starts[k].append(row["available_at"])
            self.rows[k].append(row)

    def lookup(self, review_at, sector):
        if not isinstance(review_at, datetime) or review_at.utcoffset() is None:
            raise ValueError("T5 expects an aware review clock")
        at = review_at.astimezone(timezone.utc).isoformat()
        if at[:10] >= CUTOFF:
            raise ValueError("Outside T5 development")
        j = bisect_right(self.starts.get(sector, ()), at) - 1
        if j < 0:
            return None
        row = self.rows[sector][j]
        return dict(row, run_id=self.run_id) if at < row["end_at"] else None


def _pair(calendar, spy, industry, sectors):
    days = sorted(calendar)
    index = {d: i for i, d in enumerate(days)}
    market = {}
    for r in spy:
        if r["asset"] != "SPY" or r["prediction"] is None:
            continue
        at = shared._clock(r["decision_at"])
        d = at[:10]
        if (d not in index or d in market or r["unit"] != "return" or not isfinite(r["prediction"])
                or r["method"] != t1_fit.PRIMARY or shared._clock(r["features_available_at"]) > at):
            raise ValueError("Invalid T1 mature SPY prediction")
        market[d] = (at, shared._clock(r["available_at"]), shared._clock(r["end_at"]), r["prediction"])
    previous = ""
    for row in industry:
        d = shared._day(row)
        if d <= previous:
            raise ValueError("T2 industry dates out of order")
        previous = d
        if d not in market:
            continue
        at, start, end, parent = market[d]
        i = index[d]
        if (i + 5 >= len(days) or shared._clock(row["decision_at"]) != at or at != calendar[d][2]
                or start != calendar[days[i+1]][0] or end != calendar[days[i+5]][1]
                or not at < start < end or end[:10] >= CUTOFF):
            raise ValueError("T5 T1/T2 origins or five-session endpoints differ")
        for sector in sectors:
            own = row["lead_forecast"].get(sector, {}).get("own_spy")
            if own is None:
                continue
            if not isfinite(own):
                raise ValueError("Invalid sector forecast")
            yield dict(sector=sector, benchmark="SPY", decision_at=at, available_at=start, end_at=end,
                       prediction=labels.relative(own, parent), spy_prediction=parent,
                       sector_prediction=own)


def load(project, plan_key, *, expected_run=None):
    sources = binding(project, plan_key)
    if expected_run is not None and storage.digest(sources) != expected_run:
        raise ValueError("T5 sector input changed after registration")
    calendar = t1_history._calendar([safe_child(project.data, p) for p in sources["calendar"]], CUTOFF)
    path = project.path("results", "development", "t2", t2_etf.VARIANT,
                        sources["industry_run"], "signals.jsonl.gz")
    market = t1_fit.iter_oof(project, "development", sources["t1"], method=t1_fit.PRIMARY)
    return Panel(sources, _pair(calendar, market, t2_etf_state._rows(path), sources["sectors"]))
