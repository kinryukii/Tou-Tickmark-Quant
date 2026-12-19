"""Coverage for the registered T6 next-open quantiles, on as-published development data."""
import argparse
from bisect import bisect_right
from datetime import datetime, timedelta
from functools import lru_cache
import json
from operator import gt, lt

from . import data, pipeline, storage, study, t6_open_history, t6_roster, t6_vintage, t6_vintage_delivery
from .layout import safe_child
from .resources import JobMeter


METHOD = "t6-next-open-three-lines-admission-v1"
SECTION_START = "### T6 当前训练方案：个股、所属行业和大盘共同定线"
SECTION_END = "## 手算复核"
METRICS = (
    "candidate", "point_in_time_sector", "adjacent_close_any_vintage", "adjacent_close_by_freeze",
    "stock_history_E", "stock_recent_A", "sector_history_B", "market_history_C",
    "eod_adjacent_gap", "E_on_eod_gap_close_by_freeze", "A_on_eod_gap_close_by_freeze",
    "B_on_eod_gap_close_by_freeze", "C_on_eod_gap_close_by_freeze",
    "proxy_q05_breach", "proxy_q95_breach",
)


def _at_freeze(close_at):
    return (datetime.fromisoformat(close_at) + timedelta(minutes=5)).isoformat()


def _visible(versions, clock):
    stop = bisect_right(versions, clock, key=lambda row: row["published_at"])
    return versions[stop - 1] if stop else None


def _history(bars):
    gaps = [t6_open_history.signed_gap(prior, bar) for prior, bar in zip(bars, bars[1:])]
    recent_bars = bars[-21:]
    returns = sum(prior is not None and bar is not None and prior["close"] is not None
                  and bar["close"] is not None and bar["split_ratio"] is not None
                  for prior, bar in zip(recent_bars, recent_bars[1:]))
    recent = sum(value is not None for value in gaps[-20:]) >= 15
    five_day_return = len(bars) >= 6 and all(
        bar is not None and bar["close"] is not None and (i == 0 or bar["split_ratio"] is not None)
        for i, bar in enumerate(bars[-6:])
    )
    ordered = sorted(value for value in gaps if value is not None)
    enough = len(ordered) >= t6_open_history.MIN_PAIRS and any(
        value is not None for value in gaps[-t6_open_history.STALE_SESSIONS:])
    return gaps, ordered if enough else (), recent and returns >= 15, recent and five_day_return


def _first_bar(versions, *fields):
    return next((bar for bar in versions if all(bar[field] is not None for field in fields)), None)


def coverage(sessions, members, peers, prices, first, last):
    days = sorted(sessions)
    price_assets = {asset for asset, _ in prices}
    counts = {name: [0, set(), set(), set()] for name in METRICS}

    def add(metric, asset, day, sector):
        item = counts[metric]
        item[0] += 1
        item[1].add(asset)
        item[2].add(day)
        if sector is not None:
            item[3].add(sector)

    @lru_cache(maxsize=1024)
    def history(asset, i, clock):
        start = max(0, i - t6_open_history.LOOKBACK)
        bars = [_visible(prices.get((asset, day), ()), clock) for day in days[start:i + 1]]
        return bars[-1], _history(bars)

    for i, (day, next_day) in enumerate(zip(days, days[1:])):
        if not first <= day <= last:
            continue
        clock = _at_freeze(sessions[day][1])
        if clock >= sessions[next_day][0]:
            raise ValueError("Decision clock must precede the next regular open")
        for asset, roster in members.items():
            if data._membership(roster, day, clock) is None:
                continue
            industry = data._membership(peers.get(asset, ()), day, clock)
            sector = industry["sector"] if industry else None
            add("candidate", asset, day, sector)
            if industry:
                add("point_in_time_sector", asset, day, sector)
            if asset not in price_assets:
                continue
            reference, (stock, anchor, recent, _) = history(asset, i, clock)
            by_freeze = reference is not None and reference["close"] is not None
            if by_freeze:
                add("adjacent_close_by_freeze", asset, day, sector)
            historical_close = _first_bar(prices.get((asset, day), ()), "close")
            if historical_close is not None:
                add("adjacent_close_any_vintage", asset, day, sector)
            opening = _first_bar(prices.get((asset, next_day), ()), "open", "split_ratio")
            after_close = t6_open_history.signed_gap(historical_close, opening) is not None
            if after_close:
                add("eod_adjacent_gap", asset, day, sector)
            if not anchor:
                continue
            add("stock_history_E", asset, day, sector)
            if recent:
                add("stock_recent_A", asset, day, sector)
            label = t6_open_history.signed_gap(reference, opening)
            evaluable = by_freeze and label is not None
            if evaluable:
                add("E_on_eod_gap_close_by_freeze", asset, day, sector)
                for fraction, metric, compare in (
                    (.05, "proxy_q05_breach", lt),
                    (.95, "proxy_q95_breach", gt),
                ):
                    if compare(label, t6_open_history._quantile(anchor, fraction)):
                        add(metric, asset, day, sector)
                if recent:
                    add("A_on_eod_gap_close_by_freeze", asset, day, sector)
            if not recent or not industry or industry["benchmark"] not in price_assets:
                continue
            _, (sector_gaps, _, _, sector_recent) = history(industry["benchmark"], i, clock)
            if not sector_recent:
                continue
            add("sector_history_B", asset, day, sector)
            if evaluable:
                add("B_on_eod_gap_close_by_freeze", asset, day, sector)
            if "SPY" not in price_assets:
                continue
            _, (market, _, _, market_recent) = history("SPY", i, clock)
            if market_recent and sum(None not in trio for trio in zip(stock, sector_gaps, market)) >= 60:
                add("market_history_C", asset, day, sector)
                if evaluable:
                    add("C_on_eod_gap_close_by_freeze", asset, day, sector)

    return {name: {"stock_days": rows, "stocks": len(assets), "dates": len(dates), "sectors": len(sectors)}
            for name, (rows, assets, dates, sectors) in counts.items()}


def run():
    project, meter = pipeline.LAYOUT, JobMeter()
    state, roster, files, _, _ = t6_vintage_delivery._snapshot(
        project.data, pipeline.CUTOFF, expanded=True, earlier_roster=True)
    contract = safe_child(project.source, "docs", "target-contracts.md").read_text(encoding="utf-8")
    start = contract.index(SECTION_START)
    section = contract[start:contract.index(SECTION_END, start)]
    eligible_calendar = t6_roster.read_calendar(project.data, roster)
    first = state["daily_training_first_decision"]
    last = sorted(eligible_calendar)[-2]
    last = min(last, max(item["last"] for item in roster["quarters"]))
    protocol = {
        "target": "T6", "method": METHOD, "exposure": "2025_exposed_development",
        "decision_clock": "regular_close_plus_five_minutes",
        "response": "next_regular_open_over_adjacent_close_minus_one",
        "evaluation_scope": "coverage_only", "delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
        "first_decision": first, "last_decision": last, "history_sessions": 120, "minimum_history_pairs": 60,
        "recent_sessions": 20, "minimum_recent_pairs": 15, "quantiles": [.05, .90, .95],
        "candidate_models": ["E", "A", "B", "C"], "minimum_mature_training_dates": 60,
        "minimum_training_tail_dates_per_side": 10, "outer_fold_sessions": 20,
        "date_weight": "equal_per_date", "alphas": [.001, .01, .1], "blocks": [10, 5, 20],
    }
    spec = {
        "protocol": protocol, "protocol_id": storage.digest(protocol), "fit_identity": None,
        "contract_sha256": storage.digest(section),
        "implementation": pipeline._implementation(
            "t6_overnight_coverage", "t6_open_history", "t6_vintage_delivery", "t6_vintage", "t6_roster", "data"),
    }
    with study.track(project.scope("training", "development"), "evaluation", spec) as trial:
        result = project.path("results", "development", "t6", "overnight-lines", trial.key)
        receipt_path = safe_child(result, "coverage.json")

        def build(temp):
            sessions, members = t6_roster.read(project.data, roster, state["cutoff"])
            prices, peers = t6_vintage_delivery.load_daily(
                safe_child(project.data, "T6"), files, expanded=True, include_peers=True)
            bounded = t6_vintage._bounded_prices(prices, sessions, state["cutoff"])
            metrics = coverage(sessions, members, peers, bounded, first, last)
            storage.write(temp / "coverage.json", {
                "run": trial.key, "spec": spec, "status": "development_coverage_complete",
                "fit_count": 0, "coverage": metrics, "resources": meter.snapshot(),
                "data_limitations": {
                    "same_unit_close_at_freeze": "no standalone pre-open corporate action delivery in scope",
                    "cash_distributions": "not identified in this daily delivery; gap metrics are price proxies",
                    "market": "SPY coverage counts require admitted T6 price vintages",
                    "open_arrival": "daily open has post-session publication only; no timely confirmation evidence",
                    "quotes_and_original_intents": "no bound size-bearing quotes or original T7 orders in this coverage",
                    "qualified_executable_lines": 0, "paired_executable_samples": 0,
                },
            })

        reused = not storage.publish(result, build)
        receipt = storage.read(receipt_path)
        if receipt["run"] != trial.key or receipt["spec"] != spec:
            raise ValueError("T6 coverage receipt does not match the registered design")
        trial.result = {"run": trial.key, "receipt": str(receipt_path), "reused": reused, "fit_count": 0}
        return {**trial.result, "coverage": receipt["coverage"], "resources": receipt["resources"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coverage",))
    parser.parse_args()
    print(json.dumps(run(), ensure_ascii=False))


if __name__ == "__main__":
    main()
