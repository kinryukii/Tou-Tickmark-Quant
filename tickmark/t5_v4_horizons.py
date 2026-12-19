"""Incremental T5-V4 horizons. Fixed liquidation contrasts, never a learned continuation."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from decimal import Decimal as D
import gzip
import json
import time

import numpy as np

from . import account, pipeline, storage, t5_replay, t5_data
from . import t5_v4_inputs as inputs, t5_v4_actions as value, t5_v4_prepare as base
from .layout import safe_child
from .resources import JobMeter
from .t5_reconstruct import clock_pairs

MIN = timedelta(minutes=1)


def path_stats(op, closes, terminal):
    """Close-to-close path statistics, including entry and liquidation opens."""
    values = np.concatenate(([op], closes, [terminal]))
    if not np.isfinite(values).all() or np.min(values) <= 0:
        return None
    peak = np.maximum.accumulate(values)
    return dict(mae=float(1 - np.min(values)/op), mdd=float(np.max(1-values/peak)),
                profit_giveback=float((peak[-1] - terminal)/op))


def horizon(at, end, chronology, tape, prices):
    """Archived unadjusted opens. Admit only independently confirmed neutral intervals."""
    dates, ix, sessions, settlement = chronology
    if end is None or not at < end or str(end.date()) >= base.STOP:
        return dict(gap="no_future_clock")
    days = dates[ix[str(at.date())]:ix[str(end.date())]+1]
    if end >= sessions[days[-1]][1]:
        return dict(gap="short_session")
    if any(base._missing(prices, day) for day in days[1:]):
        return dict(gap="action_unresolved")
    left = (at-sessions[days[0]][0])//MIN
    right = (end-sessions[days[-1]][0])//MIN
    first = inputs.quote(tape, days[0], left)
    last = inputs.quote(tape, days[-1], right)
    if not first or not last or first[0] <= 0 or last[0] <= 0:
        return dict(gap="no_executable_minute")
    maturity = max(end + 2*MIN, sessions[days[-1]][1] + 5*MIN)
    if str(maturity.date()) >= base.STOP:
        return dict(gap="immature")
    r = last[0]/first[0]-1
    result = dict(end_at=(end+MIN).isoformat(), available_at=maturity.isoformat(),
                  r=r, loss=int(r<0), downside2=min(r,0)**2,
                  start_quote=first[3], exit_quote=last[3])
    closes = []
    for j, day in enumerate(days):
        if day not in tape:
            return dict(result, path_gap="missing_session")
        bars, bad = tape[day][:2]
        a = left if j == 0 else 0
        b = right if day == days[-1] else len(bars)
        if (bad[a:b].any() or not np.isfinite(bars[a:b,3:5]).all() or np.any(bars[a:b,4] <= 0)):
            return dict(result, path_gap="missing_or_untraded_interval")
        closes.append(bars[a:b,3])
    result["path"] = path_stats(first[0], np.concatenate(closes), last[0])
    if len(days) > 1 and result["path"]:
        opens = [float(tape[d][0][0,0]) for d in days[1:]]
        if all(np.isfinite(o) and o > 0 for o in opens):
            result["overnight_loss"] = max([0.] + [float(1.-o/tape[d][0][-1,3])
                                                     for o, d in zip(opens, days[:-1])])
    if not result["path"]:
        result["path_gap"] = "invalid_price"
    return result


def sell(book, asset, clock, tape, chronology):
    dates, ix, sessions, settlement = chronology
    bar = base._hist_bar(tape, asset, clock, sessions, settlement, "historical")
    if not bar:
        return None
    branch = t5_replay._fork(book)
    leg = value.leg(branch, asset, D(0), clock, bar, "exit")
    if not leg or leg["unfilled"]:
        return None
    return dict(at=clock.isoformat(), settle_at=bar["settle_at"], proof=bar["evidence"],
                volume=bar["volume"], price=leg["price"], quantity=leg["quantity"],
                fee=leg["fee"], tax=leg["tax"], nav=branch.snapshot({})["nav_after_tax"])


def supplementary(row, label, book, env, tape, prices, next_at, same_at):
    at = datetime.fromisoformat(row["at"])
    asset = row["asset"]
    out = dict(sample=row["sample"])
    if row["state_gap"]:
        return dict(out, gap="unconfirmed_state")
    due = datetime.fromisoformat(row["fixed_exit"]) if row["fixed_exit"] else None
    now = sell(book, asset, at, tape, env)
    if now:
        out["immediate"] = now
    if label.get("pair_usd") is not None and row["mark"]:
        out["Y_normalized"] = D(label["pair_usd"])/(D(row["H"])*D(str(row["mark"])))
    for h, end in (("H1",next_at),("H2",same_at),("H3",due)):
        data = horizon(at, end, env, tape, prices)
        out[h] = data
        if "gap" in data:
            continue
        if not now:
            data["cash_gap"] = "current_capacity_or_settlement"
            continue
        future = sell(book, asset, end, tape, env)
        if not future:
            data["cash_gap"] = "future_capacity_or_settlement"
            continue
        # Only cash, a neutral share path and zero-interest USD. Receipt settlement
        # may change cash availability, never the common terminal wealth here.
        y = D(future["nav"]) - D(now["nav"])
        if h == "H2":
            if label.get("pair_usd") is None or y != D(label["pair_usd"]):
                raise ValueError("Inconsistent H2 receipt")
            data["paired_reference"] = row["sample"]
        else:
            data.update(exit=future, contrast_usd=y)
    return out


def _read(folder, name):
    with gzip.open(safe_child(folder, name+".jsonl.gz"), "rb") as stream:
        for line in stream:
            yield json.loads(line)


def build(project, plan, src, key, folder, expected, protocol):
    started = time.monotonic()
    meter = JobMeter()
    p = plan["calendar"]
    c, successor = t5_data._calendar(t5_data.shared_calendar_parts(project.data, p["shared_calendar"],
                                                                    base.STOP), p["source_identity"])
    dates = sorted(c)
    ix = {d:i for i,d in enumerate(dates)}
    env = dates, ix, c, base.settlement_clocks(c)
    clocks = {at: same if not gap else None for _,at,same,gap in clock_pairs(c,successor)}
    following = dict(zip(clocks,list(clocks)[1:]))
    positions = {h["holding"]:h for h in _read(src, "holdings") if not h["reason"]}
    days = defaultdict(set)
    for h in positions.values():
        j = ix[h["entry_session"]]
        days[h["asset"]].update(dates[j:j+8])
    prices = inputs.daily_panel(project.data, plan, days)
    sources = inputs.minute_sources(project.data, plan, days)
    used, counts = {}, Counter()
    evidence = storage.read(safe_child(src, "evidence.json"))
    current, last = None, None
    with gzip.GzipFile(filename=str(folder/"horizons.jsonl.gz"), mode="wb", compresslevel=3, mtime=0) as out:
        for row, label in zip(_read(src,"reviews"), _read(src,"labels"), strict=True):
            if row["sample"] != label["sample"]:
                raise ValueError("Mismatched parent rows")
            asset = row["asset"]
            if current != asset:
                tape = inputs.minute_tape(project.data,c,prices[asset],sources[asset],days[asset],used,Counter())
                if any(list(v) != evidence.get(k) for k, v in used.items()):
                    raise ValueError("Unexpected minute proof")
                current = asset
            if last != row["holding"]:
                pos = positions[row["holding"]]
                book = account.Account(plan["starting_cash"])
                for e in pos["events"]:
                    book.apply(e)
                if book.positions[asset] != D(pos["shares"]) or book.basis[asset] != D(pos["basis"]):
                    raise ValueError("Holding changed")
                last = row["holding"]
            at = datetime.fromisoformat(row["at"])
            rec = supplementary(row,label,book,env,tape,prices[asset],following.get(at),clocks[at])
            for h in ("H1","H2","H3"):
                data = rec.get(h,{})
                if "r" in data:
                    counts[h+"_return"] += 1
                if "contrast_usd" in data or "paired_reference" in data:
                    counts[h+"_paired"] += 1
                    if not row["feature_gaps"]:
                        counts[h+"_paired_complete_inputs"] += 1
                if data.get("path"):
                    counts[h+"_path"] += 1
                    if not row["feature_gaps"]:
                        counts[h+"_path_complete_inputs"] += 1
            counts["normalized"] += int("Y_normalized" in rec)
            counts["rows"] += 1
            out.write(storage.encode(rec)+b"\n")
    if counts["rows"] != expected["reviews"] or counts["H2_paired"] != expected["paired"]:
        raise ValueError("Parent review coverage changed")
    path = folder/"horizons.jsonl.gz"
    result = dict(protocol=key, parent=protocol["parent"], counts=dict(counts), sha256=storage.file_hash(path),
                  size=path.stat().st_size, elapsed_s=round(time.monotonic()-started,2),
                  resources=meter.snapshot(), training_started=False)
    storage.write(folder/"receipt.json", result)


def run(project, key):
    parent_path = project.path("training","development","t5","protocols",key,"protocol.json")
    plan = storage.read(parent_path)
    if (storage.digest(plan)!=key or plan["cutoff"]!=base.STOP or plan["fit"] is not False or
            plan["implementation"]!=storage.file_hash(base.__file__) or plan["scope"]!="development"):
        raise ValueError("Invalid V4 base")
    modules = (inputs, value, account, base.t5_reconstruct, base.t5_execution_supply,
               base.t5_history_minutes, base.t5_history_daily, t5_replay, t5_data,
               base.t5_history_build, base.t3_backtest_rules, base.t5_sector_oof, base.t3_backtest_delivery)
    if (plan["sources"] != {m.__name__: storage.file_hash(m.__file__) for m in modules}
            or pipeline.CONFIG["development_end_exclusive"] != base.STOP or plan["formal_test"] is not False):
        raise ValueError("Source version mismatch")
    src=safe_child(project.data,"T5","reconstruction",key,"v4")
    rc=base.verify(src,key)
    protocol=dict(target="T5", stage="T5-V4-horizon-supplement", scope="development", parent=key,
                  base_sha=storage.file_hash(src/"manifest.json"), cutoff=base.STOP, fit=False,
                  file=storage.file_hash(__file__),
                  rule="H1 wait one review then liquidate, H2 same local time, H3 original due; cash until terminal, "
                       "no re-entry, no active orders, no corporate-action gap or invented volume. Historical proxy. "
                       "Minute-close path between executable opens only with full traded coverage. Not gseq.")
    uid=storage.digest(protocol)
    p=project.path("training","development","t5","protocols",uid)
    storage.publish(p,lambda tmp:storage.write(tmp/"protocol.json",protocol))
    if storage.read(p/"protocol.json")!=protocol:
        raise ValueError("Supplement protocol mismatch")
    target=safe_child(project.data,"T5","reconstruction",uid,"v4")
    storage.publish(target,lambda tmp:build(project,plan,src,uid,tmp,rc["counts"],protocol))
    result=storage.read(target/"receipt.json")
    if (result["protocol"]!=uid or result["parent"]!=key or result["sha256"]!=storage.file_hash(
            safe_child(target,"horizons.jsonl.gz"))):
        raise ValueError("Invalid supplement")
    path=project.path("results","development","t5","preparation",uid)
    storage.publish(path,lambda tmp:storage.write(tmp/"coverage.json",result))
    if result!=storage.read(path/"coverage.json"):
        raise ValueError("Coverage mismatch")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",required=True)
    print(storage.encode(run(pipeline.LAYOUT,parser.parse_args().base)).decode())
