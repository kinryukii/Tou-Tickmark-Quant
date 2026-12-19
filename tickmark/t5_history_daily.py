"""T5 retrospective prior-close projections, using physically bounded registered native EOD files."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from datetime import datetime, timezone
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import pstdev
from tempfile import TemporaryDirectory
from time import perf_counter

from . import pipeline, storage
from .data import HARD_STOP
from .data import _day
from .layout import safe_child
from .resources import JobMeter
from .t1_history_daily import _bounds

POLICY = {
    "kind":"historical_daily_proxy", "cutoff_exclusive":HARD_STOP,
    "population":"all T6 native, disclosure-boundary and extension EOD parts with proven date bounds, through the cutoff; apply supplied full-session flag; never select by realized return",
    "key":"holding CUSIP and following NY session; one row per security present in any of the preceding 21 sessions; keys beyond this roster have no recent source coverage",
    "feature":"exact prior 21 NY closes; one-session gross return and population standard deviation of the 20 simple gross returns",
    "clock":"prior close available for next regular-session open (historical convention); historical vendor versions and first releases unverified",
    "actions":"require explicit vendor zero cash/neutral split and corroborating event annotation within the covered native source, or separately screened extension source coverage. Exclude unresolved events/cash units; as-traded verified pure splits use official new/old, vendor_split_adjusted prices already carry a common scale",
    "identity":"require adjacent records of the same traded CUSIP, source and basis, stable across the window; conflicting duplicate holding/day input is unusable",
    "fields":["asset","session","daily_return_1d","daily_volatility_20d","missing_reason"],
    "optimization":["project necessary columns from bounded groups; 2048 rows per read","incremental 21-session windows; one compressed Parquet output per year"],
}


def _entry():
    root = pipeline.LAYOUT.data
    registry_path = safe_child(root,"T6","daily-sources.json")
    inventory = storage.read(registry_path)
    if inventory["development_end_exclusive"] != HARD_STOP:
        raise ValueError("Expected frozen pre-2026 source inventory")
    parts = sorted(inventory["partitions"], key=lambda p:(p["first"],p["path"]))
    admitted=[]
    import pyarrow.parquet as pq
    for p in parts:
        if p["kind"] not in ("native","historical_extension","disclosure_boundary") or not p["first"] <= p["last"] < HARD_STOP:
            raise ValueError("Unadmitted EOD partition")
        path=safe_child(root,p["path"])
        if _bounds(path,"date")!=(p["first"],p["last"]):
            raise ValueError("Historical EOD partition no longer has the registered bounds: "+p["path"])
        actual=storage.file_hash(path)
        file=pq.ParquetFile(path)
        if not {"date","traded_cusip","source","price_basis","close","divCash","splitFactor"}<=set(file.schema.names):
            raise ValueError("Incomplete replacement EOD schema")
        admitted.append({**{k:p[k] for k in ("kind","first","last","path","full_session_flag_applied")},
                         "original_inventory_sha256":p["sha256"],"sha256":actual,
                         "bytes":path.stat().st_size,"rows":file.metadata.num_rows})
    parts=admitted
    calendar = storage.read(safe_child(root,"T4","sources.json"))["shared_calendar"]["parts"]
    if any(not c["first"] <= c["last"] < HARD_STOP for c in calendar):
        raise ValueError("Unadmitted calendar")
    evidence = {}
    for p in parts:
        if p["kind"] == "historical_extension":
            quarter = Path(p["path"]).parts[1]
            path = safe_child(root,"历史扩展",quarter,"公司行动","来源覆盖.csv")
            if path.exists():
                # This small, quarter-scoped coverage index is updated by a separate producer.
                # Freeze just accepted no-action intervals from the same bytes as the digest.
                raw=path.read_bytes()
                accepted=[]
                for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
                    if row["quarter"]!=quarter or not row["start"]<=row["end"]<HARD_STOP:
                        raise ValueError("Invalid historical extension coverage interval")
                    if row["observed_candidates"]=="0" and all(row[k]=="checked" for k in
                            ("Yahoo_actions","dividend_Dolt","split_Dolt")):
                        accepted.append([row["holding_cusip"],row["traded_cusip"],row["start"],row["end"]])
                evidence[quarter] = {"path":path.relative_to(root).as_posix(),"sha256":hashlib.sha256(raw).hexdigest(),
                                     "accepted_no_action_intervals":sorted(accepted)}
    design = dict(policy=POLICY, parts=parts, calendar=calendar, extension_coverage=evidence,
                  source_partition_table=storage.digest(parts), code=storage.file_hash(__file__))
    output = safe_child(root,"T5","historical-daily",storage.digest(design))
    return root,output,design


def _days(root,calendar):
    days=[]
    for c in sorted(calendar,key=lambda p:p["first"]):
        path=safe_child(root,c["path"])
        if storage.file_hash(path)!=c["sha256"]:
            raise ValueError("Calendar changed")
        with path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                day=row["session"]
                if not c["first"]<=day<=c["last"] or (days and day<=days[-1]):
                    raise ValueError("Invalid calendar")
                days.append(day)
    return days


def _absent(value):
    return value is None or (isinstance(value,str) and not value.strip())


def _finite(value):
    try:
        n=float(value)
    except (ValueError,TypeError):
        return None
    return n if math.isfinite(n) else None


def _observation(row, extension_clear, *, action_only=False):
    trade,source,basis=(row.get(k) for k in ("traded_cusip","source","price_basis"))
    price = None if action_only else _finite(row.get("close"))
    cash,split=(_finite(row.get(k)) for k in ("divCash","splitFactor"))
    identity=(trade,source,basis)
    if not trade or not source or basis not in ("as_traded","vendor_split_adjusted"):
        return None,"unverified_identity_or_price_basis"
    if not action_only and (price is None or price<=0):
        return None,"invalid_close"
    if not extension_clear and ("dividend_event_ids" not in row or "split_event_id" not in row):
        return None,"action_coverage_unverified"
    if not extension_clear and row.get('split_day_status') not in ('no_split_observed_in_checked_sources','verified_split'):
        return None,'split_check_unavailable'
    if cash is None or split is None or split<=0:
        return None,"missing_action_fields"
    if cash!=0 or not _absent(row.get("dividend_event_ids")):
        return None,"distribution_share_basis_or_event_unverified"
    official=_finite(row.get("official_new_per_old"))
    has_split=not _absent(row.get("split_event_id"))
    if split!=1 or has_split or row.get("split_day_status")=="verified_split" or (official is not None and official!=1):
        if basis!="as_traded" or not has_split or official is None or official<=0 or row.get("split_day_status")!="verified_split" or not math.isclose(split,official):
            return None,"split_scale_or_event_unverified"
    return (identity,price,split),""



def _clusters(parts):
    cluster=[]
    last=""
    for p in parts:
        if cluster and p["first"]>last:
            yield cluster
            cluster=[]
        last=max(last,p["last"])
        cluster.append(p)
    if cluster:
        yield cluster


def _confirmed_boundary_splits(root, design, parts):
    proof = design.get("split_confirmation")
    if proof is None:
        return frozenset()
    identity, day = proof["receipt"], proof["session"]
    if not re.fullmatch("[0-9a-f]{64}", identity) or not _day(day) < HARD_STOP:
        raise ValueError("T5 boundary split evidence outside development")
    if not any(p["kind"] == "disclosure_boundary" and p["first"] == p["last"] == day
               and p["sha256"] == proof["native_sha256"] for p in parts):
        return frozenset()  # This batch or pilot does not include the supplemented partition.
    receipt = storage.read(safe_child(root, "T5", "reconstruction", identity, "split-check", "coverage.json"))
    if (storage.digest(receipt) != identity or receipt["schema"] != 1
            or receipt["kind"] != "t5_boundary_split_corroboration"
            or receipt["daily"] != design["base_daily"]
            or receipt["session"] != day or receipt["exclusive_cutoff"] != HARD_STOP
            or receipt["native_sha256"] != proof["native_sha256"]):
        raise ValueError("Frozen T5 split confirmation changed")
    assets = set()
    for row in receipt["records"]:
        asset = row["asset"]
        if (row["session"] != day or asset in assets or asset not in receipt["ticker_by_asset"]
                or row["splitFactor"] != 1 or row["divCash"] != 0):
            raise ValueError("Invalid T5 boundary split confirmation")
        assets.add(asset)
    if assets != receipt["ticker_by_asset"].keys():
        raise ValueError("Incomplete T5 boundary split confirmation")
    return frozenset((proof["native_sha256"], asset, day) for asset in assets)


def _rows(root,parts,coverage,audit,split_checks=frozenset()):
    import pyarrow.parquet as pq
    byday=defaultdict(dict)
    for p in parts:
        path=safe_child(root,p["path"])
        if _bounds(path,"date")!=(p["first"],p["last"]):
            raise ValueError("Parquet footer changed or not bounded")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=p["sha256"]:
                raise ValueError("Frozen EOD source version changed: "+p["path"])
            stream.seek(0)
            table=pq.ParquetFile(stream)
            fields=set(table.schema.names)
            asset_col="holding_cusip" if p["kind"]=="historical_extension" else "cusip"
            required={asset_col,"date","traded_cusip","source","price_basis","close","divCash","splitFactor"}
            columns=required|({"full_session_within_disclosure_window"} if p["full_session_flag_applied"] else set())
            if not columns<=fields:
                raise ValueError("Missing identity, action or session columns")
            columns|=fields&{"dividend_event_ids","split_event_id","split_day_status","official_new_per_old"}
            quarter=Path(p["path"]).parts[1] if p["kind"]=="historical_extension" else None
            for batch in table.iter_batches(batch_size=2048,columns=sorted(columns),use_threads=False):
                for r in batch.to_pylist():
                    audit["source_rows"]+=1
                    day=str(r["date"])[:10]
                    if not p["first"]<=day<=p["last"]:
                        raise ValueError("Price date escaped certified physical partition")
                    if p["full_session_flag_applied"] and r["full_session_within_disclosure_window"] is not True:
                        audit["not_full_disclosure_session"]+=1
                        continue
                    asset=r[asset_col]
                    if not isinstance(asset,str) or not asset.strip():
                        audit["no_holding_key"]+=1
                        continue
                    q=coverage.get((quarter,asset,r.get("traded_cusip")))
                    if (p["sha256"], asset, day) in split_checks:
                        if (p["kind"] != "disclosure_boundary" or r["traded_cusip"] != asset
                                or r["price_basis"] != "as_traded" or r["splitFactor"] != 1 or r["divCash"] != 0
                                or r.get("split_day_status") != "no_selected_split_found_in_checked_sources"):
                            raise ValueError("T5 split confirmation no longer matches the native observation")
                        r["split_day_status"] = "no_split_observed_in_checked_sources"
                        audit["corroborated_native_split_checks"] += 1
                    obs=_observation(r, bool(q and q[0]<=day<=q[1]))
                    target=byday[day]
                    if asset in target and target[asset]!=obs:
                        obs=(None,"conflicting_same_security_day")
                        audit["duplicate_conflicts"]+=1
                    target[asset]=obs
    return byday


def _coverage(root,design,parts):
    allowed={Path(p["path"]).parts[1] for p in parts if p["kind"]=="historical_extension"}
    out={}
    for quarter in allowed:
        record=design["extension_coverage"].get(quarter,{})
        for asset,trade,first,last in record.get("accepted_no_action_intervals",()):
            out[quarter,asset,trade]=(first,last)
    return out


def _calculate(root,folder,design,parts):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema=pa.schema([("asset",pa.string()),("session",pa.string()),("daily_return_1d",pa.float64()),
                      ("daily_volatility_20d",pa.float64()),("missing_reason",pa.string())])
    meter=JobMeter(); started=perf_counter()
    days=_days(root,design["calendar"])
    successor=dict(zip(days,days[1:]))
    day_index={d:i for i,d in enumerate(days)}
    coverage=_coverage(root,design,parts)
    split_checks = _confirmed_boundary_splits(root, design, parts)
    audit=Counter(); reasons=Counter(); peryear=Counter(); assets=set()
    state={}; year=None; writer=None
    previous=None
    try:
        for cluster in _clusters(parts):
            rows=_rows(root,cluster,coverage,audit,split_checks)
            first,last=cluster[0]["first"],max(p["last"] for p in cluster)
            begin=day_index[first] if previous is None else day_index[previous]+1
            for index in range(begin,day_index[last]+1):
                day=days[index]; session=successor.get(day)
                if session is None:
                    audit["no_next_development_session"]+=len(rows.pop(day,{}))
                    break
                target=rows.pop(day,{})
                output=[]
                for asset in sorted(state.keys()|target.keys()):
                    old,window,last_seen=state.get(asset,(None,deque(maxlen=20),index))
                    new,why=target.get(asset,(None,"missing_previous_session_close"))
                    if asset in target: last_seen=index
                    if index-last_seen>=21:
                        del state[asset]
                        continue
                    if not why:
                        if old is None: why="missing_prior_level"
                        elif old[0]!=new[0]: why="source_or_security_changed"
                    ret=new[1]*new[2]/old[1]-1 if not why else None
                    window.append((ret,why))
                    state[asset]=(new,window,last_seen)
                    reason=next((r for _,r in reversed(window) if r),"")
                    if len(window)<20: reason=reason or "insufficient_21_sessions"
                    values=([v for v,_ in window] if not reason else None)
                    output.append(dict(asset=asset,session=session,daily_return_1d=values[-1] if values else None,
                                       daily_volatility_20d=pstdev(values) if values else None,missing_reason=reason))
                    reasons[reason or "available"]+=1
                    if values:
                        assets.add(asset); peryear[session[:4]]+=1
                if output:
                    if session[:4]!=year:
                        if writer: writer.close()
                        year=session[:4]
                        writer=pq.ParquetWriter(folder/(year+".parquet"),schema,compression="zstd")
                    writer.write_table(pa.Table.from_pylist(output,schema=schema))
            if rows: raise ValueError("EOD date outside frozen exchange calendar")
            previous=last
    finally:
        if writer: writer.close()
    if audit["corroborated_native_split_checks"] != len(split_checks):
        raise ValueError("Incomplete application of T5 boundary split confirmations")
    files={p.name:storage.file_hash(p) for p in sorted(folder.glob("*.parquet"))}
    return dict(kind=POLICY["kind"],status="historical_proxy_only",parts=len(parts),audit=dict(audit),
                counts=dict(reasons),available_assets=len(assets),available_by_year=dict(peryear),
                files=files,payload_bytes=sum((folder/f).stat().st_size for f in files),
                seconds=round(perf_counter()-started,4),resources=meter.snapshot())


def run(mode, identity=None):
    if identity is None:
        root,out,design=_entry()
    else:
        if mode=="register" or not re.fullmatch("[0-9a-f]{64}",identity):
            raise ValueError("Invalid pinned protocol")
        root=pipeline.LAYOUT.data
        out=safe_child(root,"T5","historical-daily",identity)
        design=storage.read(safe_child(out,"protocol.json"))
        if storage.digest(design)!=identity or design["code"]!=storage.file_hash(__file__):
            raise ValueError("Pinned protocol content or implementation changed")
    out.mkdir(parents=True,exist_ok=True)
    spec=out/"protocol.json"
    if mode=="register":
        if spec.exists() and storage.read(spec)!=design: raise ValueError("Conflicting frozen protocol")
        if not spec.exists(): storage.atomic_write(spec,design)
        return dict(path=str(out),registered=True,parts=len(design["parts"]))
    if not spec.is_file() or storage.read(spec)!=design: raise ValueError("Register before observing EOD data")
    if mode=="pilot":
        with TemporaryDirectory(dir=out,prefix=".pilot-") as temp:
            report=_calculate(root,Path(temp),design,[next(p for p in design["parts"] if p["kind"]=="native")])
        storage.atomic_write(out/"pilot.json",report)
        return report
    if not (out/"pilot.json").is_file(): raise ValueError("Representative source measurement required")
    results=safe_child(out,"features")
    def build(staging):
        proof = design.get("split_confirmation")
        if proof is None:
            receipt = _calculate(root, staging, design, design["parts"])
        else:
            sessions = _days(root, design["calendar"])
            at = sessions.index(proof["session"])
            years = {day[:4] for day in sessions[at + 1:at + 22]}
            if not years:
                raise ValueError("The T5 split confirmation has no following feature window")
            first = next(i for i, d in enumerate(sessions) if d[:4] == min(years))
            last = max(i for i, d in enumerate(sessions) if d[:4] == max(years))
            start_source, end_source = sessions[max(0, first - 21)], sessions[last - 1]
            parts = [part for part in design["parts"] if part["first"] <= end_source and part["last"] >= start_source]
            receipt = _calculate(root, staging, design, parts)
            changed = {year + ".parquet" for year in years}
            if not changed <= receipt["files"].keys():
                raise ValueError("Missing affected T5 daily projection")
            for extra in receipt["files"].keys() - changed:
                safe_child(staging, extra).unlink()
            files = {f: receipt["files"][f] for f in changed}
            materialized = sum(safe_child(staging, f).stat().st_size for f in files)
            base = safe_child(root, "T5", "historical-daily", design["base_daily"], "features")
            previous = storage.read(safe_child(base, "receipt.json"))["files"]
            for file, digest in previous.items():
                if file in changed:
                    continue
                source = safe_child(base, file)
                if storage.file_hash(source) != digest:
                    raise ValueError("Unchanged T5 base projection failed verification")
                os.link(source, safe_child(staging, file))
                files[file] = digest
            receipt.update(files=files, rebuilt_years=sorted(years), source_window=[start_source, end_source],
                           materialized_payload_bytes=materialized,
                           payload_bytes=sum(safe_child(staging, f).stat().st_size for f in files))
        storage.write(staging/"receipt.json",receipt)
    try:
        created=storage.publish(results,build)
    except (ValueError,OSError,KeyError) as exc:
        attempt=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        storage.atomic_write(out/(attempt+"-failure.json"),dict(status="failed",error=str(exc)))
        raise
    report=storage.read(results/"receipt.json")
    if not created and any(storage.file_hash(safe_child(results,f))!=h for f,h in report["files"].items()):
        raise ValueError("Saved T5 historical projection integrity failed")
    return {**report,"source":str(results),"new_payload_bytes":report.get("materialized_payload_bytes",report["payload_bytes"]) if created else 0}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","pilot","run"))
    parser.add_argument("--design")
    args=parser.parse_args()
    print(json.dumps(run(args.mode,args.design),ensure_ascii=True))
