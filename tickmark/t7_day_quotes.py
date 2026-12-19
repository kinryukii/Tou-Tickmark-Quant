"""Bounded historical USD day bars for gaps in a registered T7 nomination inventory.

Quote evidence only. Corporate actions, identity and membership come from the
existing point-in-time native partitions. Daily turnover is never requested.
"""
import argparse
from contextlib import closing
from datetime import date
import json
import math
import re
import sqlite3
import time

import requests

from . import data, pipeline, storage, study
from .layout import safe_child

URL = "https://63.push2his.eastmoney.com/api/qt/stock/kline/get"
RULE = "T7 original USD quote repair inventory"


def _inventory(project, number):
    root = project.scope("training", "development")
    with closing(sqlite3.connect((root / "research_trials.sqlite3").as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT d.id,d.spec,a.result FROM attempts a JOIN designs d ON a.design_id=d.id
            WHERE a.id=? AND a.status='completed' AND d.stage='fit'
              AND json_extract(d.spec,'$.operation')=? AND json_extract(d.spec,'$.protocol.target')='T7'
              AND json_extract(d.spec,'$.protocol.scope')='development'
              AND json_extract(d.spec,'$.protocol.cutoff')=?""", (number, RULE, data.HARD_STOP)).fetchone()
    if not row:
        raise ValueError("Missing registered T7 development inventory")
    key, spec, result = row[0], json.loads(row[1]), json.loads(row[2])
    if storage.digest(dict(stage="fit", spec=spec)) != key or storage.digest(spec["protocol"]) != spec["prior_input"]:
        raise ValueError("T7 source inventory mismatch")
    bounds = spec["protocol"]["price_source"]
    assets = {a:v[0] for a,v in result["assets"].items() if v[3] and v[4] < 1000}
    if not assets or not "2021-01-01" <= bounds["start_day"] <= bounds["last_day"] < data.HARD_STOP:
        raise ValueError("Unbounded daily inputs")
    return dict(target="T7", scope="development", cutoff=data.HARD_STOP, stage="t7-us-day-bars-v1",
                inventory=number, design=key, result=storage.digest(result), daily=bounds["daily"],
                first=bounds["start_day"], last=bounds["last_day"], assets=assets,
                fit=False, formal_test=False, execution_admission=False, provider=URL,
                use="Missing USD unadjusted opens and closes only. No first publication claim.",
                source_fields=["date","open","close"], adjustment=0, interval="daily",
                implementation=storage.file_hash(__file__))


def _request(plan, secid):
    if (not re.fullmatch(r"10[56]\.[A-Z]{1,6}", secid)
            or not "2021-01-01" <= plan["first"] <= plan["last"] < data.HARD_STOP
            or plan["cutoff"] != data.HARD_STOP or plan["provider"] != URL):
        raise ValueError("Invalid development price request")
    return dict(secid=secid, fields1="f1,f2,f3,f4,f5,f6", fields2="f51,f52,f53",
                klt=101, fqt=0, beg=plan["first"].replace("-",""), end=plan["last"].replace("-",""))


def parse(plan, secid, payload):
    _request(plan, secid)
    raw = payload["data"]
    if raw is None:
        return []
    if str(raw["market"])+"."+raw["code"] != secid or not raw.get("name"):
        raise ValueError("Unmatched venue or ticker")
    rows, last = [], ""
    for line in raw["klines"]:
        day, op, cl = line.split(",")
        if not (last < day and plan["first"] <= day <= plan["last"] and date.fromisoformat(day).isoformat() == day):
            raise ValueError("Day bars outside requested development dates or out of order")
        op, cl = float(op), float(cl)
        if not all(math.isfinite(x) and x>0 for x in (op,cl)):
            raise ValueError("Invalid unadjusted day bar")
        rows.append([day,op,cl])
        last = day
    return rows


def _directory(project, key):
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid quote source key")
    return safe_child(project.data, "T7", "day-quotes", key)


def _read(project, key, plan, secid, sha):
    _request(plan, secid)
    f = safe_child(_directory(project,key), secid, "bars.json")
    if storage.file_hash(f) != sha:
        raise ValueError("Altered T7 quote archive")
    return parse(plan,secid,storage.read(f))


def acquire(project, number, listings):
    plan = _inventory(project, number)
    by_symbol = {k.split(".")[-1]:k for k in listings}
    required = {sym for names in plan["assets"].values() for sym in names}
    if len(by_symbol) != len(listings) or set(by_symbol) != required:
        raise ValueError("Expected the registered incomplete symbols: "+str(sorted(required)))
    plan["requests"] = {s:_request(plan,s) for s in listings}
    key = storage.digest(plan)
    reg = project.path("training","development","t7","protocols",key)
    storage.publish(reg, lambda tmp:storage.write(tmp/"protocol.json",plan))
    if storage.read(reg/"protocol.json") != plan:
        raise ValueError("Changed quote registration")
    base = _directory(project,key)
    with study.track(project.scope("training","development"),"fit",dict(protocol=plan)) as tr:
        receipt, errors = {}, {}
        with requests.Session() as client:
            for name, params in sorted(plan["requests"].items()):
                dest = safe_child(base,name)
                path = safe_child(dest,"bars.json")
                if not path.exists():
                    time.sleep(1)
                    try:
                        r = client.get(URL,params=params,timeout=16,allow_redirects=False)
                        if r.status_code != 200:
                            errors[name] = str(r.status_code)
                            if r.status_code in (403,429):
                                break
                            continue
                        payload = r.json()
                        rows = parse(plan,name,payload)
                        if not rows:
                            errors[name] = "unavailable"
                            continue
                        storage.publish(dest,lambda tmp:storage.write(tmp/"bars.json",dict(data=payload["data"])))
                    except (requests.RequestException,KeyError,TypeError,ValueError) as exc:
                        errors[name] = type(exc).__name__
                        if len(errors)>=5 and not receipt:
                            break
                        continue
                sha = storage.file_hash(path)
                rows = _read(project,key,plan,name,sha)
                receipt[name] = dict(sha256=sha,rows=len(rows),first=rows[0][0],last=rows[-1][0])
                if len(receipt)%10 == 0:
                    print("archives",len(receipt),"gaps",len(errors),flush=True)
        if not receipt:
            raise ValueError("No bounded archive returned: "+str(errors))
        manifest = dict(protocol=key, quotes=receipt, missing=sorted(set(listings)-set(receipt)))
        release = storage.digest(manifest)
        storage.publish(safe_child(base,"releases",release),lambda tmp:storage.write(tmp/"manifest.json",manifest))
        tr.result = dict(fit_count=0, protocol=key, release=release, assets=len(receipt), failures=errors,
                         rows=sum(item["rows"] for item in receipt.values()))
        print(json.dumps(tr.result,sort_keys=True))


def describe(project, ref, daily):
    if not re.fullmatch("[a-f0-9]{64}/[a-f0-9]{64}",ref):
        raise ValueError("Invalid source reference")
    key, release = ref.split("/")
    plan = storage.read(project.path("training","development","t7","protocols",key,"protocol.json"))
    info = storage.read(safe_child(_directory(project,key),"releases",release,"manifest.json"))
    if (storage.digest(plan)!=key or storage.digest(info)!=release or info["protocol"]!=key
            or plan["stage"]!="t7-us-day-bars-v1" or plan["scope"]!="development" or plan["daily"]!=daily
            or plan["implementation"]!=storage.file_hash(__file__) or plan["formal_test"] is not False
            or not info["quotes"] or set(info["quotes"])|set(info["missing"])!=set(plan["requests"])):
        raise ValueError("Mismatched source, scope or daily identity")
    for name, params in plan["requests"].items():
        if _request(plan,name) != params:
            raise ValueError("Day archive request has changed")
    return plan,info


def load(project, ref, daily):
    plan, info = describe(project,ref,daily)
    out = {}
    for secid,r in info["quotes"].items():
        symbol = secid.split(".")[1]
        rows = _read(project,info["protocol"],plan,secid,r["sha256"])
        if (len(rows),rows[0][0],rows[-1][0]) != (r["rows"],r["first"],r["last"]) or symbol in out:
            raise ValueError("Ambiguous quote archive")
        out[symbol] = {d:(o,c) for d,o,c in rows}
    return plan["assets"],out


def join(project, ref, base, selected, raw):
    """Bind by that day's traded CUSIP and symbol. A later alias never backfills an earlier ticker."""
    from . import t5_v4_inputs as inputs
    from .t1_history_daily import _bounds
    from pathlib import Path
    import pyarrow.parquet as pq
    assets, by_name = load(project, ref, base["daily"])
    parts = inputs.protocol(project.data, "historical-daily", base["daily"])
    if parts["policy"]["cutoff_exclusive"] != data.HARD_STOP:
        raise ValueError("Mismatched daily scope")
    cols = ["date", "cusip", "traded_cusip", "traded_ticker", "price_basis", "full_session_within_disclosure_window"]
    eligible, ambiguous, owners = {}, set(), {}
    for part in parts["parts"]:
        if part["kind"] != "native":
            continue
        path = safe_child(project.data, *Path(part["path"]).parts)
        if (not part["first"] <= part["last"] < data.HARD_STOP or
                _bounds(path, "date") != (part["first"], part["last"]) or storage.file_hash(path) != part["sha256"]):
            raise ValueError("Out-of-scope daily identity")
        for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=4096,use_threads=False):
            for dt,a,trade,sym,basis,full in zip(*(c.to_pylist() for c in batch.columns)):
                day = str(dt)[:10]
                if not full or sym not in by_name or day not in by_name[sym]:
                    continue
                if owners.setdefault((sym,day),trade) != trade:
                    ambiguous.add((sym,day))
                if a in selected and a == trade and sym in assets.get(a,()) and basis == "vendor_split_adjusted":
                    if eligible.setdefault((a,day),sym) != sym:
                        raise ValueError("Ambiguous traded ticker")
    evidence, overlap, differed = {}, 0, 0
    for (a,d),sym in eligible.items():
        if (sym,d) in ambiguous:
            continue
        prices = by_name[sym][d]
        witness = raw.get(a,{}).get(d)
        if witness is None:
            evidence[a,d] = prices
        elif witness[0] and witness[1]:
            overlap += 1
            differed += any(abs(x-y)>0.011 for x,y in zip(prices,witness))
    return evidence, dict(bound=len(evidence),ambiguous=len(ambiguous),overlap=overlap,
                          overlap_differed_by_more_than_one_cent=differed)


def _rename_identity(project, record):
    """Use the new symbol only as an archive locator. The CUSIP and dated native symbols are authoritative."""
    from . import t7_supplement as old
    from pathlib import Path
    import pyarrow.parquet as pq
    from urllib.parse import urlparse
    req = old._plan(record["asset"])
    source = old.source
    base = source._protocol(project,old.expand.BASE)
    spec = source.inputs.protocol(project.data,"historical-daily",base["daily"])
    if (spec["policy"]["cutoff_exclusive"]!=req["cutoff"] or record["scope"]!="development"
            or record["same_cusip"] is not True or not record["announced"]<record["effective"]<req["cutoff"]
            or record["before"]==record["after"] or not urlparse(record["issuer_url"]).hostname
            or not record["issuer_url"].startswith("https://") or
            any(not source.SYMBOL.fullmatch(record[k]) for k in ("before","after"))):
        raise ValueError("Invalid issuer rename terms")
    check = {}
    for part in spec["parts"]:
        if part["kind"]!="native":
            continue
        path = safe_child(project.data,*Path(part["path"]).parts)
        if (not part["first"]<=part["last"]<req["cutoff"] or source._bounds(path,"date")!=(part["first"],part["last"])
                or storage.file_hash(path)!=part["sha256"]):
            raise ValueError("Unbounded native ticker information")
        cols = ["date","cusip","traded_cusip","traded_ticker","full_session_within_disclosure_window"]
        for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=8192,use_threads=False):
            for dt,a,trade,name,visible in zip(*(c.to_pylist() for c in batch.columns)):
                if not visible or a!=trade:
                    continue
                d = str(dt)[:10]
                expected = record["before"] if d<record["effective"] else record["after"]
                if a==record["asset"]:
                    if name!=expected:
                        raise ValueError("Unexpected historical ticker")
                    check[d]=name
                elif name==expected:
                    raise ValueError("Reused historical symbol")
    if set(check.values())!={record["before"],record["after"]}:
        raise ValueError("Both historical ticker intervals are required")
    return dict(req,stage="t7-theory-issuer-rename-v1", rename=record, daily=base["daily"],
                identities=storage.digest(check), reader=storage.file_hash(__file__))


def acquire_renamed(project, plan):
    from . import t7_supplement as old
    if plan!=_rename_identity(project,plan["rename"]):
        raise ValueError("Ticker registration changed")
    key = storage.digest(plan)
    reg, root = old._paths(project,key)
    storage.publish(reg,lambda tmp:storage.write(tmp/"protocol.json",plan))
    if storage.read(reg/"protocol.json")!=plan:
        raise ValueError("Changed registered symbol evidence")
    item = dict(cusip=plan["asset"],symbol=plan["rename"]["after"])
    with study.track(project.scope("training","development"),"fit",dict(protocol=plan)) as tr:
        latest = old.source._supply(project,root,key,item)
        if latest["status"]=="ok":
            binding = dict(protocol=key, receipt=storage.digest(latest))
            if not (reg/"release.json").exists():
                storage.atomic_write(reg/"release.json",binding)
            if storage.read(reg/"release.json")!=binding:
                raise ValueError("Conflicting ticker archive")
        tr.result = dict(fit_count=0,status=latest["status"],protocol=key,rows=latest.get("rows"))
        return tr.result


def _renamed(project,key):
    from . import t7_supplement as old
    reg,folder = old._paths(project,key)
    plan = storage.read(safe_child(reg,"protocol.json"))
    if (storage.digest(plan)!=key or plan["stage"]!="t7-theory-issuer-rename-v1"
            or plan["reader"]!=storage.file_hash(__file__) or plan["scope"]!="development"
            or plan["cutoff"]!=data.HARD_STOP or plan["formal_test"] is not False
            or plan["implementation"]!=old._plan(plan["asset"])["implementation"]):
        raise ValueError("Invalid issuer rename registration")
    dst = safe_child(folder,"assets",plan["asset"])
    receipt = storage.read(safe_child(dst,"receipt.json"))
    if (receipt["protocol"]!=key or receipt["status"]!="ok" or receipt["cusip"]!=plan["asset"]
            or receipt["symbol"]!=plan["rename"]["after"] or
            storage.read(safe_child(reg,"release.json"))!=dict(protocol=key,receipt=storage.digest(receipt))):
        raise ValueError("Incorrect issuer receipt")
    table = old._verified_table(safe_child(dst,"daily.parquet"),receipt["first"],receipt["last"],
                                receipt["rows"],receipt["sha256"])
    return plan,receipt,table


def describe_renamed(project,key):
    plan,r,_ = _renamed(project,key)
    return dict(protocol=key,receipt=storage.digest(r),scope="development",cutoff=plan["cutoff"],
                evidence=r["sha256"],first=r["first"],last=r["last"],rows=r["rows"],execution_admission=False)


def renamed_records(project,key):
    from . import t7_supplement as old
    plan,r,table = _renamed(project,key)
    if plan!=_rename_identity(project,plan["rename"]):
        raise ValueError("Changed historical issuer identity")
    prior = ""
    for batch in table.iter_batches(columns=old.source.eod.FIELDS,batch_size=1024,use_threads=False):
        for row in batch.to_pylist():
            d = row["session"]
            if not prior<d or not r["first"]<=d<=r["last"]:
                raise ValueError("Out-of-order issuer archive")
            prior = d
            yield dict(row,cusip=r["cusip"],symbol=plan["rename"]["before" if d<plan["rename"]["effective"]
                                                            else "after"],evidence=r["sha256"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory",required=True,type=int)
    ap.add_argument("--listings",nargs="+",required=True)
    args = ap.parse_args()
    acquire(pipeline.LAYOUT,args.inventory,args.listings)
