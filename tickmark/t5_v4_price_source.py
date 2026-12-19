"""T5 development: bounded independent raw EOD witnesses. No model fit or execution admission."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import re

import pyarrow as pa
import pyarrow.parquet as pq

from . import pipeline, storage, t5_data, t5_v4_inputs as inputs
from .layout import safe_child
from .t1_history_daily import _bounds
from tools import t3_fund_december as vendor, t3_sector_history as eod, t8_tiingo_quota as quota

BASE = "748a7f13bc3fd957537b0732340d9da002630ff02ed88f09c487f49360488c9d"
AUDIT = "393ccee7ce202aa804ed34cc3ca6397407924c74293bd68bc73316ca4084333e"
FIRST, LAST, END = "2020-02-01", "2025-12-31", "2026-01-01"
CAP = 35
SYMBOL = re.compile(r"[A-Z]{1,6}")
PARAMS = dict(startDate=FIRST, endDate=LAST, resampleFreq="daily", columns=",".join(eod.RAW), format="json")


def request(symbol):
    if not SYMBOL.fullmatch(symbol) or PARAMS["startDate"] != FIRST or PARAMS["endDate"] != LAST:
        raise ValueError("Unapproved symbol or interval")
    return dict(endpoint="https://api.tiingo.com/tiingo/daily/"+symbol+"/prices", params=dict(PARAMS))


def _protocol(project, key):
    p = storage.read(project.path("training", "development", "t5", "protocols", key, "protocol.json"))
    if (storage.digest(p) != key or p["target"] != "T5" or p["scope"] != "development"
            or p["fit"] is not False or p["formal_test"] is not False or p["cutoff"] != END
            or pipeline.CONFIG["development_end_exclusive"] != END):
        raise ValueError("Invalid T5 development protocol")
    return p


def register(project):
    p = _protocol(project, BASE)
    if _protocol(project, AUDIT)["parent"] != BASE:
        raise ValueError("Different audit source")
    for mod in (inputs, inputs.delivery, inputs.routes, t5_data):
        if storage.file_hash(mod.__file__) != p["sources"][mod.__name__]:
            raise ValueError("Version of upstream inputs changed")
    archive = safe_child(project.data, "T3", "stock-daily", "tiingo-eod-as-traded")
    prior = {}
    for f in sorted(archive.glob("*-2020-10-07-to-2025-12-31-v1/*.source.json")):
        meta = storage.read(f)
        if (meta["scope"] != "development_only_source_archive" or meta["first_session"] != "2020-10-07"
                or meta["last_session"] != LAST or not meta["complete_exchange_calendar"]):
            raise ValueError("Unexpected legacy stock archive")
        prior[meta["cusip"]] = storage.file_hash(f)
    protocol = dict(target="T5", stage="T5-V4-independent-price-witness", parent=BASE, audit=AUDIT,
                    scope="development", cutoff=END, formal_test=False, fit=False,
                    versions={Path(f).name:storage.file_hash(f) for f in
                              (__file__,vendor.__file__,eod.__file__,quota.__file__)},
                    selection="All positive candidate nominations in the parent. Rank by missing native raw "
                              "EOD on disclosed same-identity adjusted entry sessions with Syncster coverage, "
                              "descending, then CUSIP. Unique CUSIP and ticker only. No ranking by outcomes.",
                    purpose="Cross-check only. No execution or first-publication admission. Compare source coverage.",
                    excluded_t3_archives=prior, daily=p["daily"], minutes=p["minutes"], t3=p["t3_plan"],
                    quota=quota.SHARED_POLICY, cap=CAP, supplier="Tiingo historical EOD", params=PARAMS)
    key = storage.digest(protocol)
    dest = project.path("training","development","t5","protocols",key)
    storage.publish(dest,lambda stage:storage.write(stage/"protocol.json", protocol))
    if _protocol(project,key) != protocol:
        raise ValueError("Registration changed")
    return p, protocol, key


def ranked(eligible, aliases, symbol_ids, prior):
    picks, excluded = [], {}
    for asset, n in sorted(eligible.items(), key=lambda x:(-x[1],x[0])):
        if asset in prior:
            excluded[asset] = "t3_existing_full_archive"
        elif len(aliases[asset]) != 1 or not SYMBOL.fullmatch(next(iter(aliases[asset]))):
            excluded[asset] = "changed_or_unclear_symbol"
        else:
            ticker = next(iter(aliases[asset]))
            if symbol_ids[ticker] != {asset}:
                excluded[asset] = "reused_symbol"
            else:
                picks.append(dict(cusip=asset, symbol=ticker, eligible=n))
    return dict(selected=picks[:CAP], overflow=len(picks[CAP:]), excluded=excluded)


def selection(project, p, protocol):
    calendar = p["calendar"]
    _, successor = t5_data._calendar(t5_data.shared_calendar_parts(
        project.data, calendar["shared_calendar"], END), calendar["source_identity"])
    counts = Counter()
    found = inputs.nominations(project,p,successor,counts)
    if counts["positive_nominations"] != 4886:
        raise ValueError("T3 cohort changed")
    needed = {(asset,x[1]) for asset,rows in found.items() for x in rows if FIRST <= x[1] <= LAST}
    sync = {(asset,item["year"],item["quarter"])
            for asset,refs in inputs.minute_sources(project.data,p,found).items()
            for _,spec,item in refs if spec["source"] == "syncster"}
    day = inputs.protocol(project.data,"historical-daily",p["daily"])
    if day["policy"]["cutoff_exclusive"] != END:
        raise ValueError("Different daily freeze")
    cols = "cusip traded_cusip traded_ticker date quarter price_basis full_session_within_disclosure_window".split()
    aliases, symbol_ids = defaultdict(set), defaultdict(set)
    matches, raw = set(), set()
    for part in day["parts"]:
        if part["kind"] != "native":
            continue
        f = safe_child(project.data,*Path(part["path"]).parts)
        if (not part["first"] <= part["last"] < END or _bounds(f,"date") != (part["first"],part["last"])
                or storage.file_hash(f) != part["sha256"]):
            raise ValueError("Native date range or identity changed")
        for batch in pq.ParquetFile(f).iter_batches(columns=cols,batch_size=8192,use_threads=False):
            for row in batch.to_pylist():
                asset = row["cusip"]
                if asset != row["traded_cusip"] or row["full_session_within_disclosure_window"] is not True:
                    continue
                ticker = row["traded_ticker"] or ""
                aliases[asset].add(ticker)
                symbol_ids[ticker].add(asset)
                date = str(row["date"])[:10]
                if (asset,date) not in needed:
                    continue
                if row["price_basis"] == "as_traded":
                    raw.add((asset,date))
                elif (row["price_basis"] == "vendor_split_adjusted"
                      and (asset,int(date[:4]),row["quarter"]) in sync):
                    matches.add((asset,date))
    return ranked(Counter(asset for asset,_ in matches - raw),aliases,symbol_ids,protocol["excluded_t3_archives"])


def normalized(symbol, rows):
    out = eod.normalize(request(symbol),rows)
    if any(not r["volume"].is_integer() for r in out):
        raise ValueError("Unexpected fractional historical volume")
    for row in out:
        row["volume"] = int(row["volume"])
    return out


def _folder(project,key):
    return safe_child(project.data,"T5","price-source",key)


def _supply(project,folder,key,item):
    asset = item["cusip"]
    if not re.fullmatch("[A-Z0-9]{9}",asset):
        raise ValueError("Unexpected stock identifier")
    symbol = item["symbol"]
    spec = request(symbol)
    dst = safe_child(folder,"assets",asset)
    if not dst.exists():
        with quota.session_lock(project.data) as locked:
            if not locked:
                return dict(status="busy",**item)
            if not dst.exists():
                try:
                    digest, rows = vendor.fetch(project,spec)
                    table = pa.Table.from_pylist(normalized(symbol,rows))
                except (ValueError,TypeError,RuntimeError,OSError,KeyError) as exc:
                    reason = type(exc).__name__
                    match = re.search(r"http_[0-9]{3}|provider_rate_limit|quota unavailable|unsupported_payload",str(exc))
                    return dict(status=match.group(0) if match else reason,**item)
                def save(stage):
                    file = stage/"daily.parquet"
                    pq.write_table(table,file,compression="zstd",write_statistics=True)
                    receipt = dict(protocol=key,**item,response=digest,rows=len(table),status="ok",
                                   first=table["session"][0].as_py(),last=table["session"][-1].as_py(),
                                   sha256=storage.file_hash(file),received_at=datetime.now(timezone.utc).isoformat())
                    storage.write(stage/"receipt.json",receipt)
                storage.publish(dst,save)
    result = storage.read(dst/"receipt.json")
    if any(result[k] != v for k,v in item.items()) or result["protocol"] != key:
        raise ValueError("Stock receipt changed")
    return result


def run(project, probe=False):
    p, protocol, key = register(project)
    print("protocol", key, flush=True)
    folder = _folder(project,key)
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"selection.json"
    if not path.exists():
        storage.atomic_write(path,selection(project,p,protocol))
    chosen = storage.read(path)
    check = project.path("training","development","t5","protocols",key,"selection.json")
    bound = dict(sha256=storage.file_hash(path),protocol=key)
    if not check.exists():
        storage.atomic_write(check,bound)
    if bound != storage.read(check):
        raise ValueError("Selection mismatch")
    print("chosen",len(chosen["selected"]), "eligible",sum(x["eligible"] for x in chosen["selected"]),flush=True)
    manifest = folder/"manifest.json"
    if manifest.exists():
        return key
    results = []
    for i,item in enumerate(chosen["selected"]):
        row = _supply(project,folder,key,item)
        print(i+1,row["symbol"],row["status"],row.get("rows",0),flush=True)
        results.append(row)
        if row["status"] != "ok":
            storage.atomic_write(folder/("failure-"+datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")+".json"),row)
        if probe or row["status"] not in ("ok","http_404","http_400","ValueError"):
            break
    if not probe:
        result = dict(protocol=key,selection=bound,assets=results,attempted_assets=len(results),
                      unattempted=len(chosen["selected"])-len(results),training_started=False,
                      formal_test=False,execution_admission=False,original_publication_verified=False,
                      historical_witness_only=True)
        storage.atomic_write(manifest,result)
        total=sum(1 for _ in records(project,key))
        print("verified", total,storage.file_hash(manifest),flush=True)
    return key


def records(project,key):
    """Expose independent daily raw price witnesses. Match to the native security and day before use."""
    p = _protocol(project,key)
    if (p["stage"]!="T5-V4-independent-price-witness" or p["parent"]!=BASE
            or p["audit"]!=AUDIT or p["params"]!=PARAMS):
        raise ValueError("Wrong historical stock source")
    folder = _folder(project,key)
    selected = storage.read(folder/"selection.json")
    frozen = storage.read(project.path("training","development","t5","protocols",key,"selection.json"))
    m = storage.read(folder/"manifest.json")
    if (m["protocol"]!=key or m["selection"]!=frozen or frozen["sha256"]!=storage.file_hash(folder/"selection.json")
            or m["formal_test"] is not False or m["execution_admission"] is not False
            or m["attempted_assets"]!=len(m["assets"]) or len(m["assets"])+m["unattempted"]!=len(selected["selected"])):
        raise ValueError("Inconsistent price-source manifest")
    for idx,r in enumerate(m["assets"]):
        if any(r[k]!=v for k,v in selected["selected"][idx].items()):
            raise ValueError("Changed security")
        if r["status"]!="ok":
            continue
        dst = safe_child(folder,"assets",r["cusip"])
        file = dst/"daily.parquet"
        if (storage.read(dst/"receipt.json")!=r or r["protocol"]!=key or not FIRST<=r["first"]<=r["last"]<=LAST
                or _bounds(file,"session")!=(r["first"],r["last"]) or storage.file_hash(file)!=r["sha256"]):
            raise ValueError("Unbounded or inconsistent quote file")
        table = pq.ParquetFile(file)
        if table.metadata.num_rows != r["rows"]:
            raise ValueError("Stock count mismatch")
        for batch in table.iter_batches(batch_size=1024,use_threads=False):
            for row in batch.to_pylist():
                yield dict(row,cusip=r["cusip"],symbol=r["symbol"],evidence=r["sha256"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe",action="store_true")
    run(pipeline.LAYOUT,parser.parse_args().probe)
