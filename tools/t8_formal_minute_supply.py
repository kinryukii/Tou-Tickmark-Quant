"""Recheck one frozen 2026 Yahoo minute window and publish matching incremental bars."""

import argparse
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import csv,json,math
from collections import Counter
from urllib.parse import urlencode
from urllib.request import Request,build_opener
from urllib.error import HTTPError,URLError
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tickmark import pipeline,storage
from tickmark.layout import safe_child
from tools.t8_formal_price_intake import NoRedirect
from tools.t8_formal_replenish import _catalog,_window_keys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--archive", required=True, help="relative Yahoo partition within the 2026 stock or ETF archive")
    args=parser.parse_args()
    root=pipeline.LAYOUT.data
    day,asset,ticker=args.session,args.asset,args.ticker
    if not date(2026,1,1) <= date.fromisoformat(day) <= date(2026,12,1):
        parser.error("session is outside the registered 2026 supply window")
    sector_etf=asset==ticker
    supply=safe_child(root,"T8","formal-supply")
    groups,hashes=_catalog(supply)
    matches=[a for a,g in groups.items() if a[0]=="2026" and (asset,ticker,day) in _window_keys(g)]
    if len(matches)!=1: raise ValueError("Minute key is not uniquely covered by the registered point-in-time request plan")
    _,plan,offset=matches[0]
    calendar=safe_child(root,"交易日历","2026","nyse-v1","2026-01-02_2026-12-31.csv")
    with calendar.open(encoding="utf-8-sig",newline="") as stream:
        [session]=[r for r in csv.DictReader(stream) if r["session"]==day]
    begin,end=[datetime.fromisoformat(session[k]).astimezone(timezone.utc) for k in ("open_at","close_at")]
    market=("T3","sector-etf-minutes","美股分钟线") if sector_etf else ("美股分钟线",)
    prices=safe_child(root,*market,"yahoo","year=2026")
    relative=Path(args.archive)
    if relative.name!=asset+".parquet":
        parser.error("archive filename must match the registered asset")
    prior=safe_child(prices,relative)
    archive=ds.dataset(prior,format="parquet")
    scope=(ds.field("ts")>=begin)&(ds.field("ts")<end)&(ds.field("session")==day)&(ds.field("ticker")==ticker)
    if not sector_etf:
        scope=scope & (ds.field("cusip")==asset)
    fields=("open","high","low","close","volume")
    old={r["ts"]:r for r in archive.to_table(columns=["ts",*fields],filter=scope).to_pylist()}
    expected={begin+timedelta(minutes=i) for i in range(int((end-begin).total_seconds()/60))}
    if not old.keys()<=expected: raise ValueError("Archive clocks fall outside registered 1-minute grid")
    missing=expected-old.keys()
    protocol=dict(schema="t8-formal-minute-source-probe-v1",purpose="supplier_only_independent_formal_preparation",
                  provider="Yahoo Finance Chart",asset=asset,ticker=ticker,session=day,interval="1m",
                  window_utc=[begin.isoformat(),end.isoformat()],calendar_sha256=storage.file_hash(calendar),
                  registered_stock_source_plan=plan,request_group=offset,request_sha256=hashes[plan,"2026"],
                  prior_file=prior.relative_to(root).as_posix(),prior_sha256=storage.file_hash(prior),
                  missing_grid_sha256=storage.digest([v.isoformat() for v in sorted(missing)]))
    identity=storage.digest(protocol)
    out=safe_child(prices,"T8-formal-minute-v1",identity)
    path=safe_child(out,"receipt.json")
    if path.is_file():
        receipt=storage.read(path)
        assert receipt["protocol"]==protocol
        print(json.dumps({k:receipt[k] for k in ("status","before","returned","new_rows","after")} | {"receipt":str(path)},ensure_ascii=True))
        raise SystemExit
    register=safe_child(supply,"minute-intake-registrations",identity)
    storage.publish(register,lambda temp:storage.write(temp/"request.json",protocol))
    assert storage.read(safe_child(register,"request.json"))==protocol
    params=urlencode(dict(period1=int(begin.timestamp()),period2=int(end.timestamp()),interval="1m",includePrePost="false"))
    url="https://query1.finance.yahoo.com/v8/finance/chart/"+ticker+"?"+params
    rows={}
    status="source_unavailable"
    retrieved=datetime.now(timezone.utc).isoformat()
    try:
        request=Request(url,headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"})
        with build_opener(NoRedirect).open(request,timeout=18) as response:
            body=json.loads(response.read(1024*1024))
        graph=body["chart"]
        if graph.get("error") or not graph.get("result"):
            status="provider_error_or_empty"
        else:
            [result]=graph["result"]
            m=result["meta"]
            if (m.get("symbol")!=ticker or m.get("currency")!="USD"
                or m.get("exchangeTimezoneName")!="America/New_York" or m.get("dataGranularity")!="1m"):
                raise ValueError("Symbol, currency or minute clock mismatch")
            [values]=result["indicators"]["quote"]
            for idx,epoch in enumerate(result.get("timestamp",[])):
                ts=datetime.fromtimestamp(epoch,timezone.utc)
                if ts==end: continue
                if ts not in expected or ts in rows:
                    raise ValueError("Provider exceeded approved regular minute window")
                v={k:values[k][idx] for k in fields}
                if any(x is None for x in v.values()): continue
                if (not all(type(x) in (int,float) and math.isfinite(x) for x in v.values())
                    or min(v[k] for k in fields[:-1])<=0 or v["volume"]<0
                    or v["low"]>min(v["open"],v["close"]) or v["high"]<max(v["open"],v["close"])):
                    raise ValueError("Invalid provider bar")
                rows[ts]=dict(ts=ts,session=day,cusip=None if sector_etf else asset,asset=asset,ticker=ticker,interval="1m",
                   source="Yahoo Finance Chart",price_basis="unverified",**v)
            status="received"
    except HTTPError as exc:
        status=f"http_{exc.code}"
    except (URLError, OSError, TimeoutError) as exc:
        status=type(exc).__name__
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        status=f"invalid_provider_response_{type(exc).__name__}"
    extra=[]
    overlap=old.keys()&rows.keys()
    mismatch=0
    if status=="received":
        mismatch=sum(any(not math.isclose(float(old[t][k]),float(rows[t][k]),abs_tol=1e-6,rel_tol=1e-8) for k in fields) for t in overlap)
        if mismatch:
            status="received_revision_unconfirmed"
        elif not overlap and old:
            status="received_share_basis_unconfirmed"
        else:
            extra=[rows[ts] for ts in sorted(missing&rows.keys())]
    summary=dict(protocol=protocol,status=status,retrieved_utc=retrieved,before=len(old),returned=len(rows),matched_prior_grid=len(overlap),
                 overlap_value_mismatch=mismatch,new_rows=len(extra),after=len(old)+len(extra),expected=len(expected),
                 formal_admission=False,exchange_halts_certified=False,first_publication_certified=False)
    def build(temp):
        hashes={}
        if extra:
            bars=safe_child(temp,asset+".parquet")
            pq.write_table(pa.Table.from_pylist(extra),bars,compression="zstd")
            hashes[bars.name]=storage.file_hash(bars)
        storage.write(safe_child(temp,"receipt.json"),dict(summary,hashes=hashes))
    storage.publish(out,build)
    saved=storage.read(path)
    assert saved["protocol"]==protocol and all(storage.file_hash(safe_child(out,k))==v for k,v in saved["hashes"].items())
    print(json.dumps({k:saved[k] for k in ("status","before","returned","new_rows","after","overlap_value_mismatch")} | {"receipt":str(path)},ensure_ascii=True))


if __name__ == "__main__":
    main()
