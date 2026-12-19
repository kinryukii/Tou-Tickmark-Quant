"""Publish T6 pre-2026 daily vintages whose share units have independent evidence."""
import csv
import json
import math
import os
import sqlite3
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage
from tickmark.layout import market_data_directory, safe_child
from tools import t3_sector_membership as sectors
from tools.t6_daily_vintages import BASE, ETFS, OUT, START, STOP


def price_evidence(quotes, basis):
    identities = dict(quotes.execute("SELECT symbol,asset FROM identity"))
    identities.update((f, f) for f in ETFS)
    by_asset = defaultdict(list)
    for symbol, asset in identities.items():
        by_asset[asset].append(symbol)
    verified = defaultdict(list)
    checks = []
    for asset,day,known,val,acc,etf,url in basis.execute("select * from sec_values order by known_at"):
        for symbol in by_asset[asset]:
            hist = list(quotes.execute("select known_at,revision,close from quotes where session=? and symbol=? order by known_at", (day,symbol)))
            if not hist:
                hist = [(START,rev,close) for rev,close in basis.execute("select revision,close from historic_anchor_close where session=? and asset_symbol=?", (day,symbol))]
            if not hist: continue
            _, revision, historical_close = hist[0]
            discrepancy=abs(historical_close/val-1)
            check = dict(asset=asset,symbol=symbol,report_date=day,public_since=known,filing=acc,source=url,
                         basis="fund NAV per share" if asset in ETFS else "equity holding USD value divided by actual units of shares",
                         historical_close_revision=revision,absolute_relative_difference=discrepancy,accepted=discrepancy<=.01)
            checks.append(check)
            if check["accepted"]: verified[asset].append((known[:10],day,"SEC "+acc+" "+day))
    attrs = {}
    indexes = []
    for q in ("2024Q3","2024Q4","2025Q1","2025Q2","2025Q3"):
        path=safe_child(BASE,"美股日线","2025",q+".parquet")
        pf=pq.ParquetFile(path); ix=pf.schema.names.index("date")
        for g in range(pf.num_row_groups):
            stats=pf.metadata.row_group(g).column(ix).statistics
            if not stats or not stats.has_min_max or str(stats.min)[:4]!="2025" or str(stats.max)[:4]!="2025": raise ValueError("unproven date group")
        cols=["cusip","traded_cusip","traded_ticker","date","price_basis","source","open","high","low","close","splitFactor","volume"]
        for batch in pf.iter_batches(columns=cols):
            for r in batch.to_pylist():
                asset,day,ticker=r["cusip"],str(r["date"])[:10],r["traded_ticker"]
                if ticker in identities and identities[ticker]==asset and asset==r["traded_cusip"]:
                    attrs[asset,day,ticker]=r
        indexes.append((q,storage.file_hash(path)))
    return identities,verified,checks,attrs,indexes


def peer_entries(assets,calendar):
    filings, complete=sectors.portfolio(BASE, "2026-01-01")
    active={}
    past=iter(sorted(filings,key=lambda r:r["published_at"])); nxt=next(past,None)
    previous={}
    records=[]
    for day,clock in sorted(calendar.items()):
        if day<START:continue
        while nxt is not None and nxt["published_at"]<=clock:
            sectors.latest(active,nxt);nxt=next(past,None)
        members, cov=sectors.coverage(active,complete,clock)
        for a in assets:
            status,bench,matched=sectors.classify(a,members)
            proof=[]
            if status=="single_sector":
                proof=active[bench]
            item=(bench,tuple(x["accession"] for x in proof)) if proof else None
            if previous.get(a,(None,None))[0]==item:continue
            old=previous.pop(a,None)
            if old:
                old[1]["valid_to"]=(date.fromisoformat(day)-timedelta(days=1)).isoformat()
                records.append(old[1])
            if item:
                row=dict(asset=a,valid_from=day,valid_to=STOP,published_at=max(x["published_at"] for x in proof),
                         sector=sectors.SECTOR[bench],benchmark=bench,source_accession=",".join(item[1]))
                previous[a]=(item,row)
    records.extend(row for _,row in previous.values())
    return sorted(records,key=lambda x:(x["asset"],x["valid_from"]))


def publish():
    dest=safe_child(OUT,"manifest.json")
    if dest.exists():
        for it in storage.read(dest)["files"]:
            if storage.file_hash(safe_child(OUT,it["path"]))!=it["sha256"]: raise ValueError("Published artifact changed")
        return
    quote=sqlite3.connect(safe_child(OUT,"source-staging.sqlite3").as_uri()+"?mode=ro",uri=True)
    evidence_file=safe_child(OUT,"basis-evidence.sqlite3")
    basis=sqlite3.connect(evidence_file.as_uri()+"?mode=ro",uri=True)
    ident, anchors,checks,attrs,native=price_evidence(quote,basis)
    verified_revs={r[0] for r in basis.execute("select rev from split_checked")}
    action={(rev,s,d):f for rev,s,d,f in basis.execute("select * from split_events")}
    assert {r[0] for r in quote.execute("select distinct revision from quotes")}<=verified_revs
    ss=storage.read(safe_child(market_data_directory(BASE, "etf_actions"), "statestreet-20251120-sector-splits.json"))
    event={(r["symbol"],r["effective_session"]):r["ratio_new_shares"]/r["ratio_old_shares"] for r in ss["records"]}
    with safe_child(BASE,"training-input","calendar","2025-01-02_2025-12-31_2025-12-31.csv").open(encoding="utf-8-sig",newline="") as fd:
        calendar={r["session"]:sectors.utc(r["decision_at"]) for r in csv.DictReader(fd)}
    # Quoted prices use the immutable revision only. A reference price is a unit check, never an input or label.
    counts=Counter(); reasons=defaultdict(set); last={}; admitted=[]; price_fields=("open","high","low","close")
    sql="select revision,known_at,session,symbol,open,high,low,close,volume from quotes order by known_at,session,symbol"
    for rev,known,d,s,op,high,low,close,vol in quote.execute(sql):
        a=ident.get(s); tag=None
        if not a: continue
        p=(op,high,low,close)
        physical=attrs.get((a,d,s))
        if any(x is None for x in p) or vol is None:tag="source_null"
        elif not all(math.isfinite(v) for v in p) or min(p)<=0 or low>min(op,close) or high<max(op,close) or not 0<=vol==int(vol):tag="invalid_ohlcv"
        elif a not in ETFS and physical is None:tag="no_native_traded_identity_on_session"
        if tag:
            reasons[tag].add((a,d));continue
        ratio=action.get((rev,s,d),1.0)
        if ratio!=1.0 and event.get((s,d))!=ratio and not (physical and physical["source"]=="Tiingo EOD" and physical["splitFactor"]==ratio):
            reasons["split_without_independent_event"].add((a,d));continue
        candidates=[x for x in anchors[a] if x[0]<=known[:10] and x[1]<=d]
        if candidates:
            evidence=max(candidates)[2]
        elif physical and physical["price_basis"]=="as_traded" and physical["source"]=="Tiingo EOD" and all(physical[f] and abs(v/physical[f]-1)<=.01 for f,v in zip(price_fields,p)):
            evidence="Native Tiingo EOD original share observations; four-field unit cross-check"
        else:
            reasons["unit_unverified"].add((a,d));continue
        x=(op,high,low,close,vol,ratio)
        if last.get((a,d))==x:
            counts["repeated_unchanged_versions"]+=1
            continue
        last[a,d]=x
        admitted.append(dict(asset=a,session=d,published_at=known,open=op,high=high,low=low,close=close,volume=vol,
                             split_ratio=ratio,source_revision=rev,basis_evidence=evidence))
    peers=peer_entries(sorted(set(ident.values())-set(ETFS)),calendar)
    assert peers and admitted
    null_revs=basis.execute("select count(*) from null_checked").fetchone()[0]
    if null_revs!=len(verified_revs): raise ValueError("Incomplete source-null audit")
    null_rows=list(basis.execute("select distinct symbol,session from missing_fields"))
    for s,d in null_rows:reasons["source_null"].add((ident.get(s,s),d))
    files=[]
    for name,records,date_field in (("prices.parquet",admitted,"session"),("peer_membership.parquet",peers,"valid_from")):
        out=safe_child(OUT,name); tmp=safe_child(OUT,"."+name+".partial")
        tbl=pa.Table.from_pylist(records)
        pq.write_table(tbl,tmp,compression="zstd",write_statistics=True,row_group_size=2000)
        os.replace(tmp,out)
        files.append(dict(path=name,sha256=storage.file_hash(out),rows=len(records),first=min(x[date_field] for x in records),
                          last=max(x.get("valid_to",x[date_field]) for x in records),last_knowledge_date=max(r["published_at"][:10] for r in records)))
    def compressed_gaps(keys):
        rows=defaultdict(list)
        for a,d in sorted(keys): rows[a].append(d)
        return {a:ds for a,ds in rows.items()}
    manifest=dict(schema=1,kind="real",exclusive_cutoff="2026-01-01",first_decision="2025-07-14",last_decision="2025-12-31",files=files,
         quantity_basis="Dolt immutable OHLCV shares with source split table checked at each revision. Sector ETF split independently corroborated by the dated State Street effective-session source.",
         share_unit_evidence=checks, comparison="Fund/issuer valuation is a scale check within 1 percent on the original economic unit only. Dolt OHLCV and the source's share volume remain the values actually fitted. No volume match to SEC NAV is claimed.",
         release_clock="Dolt timestamp plus 12h conservatively covers unspecified timezone, using only actual returned complete previous-session data; one whole-source revision per calendar week plus overlap. Preserve real revisions and eliminate repeated identical values.",
         original_vintages="../dolt-daily-vintages.json", basis_evidence_file=evidence_file.name, basis_evidence_sha256=storage.file_hash(evidence_file), native_date_and_identity_proofs=dict(native),
         roster="PIT 13F universe supplied separately, including all missing price/sector/minute candidates.",
         industry="Latest disclosed complete sector ETF holding at each decision; actual fund market price serves as the disclosed-industry proxy. Changes replace the old classification. No future filing backfill.",
         industry_source="T3/sector-etf-holdings.sqlite3", sector_accessions=sorted({row["source_accession"] for row in peers}),
         query_counts=dict(weekly_versions=len(verified_revs),null_field_query_versions=null_revs,weekly_requests=quote.execute("select count(*) from batches").fetchone()[0]),
         exclusions={k:len(v) for k,v in reasons.items()}, exclusions_by_asset_day={k:compressed_gaps(v) for k,v in reasons.items() if k in ("source_null","invalid_ohlcv","split_without_independent_event")},
         missing_price_rule="No returned row on an active decision/feature/label day remains explicitly unavailable in the full roster sample builder. Missing security days are not zero volume or interpolation.",
         exact_immutable_price_rows=len(admitted),unique_asset_sessions=len(last),reuse_counts=dict(counts), assets_with_prices=sorted({r["asset"] for r in admitted}))
    storage.atomic_write(dest,manifest)
    print("formal daily",[(r["path"],r["rows"],r["first"],r["last"]) for r in files], "admitted assets",manifest["assets_with_prices"],"rejection counts",manifest["exclusions"], "passed unit anchors",sum(r["accepted"] for r in checks),flush=True)
    quote.close();basis.close()


if __name__=="__main__":
    publish()