"""Read-only development sources. Check physical bounds BEFORE accepting any prices."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from . import (data, storage, t3_early_market as early, t3_expanded_input as ext,
               t4_minute_index, t5_history_daily, t6_overnight_proxy as proxy)
from .layout import safe_child
from .t1_history_daily import _bounds
from .t6_a2_plan import LAYOUT, END, SHARED, require

ROOT = LAYOUT.data


def local(name):
    return safe_child(ROOT, name)


def checked(name, sha):
    path = local(name)
    require(storage.file_hash(path) == sha, "Changed source "+str(name))
    return path


def bounded(path, key):
    lo,hi = _bounds(path, key)
    require(lo <= hi < END, "Outside development "+path.name)
    return lo,hi


def shared_sources():
    result = []
    for part in ("daily-input","historical-input"):
        base = LAYOUT.path("training","development","t3","long-industry-v1",part)
        found = list(base.glob("*/manifest.json"))
        require(len(found)==1, "Ambiguous T3 inputs "+part)
        p = safe_child(base, found[0].parent.name)
        meta = storage.read(safe_child(p, "manifest.json"))
        require(meta["id"] == p.name and max(meta["calendar"]) < END and
                meta["daily"]["cutoff"] == END, "Invalid T3 calendar")
        path = safe_child(p, "panel.parquet")
        tab = pq.ParquetFile(path)
        for field in ("decision_at","available_at","end_at","label_available_at",
                      "own_label_available_at","feature_at"):
            col = tab.schema.names.index(field)
            for group in range(tab.num_row_groups):
                rg = tab.metadata.row_group(group)
                st = rg.column(col).statistics
                require(st is not None and (st.null_count == rg.num_rows or
                        st.has_min_max and str(st.max)[:10] < END), "Unbounded T3 shard")
        require(storage.file_hash(path) == meta["sha256"], "T3 input seal")
        result.append(dict(part=part, key=p.name, sha=meta["sha256"]))
    return result


def inventory():
    t4 = storage.read(local("T4/sources.json"))
    t6 = storage.read(local("T6/daily-sources.json"))
    t2 = storage.read(local("T2/universe-proxy-v1.json"))
    require(t4["development_end_exclusive"] == t6["development_end_exclusive"] ==
            t2["cutoff_exclusive"] == END == "2026-01-01", "Invalid inventory cutoff")
    mi = t4_minute_index.MinuteIndex()
    cal = storage.read(mi._part("calendar.json"))
    require(max(cal) < END and all(k==v[0][:10]==v[1][:10]==v[2][:10] and
            v[0] < v[1] < v[2] for k,v in cal.items()), "Invalid session clock")
    parts = sorted(t6["partitions"], key=lambda x:(x["first"], x["path"]))
    original = {b["path"]:b["sha256"] for b in parts}
    files = []
    for q,a,b,at,rf,receipt,*_ in t4["verified_historical_roster_refs"]["rows"]:
        require("2013Q2"<=q<="2020Q3" and a<=b<END and at<=cal[a][0], "Historical roster clock")
        proof = storage.read(local(receipt))
        require(proof["status"]=="verified" and (proof["first_session"],proof["last_session"])==(a,b),
                "Roster verification")
        roster_sha = proof["files_sha256"]["roster.csv"]
        checked(rf, roster_sha)
        base = "历史扩展/"+q+"/"
        name = base+early.FILES[0]
        p = local(name)
        lo,hi = bounded(p,"date")
        require(a<=lo<=hi<=b and bounded(p,"end")[1]<END, "Historical time range")
        actions = [(base+x,storage.file_hash(local(base+x))) for x in early.FILES[1:4]]
        files.append(dict(kind="extension",q=q,first=a,last=b,at=at,roster=rf,roster_sha=roster_sha,
                          name=name,sha=storage.file_hash(p),original=original.get(name),actions=actions))
    for item in parts:
        name,kind = item["path"],item["kind"]
        if kind=="historical_extension":
            require(any(x["name"]==name for x in files),"Unresolved extension")
            continue
        p = local(name)
        require(kind in ("native","disclosure_boundary") and
                bounded(p,"date")==(item["first"],item["last"]), "Invalid native bounds")
        files.append(dict(kind=kind,q=p.stem,first=item["first"],last=item["last"],name=name,
                          sha=storage.file_hash(p),original=item["sha256"]))
    for item in t2["partitions"]:
        path = local("T2/"+item["path"])
        require(max(path.name[:10],path.name[11:21],path.name[22:32])<END and
                all(bounded(path,k)[1]<END for k in ("valid_from","valid_to","published_at")),
                "Unbounded T2 period")
        checked("T2/"+item["path"], item["sha256"])
    ids = [p.parent.name for p in local("T3/early-spdr-security-v1").glob("*/manifest.json")]
    require(len(ids)==1, "Ambiguous early evidence")
    proofs={}
    for path in local("T5/historical-daily").glob("*/protocol.json"):
        protocol=storage.read(safe_child(local("T5/historical-daily"),path.parent.name,"protocol.json"))
        proof=protocol.get("split_confirmation")
        if proof and proof["session"]<END and any(f["kind"]=="disclosure_boundary" and
                f["first"]==f["last"]==proof["session"] and f["sha"]==proof["native_sha256"] for f in files):
            require(storage.digest(protocol)==path.parent.name, "Invalid boundary proof design")
            proofs[proof["receipt"]]=dict(base_daily=protocol["base_daily"],split_confirmation=proof)
    return dict(boundary_proofs=proofs,calendar=cal, calendar_id=mi.meta["id"], files=files,
                daily_catalog=storage.digest(t6), spy=proxy._etf_sources(ROOT,END),
                t2=t2["partitions"], early_id=ids[0], shared=shared_sources())


def projection(part, fields):
    path = checked(part["name"],part["sha"])
    return pq.ParquetFile(path).read(columns=fields,use_threads=False).to_pandas()


def memberships(spec, days):
    ranks,scopes,by_day = {},{},{}
    for f in spec["files"]:
        q,a,b = f["q"],f["first"],f["last"]
        if f["kind"]=="disclosure_boundary":
            continue
        if q in scopes:
            require(a>scopes[q][1],"Overlapping roster")
            scopes[q][1]=b
            continue
        if f["kind"]=="extension":
            with checked(f["roster"],f["roster_sha"]).open(encoding="utf-8-sig",newline="") as s:
                pairs=[(int(r["rank"]),str(r["cusip"]).strip()) for r in csv.DictReader(s)]
        else:
            g=projection(f,["date","rank","cusip","full_session_within_disclosure_window"])
            g=g[g.date.astype(str).eq(a)&g.full_session_within_disclosure_window.eq(True)]
            pairs=list(zip(g["rank"].astype(int),g.cusip))
        require(len(pairs)==300 and {k for k,_ in pairs}==set(range(1,301)) and
                len(set(x for _,x in pairs))==300, "Incomplete opening roster "+q)
        ranks[q]={x:k for k,x in pairs}
        scopes[q]=[a,b]
    # When the signed supplement already proves all 300 ranks for a complete
    # session, it supersedes the last (partial) session of the old membership.
    for f in spec["files"]:
        if f["kind"]!="disclosure_boundary":
            continue
        q,d=f["q"],f["first"]
        g=projection(f,["date","rank","cusip","full_session_within_disclosure_window"])
        require(d==f["last"] and len(g)==300 and g.full_session_within_disclosure_window.eq(True).all()
                and dict(zip(g.cusip,g["rank"].astype(int)))==ranks[q] and days[days.index(d)+1]==scopes[q][0],
                "Partial boundary roster")
        old,=[x for x,(a,b) in scopes.items() if b==d and x!=q]
        scopes[old][1]=days[days.index(d)-1]
        scopes[q][0]=d
    for q,(a,b) in scopes.items():
        for d in days:
            if a<=d<=b:
                require(d not in by_day, "Duplicate session")
                by_day[d]=q
    require(set(days)==set(by_day), "Missing roster dates")
    return ranks,by_day


def action_state(g, f, key):
    neutral = (g.divCash.eq(0)&g.splitFactor.eq(1)).to_numpy()
    known = (np.isfinite(g.divCash)&np.isfinite(g.splitFactor)&(g.splitFactor>0)).to_numpy()
    if f["kind"]=="extension":
        q=f["q"]
        paths=[checked(n,h) for n,h in f["actions"]]
        h=hashlib.sha256()
        windows=(early.action_windows(q,*paths,h) if q<="2019Q2" else ext._actions(q,*paths,END,h))
        def status(x,t,d):
            events=[e for a,b,e in windows.get((x,t),()) if a<=d<=b]
            return 0 if len(events)!=1 else (2 if d in events[0] else 1)
        state=np.fromiter((status(x,t,d) for x,t,d in zip(g[key],g.traded_cusip,g.day)),np.int8)
        return known&(state>0),neutral&(state==1)
    valid=g.split_day_status.isin(["no_split_observed_in_checked_sources","verified_split"])
    flat=(g.split_day_status.eq("no_split_observed_in_checked_sources") &
          g.dividend_event_ids.fillna("").str.strip().eq("") & g.split_event_id.fillna("").str.strip().eq(""))
    return known&valid.to_numpy(),neutral&flat.to_numpy()


def stock_panel(spec, days, assets, ranks, by_day):
    shape=len(assets),len(days)
    op,cl,vol=(np.full(shape,np.nan) for _ in range(3))
    unit=np.zeros(shape,np.int16)
    rank=np.zeros(shape,np.int16)
    clean=np.zeros(shape,bool)
    status=np.zeros(shape,np.int8)
    units={}
    for j,d in enumerate(days):
        for asset,r in ranks[by_day[d]].items():
            rank[assets[asset],j]=r
    idx={d:j for j,d in enumerate(days)}
    supplements=[dict(kind=r["kind"],first=r["first"],last=r["last"],sha256=r["sha"])
                 for r in spec["files"] if r["kind"]=="disclosure_boundary"]
    checks=set()
    for entry in spec["boundary_proofs"].values():
        checks.update(t5_history_daily._confirmed_boundary_splits(ROOT,entry,supplements))
    for f in spec["files"]:
        q=f["q"]
        old=f["kind"]=="extension"
        key="holding_cusip" if old else "cusip"
        flag="whole_day_membership_proven" if old else "full_session_within_disclosure_window"
        fields=["date","quarter",key,"traded_cusip","source","price_basis","open","close","volume",
                "divCash","splitFactor",flag]
        if not old:
            fields+=["split_event_id","dividend_event_ids","split_day_status"]
        g=projection(f,fields)
        g=g[g[flag].eq(True)].copy()
        g["day"]=g.date.astype(str).str[:10]
        g=g[g.day.map(by_day)==q]
        require(set(g[key])<=ranks[q].keys() and g.quarter.eq(q).all(),"Wrong CUSIP roster")
        i,j=g[key].map(assets).to_numpy(),g.day.map(idx).to_numpy()
        duplicate=g.duplicated([key,"day"],keep=False).to_numpy() | (status[i,j]!=0)
        same=(g[key].eq(g.traded_cusip)&g.source.notna()&g.source.ne(""))
        basis=g.price_basis.isin(["as_traded","vendor_split_adjusted"])
        if old:
            basis &= g.source.eq("Yahoo Finance")&g.price_basis.eq("vendor_split_adjusted")
        if f["kind"]=="disclosure_boundary":
            confirmed=np.array([(f["sha"],x,d) in checks for x,d in zip(g[key],g.day)],bool)
            require((same&g.price_basis.eq("as_traded")&g.splitFactor.eq(1)&g.divCash.eq(0)&
                     g.split_day_status.eq("no_selected_split_found_in_checked_sources"))[confirmed].all(),
                    "Inconsistent corroborated split")
            g.loc[confirmed,"split_day_status"]="no_split_observed_in_checked_sources"
        known,flat=action_state(g,f,key)
        close=(np.isfinite(g.close)&g.close.gt(0)).to_numpy()
        status[i,j]=np.select([duplicate,~same.to_numpy(),~basis.to_numpy(),~known,~close],
                              [1,2,3,4,5],default=6)
        unit[i,j]=[units.setdefault(x,len(units)+1) for x in zip(g.source,g.price_basis)]
        op[i,j],cl[i,j],vol[i,j]=g.open,g.close,g.volume
        clean[i,j]=flat
    return dict(op=op,cl=cl,vol=vol,unit=unit,rank=rank,clean=clean,status=status,
                vendors=[list(k) for k in units])


def environment(spec, days, assets, ranks, by_day):
    cal=spec["calendar"]
    bars=proxy._etf_bars(ROOT,spec["spy"],set(days),END)
    names=sorted(spec["spy"]["files"])
    syms={s:i+1 for i,s in enumerate(names)}
    sector=np.zeros((len(assets),len(days)),np.int8)
    for item in spec["t2"]:
        path=checked("T2/"+item["path"],item["sha256"])
        history=defaultdict(list)
        fields=["asset","membership_id","valid_from","valid_to","published_at","benchmark","source"]
        for row in pq.ParquetFile(path).read(columns=fields,use_threads=False).to_pylist():
            row["published_at"]=data._stamp(row["published_at"])
            row["valid_from"],row["valid_to"]=str(row["valid_from"])[:10],str(row["valid_to"])[:10]
            history[row["asset"]].append(row)
        for j,d in enumerate(days):
            if not path.name[:10]<=d<=path.name[11:21]:
                continue
            q=by_day[d]
            for x in ranks[q]:
                r=data._membership(history[x],d,cal[d][2]) if x in history else None
                if r and ("13F:"+q+"|") in r["source"] and r["benchmark"] in syms:
                    sector[assets[x],j]=syms[r["benchmark"]]
    key=spec["early_id"]
    admission=early.identity.verify(LAYOUT,key)
    require(admission["binding"]["protocol"]["cutoff_exclusive"]=="2020-01-01" and
            admission["strict_admission"] is False, "Unexpected early proxy")
    schedules=storage.read(local("T3/early-spdr-security-v1/"+key+"/schedules.json"))
    for j,d in enumerate(days):
        if by_day[d] not in admission["audit"] or by_day[d]>"2019Q1":
            continue
        at=cal[d][2]
        schedule=early.at(schedules,d,at)
        if schedule:
            for x in ranks[by_day[d]]:
                r=schedule["members"].get(x)
                if r and r["known"]<=at and r["sector"] in syms:
                    sector[assets[x],j]=syms[r["sector"]]
    return names,sector,bars


def supplement(spec, days, assets, positions, count):
    idx={d:j for j,d in enumerate(days)}
    out=np.full((count,len(SHARED)),np.nan)
    flags=[k for k,name in enumerate(SHARED) if name.endswith("_present")]
    for ref in spec["shared"]:
        path=LAYOUT.path("training","development","t3","long-industry-v1",ref["part"],ref["key"],"panel.parquet")
        require(storage.file_hash(path)==ref["sha"],"Changed enhanced projection")
        cols=["asset","decision_at","feature_at","enhanced"]
        for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=8192,use_threads=False):
            for r in batch.to_pylist():
                x,at,f=r["asset"],r["decision_at"],r["enhanced"]
                if f is None or x not in assets or at[:10] not in idx:
                    continue
                d=at[:10]
                i=positions[assets[x],idx[d]]
                if i<0 or not r["feature_at"] or r["feature_at"]>at or spec["calendar"][d][2]!=at:
                    continue
                require(np.isnan(out[i,0]) and len(f)==len(SHARED) and np.isfinite(f).all() and
                        all(f[k] in (0,1) for k in flags), "Invalid T3 alignment")
                out[i]=f
    return out
